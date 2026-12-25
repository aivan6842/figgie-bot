"""Serve one frozen imitation checkpoint over a batched JSON HTTP endpoint.

Run with python -m imitation_learning.strategy_rl.server. GET /sample returns model configuration
and input shapes. POST /sample accepts one local array (4, 113), one shared
array (6,), one boolean action mask (16,), and an optional unsigned 64-bit
sampling seed. The response contains a single integer action index.
"""

import argparse
import json
import logging
import threading
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Full, Queue
from time import monotonic

import numpy as np
import torch

from ..paths import BEHAVIOR_ARTIFACTS
from .features import neural_experiment

DEFAULT_CHECKPOINT = BEHAVIOR_ARTIFACTS / "neural_wide_policy.pt"
MAX_REQUEST_BYTES = 65536
LOGGER = logging.getLogger(__name__)


class OpponentHTTPServer(ThreadingHTTPServer):
    """Accept bursts of concurrent environment requests."""

    request_queue_size = 128


class PolicyBatcher:
    """Load one model and collect concurrent requests in a single worker."""

    def __init__(self, checkpoint=DEFAULT_CHECKPOINT, *, device="cpu", batch_size=64, batch_wait_ms=2.0):
        if batch_size < 1 or not np.isfinite(batch_wait_ms) or batch_wait_ms < 0:
            raise ValueError("Batch size must be positive and batch wait must be finite and nonnegative")
        neural = neural_experiment()
        self.model, config = neural.load_policy(checkpoint, device=device)
        self.model.requires_grad_(False)
        self.device = device
        self.configuration = vars(config)
        self.local_shape = (len(neural.SUITS), self.model.encode[0].in_features)
        self.shared_shape = (self.model.score[0].in_features - config.width * (3 + int(config.paired)),)
        self.legal_shape = (len(neural.LABELS),)
        self.batch_size = batch_size
        self.batch_wait = batch_wait_ms / 1000
        self.requests = Queue(maxsize=batch_size * 16)
        self.worker = threading.Thread(target=self._run, name="opponent-policy", daemon=True)
        self.worker.start()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.requests.put(None)
        self.worker.join()

    def metadata(self):
        return {
            "configuration": self.configuration,
            "shapes": {"local": self.local_shape, "shared": self.shared_shape, "legal": self.legal_shape},
        }

    def submit(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        local = np.asarray(payload["local"], dtype=np.float32)
        shared = np.asarray(payload["shared"], dtype=np.float32)
        legal = np.asarray(payload["legal"])
        if local.shape != self.local_shape or shared.shape != self.shared_shape:
            raise ValueError(f"Expected local shape {self.local_shape} and shared shape {self.shared_shape}")
        if not np.all(np.isfinite(local)) or not np.all(np.isfinite(shared)):
            raise ValueError("Features must be finite")
        if legal.shape != self.legal_shape or legal.dtype != np.bool_ or not legal.any():
            raise ValueError(f"Expected a boolean legal mask of shape {self.legal_shape} with a legal action")
        seed = payload.get("seed")
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
            raise ValueError("Seed must be an unsigned 64-bit integer")
        future = Future()
        self.requests.put_nowait((local, shared, legal, seed, future))
        return future

    @torch.inference_mode()
    def _run(self):
        rng = np.random.default_rng()
        while True:
            first = self.requests.get()
            if first is None:
                return
            batch = [first]
            closing = False
            deadline = monotonic() + self.batch_wait
            while len(batch) < self.batch_size:
                try:
                    request = self.requests.get(timeout=max(0, deadline - monotonic()))
                except Empty:
                    break
                if request is None:
                    closing = True
                    break
                batch.append(request)

            local, shared, legal, seeds, futures = zip(*batch)
            try:
                inputs = [torch.from_numpy(np.stack(values)).to(self.device) for values in (local, shared, legal)]
                logits = self.model(*inputs).masked_fill(~inputs[2], -torch.inf)
                probabilities = logits.softmax(dim=1).cpu().numpy().astype(np.float64)
                probabilities /= probabilities.sum(axis=1, keepdims=True)
                actions = [
                    int((rng if seed is None else np.random.default_rng(seed)).choice(len(row), p=row))
                    for row, seed in zip(probabilities, seeds)
                ]
            except Exception as exc:
                LOGGER.exception("Frozen opponent inference failed")
                for future in futures:
                    future.set_exception(exc)
            else:
                for future, action in zip(futures, actions):
                    future.set_result(action)
            if closing:
                return


def handler_for(batcher):
    class OpponentHandler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(10)
            super().setup()

        def log_message(self, format, *args):
            LOGGER.debug(format, *args)

        def respond(self, status, body):
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self):
            if self.path == "/sample":
                self.respond(200, batcher.metadata())
            else:
                self.respond(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if self.path != "/sample":
                self.respond(404, {"error": "Unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > MAX_REQUEST_BYTES:
                    self.respond(413, {"error": "Request body is too large"})
                    return
                if length <= 0:
                    raise ValueError("Request body is required")
                future = batcher.submit(json.loads(self.rfile.read(length)))
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
                self.respond(400, {"error": str(exc)})
                return
            except Full:
                self.respond(503, {"error": "Inference queue is full"})
                return
            try:
                action = future.result(timeout=10)
            except TimeoutError:
                self.respond(503, {"error": "Inference timed out"})
                return
            except Exception:
                self.respond(500, {"error": "Inference failed"})
                return
            self.respond(200, {"action": action})

    return OpponentHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch intra-operation threads")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batch-wait-ms", type=float, default=2.0)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.set_num_threads(args.threads)
    with PolicyBatcher(
        args.checkpoint, device=args.device, batch_size=args.batch_size, batch_wait_ms=args.batch_wait_ms
    ) as batcher, OpponentHTTPServer((args.host, args.port), handler_for(batcher)) as server:
        LOGGER.info("Frozen opponent listening on http://%s:%d/sample", *server.server_address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
