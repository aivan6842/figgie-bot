"""Thread-safe HTTP client for the shared frozen opponent policy."""

import json
from argparse import Namespace
from operator import index
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

DEFAULT_URL = "http://127.0.0.1:8765/sample"


class OpponentClient:
    """Submit prepared features to a shared service using the full sample URL."""

    def __init__(self, url=DEFAULT_URL, *, timeout=10.0):
        self.url = url
        self.timeout = timeout

    def _request(self, payload=None):
        request = Request(self.url)
        if payload is not None:
            request.data = json.dumps(payload, allow_nan=False).encode("utf-8")
            request.add_header("Content-Type", "application/json")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            with exc:
                detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Opponent service returned HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach opponent service at {self.url}: {exc}") from exc

    def configuration(self):
        """Return the model's feature configuration as an argparse.Namespace."""
        return Namespace(**self._request()["configuration"])

    def sample(self, local, shared, legal, *, seed=None):
        """Return the sampled checkpoint action index."""
        payload = {
            "local": np.asarray(local).tolist(),
            "shared": np.asarray(shared).tolist(),
            "legal": np.asarray(legal).tolist(),
        }
        if seed is not None:
            payload["seed"] = index(seed)
        return int(self._request(payload)["action"])
