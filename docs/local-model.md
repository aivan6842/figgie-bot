# Run Qwen3.5-4B locally with llama.cpp

[Project overview](../README.md) · [Strategy guide](../strategies/README.md#model-driven-strategy)

These instructions launch a persistent local inference server on an NVIDIA GPU.
For an RTX 3070 with 8 GB VRAM, start with Q4_K_M quantization, an 8,192-token
context, and one inference slot. Leave room for desktop applications and runtime
buffers in addition to the model weights.

The Figgie agentic strategy supports this server through `--base-url`. Running
the local model requires neither an OpenAI API key nor a ChatGPT subscription.
Without `--base-url`, `--model` continues to select OpenAI's hosted API.

### 1. Install build dependencies (Ubuntu)

Check that `nvidia-smi` works in your terminal, then install the build tools:

```bash
sudo apt update
sudo apt install build-essential cmake git curl libssl-dev nvidia-cuda-toolkit
nvcc --version
```

The CUDA version displayed by `nvidia-smi` describes driver compatibility; it
does not confirm that the CUDA compiler toolkit is installed. If `nvcc` is
already installed, use that toolkit. If Ubuntu cannot locate the toolkit
package, follow [NVIDIA's CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
for your Ubuntu release. A working driver does not need replacing merely to
install the toolkit.

### 2. Build llama.cpp with CUDA

Keep the inference engine outside this repository:

```bash
mkdir -p ~/src
cd ~/src
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build --config Release -j 4 --target llama-server
```

If you already have a checkout, use it instead of cloning again. Use a recent
version with Qwen3.5 support. See the upstream
[build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

### 3. Launch the model

```bash
cd ~/src/llama.cpp
./build/bin/llama-server \
  -hf bartowski/Qwen_Qwen3.5-4B-GGUF:Q4_K_M \
  --alias figgie-qwen \
  --host 127.0.0.1 \
  --port 8080 \
  --n-gpu-layers 99 \
  --ctx-size 8192 \
  --parallel 1 \
  --jinja \
  --chat-template-kwargs '{"enable_thinking":false}' \
  --cache-prompt
```

The first launch downloads the model from Hugging Face; later launches reuse
the cached download. Keep this terminal running so the model stays loaded.
Press Ctrl+C to stop it and release its GPU memory. Run the same command to
start it again.

The server listens only on localhost, port 8080 (the Figgie server uses 8765).
These options request GPU offloading, disable thinking for the initial latency
baseline, and enable prompt caching. Check the startup logs for CUDA detection
and GPU layer offloading. Prompt reuse depends on a matching prefix; keep rules
and other stable content before changing market snapshots.

References: [model files](https://huggingface.co/bartowski/Qwen_Qwen3.5-4B-GGUF)
and [server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

### 4. Test inference

In another terminal, check readiness:

```bash
curl --fail http://127.0.0.1:8080/health
```

Wait for model loading to finish if the health endpoint reports that it is
still loading. Then send a test request:

```bash
curl --fail http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "figgie-qwen",
    "messages": [
      {"role": "user", "content": "Reply with: Ready to play Figgie."}
    ],
    "max_tokens": 64,
    "stream": false
  }'
```

The reply should contain generated text under `choices[0].message.content`.
Use `nvidia-smi` to check GPU memory usage and the server logs to inspect timing.
This smoke test verifies local inference, not trading quality or the bot's
decision latency.

### 5. Run the Figgie strategy against llama.cpp

Leave llama.cpp running and, in another terminal, start the bot from this
repository:

```bash
uv run python -m figgie_bot \
  --model figgie-qwen \
  --base-url http://127.0.0.1:8080/v1
```

The base URL must include `/v1`; the strategy appends `/chat/completions`.
Use the alias set with llama.cpp's `--alias`. No OpenAI credentials are sent to
the local endpoint. The strategy requests schema-constrained JSON, disables
thinking, enables prompt reuse, and validates the returned action against the
snapshot. The model stays loaded even when the bot cancels a strategy worker.

Connect the browser adapter and start in **Dry run**. The browser discards
decisions older than 1,000ms by default; in the game page's developer console,
allow a little more headroom for initial prompt processing if needed:

```js
figgieBot.config.maxDecisionAgeMs = 3000
```

New market updates still invalidate obsolete decisions. The default server
timeout remains 10 seconds, with a 9-second inference HTTP timeout. The server
terminal logs llama.cpp token usage, cached tokens (when reported), and timing.
Three sample decisions on the RTX 3070 took approximately 1.03s, 0.63s, and
0.63s; the latter two reused 691 prompt tokens. These are smoke-test results,
not guarantees for larger trade histories or busy markets. Test real snapshots
in dry run before submitting orders.

Fine-tuning is a separate training workflow using the original training-format
weights. This quantized GGUF is the inference artifact; a compatible fine-tuned
model can later be converted and quantized for serving here.
