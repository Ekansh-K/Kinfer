<p align="center">
  <img src="assets/logo.svg" alt="Kinfer" width="310" />
</p>

# Kinfer

Current release **v0.2.0**. Download the wheel or source archive from [GitHub Releases](https://github.com/Ekansh-K/Kinfer/releases/tag/v0.2.0).

Kinfer is an open ML research project and hands-on application built so people can try large multimodal MoE models (`Qwen/Qwen4-35B-A3B`) themselves, see how far inference optimizations can be pushed on constrained dual NVIDIA T4 GPUs, and learn how CUDA kernel tuning, quantization, sparse attention, and speculative decoding work in practice.

For interactive experimentation and benchmarking, it runs `Qwen/Qwen4-35B-A3B` (text + vision, 64K to 256K context) on Kaggle's dual NVIDIA T4 GPUs behind a private HTTPS endpoint supporting both the **OpenAI API** (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and the **Anthropic API** (`/v1/messages`).

Kinfer runs a custom SM75 (Turing) fork of `ninfer-all` (`2026-12-19.6`, [runtime included in v0.1.7](https://github.com/Ekansh-K/Kinfer/releases/tag/v0.1.7), patch in [ninfer-sm75-opt-v3.patch](src/kinfer/configs/patches/ninfer-sm75-opt-v3.patch)) tuned for Kaggle's dual-T4 setup (70 W TDP each, PCIe Gen3) to cut cold 64K prefill TTFT to **38.0 to 39.1 s** (**0.11 s** on warm multi-turn prefix reuse), Vision TTFT to **0.47 to 0.53 s**, and deliver **126 to 138 tps** harmonic decode (`112 to 123 tps` at 64K, `~11%` faster) on `fast` and **114 to 123 tps** (`96 to 102 tps` at 64K, `+4.6%` higher quality than `fast`) on `quality`.

What I have changed in the kernel and runtime:

- **DP4A INT8 Hyper-Connection down-projection (`hyper_connection.cu`, `NINFER_HC_DP4A=1`):** Replaced the FP32 register-spilling Q8_0 down GEMV on Turing SM75 with coalesced `Q8_1` activation quantization and 8x `__dp4a` per block, cutting `hc_down_narrow_q8` kernel time by **46.3%** (`35.6 us` down to `19.1 us` per call).
- **Native FP16 Tensor Core GEMMs (`sm75_mma.cuh`, `sm75_fp16_cublas.cuh`):** Replaced emulated BF16 MMA and cuBLAS SIMT paths on Turing SM75 (GGUF dequantized prefill, Hyper-Connections, MoE router, and BF16/Vision projections) with saturating FP16 Tensor Core GEMMs, cutting 64K prefill TTFT from `50.1 s` upstream down to **38.0 s** (`1,620+ tok/s`) and Vision prefill up to **`1.89x` faster**.
- **SM75 FP16 Tensor Core QSA sparse-attention scoring (`qsa_indexer.cu`) + INT8 QSA indexer:** Added native `mma.sync.aligned.m16n8k8.f32.f16` block-scoring kernels paired with `--qsa-indexer-dtype int8`, `NINFER_QSA_TOP_BLOCKS=256`, and a live `2026-12-19.6` Tesla T4 calibration (`139` measured SM75 routes in [t4-device-profile.json](src/kinfer/configs/t4-device-profile.json)).
- **2x-packed tensor-parallel transfers (`tensor_parallel_words_kernel`), `K=6` token-alpha MoE routing, and prefix reuse:** Packed BF16 inter-GPU word exchanges across PCIe Gen3, paired with balanced dual-T4 splits (`50,50` on `fast`, `48,52` on `quality` at 64K), `--experts-per-token 6 --expert-token-alpha`, DFlash2 (`d7`), and `--prefix-reuse` (`50.1 s -> 0.11 s` warm 64K TTFT, `99.9%` cache reuse on multi-turn coding chats).
- **Cross-platform coding-CLI and app connectors (`clients.py`):** Auto-attaches and syncs OpenCode (`~/.config/opencode/opencode.json`, CLI + App with live `opencode reload`), Codex (`~/.codex/config.toml` + `~/.codex/kinfer-models.json` for direct `/model` selection in Codex CLI and local Codex Desktop App without `-p`), Pi (`~/.pi/agent/models.json` with `maxTokens`), and Claude Code (`~/.claude/settings.json` for CLI and Claude Desktop Code tab with model display names and context guards) across Linux, macOS, and Windows. Stopping or expiring a server automatically hides Kinfer from every connected app's model selector while keeping auto-sync ready for the next start.
- **Fast Kaggle cold start (`81.5 s` best `fast`, `148.9 s` best `quality`):** Mounted weights from a version-pinned public Kaggle dataset, zero-hash parallel per-handle `gcsfuse` prefetching, overlapped `tar`/`cc`/`cloudflared` setup, and live streaming log exit on `tunnel_ready`.

## Install

With `uv` (recommended, Linux / Windows / macOS):

```sh
uv tool install git+https://github.com/Ekansh-K/Kinfer.git
```

Or with `pip` (Python 3.11+):

```sh
pip install git+https://github.com/Ekansh-K/Kinfer.git
```

Update to the latest version (close any running `kinfer` window first on Windows; run in a normal non-admin terminal):

```sh
uv tool install --refresh --force git+https://github.com/Ekansh-K/Kinfer.git
```

## Quick start

Run `kinfer` in your terminal:

```sh
kinfer
```

On first launch, `kinfer` checks for the `kaggle` CLI (installing it automatically if missing), guides you through adding your Kaggle API token (`~/.config/kinfer/accounts.env`, `chmod 600`), checks your GPU quota, and opens an interactive menu.

You can also run commands directly:

```sh
# Configure your Kaggle API token
kinfer setup

# Start a private dual-T4 server (hardened Cloudflare Quick Tunnel)
kinfer serve --preset fast --qsa-top-blocks 256
kinfer serve --preset quality

# Auto-attach active server to OpenCode, Codex CLI, Pi, Claude Code, or view creds for any custom client
kinfer connect opencode      # or: codex | pi | claude | custom

# Quick live Code + Prose + Structured harmonic TPS benchmark
kinfer bench

# Verify health, auth, streaming, and vision
kinfer smoke --vision

# Check status or stop the Kaggle kernel when done
kinfer status
kinfer stop
```

Active connection details (`base_url`, `api_key`, `model = "kinfer-Qwen4-35B"`) are saved in `~/.config/kinfer/session.json` (`chmod 600`). Run `kinfer connect custom` (or **Connect client -> Custom client**) to view Base URL, API key, model name, and shell-escaped Bash/PowerShell env snippets.

## Security and privacy

- **Per-session authentication:** Every remote session generates a 192-bit Bearer API key (`sk-kinfer-...`) saved in `~/.config/kinfer/session.json` (`chmod 600`), and startup smoke checks verify that unauthenticated requests to `/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/completion`, `/tokenize`, and `/props` are rejected. CORS is disabled by default (`--cors` is opt-in).
- **Pinned, verified tunnel binary:** Kinfer downloads a version-pinned `cloudflared` (`2026.12.2`), verifies its SHA-256 checksum across Linux, macOS, and Windows, enables post-quantum edge TLS (`TUNNEL_POST_QUANTUM=true`), and binds metrics to loopback (`--metrics 127.0.0.1:0`).
- **Trust boundary notice:** Cloudflare Quick Tunnels terminate TLS at Cloudflare's edge before forwarding to Kaggle, and prompts and images are processed in plaintext inside Kaggle's container RAM and GPU VRAM. Do not send regulated, confidential, or secret production code through Cloudflare Quick Tunnels or Kaggle GPUs; use `kinfer local` on hardware you control for sensitive workloads.

## Presets and validated TPS

Both presets run 2-GPU tensor parallelism (`50,50` on `fast`, `48,52` on `quality` at 64K) with Vision enabled (`overlay`), the 10.73 GiB Engram table in host RAM (`0.0 MiB` swap), `--experts-per-token 6 --expert-token-alpha`, `--qsa-indexer-dtype int8`, `--prefix-reuse`, and DFlash2 speculative decoding. TPS below is measured with Kinfer's validated chat-templated benchmark (`validated_speed_suite`: 5 short tasks plus 2 non-repeating 64K stdlib code/doc tasks with zero repeated 32-token windows, natural EOS, harmonic mean TPS, and automated repetition-loop rejection).

| Preset | Model | Relative Quality | Overall Harm TPS (Sampled / Greedy) | 64K Harm TPS (Sampled / Greedy) | 64K TTFT (Cold / Warm) | Vision TTFT | Best Cold Start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fast` | `GSQ-RCO-IQ2_S` (13.94 GiB) | Baseline (`~11%` faster) | **126.3 / 137.9 tps** (`140.0` peak G) | **112.4 / 123.4 tps** | **38.0 s / 0.11 s** | **0.47 s** | **81.5 s** (`112.1 s` 5-run mean) |
| `quality` | `UD-Q4_K_M` (23.11 GiB) | **+4.6% vs `fast`** | **114.4 / 122.7 tps** | **95.7 / 101.5 tps** | **39.1 s / 0.11 s** | **0.53 s** | **148.9 s** (`173.0 s` 5-run mean) |

## Benchmark results

All benchmarks ran on Kaggle dual T4 GPUs (Turing SM75, 70 W TDP each) with Vision enabled, `3/3` 64K needle retrieval, and `0.0 MiB` host swap.

### Validated 64K non-repeating chat suite (`v0.1.7` SM75 Fork v3, 0 loops)

| Preset / Config | Context | KV | Split | Short / 64K / Overall Sampled (tps) | Short / 64K / Overall Greedy (tps) | MAT (S / G) | 64K Cold TTFT | Relative Quality |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fast` (`IQ2_S`, `K=6`, `bf16` TP, default) | 65,536 | `rk4v4` | `50,50` | 132.8 / **112.4** / **126.3** | 144.7 / **123.4** / **137.9** | 2.89 / 3.21 | **38.0 s** | Baseline |
| `fast` (`IQ2_S`, `K=6`, `int8` TP prompt) | 65,536 | `rk4v4` | `50,50` | 150.2 / 110.4 / **136.2** | 143.4 / 120.5 / 135.9 | 2.99 / 3.21 | **35.8 s** | - |
| `fast` (`IQ2_S`, lossless `K=8`) | 65,536 | `rk4v4` | `50,50` | 131.6 / 111.5 / 125.2 | 140.4 / 116.7 / 132.8 | 3.04 / 3.25 | 39.2 s | - |
| `quality` (`UD-Q4_K_M`, `K=6`, default) | 65,536 | `int8` | `48,52` | 124.2 / **95.7** / **114.4** | 133.9 / **101.5** / **122.7** | 3.01 / 3.29 | **39.1 s** | **+4.6% vs `fast`** |
| `quality` (`UD-Q4_K_M`, `K=6`, `rk4v4` KV) | 65,536 | `rk4v4` | `48,52` | 117.7 / 93.0 / 109.2 | 132.8 / **103.0** / **122.7** | 2.85 / 3.25 | 39.4 s | +3.1% vs `fast` |
| `quality` (`UD-Q4_K_M`, lossless `K=8`) | 65,536 | `int8` | `48,52` | 118.4 / 94.2 / 110.3 | 132.6 / 96.0 / 119.8 | 3.19 / 3.40 | 40.9 s | - |

### Stretch context checks (128K and 256K memory and prefill verification)

| Preset / Build | Context | KV | Speculation | Decode TPS | Prefill TTFT | Vision TTFT |
| --- | --- | --- | --- | --- | --- | --- |
| `fast` (`IQ2_S`, SM75 fork `b512`) | 131,072 | `rk4v4` | DFlash2 d7 p0.65 | 113.2 | 129.9 s | 0.46 s |
| `fast` (`IQ2_S`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 122.1 | 268.9 s | 0.46 s |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 131,072 | `rk8v4` | DFlash2 d7 p0.65 | 86.6 | 121.4 s | 0.47 s |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 77.5 | 324.6 s | 0.47 s |

*Note: Earlier README figures (`182.4` / `147.5 tps` median at 64K) came from the legacy raw `/completion` synthetic-padding harness, where repetitive filler caused degeneration loops that inflated speculative acceptance. `kinfer bench` measures fresh uncached Code, Prose, and Structured JSON prompts live over the HTTPS tunnel and reports harmonic mean TPS, MAT, and loop checks.*

## How it works

Kinfer mounts [the public serving dataset](https://www.kaggle.com/datasets/ekanshkhullar/kinfer-qwen4-35b-a3b-sm75-v1) in a private Kaggle kernel. NInfer reads the model and the 10.7 GiB Engram table directly from the mount. A Linux helper compiled with `cc -fopenmp` fills NInfer's GPU staging buffers in parallel and enables sequential reads as Engram loads into RAM. If compilation fails, Kinfer stages Engram in temporary storage. Both models already include DFlash2. The mounted path skips pip, Hugging Face downloads, and the quality model rewrite. If Kaggle omits the mount, Kinfer downloads the original files. Use `--no-dataset` to select that path explicitly.

`kinfer serve` defaults to `fast` at 64K. The default for `kinfer local` is `quality`.

Cloudflare starts in parallel while `ninfer-serve` unpacks and loads weights. On the version-pinned Kaggle dataset, Kinfer checks exact file sizes and warms the Linux page cache in parallel across independent `gcsfuse` handles without burning vCPUs on 37 GiB of SHA-256 hashing (`--verify-mounted` opts back into full 8 MiB chunk-merkle SHA-256 verification). Kinfer streams `kaggle kernels logs --follow` live so readiness triggers as soon as `tunnel_ready` arrives.

The startup smoke test measures time from launch through the first nonempty streamed token. `kinfer serve --json` reports this as `smoke.launch_to_first_token_s` alongside `running_s` and `tunnel_s`. The separate `smoke.ttft_s` measures only the chat request.

## Development

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -q
kinfer local --preset fast --tunnel --dry-run
```

See [docs/plan.md](docs/plan.md) for the full optimization log and profiling notes.
