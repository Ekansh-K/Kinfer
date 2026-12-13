<p align="center">
  <img src="assets/logo.svg" alt="Kinfer" width="310" />
</p>

# Kinfer

Current release **v0.1.6**. Download the wheel or source archive from [GitHub Releases](https://github.com/Ekansh-K/Kinfer/releases/tag/v0.1.6).

Run multimodal `Qwen/Qwen4-35B-A3B` (text + vision, 64K to 256K context) as a private HTTPS API supporting both the **OpenAI API** (`/v1/chat/completions`, `/v1/responses`, `/v1/models`) and the **Anthropic API** (`/v1/messages`) on Kaggle's free dual NVIDIA T4 GPUs.

Kinfer runs a custom-modified SM75 (Turing) fork of the NInfer CUDA kernel ([runtime included in v0.1.6](https://github.com/Ekansh-K/Kinfer/releases/tag/v0.1.6), patch in [ninfer-sm75-opt.patch](src/kinfer/configs/patches/ninfer-sm75-opt.patch)) that I tuned specifically for Kaggle's dual-T4 setup (2 x 15,360 MiB VRAM, 70 W TDP each, PCIe Gen3) to cut 64K prefill TTFT to **44.7 s** (`1,439 tok/s`), Vision TTFT to **0.47–0.53 s**, and reach up to **199.6 t/s** prose and **168.2 t/s** code.

What I have changed in the kernel and runtime so far:

- **Native FP16 Tensor Core GEMMs (`sm75_mma.cuh`, `sm75_fp16_cublas.cuh`):** Replaced emulated BF16 MMA and cuBLAS SIMT paths on Turing SM75 (GGUF dequantized prefill, Hyper-Connections, MoE router, and BF16/Vision projections) with saturating FP16 Tensor Core GEMMs, cutting 64K prefill TTFT from 61.8 s down to **44.7 s** (`1.38x` faster) and Vision prefill up to **`1.89x` faster**.
- **SM75 FP16 Tensor Core QSA sparse-attention scoring (`qsa_indexer.cu`):** Added native `mma.sync.aligned.m16n8k8.f32.f16` block-scoring kernels for both prefill (`32x128`) and decode (`16x256`), plus configurable `NINFER_QSA_TOP_BLOCKS` (`512` exact, `256` faster) and live Tesla T4 calibration (`137` measured SM75 routes in [t4-device-profile.json](src/kinfer/configs/t4-device-profile.json)).
- **2x-packed tensor-parallel transfers (`tensor_parallel_words_kernel`):** Packed BF16 inter-GPU word exchanges across the PCIe link, paired with asymmetric `44,56` dual-T4 splits, tuned DFlash2 (`d7`) speculative decoding, and `GSQ-RCO-IQ2_S` + `rk4v4` KV on `fast`.
- **Fast Kaggle cold start (`81.5 s` best `fast`, `148.9 s` best `quality`):** Mounted weights from a version-pinned public Kaggle dataset, zero-hash parallel per-handle `gcsfuse` prefetching, overlapped `tar`/`cc`/`cloudflared` setup, live streaming log exit on `tunnel_ready`, and 2-account speculative queue racing in `--account auto` mode.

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

On first launch, `kinfer` checks for the `kaggle` CLI (installing it automatically if missing), guides you through adding one or more Kaggle API tokens (`~/.config/kinfer/accounts.env`, `chmod 600`), checks your GPU quotas, and opens an interactive menu.

You can also run commands directly:

```sh
# Manage Kaggle accounts and check live GPU quotas
kinfer setup
kinfer accounts quota
kinfer accounts add

# Start a private dual-T4 server with mounted weights and an HTTPS tunnel
kinfer serve --preset fast --qsa-top-blocks 256
kinfer serve --preset quality

# Auto-attach active server to OpenCode, Codex CLI, Pi, Claude Code, or copy creds for any custom client
kinfer connect opencode      # or: codex | pi | claude | custom

# Quick live Code + Prose TPS benchmark
kinfer bench

# Verify health, auth, streaming, and vision
kinfer smoke --vision

# Check status or stop the Kaggle kernel when done
kinfer status
kinfer stop
```

Active connection details (`base_url`, `api_key`, `model = "kinfer-Qwen4-35B"`) are saved in `~/.config/kinfer/session.json` (`chmod 600`). Run `kinfer connect custom` (or **Connect client -> Custom client**) to view and copy Base URL, API key, model name, and Bash/PowerShell env snippets directly to your clipboard.

## Presets and best TPS

Both presets run 2-GPU tensor parallelism (`--tensor-split 44,56`) with Vision enabled (`overlay`), the 10.73 GiB Engram table in host RAM (`0.0 MiB` swap), and RadixArk DFlash2 speculative decoding.

| Preset | Model | 80-Task Quality | Best Code TPS | Best Prose TPS | 64K Prefill TTFT (`v0.1.6`) | Vision TTFT | Best Cold Start | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fast` | `GSQ-RCO-IQ2_S` (13.94 GiB) | 81.25% (`65/80`) | **168.2 t/s** | **199.6 t/s** | **44.7 s** (`1,439 tok/s`) | **0.47 s** | **81.5 s** (`112.1 s` 5-run mean) | `[9673, 8825]` |
| `quality` | `UD-Q4_K_M` (23.11 GiB) | 85.0% (`68/80`) | **130.1 t/s** | **196.7 t/s** | **45.4 s** (`1,414 tok/s`) | **0.53 s** | **148.9 s** (`173.0 s` 5-run mean) | `[13907, 14221]` |

## Benchmark results

All benchmarks ran on Kaggle dual T4 GPUs (2 x 15,360 MiB VRAM, Turing SM75, 70 W TDP each) with Vision enabled and `0.0 MiB` host swap.

| Preset / Build | Context | KV | Speculation | Code / Prose TPS (Median) | TTFT | Vision TTFT | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `fast` (`IQ2_S`, SM75 fork `b256`) | 65,536 | `rk4v4` | DFlash2 d7 p0.65 | 165.3 / **199.6** (**182.4**) | 57.6 s | 0.46 s | `[9575, 8739]` |
| `fast` (`IQ2_S`, SM75 fork `b512`) | 65,536 | `rk4v4` | DFlash2 d7 p0.75 | **168.2** / 189.7 (178.9) | 61.1 s | 0.46 s | `[9571, 8735]` |
| `fast` (`IQ2_S`, SM75 fork `b512`) | 131,072 | `rk4v4` | DFlash2 d7 p0.65 | 113.2 | 129.9 s | 0.46 s | `[9827, 9031]` |
| `fast` (`IQ2_S`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 122.1 | 268.9 s | 0.46 s | `[10341, 9801]` |
| `quality` (`UD-Q4_K_M`, SM75 fork) | 65,536 | `int8` | DFlash2 d7 p0.65 | **130.1** / **196.7** (143.0) | 57.4 s | 0.56 s | `[13807, 14101]` |
| `quality` (`UD-Q4_K_M`, stock `2026-12-08.1`) | 65,536 | `int8` | DFlash2 d7 p0.65 | 118.5 / 176.6 (**147.5**) | 68.2 s | 0.55 s | `[13803, 14099]` |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 131,072 | `rk8v4` | DFlash2 d7 p0.65 | 86.6 | 121.4 s | 0.47 s | `[14063, 14397]` |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 77.5 | 324.6 s | 0.47 s | `[14071, 14307]` |
| Baseline `quality` (`2026-12-07.2`) | 65,536 | `int8` | DFlash2 d6 p0.6 | 80.1 / 134.9 (107.5) | 74.5 s | 0.55 s | `[13569, 13781]` |
| Baseline `fast` (`IQ3_S`, `2026-12-07.2`) | 65,536 | `rk8v4` | DFlash2 d6 p0.6 | 92.4 / 144.2 (118.3) | 69.9 s | 0.59 s | `[11805, 9801]` |

*Note: `kinfer bench` measures fresh open-ended 256-token prompts live over the Cloudflare HTTPS tunnel (for example, `131.8 t/s` code and `112.8 t/s` prose on `fast`), while the 64K benchmark table above measures sustained decode on the full evaluation suite.*

## How it works

Kinfer mounts [the public serving dataset](https://www.kaggle.com/datasets/ekanshkhullar/kinfer-qwen4-35b-a3b-sm75-v1) in a private Kaggle kernel. NInfer reads the model and the 10.7 GiB Engram table directly from the mount. A Linux helper compiled with `cc -fopenmp` fills NInfer's GPU staging buffers in parallel and enables sequential reads as Engram loads into RAM. If compilation fails, Kinfer stages Engram in temporary storage. Both models already include DFlash2. The mounted path skips pip, Hugging Face downloads, and the quality model rewrite. If Kaggle omits the mount, Kinfer downloads the original files. Use `--no-dataset` to select that path explicitly.

`kinfer serve` defaults to `fast` at 64K. A kernel still marked `QUEUED` 10 seconds after a successful push is deleted and resubmitted until one runs. If Kaggle rate limits a submission, Kinfer retries the same submission after 60 seconds and doubles that delay up to five minutes. Press Ctrl+C to cancel, or use `--max-retries 3` to stop after three attempts. `--queue-wait` sets the wait in seconds. The default for `kinfer local` is `quality`.

Cloudflare starts in parallel while `ninfer-serve` unpacks and loads weights. On the version-pinned Kaggle dataset, Kinfer checks exact file sizes and warms the Linux page cache in parallel across independent `gcsfuse` handles without burning vCPUs on 37 GiB of SHA-256 hashing (`--verify-mounted` opts back into full 8 MiB chunk-merkle SHA-256 verification). Kinfer streams `kaggle kernels logs --follow` live so readiness triggers as soon as `tunnel_ready` arrives, and in `--account auto` mode races two healthy accounts simultaneously to skip queue spikes.

The startup smoke test measures time from launch through the first nonempty streamed token, including queue retries. `kinfer serve --json` reports this as `smoke.launch_to_first_token_s` alongside `attempts`, `running_s`, and `tunnel_s`. The separate `smoke.ttft_s` measures only the chat request.

## Development

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -q
kinfer local --preset fast --tunnel --dry-run
```

See [docs/plan.md](docs/plan.md) for the full optimization log and profiling notes.
