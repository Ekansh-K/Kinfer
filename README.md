# Kinfer

Kinfer v2 runs multimodal `Qwen/Qwen4-35B-A3B` (text and vision) for single-user chat on Kaggle's dual NVIDIA T4 GPUs (2 x 15,360 MiB VRAM, Turing SM75, 70 W TDP each, PCIe Gen3 x16 PHB, ~31.35 GiB host RAM).

Every serving configuration enforces at least 65,536 context tokens with stretch tiers at 131,072 and 262,144 tokens, keeps the 10.73 GiB IQ4_NL Engram table pinned in host RAM (`--ngram-residency ram`, `0.0 MiB` swap), enables Vision (`--vision --vision-residency overlay`), and blocks BF16 KV caches on SM75 Turing.

## Architecture

Kinfer v2 uses NInfer v3 (`2026-12-08.1`, commit `758baa4`, plus our prebuilt SM75 CUDA fork released at `v2.1.0-sm75` from [ninfer-sm75-opt.patch](src/kinfer/configs/patches/ninfer-sm75-opt.patch)) as its sole inference engine after Phase 1 and Phase 2 proved NInfer v3 runs 1.5x to 1.9x faster than `llama.cpp`, scores higher on the 80-task quality suite (`68/80` vs `63/80`), and fits 128K and 256K context on dual T4s where `llama.cpp` runs out of VRAM.

All runtime pins, model digests, and Kaggle jobs live in [src/kinfer/configs/protocol.json](src/kinfer/configs/protocol.json), [src/kinfer/configs/models.json](src/kinfer/configs/models.json), and [src/kinfer/configs/jobs.json](src/kinfer/configs/jobs.json).

## Presets

`python3 -m kinfer.serve` exposes two verified dual-T4 presets across 64K, 128K, and 256K context:

- **`quality` (default).** Uses `WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3` (23.11 GiB, `68/80` = 85.0% on the 80-task quality suite) and automatically attaches RadixArk DFlash2 (`q8_0`, 0.5 GiB) via `scripts.pods.attach_dflash2`. Runs 2-GPU tensor parallelism with `--tensor-split 44,56`, `--spec dflash2 --draft-tokens 7 --draft-min-p 0.65`, `--tensor-parallel-prompt-partials bf16`, `--prefill-chunk 2048` (64K/128K) / `512` (256K), prefix reuse, NInfer fast-path env flags, and context-tiered KV (`int8` at 64K, `rk8v4` at 128K, `rk4v4` at 256K).
- **`fast`.** Uses `WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-v3` (13.94 GiB, `65/80` = 81.25% quality matching `IQ3_S`, bundled DFlash2 `q8_0`, 2.2 GiB lower VRAM) with `--tensor-split 44,56`, `--spec dflash2 --draft-tokens 7 --draft-min-p 0.75`, `--prefill-chunk 2048`, `--tensor-parallel-prompt-partials bf16`, NInfer fast-path env flags, and uniform `rk4v4` KV across 64K, 128K, and 256K.

Context lookup (`--lookup-ngram 8`) is off by default for DFlash2 presets because 8-gram drafts compete with 6-token DFlash2 drafts on repetitive long prompts. For verbatim copy workloads or zero-attach serving on `UD-Q4_K_M`, override with `--spec mtp --draft 2 --draft-min-p 0.5 --tensor-split 45,55 --lookup-ngram 8` (measured at 186.7 TPS on 2K copy).

## Verified dual-T4 benchmarks

All Phase 3 and Phase 4 rows ran on Kaggle dual T4 GPUs with Vision enabled (`overlay`), Engram in RAM, and `0.0 MiB` host swap.

| Preset / Arm | Context | KV | Speculation | 64K+ Code / Prose TPS | TTFT | Vision TTFT | Peak VRAM (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `quality` (`UD-Q4_K_M`, stock `2026-12-08.1`) | 65,536 | `int8` | DFlash2 d7 p0.65 | 118.5 / 176.6 (147.5 med) | 68.2 s | 0.55 s | `[13803, 14099]` |
| `quality` (`UD-Q4_K_M`, SM75 fork `b512` / `b256`) | 65,536 | `int8` | DFlash2 d7 p0.65 | 130.1 code / 196.7 prose (143.0 med) | 57.4 s | 0.56 s | `[13807, 14101]` |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 131,072 | `rk8v4` | DFlash2 d7 p0.65 | 86.6 | 121.4 s | 0.47 s | `[14063, 14397]` |
| `quality` (`UD-Q4_K_M`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 77.5 | 324.6 s | 0.47 s | `[14071, 14307]` |
| `fast` (`GSQ-RCO-IQ2_S`, SM75 fork `b512`) | 65,536 | `rk4v4` | DFlash2 d7 p0.75 | 168.2 / 189.7 (178.9 med) | 61.1 s | 0.46 s | `[9571, 8735]` |
| `fast` (`GSQ-RCO-IQ2_S`, SM75 fork `b256`) | 65,536 | `rk4v4` | DFlash2 d7 p0.65 | 165.3 / 199.6 (182.4 med) | 57.6 s | 0.46 s | `[9575, 8739]` |
| `fast` (`GSQ-RCO-IQ2_S`, SM75 fork `b512`) | 131,072 | `rk4v4` | DFlash2 d7 p0.65 | 113.2 | 129.9 s | 0.46 s | `[9827, 9031]` |
| `fast` (`GSQ-RCO-IQ2_S`, SM75 fork `b256`) | 262,144 | `rk4v4` | DFlash2 d7 p0.65 | 122.1 | 268.9 s | 0.46 s | `[10341, 9801]` |
| Baseline Phase 3 `quality` (`2026-12-07.2`) | 65,536 | `int8` | DFlash2 d6 p0.6 | 80.1 / 134.9 (107.5 med) | 74.5 s | 0.55 s | `[13569, 13781]` |
| Baseline Phase 3 `fast` (`IQ3_S`, `2026-12-07.2`) | 65,536 | `rk8v4` | DFlash2 d6 p0.6 | 92.4 / 144.2 (118.3 med) | 69.9 s | 0.59 s | `[11805, 9801]` |

## Nsight Systems SM75 findings

Node-level `nsys` traces captured on both presets confirm that dual-T4 decode is memory-bandwidth-bound in quantized GGUF matvecs rather than PCIe-bound:

- **Kernel breakdown.** Linear GGUF (`Q8_0`/`Q6_K`/HC) plus MoE expert matvecs take 83.0% of kernel time on `quality` at 512 context (51.1% linear, 31.9% MoE) and 76.3% on `fast` at 64K context (44.2% linear, 32.1% MoE), while sparse attention plus the QSA indexer rises from 3.5% at 512 tokens to 11.0% at 64K tokens.
- **PCIe overhead.** Device-to-device and host copies consume 2.0% to 3.8% of wall time (`59.6 ms` for `839.5 MiB` on `quality`, `74.3 ms` for `1,037.5 MiB` on `fast` at 64K). Enabling `--tensor-parallel-prompt-partials bf16` reduces 8 MiB TP exchange time from `1,333.4 us` to `942.6 us` (-29.3%).
- **GPU balance.** GPU0 stays active 89% to 90% of the window while GPU1 sits at 68% to 70% because GPU0 runs the DFlash2 drafter and selector serially between TP verification steps. Setting `--tensor-split 44,56` on both presets shifts extra expert and linear rows onto GPU1 and keeps dual-T4 VRAM balanced within 250 MiB.

## Quick start: install with `uv` or `pip`

Install the `kinfer` CLI (bundles configs and `kaggle` CLI automatically):

```sh
# With uv (recommended)
uv tool install git+https://github.com/Ekansh-K/Kinfer.git

# Or with pip
pip install git+https://github.com/Ekansh-K/Kinfer.git
```

Then run `kinfer` in your terminal:

```sh
kinfer
```

On first run, `kinfer` checks for the Kaggle CLI (installing it via `uv` or `pip` if missing), walks you through adding one or more Kaggle API tokens into `~/.config/kinfer/accounts.env` (`chmod 600`), verifies live GPU quotas, and opens an interactive menu to launch servers, run benchmarks, and stop sessions.

You can also run every action directly as a subcommand:

```sh
# Guided setup or multi-account management
kinfer setup
kinfer accounts quota
kinfer accounts add

# Launch hosted dual-T4 OpenAI API (auto-picks the account with highest GPU quota,
# downloads our SM75 fork release binary, starts HTTPS tunnel + bearer auth, and runs smoke checks)
kinfer serve --preset fast --qsa-top-blocks 256
kinfer serve --preset quality

# Quick live Code + Prose TPS benchmark (~15 seconds)
kinfer bench

# Health + auth + streaming + vision verification, status, and teardown
kinfer smoke --vision
kinfer status --quotas
kinfer stop
```

Active session details (`base_url`, `api_key`, `model`, Kaggle handle) are saved locally in `~/.config/kinfer/session.json` (`chmod 600`). Point any OpenAI-compatible IDE or agent (Cursor, OpenCode, Continue, OpenAI SDK) or Anthropic client (`/v1/messages`) at `base_url` with `model = "kinfer"` and `api_key` from that file.

## Local checks

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src python3 -m pytest -q
python3 -m compileall -q src tests
kinfer local --preset quality --dry-run
kinfer local --preset quality --context 262144 --dry-run
kinfer local --preset fast --tunnel --dry-run
```

## Kaggle workflow

Package, launch (with automatic queued-job retry), monitor, and collect private dual-T4 jobs through the numbered account selector:

```sh
PYTHONPATH=src python3 -m kinfer.control quota
PYTHONPATH=src python3 -m kinfer.control launch --job phase3-quality-preset
PYTHONPATH=src python3 -m kinfer.control status
PYTHONPATH=src python3 -m kinfer.control logs --job phase3-quality-preset
PYTHONPATH=src python3 -m kinfer.control collect --job phase3-quality-preset
```

See [docs/plan.md](docs/plan.md) for the completed phased roadmap and recorded evidence.
