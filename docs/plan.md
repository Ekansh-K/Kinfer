# Kinfer v2 plan

Target: multimodal `Qwen/Qwen4-35B-A3B` (text and vision) on Kaggle dual T4 GPUs (2 x 15,360 MiB VRAM, ~31.35 GiB host RAM, SM75 Turing).

## Hard constraints

1. Minimum context floor is 65,536 tokens; stretch tiers are 131,072 and 262,144 tokens.
2. Vision stays enabled in serving and benchmarks (`--vision --vision-residency overlay` in NInfer v3).
3. The 10.73 GiB IQ4_NL Engram table stays pinned in host RAM (`--ngram-residency ram`). Telemetry tracks host RAM, swap (`0.0 MiB` required), and server major page faults.
4. BF16 KV caches are blocked on SM75 Turing; serving uses `int8`, `rk8v4`, `rk4v4`, `k8v4`, or `fp16`.

## Completed phases

1. **Phase 0 (Overhaul).** Removed obsolete Qwen3.8-27B code and 13 GB of legacy artifacts. Built a clean multimodal harness enforcing 64K+ context, RAM-pinned Engram, Vision verification, and SM75 KV guards.
2. **Phase 1 (Dual-engine and split shootout).** Built and benchmarked mainline `llama.cpp` (`qwen4exp`) against NInfer v3 on Kaggle dual T4s across `layer` and `tensor` splits, 64K/128K/256K context, Vision, and retrieval. NInfer v3 with `--tensor-parallel`, `int8` KV, and `overlay` Vision won every tier (`84.4 / 82.6 TPS` at 64K, `0.58 s` Vision TTFT) and fit 256K context cleanly.
3. **Phase 2 (Quantization, speculation, and 80-task quality).** Evaluated `UD-Q4_K_M`, `UD-IQ4_XS`, `GSQ-RCO-IQ3_S` (NInfer v3), and `UD-Q4_K_XL` (`llama.cpp`) on EvalPlus, MMLU-Pro, IFEval, and GSM8K (80 tasks) plus chat-templated multi-turn equivalence and speculative decoding:
   - NInfer v3 `UD-Q4_K_M` led accuracy at `68/80` (85.0%).
   - NInfer v3 `GSQ-RCO-IQ3_S` (`65/80`, 81.25%) matched `UD-IQ4_XS` (`65/80`) while bundling RadixArk DFlash2 `q8_0`.
   - `llama.cpp` `UD-Q4_K_XL` scored lowest (`63/80`, 78.75%), ran 1.5x to 1.9x slower, and ran out of VRAM at 128K.
4. **Phase 3 (NInfer-only cleanup, combined presets, and SM75 Nsight profiling).**
   - Retired unused `llama.cpp` code and upgraded NInfer v3 to `2026-12-07.2` (`1147838`).
   - Added automatic RadixArk DFlash2 `q8_0` attachment (`attach_dflash2_q8_0`) so `UD-Q4_K_M` runs with DFlash2 d6 on dual T4s (`--tensor-split 44,56`, `107.5` median TPS at 64K, `76.6 TPS` at 128K, `79.7 TPS` at 256K, balanced VRAM `[13569, 13781]` to `[14071, 14309]` MiB, `0.0 MiB` swap).
   - Validated the combined `fast` preset (`GSQ-RCO-IQ3_S` + DFlash2 d6 + `rk8v4` + `bf16` prompt partials) across 64K (`118.3` median TPS), 128K (`76.8 TPS`), and 256K (`73.7 TPS`, `327.6 s` TTFT).
   - Found that `--lookup-ngram 8` regresses DFlash2 on repetitive 64K prose (`63.9` vs `122.4 TPS`) and disabled it by default on DFlash2 presets while preserving opt-in `--lookup-ngram 8` for MTP2 / copy-heavy workloads.
   - Captured node-level Nsight Systems traces on both presets, confirming SM75 decode is memory-bandwidth-bound in GGUF matvecs (76% to 83% of kernel time) with a 19% to 22% GPU0>GPU1 duty-cycle skew addressed by `--tensor-split 44,56`.
   - Locked final `quality` and `fast` presets in [src/kinfer/serve.py](../src/kinfer/serve.py).
5. **Phase 4 (SM75 CUDA fork, DFlash2 `d7` high-floor tuning, and `IQ2_S` promotion).**
   - Upgraded NInfer v3 to `2026-12-08.1` (`758baa4`) and built a custom SM75 CUDA fork ([configs/patches/ninfer-sm75-opt.patch](../configs/patches/ninfer-sm75-opt.patch)) with three kernel optimizations: direct saturating FP16 Tensor Cores in `sm75_mma.cuh`, multi-token tiled QSA scoring (`kTileMinTokens=4`) plus runtime `NINFER_QSA_TOP_BLOCKS` in `qsa_indexer.cu`, and 2x-packed BF16 words in `tensor_parallel_words_kernel`.
   - Verified `WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-v3` (13.94 GiB) matches `IQ3_S` on the 80-task quality suite (`65/80` = 81.25%, `12/12` GSM8K, `12/12` HumanEval, `3/3` retrieval, Vision pass, chat matched) while cutting VRAM by 2.2 GiB and reaching `168.2` code / `189.7` prose (`178.9` median, `b512`) and `165.3` code / `199.6` prose (`182.4` median, `57.6 s` TTFT, `b256`) at 64K, `113.2 TPS` at 128K, and `122.1 TPS` (`268.9 s` TTFT) at 256K.
   - Tuned `quality` (`UD-Q4_K_M`, 85.0%) to `d7`, `draft-min-p 0.65`, `--prefill-chunk 2048`, and NInfer fast-path env flags, reaching `147.5` median TPS on stock `2026-12-08.1` (`+37.2%` median, `+47.9%` code) and up to `130.1` code / `196.7` prose / `57.4 s` TTFT (`-23.0%` prefill) with the SM75 fork.
   - Updated `quality` and `fast` presets in [src/kinfer/serve.py](../src/kinfer/serve.py).
