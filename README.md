# MiniCPM5-15B-A2.5B on MacBook Air M1 (8 GB Unified RAM, Zero Swap)

[![Hugging Face Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Memory-safe **Apple Silicon M1 (8 GB unified memory, Metal + Accelerate)** build, launcher, and verified benchmarks for **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts). Runs a **34-effective-layer Looped Transformer** using our reversible `5.46 MiB` Looped `v1.1` adapter, a `16 MiB` FP16 shared-expert precision overlay, and **direct-I/O SSD expert streaming** inside macOS's `5.33 GiB` Metal GPU limit with zero swap thrashing.

- **Engine Patches, Full Zero-Overlap Benchmarks & Training Code:** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Pre-trained Looped Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(100% Apache-2.0)*

---

## 1. Verified 8 GB MacBook Air M1 Benchmarks (Apple Metal)

All accuracy evaluations use deterministic greedy decoding (`temperature=0.0`, `700`-token thinking cap unless noted) with zero macOS-specific retraining.

| Quantization & Configuration | Benchmark Suite | Score | Breakdown | Prefill | Decode (Peak) | Peak RAM / Swap |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **4-Bit (`Q4_K_M`, 192-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **42-Task Local Suite** | **`41/42` (97.6%)** | **`12/12` Math · `10/10` Code · `12/12` Abstention · `0%` loops** | `16.1–21.2` | `4.28–5.26 tok/s` (`5.77`) | `4.69 GiB` / `+0 MiB` swap |
| **4-Bit (`Q4_K_M`, 192-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **32-Task Honesty & Abstention** | **`23/32` (71.9%)** | `12/16` (75%) accurate · `11/16` honest abstention · **`0%` false refusals** | — | — | `0` timeouts |
| **4-Bit (`Q4_K_M`, 192-slot) + Looped `v1.1` (`5.46 MiB`) — Recommended** | **Thinking-Budget Scaling (`256→4K`)** | **`32/32` (100.0%)** | `8/8` across `256`, `700`, `2048`, `4096` caps · **`0` loops** | — | — | `0` timeouts |
| **4-Bit (`Q4_K_M`, 192-slot) + Looped `v1.1` (`5.46 MiB`)** | **48 Unseen Code & Math** | **`35/48` (72.9%)** | `23/28` Coding · `6/10` Math · `6/10` Abstain/QA (`0` timeouts) | — | — | Parity with iPhone |
| **4-Bit (`Q4_K_M`, 192-slot) + Looped RL-Only** | **48 & 100 Unseen Code & Math** | **`39/48` (81.3%)** · **`72/100` (72.0%)** | **`25/28` (`89.3%`)** unseen coding (`48`) · **`44/56`** coding & **`17/22`** math (`100`) | `16.7 tok/s` | `4.22 tok/s` | `0` timeouts, `258 MB` swap |
| **3-Bit (`Q3_gud`, 160-slot) + Looped** | **42-Task Local Suite** | **`39/42` (92.9%)** | `11/12` Math · `8/10` Code · **`12/12` Abstention · `8/8` Anti-Rep** | **`27.4 tok/s`** | **`7.10 tok/s`** (`8.21`) | Under `5.3 GiB` Metal cap |
| *2-Bit (`IQ2_M` + DSpark — speed tier)* | *42-Task Local Suite* | *`36/42` (85.7%)* | *`8/10` Code · `12/12` Abstention · `0.0%` loops* | *`35.8 tok/s`* | *`7.96 tok/s` (`12.81`)* | *Under `5.3 GiB` Metal cap* |

---

## 2. Model Landscape & Precision Comparison on an 8 GB Mac

On an `8 GB` MacBook Air M1, macOS caps Metal GPU allocations at **`~5.33 GiB`**, ruling out full-precision BF16 (`28.0 GiB`), 8-bit `Q8_0` (`14.9 GiB`), and newer ~2× larger models (`Qwen4-35B-A3B`, `Gemma 4 26B / 31B`, `Qwen3.5/3.6/3.8-27B`) without heavy swap thrashing.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Intelligence Density and Weight Footprint" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/blind_vault_rc1_4k_fleet_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/blind_vault_rc1_4k_fleet_light.png">
    <img src="assets/blind_vault_rc1_4k_fleet_light.png" alt="Extended 4K Reasoning Scaling and Cross-Silicon Portability" width="100%">
  </picture>
</p>

| Model / Precision Tier | Params (Total / Active) | Weight Size *(4-Bit)* | Fits `8 GB` M1 (`5.33 GiB` Metal)? | Verified Standing |
| :--- | :---: | :---: | :---: | :--- |
| **Ours: `MiniCPM5-15B` 4-Bit Looped `v1.1`** | **`15B` / `2.5B`** MoE | **`8.58 GiB`** (`4.69 GiB` RSS) | **Yes** (192-slot SSD cache, `0` swap) | **`41/42` & `23/32` honesty on M1**; sweeps stock 4-bit **`11–0–1`** on 12 zero-overlap benchmarks (`2.90×` Olympiads, `-29 pp` SimpleQA hallucinations); wins `4/7` at `4K` cap. |
| `MiniCPM5-15B` Original BF16 / 8-Bit (`Q8_0`) | `15B` / `2.5B` MoE | `28.0 GiB` / `14.9 GiB` | No (BF16) / Slow SSD (`Q8_0`) | Official BF16 unconstrained: `97.3%` AIME '25, `95.8%` AIME '26, `82.1%` LCB v6, `64.4` 36-bench avg. |
| `Qwen3.5-9B` / `Gemma 4 12B` *(similar size)* | `9B–12B` Dense | `18–24 GiB` (`5.5–7.5 GiB`) | `9B` tight / `12B` swaps heavily | Official BF16 36-bench avg: `53.7` (`Qwen3.5-9B`), `51.9` (`Gemma 4 12B`). |
| `Gemma 4 26B-A4B` / `Qwen3.5–3.6 35B-A3B` | `26B–35B` / `3–3.8B` MoE | `48–70 GiB` (`15–20 GiB`) | No (`16–24+ GB` Mac) | Official BF16 36-bench avg: `55.1` (`Gemma 4 26B`), `58.7–59.9` (`Qwen3.5/3.6 35B`). |
| `Qwen4-35B-A3B` *(Dec 2026)* | `35B` / `3B` MoE *(+20B n-gram)* | `105.8 GiB` *(split `16–20 GiB`)* | No (`24–32+ GB` Mac) | Official BF16: `86.9` GPQA, `61.8` DeepSWE v1.1, `51.7` NL2Repo. |
| `Qwen3.5/3.6/3.8-27B` / `Gemma 4 31B` / `Gemma 3 27B` | `27B–31B` Dense | `54–58 GiB` (`16–18 GiB`) | No (`24+ GB` Mac) | Official BF16: `63.0–63.2` avg (`Qwen3.5/3.6-27B`); `89.2` GPQA & `90.3` LCB v6 (`Qwen3.8-27B`); `89.2` AIME '26 (`Gemma 4 31B`). |

*See the [main core repository](https://github.com/punal100/MiniCPM5-Looped-512K) for complete 12-benchmark zero-overlap tables (`700`-token & `4K` budgets) and official model-card citations.*

---

## 3. Mapping the Exact `8 GB` macOS Metal Memory Boundary

| SSD Expert Cache Size (`Q4_K_M`) | Prefill | Sustained Decode | Peak RSS | Swap Behavior | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 64 slots (decode window 32) | `5.36 tok/s` | `3.93 tok/s` | `2,600 MiB` | `0` growth | Pass |
| 96 slots (decode window 44) | `5.74 tok/s` | `4.45 tok/s` | `3,449 MiB` | `0` growth | Pass |
| 128 slots (decode window 44) | `6.59 tok/s` | `4.42 tok/s` | `3,492 MiB` | `0` growth | Pass |
| 128 slots, non-looped baseline | `7.17 tok/s` | `4.75 tok/s` | `3,660 MiB` | `0` growth | Pass |
| 160 slots (decode window 64) | `19.05 tok/s` | `5.29–5.35 tok/s` | `4,387 MiB` | `0` growth | Pass |
| **192 slots (decode window 72 — Recommended)** | **`21.2–22.3 tok/s`** | **`5.26–5.77 tok/s`** | **`4,801 MiB`** | **`0` growth (65 min)** | **`41/42` (97.6%)** |
| 224 slots (decode window 80) | Metal OOM | — | `> 5,330 MiB` | Exceeds M1 cap | Confirms 192-slot ceiling |

### Key macOS Findings
1. **Zero-Swap 15B Looped Reasoning on `8 GB` RAM:** Direct-I/O expert streaming (`--moe-slot-bank 192 --moe-predictor --no-mmap --direct-io`, decode window 72) holds resident memory at `4.69 GiB`—comfortably inside macOS's `5.33 GiB` Metal limit—with `+0 MiB` swap growth and ~3-second warm startup.
2. **Exact Cross-Architecture Portability:** The identical `5.46 MiB` `v1.1` adapter and `16 MiB` FP16 overlay trained on CUDA transfer cleanly to Apple Metal with zero macOS retraining (`41/42` local, `23/32` honesty with `0%` false refusals, `32/32` budget scaling).

## Quick Launch
See [`launch_mac_m1_looped.sh`](./launch_mac_m1_looped.sh).

---

## Licenses & Attribution

- **Repository, Commercial-Safe Adapters (minicpm5_loop_a2_c1_s0240.loopbin, spsa_v1.loopbin), & FP16 Overlay (ovl_set1_shexp20_27_bf16.f16ovl):** [Apache License 2.0](LICENSE) — available on the main hardware-agnostic hub [**punalmanalan/MiniCPM5-Looped-15B-A2.5B**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) and core repo [**punal100/MiniCPM5-Looped-512K**](https://github.com/punal100/MiniCPM5-Looped-512K).
- **Base Model:** [OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Legacy Stage 3 Research Preview (1.1, CC-BY-NC-4.0 — Non-Commercial Research Only):** Benchmarks citing 1.1 (minicpm5_loop_rc1_opsd_r16_s400.loopbin), jetson_stageb_v1, or 
lvr_v1 refer to non-commercial research-only checkpoints archived at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters). For commercial deployments, use the 100% Apache-2.0 Stage 4 stack from [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).
