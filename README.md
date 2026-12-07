# MiniCPM5-Mac-M1-8GB — Running 15B Looped MiniCPM5 on an 8 GB MacBook Air M1 (Zero Swap)

Memory-safe **Apple Silicon M1 (8 GB unified memory, Metal + Accelerate)** build, launcher, and verified benchmarks for **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total parameters, 2.5B active per token). Uses a **34-effective-layer Looped Transformer** (repeating middle layers 12–17 twice), a **16 MB lossless 16-bit shared-expert precision overlay**, and **SSD-backed Mixture-of-Experts streaming** so a 15-billion-parameter model runs without swap thrashing on an 8 GB laptop.

> Engine patches & Jetson reference stack: [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)  
> Pre-trained Looped Adapters & Overlays (`.loopbin`, `.f16ovl`): [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Verified 8 GB MacBook Air M1 Benchmark Matrix

All accuracy evaluations use deterministic decoding (`temperature=0.0`, `max_tokens=1024`) across our 42-task math, Python coding, hallucination/abstention, and repetition-resistance suite with a 700-token reasoning budget.

| Quantization & Mode | Overall Accuracy (42 tasks) | Breakdown | Prefill Speed | Decode Speed (Peak) | Peak RAM / Swap | Notes |
|---|:---:|---|---:|---:|---|---|
| **4-bit (`Q4_K_M`, 192-slot SSD cache — Flagship Recommended)** | **`41/42` (97.6%)** | `11/12` Math · **`10/10` Code** · **`12/12` No-Hallucination** · **`8/8` Anti-Repetition** | `21.2 tok/s` | `5.26 tok/s` (`5.77`) | `4.69 GiB` / `+0 MiB` swap growth | Primary max-intelligence profile; zero swap growth over 65 min; `16/16 (100%)` hard subset |
| **3-bit (`Q3_gud`, 160-slot SSD cache)** | **`39/42` (92.9%)** | `11/12` Math · `8/10` Code · **`12/12` No-Hallucination** · **`8/8` Anti-Repetition** | **`27.4 tok/s`** | **`7.10 tok/s`** (`8.21`) | Under 5.3 GiB Metal limit | Balanced alternative (`+35%` faster decode, `0.0%` non-termination) |
| *2-bit (`IQ2_M` + DSpark — speed-only trade-off)* | *`36/42` (85.7%)* | *`8/10` Code · `12/12` No-Hallucination · `0.0%` cycles* | *`35.8 tok/s`* | *`7.96 tok/s` (`12.81`)* | *Under 5.3 GiB Metal limit* | *Optional speed profile; noticeably lower reasoning/long-context accuracy than 4-bit* |

---

## Mapping the Exact 8 GB macOS Metal Memory Boundary

macOS on an 8 GB M1 enforces a `~5.33 GiB` (`5,461 MiB`) Metal GPU working-set limit. Sweeping the SSD expert cache size empirically mapped the exact cliff:

| SSD Expert Cache Size (`Q4_K_M`) | Prefill | Sustained Decode | Peak RSS | Swap Behavior | Status |
|---|---:|---:|---:|---|---|
| 64 slots (decode window 32) | `5.36 tok/s` | `3.93 tok/s` | `2,600 MiB` | `0` growth | Pass |
| 96 slots (decode window 44) | `5.74 tok/s` | `4.45 tok/s` | `3,449 MiB` | `0` growth | Pass |
| 128 slots (decode window 44) | `6.59 tok/s` | `4.42 tok/s` | `3,492 MiB` | `0` growth | Pass |
| 128 slots, non-looped baseline | `7.17 tok/s` | `4.75 tok/s` | `3,660 MiB` | `0` growth | Pass |
| 160 slots (decode window 64) | `19.05 tok/s` | `5.29–5.35 tok/s` | `4,387 MiB` | `0` growth | Pass |
| **192 slots (decode window 72 — Recommended)** | **`21.2–22.3 tok/s`** | **`5.26–5.77 tok/s`** | **`4,801 MiB`** | **`0` growth (65 min)** | **`41/42 (97.6%)`** |
| 224 slots (decode window 80) | Metal OOM | — | `> 5,330 MiB` | Exceeds M1 cap | Confirms 192-slot limit |

---

## Key Engineering Findings

1. **Zero-Swap 15B Looped Reasoning on 8 GB Unified RAM:** Combining OpenBMB's layout-optimized checkpoint with direct-I/O expert streaming (`--moe-slot-bank 192 --moe-predictor --no-mmap --direct-io`, decode window 72) caps resident memory at `4,801 MiB` (`4.69 GiB`)—comfortably below macOS's `5.33 GiB` Metal limit—with `+0 MiB` swap growth across a 65-minute benchmark and ~3-second warm startup.
2. **Exact Cross-Architecture Transfer Without Retraining:** The same tiny looped adapter (`.loopbin`) and 16-bit shared-expert precision overlay (`.f16ovl`) trained on NVIDIA CUDA transfer directly to Apple Metal with zero macOS-specific tuning, matching the `41/42 (97.6%)` record (`10/10` Code, `12/12` Hallucination, `8/8` Anti-Repetition).
3. **3-Bit & 2-Bit Fast Profiles:** Stepping down to 3-bit (`Q3_gud`) lifts decode speed to `7.10 tok/s` (`8.21` peak) while retaining `39/42 (92.9%)` accuracy, and 2-bit (`IQ2_M`) paired with DSpark speculative drafting reaches `12.81 tok/s` peak with zero hallucinations (`12/12`).

## Quick Launch
See [`launch_mac_m1_looped.sh`](./launch_mac_m1_looped.sh).
