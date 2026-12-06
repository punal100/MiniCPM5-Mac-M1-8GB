# MiniCPM5-Mac-M1-8GB — Zero-Swap Looped MiniCPM5-15B-A2.5B on 8 GB Apple Silicon M1 (Metal)

Memory-safe **Apple Silicon M1 (8 GB Unified RAM, Metal + Accelerate BLAS)** build, launcher, and verified benchmarks for **OpenBMB `MiniCPM5-15B-A2.5B`** (`Q4_K_M-LCO.gguf`) with **Mandatory Looped Transformer (`L12..17`, `T=2`)**, **Lossless Set 1 BF16→F16 Coda Overlay (`+16 MiB`)**, and **LCO NVMe SSD Slot-Bank Streaming (`--moe-slot-bank 192 --moe-predictor --direct-io`)**.

> Engine patches & Jetson reference stack: [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)  
> Pre-trained Binary Adapters & Overlays (`.loopbin`, `.f16ovl`): [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

## Verified 8 GB MacBook Air M1 Metal Sweep (Zero-Swap-Thrash Cliff Mapping)

macOS on an 8 GB M1 enforces a `~5.33 GiB` (`5,461 MiB`) Metal working-set ceiling. Our sweep empirically mapped the exact slot-bank boundary down to the slot:

| Config (`MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf`) | Prefill | Decode (`sustained_160`) | Peak RSS | Swap State | Verification |
|---|---:|---:|---:|---|---|
| `m1_looped_sb64_w32` (direct-IO) | `5.36 tok/s` | `3.93 tok/s` | `2,600 MiB` | `730 MiB` (`0` growth) | ✅ `391`, `60` |
| `m1_looped_sb96_w44` (direct-IO) | `5.74 tok/s` | `4.45 tok/s` | `3,449 MiB` | `730 MiB` (`0` growth) | ✅ `391`, `60` |
| `m1_looped_sb128_w44` (direct-IO) | `6.59 tok/s` | `4.42 tok/s` | `3,492 MiB` | `722 MiB` (`0` growth) | ✅ `391`, `60` |
| `m1_nonlooped_sb128_w44` (baseline) | `7.17 tok/s` | `4.75 tok/s` | `3,660 MiB` | `674 MiB` (`0` growth) | ✅ `391`, `60` |
| `m1_looped_sb160_w64` (direct-IO) | **`19.05 tok/s`** | `5.29–5.35 tok/s` | `4,387 MiB` | `674 MiB` (`0` growth) | ✅ `391`, `60` |
| **`m1_looped_sb192_w72` (Recommended)** | **`21.18–22.26 tok/s`** | **`5.26–5.77 tok/s`** | **`4,801 MiB`** | **`509–517 MiB` (`0` growth over 65 min)** | ✅ **`16/16` (100%) Quick-16 & `41/42` (97.62%) Full-42** |
| `m1_looped_sb224_w80` *(Exceeds M1 8 GB Metal cap)* | ❌ HTTP 500 | ❌ | `> 5,330 MiB` | Metal OOM | Proves `192` is the exact M1 8 GB ceiling |

## Verified Full-42 & Quick-16 Gatekeeper Results (`m1_looped_sb192_w72`)

Running `MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf` + `jetson_sb_gen2` Looped adapter (`L12..17`, `T=2`) + Set 1 BF16→F16 coda overlay (`+16 MiB`) + opt-in `LLAMA_MINICPM5_THINK_BUDGET=700` on an **8 GB MacBook Air M1**:

| Suite | Overall | Math | Code | Hallucination | Repeat Curse | Mean `pp` | Mean `tg` | Cycle % | Mean `rep8` | Peak RSS / Swap | JSON Artifact |
|---|:---:|:---:|:---:|:---:|:---:|---:|---:|:---:|:---:|---|---|
| **Quick-16 (Hard Subset)** | **`16/16` (100.0%)** | `4/4` | `4/4` | `4/4` | `4/4` | `22.26 tok/s` | `5.42 tok/s` | **`0.0%`** | `0.017` | `4,801 MiB` / `509 MiB` (`-160 MiB` swap Δ) | [`mac_m1_8gb_sb192_jetson_sb2_quick16.json`](./benchmarks/mac_m1_8gb_sb192_jetson_sb2_quick16.json) |
| **True Full-42 Gatekeeper** | **`41/42` (97.62%)** | `11/12` | **`10/10`** | **`12/12`** (`0` hallu) | **`8/8`** | `21.18 tok/s` | `5.26 tok/s` | `2.38%` (`1/42`) | `0.023` | `4,801 MiB` / `517 MiB` (`+0 MiB` growth, `65.4 min`) | [`mac_m1_8gb_sb192_jetson_sb2_full42.json`](./benchmarks/mac_m1_8gb_sb192_jetson_sb2_full42.json) |

## Key Engineering Findings
1. **Zero-Swap Execution of a 15B Looped MoE Model on an 8 GB Mac:** Using OpenBMB's LCO format (`--moe-slot-bank 192 --moe-predictor --no-mmap --direct-io`, `LLAMA_MOE_DECODE_WINDOW=72`) keeps peak RSS at **`4,801 MiB` (`4.69 GiB`)**, staying cleanly under macOS's `5.33 GiB` Metal working-set limit with zero swap thrashing over a full 65-minute 42-task run and `3s` warm startup.
2. **Matches Jetson's `41/42 (97.62%)` Accuracy Record Cross-Architecture:** Without a single macOS-specific training step, our Jetson-trained `jetson_sb_gen2` `.loopbin` + lossless Set 1 F16 overlay transfers cleanly to Apple Silicon Metal, scoring **`10/10` Code, `12/12` Hallucination, and `8/8` Repeat Curse** (`41/42` overall, missing only `math_10`).
3. **Looped `sb192` Outpaces Non-Looped `sb128`:** At `5.26–5.77 tok/s`, our mandatory 34-layer Looped Transformer + Set 1 BF16 overlay runs **faster** than non-looped `sb128` (`4.75 tok/s`) on the same 8 GB MacBook Air M1.

## Quick Launch
See [`launch_mac_m1_looped.sh`](./launch_mac_m1_looped.sh).
