# Latent CPU Control — Stage 1: Attention-First Latent Bus + Compiled RV32 CTX Firmware

## What Changed vs Phase 0–0e

1. **Real compiled RV32 firmware (`tests/data/rv/latent-bus.elf`)**:
   - Fixed memory-mapped latent bus at RAM `0x4000` (`env/calc/latent_bus.c`):
     - 8-word syscall mailbox (`ADD, SUB, MUL, DIV, FLOORDIV, MOD, POW, GCD, EVAL_SPAN, MMIO_WRITE, MMIO_READ`)
     - 3 operand modes per slot: `CTX_PTR` (token index), `CPU_REG` (`r0..r7` persistent exact-string registers), `SMALL_IMM`
     - Passive `CTX` buffer (1,024 tokens / 6 KB UTF-8) with a C span-expander that extracts exact signed/decimal/comma numbers from any anchor token index.
   - Fixed a latent bug in `calc.c::shift(0, k)` where shifting zero produced an untrimmed multi-digit zero (`(-0.495) + 0` previously returned `9.505`).
2. **Honest end-to-end gold-answer grading (`chipformer/rv/latent_eval.py`)**:
   - Every benchmark is scored against **true gold rational answers** (`arith_bench` exact `Fraction` equality) — never against Qwen's own tool calls, and never dropping signed rows.
   - Includes 100 hard negative prompts containing distracting numbers (IDs, years, zip codes, comparisons) to measure false-fire rate.
3. **Attention-First Latent Bus Reader (`chipformer/rv/latent_bus.py`, 620,301 params = 0.015% of 4B)**:
   - Qwen3.5-4B is **100% frozen**.
   - Operand pointers read strictly from Qwen's 128 full-attention heads (span-aggregated + per-token + antisymmetric head differences for order), preventing the 2560-dim key overfitting seen in v1.
   - Same-span suppression prevents both slots from landing on two digits of the same number.
   - Trained solely on 3,000 zero-leakage synthetic + hard-negative prompts (~3.4 min single-pass collection on 1 A10G, <1 min training); template-disjoint OOD validation scored 87.6% full command, 98.7% op, 0.0% FP / 0.0% FN.

## Live End-to-End Results (Real RV32 Execution, Zero Tool-Call Text, True Gold Answers)

| Strictly held-out benchmark | n | `base_direct` | `latent_bus` v1 (w/ `k_proj`) | **`latent_bus` v2 (attn-first + `EVAL_SPAN`)** | Fire rate |
|---|---|---|---|---|---|
| `dmx_add_or_sub_big` (full signed + dec) | 100 | 64.0% | 94.0% | **96.0%** (+32 pp) | 100% |
| `dmx_mul_big` (full signed + dec) | 100 | 38.0% | 95.0% | **100.0%** (+62 pp) | 100% |
| `dmx_div_big` (full signed + exact frac) | 100 | 37.0% | 100.0% | **96.0%** (+59 pp) | 100% |
| `arith` (mixed 1-op + multi-op exprs) | 100 | 24.0% | 39.0% | **90.0%** (+66 pp) | 100% |
| `svamp` (word problems, zero-shot) | 150 | 57.3% | 19.3% | **57.3%** (exact tie) | 100% |
| `gsm8k` (multi-step stories) | 100 | 13.0% | 1.0% | 11.0% | 100% |
| `dmx_mul_div_multiple_longer` | 100 | 2.0% | 2.0% | 6.0% | 100% |
| `negatives` (hard non-math prompts) | 100 | — | **0.0% FP** | **0.0% FP** | 0% |

Full machine-readable summary: `stage1-e2e.json`.

## Key Takeaways & Stage 2 Handoff

- **Solved in Stage 1 (frozen Qwen + 620k-param Bus Reader):** single-step signed/decimal/fraction big arithmetic (96–100%), multi-op expressions via `SYS_EVAL_SPAN` (90%, with the 10 misses just truncating the last digit of the trailing number), zero false fires on hard negatives (0/100), and zero-shot parity on SVAMP (57.3% vs 57.3%).
- **Why multi-step stories (`SVAMP` 2-step, `GSM8K`) and deeply nested chains (`dmx_mul_div_multiple_longer`) remain open:** a single pre-answer syscall cannot execute 2–6 sequential reasoning steps or feed intermediate CPU results back into Qwen's thoughts.
- **Stage 2:** unlock a tiny co-adapted LoRA (~0.15% params, KL-anchored) + silent latent bus token + `Return Projector` (`CPU_REG` → `K` soft latent tokens) so Qwen actively chains multiple silent RV32 calls (`r0..r7`), reads exact CPU results latently, and drives general RV32 / MMIO syscalls.
