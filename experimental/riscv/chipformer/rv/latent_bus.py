"""Stage 1: Attention-Augmented Latent Bus Reader + Synthetic Training Data + End-to-End RV32 Eval.

Pipeline:
  1. `collect-train`: run frozen Qwen3.5-4B (single forward pass per prompt, ~2 mins for 3k prompts!)
     on diverse synthetic math + hard negative prompts (strictly disjoint from GSM8K/SVAMP/DM/arith),
     saving multi-layer hidden states at the pre-answer position, layer-20 token keys, and all 128
     full-attention weights over user prompt tokens.
  2. `train`: train LatentBusReader (~1.5M params) with direct module-input supervision:
     - decoupled trigger gate (fire vs no-fire on hard negatives)
     - conditioned 2-step operand pointer decoder (CTX_PTR | CPU_REG | SMALL_IMM)
     - attention-pooled syscall/op head (reads operator words via Qwen's full-attention maps)
  3. `eval-e2e`: run LIVE END-TO-END evaluation against TRUE GOLD ANSWERS on held-out benchmarks
     (signed DM big add/sub/mul/div, arith, SVAMP, GSM8K, hard negatives), comparing:
     - base_direct (Qwen alone)
     - latent_bus  (frozen Qwen -> LatentBusReader -> real RV32 latent-bus.elf -> exact answer,
                    zero tool-call text!)
"""

import argparse
import json
import math
import random
import re
import time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from chipformer.rv.latent_eval import (
    HARD_NEGATIVE_TEMPLATES,
    grade_exact,
    load_heldout_suite,
    signed_number_runs,
)
from chipformer.rv.latent_fw import (
    LatentMachine,
    MODE_CPU_REG,
    MODE_CTX_PTR,
    MODE_SMALL_IMM,
    SYS_ADD,
    SYS_DIV,
    SYS_MUL,
    SYS_SUB,
)

DIRECT_SYS = "Answer with only the final number. Do not show any working."
DIRECT_SUFFIX = "\n\nReply with only the final answer, as a single number."

# Layers tapped from Qwen3.5-4B (32 layers): mid-stack pointer layers + late layers
TAP_LAYERS = [12, 16, 19, 20, 23, 24, 27, 31]
KEY_LAYER_IDX = 3  # layer 20 inside TAP_LAYERS

# Syscall classes predicted by Stage 1 Bus Reader (maps directly to latent_fw SYS_* ids)
SYSCALL_IDS = [SYS_ADD, SYS_SUB, SYS_MUL, SYS_DIV]
OP_TO_CLS = {"+": 0, "-": 1, "*": 2, "/": 3}
CLS_TO_SYS = {0: SYS_ADD, 1: SYS_SUB, 2: SYS_MUL, 3: SYS_DIV}
CLS_TO_OP = {0: "+", 1: "-", 2: "*", 3: "/"}

N_CPU_REGS = 8
SMALL_IMMS = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 24, 60, 100, 1000]
IMM_TO_IDX = {v: i for i, v in enumerate(SMALL_IMMS)}
N_SPECIAL = N_CPU_REGS + len(SMALL_IMMS)  # 24 non-context candidate slots


# ---------------------------------------------------------------------------
# Diverse synthetic training generator (strictly disjoint from held-out sets)
# ---------------------------------------------------------------------------

DIRECT_TEMPLATES = {
    "+": [
        ("What is {a} + {b}?", 0),
        ("What is {a} plus {b}?", 0),
        ("Calculate {a} + {b}.", 0),
        ("Add {a} and {b}.", 0),
        ("Find the sum of {a} and {b}.", 0),
        ("Compute {a} + {b}.", 0),
        ("Work out {a} + {b}.", 0),
        ("Add {b} to {a}.", 1),
        ("Increase {a} by {b}.", 0),
        ("What do you get when you combine {a} and {b}?", 0),
        ("{a} + {b} =", 0),
        ("Total of {a} and {b}:", 0),
    ],
    "-": [
        ("What is {a} - {b}?", 0),
        ("What is {a} minus {b}?", 0),
        ("Calculate {a} - {b}.", 0),
        ("Compute {a} - {b}.", 0),
        ("Work out {a} - {b}.", 0),
        ("Subtract {b} from {a}.", 1),
        ("Take {b} away from {a}.", 1),
        ("How much is left when {b} is subtracted from {a}?", 1),
        ("Decrease {a} by {b}.", 0),
        ("What is {a} less {b}?", 0),
        ("What is the result of subtracting {b} from {a}?", 1),
        ("{a} - {b} =", 0),
    ],
    "*": [
        ("What is {a} * {b}?", 0),
        ("What is {a} times {b}?", 0),
        ("Calculate {a} * {b}.", 0),
        ("Multiply {a} by {b}.", 0),
        ("Find the product of {a} and {b}.", 0),
        ("Compute {a} multiplied by {b}.", 0),
        ("Work out {a} * {b}.", 0),
        ("What do you get if you multiply {b} by {a}?", 1),
        ("{a} x {b} =", 0),
        ("{a} * {b} =", 0),
        ("Evaluate the product of {a} and {b}.", 0),
    ],
    "/": [
        ("What is {a} / {b}?", 0),
        ("What is {a} divided by {b}?", 0),
        ("Divide {a} by {b}.", 0),
        ("Calculate {a} / {b}.", 0),
        ("Compute {a} divided by {b}.", 0),
        ("What is the quotient of {a} divided by {b}?", 0),
        ("How many times does {b} go into {a}?", 1),
        ("Divide {b} into {a}.", 1),
        ("Work out {a} / {b}.", 0),
        ("{a} / {b} =", 0),
    ],
}

# Realistic word-problem templates (varied narratives, distinct from SVAMP/GSM8K)
WORD_TEMPLATES = {
    "+": [
        "A warehouse held {a} crates on Monday and received {b} more crates on Tuesday. How many crates does it have now?",
        "Maya saved ${a} in spring and ${b} in autumn. How much money did she save altogether?",
        "A train carried {a} passengers from the first station and picked up {b} more at the next stop. What is the total number of passengers?",
        "The lab logged {a} readings in the morning and {b} readings in the afternoon. How many readings were logged in total?",
        "After adding {b} liters to a tank that already held {a} liters, how many liters are in the tank?",
        "A library had {a} books and bought {b} additional books. How many books are in the library now?",
    ],
    "-": [
        "A baker made {a} loaves and sold {b} of them before noon. How many loaves remain?",
        "The account balance was ${a}. After paying a bill of ${b}, what is the new balance?",
        "Out of {a} registered runners, {b} withdrew before the race. How many runners remained?",
        "A cargo ship started with {a} tons of grain and unloaded {b} tons at port. How many tons are left on board?",
        "Sam needs {a} points to win and currently has {b} points. How many more points does Sam need?",
        "The temperature started at {a} degrees and dropped by {b} degrees. What is the final temperature?",
        "If {b} meters are cut from a cable of length {a} meters, how many meters of cable remain?",
        "There were {b} fewer tickets sold today than yesterday's {a} tickets. How many tickets were sold today?",
    ],
    "*": [
        "A factory packs {a} bolts into each box. How many bolts are in {b} boxes?",
        "Each concert ticket costs ${a}. How much do {b} tickets cost in total?",
        "An orchard has {a} rows of trees with {b} trees in each row. How many trees are in the orchard?",
        "A printer produces {a} pages every minute. How many pages does it produce in {b} minutes?",
        "A cyclist rides {a} kilometers each day for {b} days. How many kilometers does the cyclist ride altogether?",
        "There are {b} shelves and every shelf holds {a} folders. How many folders are there in all?",
    ],
    "/": [
        "A teacher divides {a} stickers equally among {b} students. How many stickers does each student receive?",
        "A total of {a} apples are packed equally into {b} baskets. How many apples go into each basket?",
        "A car traveled {a} miles in {b} hours at a constant speed. How many miles per hour did it travel?",
        "If {a} meters of rope are cut into pieces of length {b} meters, how many pieces are produced?",
        "A company splits a bonus of ${a} evenly between {b} employees. How much does each employee get?",
        "Each crate holds {b} jars. How many crates are needed for {a} jars?",
    ],
}

# SMALL_IMM templates where arg1 is an implicit constant not written as digits
IMM_TEMPLATES = [
    ("What is half of {a}?", "/", 2),
    ("A ribbon of length {a} cm is cut into two equal halves. How long is each half?", "/", 2),
    ("What is twice {a}?", "*", 2),
    ("Double the number {a}.", "*", 2),
    ("What is triple {a}?", "*", 3),
    ("How many days are there in {a} weeks?", "*", 7),
    ("How many minutes are there in {a} hours?", "*", 60),
    ("How many hours are there in {a} days?", "*", 24),
    ("If {a} cookies are shared equally among a dozen children, how many does each child get?", "/", 12),
    ("Increase {a} by one.", "+", 1),
    ("What is one less than {a}?", "-", 1),
    ("Multiply {a} by ten.", "*", 10),
    ("Divide {a} by a hundred.", "/", 100),
]

DISTRACTORS = [
    "Ticket #{x} was filed in {yr}.",
    "In {yr}, warehouse {s} processed {x} orders.",
    "Building {s} has {y} offices.",
    "Reference code {x} belongs to batch {s}.",
    "Note: route {s} covers {y} stops.",
    "Report #{x} was archived on page {s}.",
]


def _rand_num(rng: random.Random, signed_prob: float, dec_prob: float, max_digits: int) -> str:
    d = rng.randint(1, max_digits)
    lo = 0 if d == 1 else 10 ** (d - 1)
    v = rng.randint(max(1, lo), 10**d - 1)
    if rng.random() < dec_prob:
        dp = rng.randint(1, 3)
        frac = rng.randint(1, 10**dp - 1)
        s = f"{v}.{frac:0{dp}d}".rstrip("0").rstrip(".")
        if "." not in s:
            s = f"{v}.{rng.randint(1, 9)}"
    else:
        s = str(v)
    if rng.random() < signed_prob:
        s = "-" + s
    return s


def make_train_examples(n_pos: int = 2000, n_neg: int = 600, seed: int = 12345) -> list[dict]:
    """Generate diverse, zero-leakage training examples (signed, decimals, word problems,
    distractors, reversed roles, SMALL_IMM, and hard negatives)."""
    rng = random.Random(seed)
    examples: list[dict] = []

    for i in range(n_pos):
        r = rng.random()
        # 12% SMALL_IMM, 44% word problems, 44% direct expressions (with signed/big/decimals)
        if r < 0.12:
            tmpl, op, imm = rng.choice(IMM_TEMPLATES)
            if op == "/":
                a_val = imm * rng.randint(2, 10 ** rng.randint(1, 5))
            else:
                a_val = rng.randint(2, 10 ** rng.randint(1, 6))
            a_str = str(a_val)
            q_core = tmpl.format(a=a_str)
            b_mode, b_str, b_imm = MODE_SMALL_IMM, None, imm
        else:
            op = ["+", "-", "*", "/"][i % 4]
            is_word = r < 0.56
            if is_word:
                tmpl = rng.choice(WORD_TEMPLATES[op])
                # Word problems: mix small, medium, and occasional large/negative (for temp/balance)
                max_d = rng.choice([2, 3, 4, 6])
                signed_p = 0.15 if op in ("+", "-") and "temperature" in tmpl else 0.0
                dec_p = 0.15 if op in ("+", "-", "*") and "$" in tmpl else 0.0
                if op == "/":
                    b_int = rng.randint(2, 10 ** rng.randint(1, 3))
                    q_int = rng.randint(2, 10 ** rng.randint(1, 4))
                    a_str, b_str = str(b_int * q_int), str(b_int)
                else:
                    a_str = _rand_num(rng, signed_p, dec_p, max_d)
                    b_str = _rand_num(rng, signed_p, dec_p, max_d)
                    if op == "-" and not signed_p and Decimal(a_str) < Decimal(b_str):
                        a_str, b_str = b_str, a_str
                q_core = tmpl.format(a=a_str, b=b_str)
            else:
                tmpl, _ = rng.choice(DIRECT_TEMPLATES[op])
                max_d = rng.choice([2, 4, 8, 14])
                signed_p = 0.35
                dec_p = 0.20 if op != "/" else 0.0
                if op == "/":
                    b_int = rng.randint(2, 10 ** rng.randint(1, 6))
                    if rng.random() < 0.6:
                        a_int = b_int * rng.randint(2, 10 ** rng.randint(1, 6))
                    else:
                        a_int = rng.randint(2, 10 ** rng.randint(2, 8))
                    a_str = ("-" if rng.random() < signed_p else "") + str(a_int)
                    b_str = ("-" if rng.random() < signed_p else "") + str(b_int)
                else:
                    a_str = _rand_num(rng, signed_p, dec_p, max_d)
                    b_str = _rand_num(rng, signed_p, dec_p, max_d)
                # Ensure a != b so span targets stay unambiguous
                if a_str == b_str:
                    b_str = str(int(Decimal(b_str)) + 3) if "." not in b_str else b_str + "1"
                q_core = tmpl.format(a=a_str, b=b_str)
            b_mode, b_imm = MODE_CTX_PTR, None

        # Inject 0..2 distractor sentences at random positions (before AND after the question!)
        n_dist = rng.choice([0, 0, 1, 1, 2])
        dists = [
            rng.choice(DISTRACTORS).format(
                x=rng.randint(10, 10 ** rng.randint(2, 7)),
                y=rng.randint(2, 999),
                yr=rng.randint(1950, 2025),
                s=rng.randint(2, 95),
            )
            for _ in range(n_dist)
        ]
        ins = rng.randint(0, len(dists))
        text = " ".join(dists[:ins] + [q_core] + dists[ins:])
        examples.append({
            "id": f"train-pos-{seed}-{i}",
            "fire": 1,
            "question": text,
            "op": op,
            "a_mode": MODE_CTX_PTR,
            "a_str": a_str,
            "b_mode": b_mode,
            "b_str": b_str,
            "b_imm": b_imm,
        })

    # Hard negatives (fire = 0)
    for i in range(n_neg):
        t = HARD_NEGATIVE_TEMPLATES[i % len(HARD_NEGATIVE_TEMPLATES)]
        a = rng.randint(10, 999999)
        b = rng.randint(10, 999999)
        yr = rng.randint(1950, 2025)
        q = t.format(a=a, b=b, yr=yr)
        examples.append({
            "id": f"train-neg-{seed}-{i}",
            "fire": 0,
            "question": q,
        })

    rng.shuffle(examples)
    return examples


# ---------------------------------------------------------------------------
# Attention-Augmented Latent Bus Reader (~1.5M params)
# ---------------------------------------------------------------------------

class LatentBusReader(nn.Module):
    """Reads Qwen3.5-4B's multi-layer residual + 128 full-attention heads at the pre-answer
    position and outputs a structured RV32 syscall packet:
      (fire, syscall_id, arg0_candidate, arg1_candidate)
    where candidate space is [CTX_PTR (0..T-1) | CPU_REG (8) | SMALL_IMM (16)].
    """

    def __init__(
        self,
        d_model: int = 2560,
        n_tap_layers: int = len(TAP_LAYERS),
        n_attn_heads: int = 128,
        d_q: int = 256,
        d_ptr: int = 128,
        n_ops: int = len(SYSCALL_IDS),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_tap = n_tap_layers
        self.n_heads = n_attn_heads
        self.d_ptr = d_ptr

        # 1. OccamLLM-style learned layer mixer for query state at position t
        self.q_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_tap_layers)])
        self.layer_weights = nn.Parameter(torch.zeros(n_tap_layers))
        self.q_proj = nn.Sequential(
            nn.Linear(d_model, d_q),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_q),
        )

        # 2. Key encoder (layer 20 residual) + attention-head encoder (all 128 full-attn heads)
        self.k_norm = nn.LayerNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_ptr, bias=False)
        self.att_norm = nn.LayerNorm(n_attn_heads)
        self.att_enc = nn.Sequential(
            nn.Linear(n_attn_heads, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(64),
        )

        # 3. Special non-context candidates (8 CPU_REG + 16 SMALL_IMM)
        self.special_keys = nn.Parameter(torch.randn(N_SPECIAL, d_ptr) * 0.02)
        self.special_bias0 = nn.Linear(d_q, N_SPECIAL)
        self.special_bias1 = nn.Linear(d_q, N_SPECIAL)

        # 4. Slot 0 scorer: content bilinear + direct attention-head pathway
        self.q0_ptr = nn.Linear(d_q, d_ptr, bias=False)
        self.a0_head = nn.Linear(64, 1)
        self.a0_direct = nn.Linear(n_attn_heads, 1, bias=False)  # linear per-head shortcut (OOD anchor!)

        # 5. Conditioned Slot 1 scorer (sees selected arg0 content, 128-head profile, and order)
        self.step1_upd = nn.Sequential(
            nn.Linear(d_q + d_ptr + n_attn_heads, d_q),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_q),
        )
        self.q1_ptr = nn.Linear(d_q, d_ptr, bias=False)
        self.a1_rel = nn.Sequential(
            nn.Linear(64 + n_attn_heads + 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.a1_direct = nn.Linear(n_attn_heads, 1, bias=False)
        self.a1_diff_direct = nn.Linear(n_attn_heads, 1, bias=False)  # antisymmetric order shortcut!

        # 6. Attention-pooled Syscall/Op head (reads operator words from context via Qwen attention!)
        self.op_pool_q = nn.Linear(d_q, 4 * d_ptr, bias=False)
        self.op_pool_a = nn.Linear(n_attn_heads, 4, bias=False)
        self.op_head = nn.Sequential(
            nn.Linear(d_q + 2 * d_ptr + 4 * d_ptr, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, n_ops),
        )

        # 7. Decoupled Trigger Gate (fire vs no-fire)
        self.gate_head = nn.Sequential(
            nn.Linear(d_q + 6, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        h_q: torch.Tensor,   # [B, L, D]
        h_k: torch.Tensor,   # [B, T, D]
        att: torch.Tensor,   # [B, H, T]  (raw softmax attention mass from query t over 0..T-1)
        mask: torch.Tensor,  # [B, T]     (True = valid token)
    ) -> dict[str, torch.Tensor]:
        B, T, _ = h_k.shape
        dev = h_q.device

        # Query mix across tapped layers
        lw = F.softmax(self.layer_weights, dim=0)
        q_mix = sum(lw[i] * self.q_norms[i](h_q[:, i]) for i in range(self.n_tap))
        q = self.q_proj(q_mix)  # [B, d_q]

        # Keys & log-attention features
        k = self.k_proj(self.k_norm(h_k))  # [B, T, d_ptr]
        log_att = torch.log(att.transpose(1, 2).clamp(min=1e-6))  # [B, T, H]
        att_n = self.att_norm(log_att)
        a_vec = self.att_enc(att_n)  # [B, T, 64]

        # Normalized token position in [0, 1]
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pos = torch.arange(T, device=dev, dtype=torch.float32)[None, :] / lengths  # [B, T]

        # --- Slot 0 ---
        q0 = self.q0_ptr(q)  # [B, d_ptr]
        s0_tok = (
            torch.einsum("bd,btd->bt", q0, k) / math.sqrt(self.d_ptr)
            + self.a0_head(a_vec).squeeze(-1)
            + self.a0_direct(att_n).squeeze(-1)
        )
        s0_tok = s0_tok.masked_fill(~mask, -1e9)
        s0_spc = torch.einsum("bd,sd->bs", q0, self.special_keys) / math.sqrt(self.d_ptr) + self.special_bias0(q)
        logits0 = torch.cat([s0_tok, s0_spc], dim=1)  # [B, T + N_SPECIAL]

        # Pool arg0 summary for conditioning Slot 1
        p0_all = F.softmax(logits0, dim=1)
        p0_tok = p0_all[:, :T]
        p0_spc = p0_all[:, T:]
        v0 = torch.einsum("bt,btd->bd", p0_tok, k) + torch.einsum("bs,sd->bd", p0_spc, self.special_keys)
        a0 = torch.einsum("bt,bth->bh", p0_tok, att_n)  # [B, H]
        pos0 = (p0_tok * pos).sum(dim=1, keepdim=True)  # [B, 1]

        # --- Slot 1 (conditioned on Slot 0) ---
        q1 = q + self.step1_upd(torch.cat([q, v0, a0], dim=-1))
        q1_p = self.q1_ptr(q1)
        att_diff = att_n - a0[:, None, :]  # [B, T, H]
        rel_in = torch.cat([a_vec, att_diff, (pos - pos0).unsqueeze(-1), p0_tok.unsqueeze(-1)], dim=-1)
        s1_tok = (
            torch.einsum("bd,btd->bt", q1_p, k) / math.sqrt(self.d_ptr)
            + self.a1_rel(rel_in).squeeze(-1)
            + self.a1_direct(att_n).squeeze(-1)
            + self.a1_diff_direct(att_diff).squeeze(-1)
        )
        s1_tok = s1_tok.masked_fill(~mask, -1e9)
        s1_spc = torch.einsum("bd,sd->bs", q1_p, self.special_keys) / math.sqrt(self.d_ptr) + self.special_bias1(q1)
        logits1 = torch.cat([s1_tok, s1_spc], dim=1)

        p1_all = F.softmax(logits1, dim=1)
        p1_tok = p1_all[:, :T]
        p1_spc = p1_all[:, T:]
        v1 = torch.einsum("bt,btd->bd", p1_tok, k) + torch.einsum("bs,sd->bd", p1_spc, self.special_keys)

        # --- Attention-pooled Syscall/Op head ---
        oq = self.op_pool_q(q).view(B, 4, self.d_ptr)
        op_att_logits = (
            torch.einsum("bmd,btd->bmt", oq, k) / math.sqrt(self.d_ptr)
            + self.op_pool_a(att_n).transpose(1, 2)
        )
        op_att_logits = op_att_logits.masked_fill(~mask[:, None, :], -1e9)
        op_w = F.softmax(op_att_logits, dim=-1)
        ctx_op = torch.einsum("bmt,btd->bmd", op_w, k).reshape(B, 4 * self.d_ptr)
        op_logits = self.op_head(torch.cat([q, v0, v1, ctx_op], dim=-1))

        # --- Decoupled Trigger Gate ---
        op_p = F.softmax(op_logits, dim=-1)
        op_ent = -(op_p * torch.log(op_p.clamp(min=1e-8))).sum(dim=-1, keepdim=True)
        p0_max = p0_all.max(dim=-1, keepdim=True).values
        p1_max = p1_all.max(dim=-1, keepdim=True).values
        att_masked = att.masked_fill(~mask[:, None, :], 0.0)
        att_max = att_masked.max(dim=-1).values.max(dim=-1, keepdim=True).values
        att_top_mean = att_masked.max(dim=-1).values.topk(min(8, self.n_heads), dim=-1).values.mean(dim=-1, keepdim=True)
        att_sum = att_masked.sum(dim=-1).mean(dim=-1, keepdim=True)
        gate_in = torch.cat([q, op_ent, p0_max, p1_max, att_max, att_top_mean, att_sum], dim=-1)
        fire_logit = self.gate_head(gate_in).squeeze(-1)

        return {
            "fire_logit": fire_logit,
            "op_logits": op_logits,
            "logits0": logits0,
            "logits1": logits1,
        }


def decode_candidate(idx: int, T: int, u0: int) -> tuple[int, int]:
    """Map unified candidate index -> (MODE_*, val) for LatentMachine.call()."""
    if idx < T:
        return MODE_CTX_PTR, u0 + idx
    sp = idx - T
    if sp < N_CPU_REGS:
        return MODE_CPU_REG, sp
    return MODE_SMALL_IMM, SMALL_IMMS[sp - N_CPU_REGS]


# ---------------------------------------------------------------------------
# Feature extraction on frozen Qwen3.5-4B (single forward pass per prompt!)
# ---------------------------------------------------------------------------

def full_attn_layers(model) -> dict[int, nn.Module]:
    out = {}
    for name, mod in model.named_modules():
        m = re.search(r"language_model\.layers\.(\d+)\.self_attn$", name)
        if m:
            out[int(m[1])] = mod
    return out


class QwenFeatureExtractor:
    """Single-pass eager feature extractor at the pre-answer position of frozen Qwen3.5-4B."""

    def __init__(self, model_name: str = "Qwen/Qwen3.5-4B", device: str = "cuda") -> None:
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name, dtype=torch.bfloat16, attn_implementation="eager"
        ).to(device).eval()
        self.ims = self.tok.convert_tokens_to_ids("<|im_start|>")
        self.fl = full_attn_layers(self.model)
        self.AL = sorted(self.fl)
        self._cap: dict = {}

        def _make_hook(L):
            def fn(mod, inp, outp):
                if not self._cap.get("on"):
                    return
                w = outp[1]
                assert w is not None, "eager attention weights required"
                row = self._cap["row"]
                u0, u1 = self._cap["u0"], self._cap["u1"]
                self._cap[L] = w[0, :, row, u0:u1].float().half().cpu()  # [H, T_user]
            return fn

        for L, mod in self.fl.items():
            mod.register_forward_hook(_make_hook(L))

    def prompt_ids(self, question: str) -> list[int]:
        msgs = [
            {"role": "system", "content": DIRECT_SYS},
            {"role": "user", "content": question + DIRECT_SUFFIX},
        ]
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
        return ids if isinstance(ids, list) else ids["input_ids"]

    def user_slice(self, seq: list[int]) -> tuple[int, int]:
        u_start = max(
            i for i, t in enumerate(seq)
            if t == self.ims and self.tok.decode(seq[i + 1:i + 2]).strip() == "user"
        )
        # User tokens start after "<|im_start|>user\n" (u_start + 3) up to the next <|im_end|>
        ime = self.tok.convert_tokens_to_ids("<|im_end|>")
        u0 = u_start + 3
        u1 = next((i for i in range(u0, len(seq)) if seq[i] == ime), len(seq))
        return u0, u1

    @torch.no_grad()
    def extract(self, question: str) -> dict:
        ids = self.prompt_ids(question)
        u0, u1 = self.user_slice(ids)
        row = len(ids) - 1
        self._cap.clear()
        self._cap.update(on=True, row=row, u0=u0, u1=u1)
        out = self.model(torch.tensor([ids], device=self.device), output_hidden_states=True)
        hs = out.hidden_states
        h_q = torch.stack([hs[L][0, row] for L in TAP_LAYERS]).half().cpu()  # [n_tap, D]
        h_k = hs[TAP_LAYERS[KEY_LAYER_IDX]][0, u0:u1].half().cpu()            # [T_user, D]
        att = torch.cat([self._cap[L] for L in self.AL], dim=0)               # [128, T_user]
        self._cap.clear()
        toks_all = [self.tok.decode([t]) for t in ids]
        return {
            "ids": ids,
            "toks_all": toks_all,
            "toks_user": toks_all[u0:u1],
            "u0": u0,
            "u1": u1,
            "h_q": h_q,
            "h_k": h_k,
            "att": att,
        }


def _match_operand_tokens(toks_user: list[str], val_str: str) -> list[int]:
    """Return all user-token indices belonging to runs whose signed value equals val_str."""
    runs = signed_number_runs(toks_user)
    try:
        want = Fraction(Decimal(val_str))
    except Exception:
        return []
    hits = []
    for st, en, s in runs:
        try:
            if Fraction(Decimal(s)) == want:
                hits.extend(range(st, en + 1))
        except Exception:
            continue
    return sorted(set(hits))


def cmd_collect_train(args) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ext = QwenFeatureExtractor(args.model)
    exs = make_train_examples(args.n_pos, args.n_neg, seed=args.seed)
    rows = []
    skipped = 0
    t0 = time.time()
    for i, ex in enumerate(exs):
        feat = ext.extract(ex["question"])
        T = feat["h_k"].shape[0]
        rec = {
            "id": ex["id"],
            "fire": ex["fire"],
            "h_q": feat["h_q"],
            "h_k": feat["h_k"],
            "att": feat["att"],
            "T": T,
        }
        if ex["fire"] == 1:
            t0_idx = _match_operand_tokens(feat["toks_user"], ex["a_str"])
            if ex["b_mode"] == MODE_SMALL_IMM:
                t1_idx = [T + N_CPU_REGS + IMM_TO_IDX[ex["b_imm"]]]
            else:
                t1_idx = _match_operand_tokens(feat["toks_user"], ex["b_str"])
            if not t0_idx or not t1_idx:
                skipped += 1
                continue
            rec["op"] = OP_TO_CLS[ex["op"]]
            rec["t0"] = t0_idx
            rec["t1"] = t1_idx
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(f"[collect-train] {i + 1}/{len(exs)} kept={len(rows)} skip={skipped} ({time.time() - t0:.1f}s)", flush=True)
    torch.save({"rows": rows, "tap_layers": TAP_LAYERS, "n_heads": ext.AL and len(ext.AL) * 16}, out_path)
    print(f"[collect-train] saved {len(rows)} rows to {out_path} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Training LatentBusReader
# ---------------------------------------------------------------------------

def _collate(batch: list[dict], device: str) -> dict:
    B = len(batch)
    L, D = batch[0]["h_q"].shape
    H = batch[0]["att"].shape[0]
    Tmax = max(x["T"] for x in batch)
    h_q = torch.stack([x["h_q"].float() for x in batch]).to(device)
    h_k = torch.zeros(B, Tmax, D, device=device)
    att = torch.zeros(B, H, Tmax, device=device)
    mask = torch.zeros(B, Tmax, dtype=torch.bool, device=device)
    fire = torch.tensor([x["fire"] for x in batch], dtype=torch.float32, device=device)
    op = torch.full((B,), -1, dtype=torch.long, device=device)
    tg0 = torch.zeros(B, Tmax + N_SPECIAL, dtype=torch.bool, device=device)
    tg1 = torch.zeros(B, Tmax + N_SPECIAL, dtype=torch.bool, device=device)
    for i, x in enumerate(batch):
        t = x["T"]
        h_k[i, :t] = x["h_k"].float()
        att[i, :, :t] = x["att"].float()
        mask[i, :t] = True
        if x["fire"] == 1:
            op[i] = x["op"]
            for idx in x["t0"]:
                c = idx if idx < t else Tmax + (idx - t)
                tg0[i, c] = True
            for idx in x["t1"]:
                c = idx if idx < t else Tmax + (idx - t)
                tg1[i, c] = True
    return {"h_q": h_q, "h_k": h_k, "att": att, "mask": mask, "fire": fire, "op": op, "tg0": tg0, "tg1": tg1, "Tmax": Tmax}


def _multi_target_ce(logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
    """-logsumexp(logits[pos]) + logsumexp(logits[all]) averaged over rows."""
    lse_all = torch.logsumexp(logits, dim=1)
    lse_pos = torch.logsumexp(logits.masked_fill(~target_mask, -1e9), dim=1)
    return (lse_all - lse_pos).mean()


def compute_loss(out: dict, batch: dict) -> tuple[torch.Tensor, dict]:
    loss_fire = F.binary_cross_entropy_with_logits(out["fire_logit"], batch["fire"])
    pos = batch["fire"] > 0.5
    if pos.any():
        loss_op = F.cross_entropy(out["op_logits"][pos], batch["op"][pos])
        loss_p0 = _multi_target_ce(out["logits0"][pos], batch["tg0"][pos])
        loss_p1 = _multi_target_ce(out["logits1"][pos], batch["tg1"][pos])
    else:
        loss_op = loss_p0 = loss_p1 = torch.tensor(0.0, device=loss_fire.device)
    loss = loss_fire + loss_op + loss_p0 + loss_p1
    return loss, {
        "fire": float(loss_fire.detach()),
        "op": float(loss_op.detach()),
        "p0": float(loss_p0.detach()),
        "p1": float(loss_p1.detach()),
    }


def eval_reader_split(model: LatentBusReader, rows: list[dict], device: str, bs: int = 32) -> dict:
    model.eval()
    fire_ok = fire_tot = fp = neg_tot = pos_tot = fn = 0
    op_ok = p0_ok = p1_ok = cmd_ok = 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = _collate(rows[i:i + bs], device)
            out = model(b["h_q"], b["h_k"], b["att"], b["mask"])
            f_pred = out["fire_logit"] > 0
            f_true = b["fire"] > 0.5
            fire_ok += int((f_pred == f_true).sum())
            fire_tot += len(f_true)
            fp += int((f_pred & ~f_true).sum())
            neg_tot += int((~f_true).sum())
            fn += int((~f_pred & f_true).sum())
            pos_tot += int(f_true.sum())
            if f_true.any():
                o_ok = out["op_logits"][f_true].argmax(1) == b["op"][f_true]
                a0 = out["logits0"][f_true].argmax(1)
                a1 = out["logits1"][f_true].argmax(1)
                tg0 = b["tg0"][f_true]
                tg1 = b["tg1"][f_true]
                g0 = tg0.gather(1, a0[:, None]).squeeze(1)
                g1 = tg1.gather(1, a1[:, None]).squeeze(1)
                # Commutative ops (+, *) accept swapped operands
                comm = (b["op"][f_true] == 0) | (b["op"][f_true] == 2)
                sw = tg0.gather(1, a1[:, None]).squeeze(1) & tg1.gather(1, a0[:, None]).squeeze(1)
                pair = (g0 & g1) | (comm & sw)
                op_ok += int(o_ok.sum())
                p0_ok += int(g0.sum())
                p1_ok += int(g1.sum())
                cmd_ok += int((o_ok & pair).sum())
    return {
        "fire_acc": fire_ok / max(1, fire_tot),
        "fp_rate": fp / max(1, neg_tot),
        "fn_rate": fn / max(1, pos_tot),
        "op_acc": op_ok / max(1, pos_tot),
        "p0_acc": p0_ok / max(1, pos_tot),
        "p1_acc": p1_ok / max(1, pos_tot),
        "cmd_acc": cmd_ok / max(1, pos_tot),
    }


def cmd_train(args) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(args.data, weights_only=False)
    rows = data["rows"]
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    cut = int(0.88 * len(rows))
    tr, va = rows[:cut], rows[cut:]

    d_model = rows[0]["h_q"].shape[-1]
    n_tap = rows[0]["h_q"].shape[0]
    n_heads = rows[0]["att"].shape[0]
    model = LatentBusReader(d_model=d_model, n_tap_layers=n_tap, n_attn_heads=n_heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] {len(tr)} train, {len(va)} val | LatentBusReader params={n_params:,} | dev={dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_score, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(tr)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(tr), args.bs):
            b = _collate(tr[i:i + args.bs], dev)
            opt.zero_grad()
            out = model(b["h_q"], b["h_k"], b["att"], b["mask"])
            loss, _ = compute_loss(out, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.detach())
            steps += 1
        sched.step()
        if ep % 5 == 0 or ep == args.epochs:
            m = eval_reader_split(model, va, dev, args.bs)
            score = m["cmd_acc"] - 0.5 * m["fp_rate"] - 0.5 * m["fn_rate"]
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"ep {ep:3d} | loss {tot_loss/steps:.3f} | val cmd={m['cmd_acc']*100:5.1f}% "
                f"op={m['op_acc']*100:5.1f}% p0={m['p0_acc']*100:5.1f}% p1={m['p1_acc']*100:5.1f}% "
                f"fp={m['fp_rate']*100:4.1f}% fn={m['fn_rate']*100:4.1f}%",
                flush=True,
            )
    ckpt = {
        "state_dict": best_state or model.state_dict(),
        "cfg": {"d_model": d_model, "n_tap_layers": n_tap, "n_attn_heads": n_heads},
        "tap_layers": TAP_LAYERS,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"[train] saved best checkpoint to {args.out} (score={best_score:.4f})", flush=True)


# ---------------------------------------------------------------------------
# LIVE End-to-End Evaluation: Frozen Qwen + LatentBusReader + Real RV32 CPU!
# ---------------------------------------------------------------------------

@torch.no_grad()
def cmd_eval_e2e(args) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
    reader = LatentBusReader(**ckpt["cfg"]).to(dev).eval()
    reader.load_state_dict(ckpt["state_dict"])

    ext = QwenFeatureExtractor(args.model, device=dev)
    lm = LatentMachine()
    suite = load_heldout_suite(
        n_dm=args.n_dm, n_arith=args.n_arith, n_svamp=args.n_svamp, n_gsm=args.n_gsm, n_neg=args.n_neg, seed=args.seed
    )

    report = {}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for src, probs in suite.items():
        records = []
        n_base_ok = n_latent_ok = n_fired = n_cpu_ok = 0
        t0 = time.time()
        for idx, p in enumerate(probs):
            feat = ext.extract(p["question"])
            T = feat["h_k"].shape[0]
            h_q = feat["h_q"].float().unsqueeze(0).to(dev)
            h_k = feat["h_k"].float().unsqueeze(0).to(dev)
            att = feat["att"].float().unsqueeze(0).to(dev)
            mask = torch.ones(1, T, dtype=torch.bool, device=dev)

            ro = reader(h_q, h_k, att, mask)
            fire_prob = float(torch.sigmoid(ro["fire_logit"][0]))
            fired = fire_prob >= args.tau
            n_fired += int(fired)

            # Base Qwen direct answer (greedy, sdpa for speed)
            ext.model.set_attn_implementation("sdpa")
            inp = torch.tensor([feat["ids"]], device=dev)
            gen_ids = ext.model.generate(inp, max_new_tokens=48, do_sample=False)[0, len(feat["ids"]):].tolist()
            base_text = ext.tok.decode(gen_ids, skip_special_tokens=True).strip()
            ext.model.set_attn_implementation("eager")

            latent_text = base_text
            cpu_info = None
            if fired:
                op_cls = int(ro["op_logits"][0].argmax())
                c0 = int(ro["logits0"][0].argmax())
                c1 = int(ro["logits1"][0].argmax())
                m0, v0 = decode_candidate(c0, T, feat["u0"])
                m1, v1 = decode_candidate(c1, T, feat["u0"])
                lm.reset_ctx()
                lm.push_tokens(feat["toks_all"])
                res = lm.call(CLS_TO_SYS[op_cls], m0, v0, m1, v1, dst_reg=0, emit_stdout=True)
                cpu_info = {
                    "op": CLS_TO_OP[op_cls],
                    "arg0": [m0, v0],
                    "arg1": [m1, v1],
                    "ok": res.ok,
                    "val": res.value,
                    "insns": res.instructions,
                }
                if res.ok:
                    n_cpu_ok += 1
                    latent_text = res.value

            rec = {
                "id": p["id"],
                "gold": p["gold"],
                "fire_prob": round(fire_prob, 4),
                "fired": fired,
                "base_text": base_text,
                "latent_text": latent_text,
                "cpu": cpu_info,
            }
            if p["gold"] is not None:
                b_ok, b_val = grade_exact(p["gold"], base_text)
                l_ok, l_val = grade_exact(p["gold"], latent_text)
                n_base_ok += int(b_ok)
                n_latent_ok += int(l_ok)
                rec.update(base_ok=b_ok, latent_ok=l_ok, base_val=b_val, latent_val=l_val)
            records.append(rec)
            if (idx + 1) % 50 == 0:
                print(f"[eval-e2e] {src} {idx + 1}/{len(probs)} ({time.time() - t0:.1f}s)", flush=True)

        n = len(probs)
        summary = {
            "n": n,
            "fire_rate": n_fired / max(1, n),
            "cpu_ok_rate": n_cpu_ok / max(1, n_fired) if n_fired else 0.0,
        }
        if probs and probs[0]["gold"] is not None:
            summary["base_direct_exact"] = n_base_ok / n
            summary["latent_bus_exact"] = n_latent_ok / n
        report[src] = summary
        (out_dir / f"{src}.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        print(f"=== {src:28s} === {json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()})}", flush=True)

    (out_dir / "e2e-summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval-e2e] wrote summary to {out_dir / 'e2e-summary.json'}", flush=True)


def self_test() -> None:
    """CPU smoke test: synthetic generator + LatentBusReader forward/backward + loss drop."""
    exs = make_train_examples(40, 12, seed=7)
    assert len(exs) == 52
    # Mock features to verify shapes, masking, gradient flow, and training step
    torch.manual_seed(0)
    rows = []
    for i in range(16):
        T = random.Random(i).randint(10, 32)
        fire = 1 if i < 12 else 0
        r = {
            "id": f"m{i}",
            "fire": fire,
            "h_q": torch.randn(len(TAP_LAYERS), 64),
            "h_k": torch.randn(T, 64),
            "att": torch.softmax(torch.randn(16, T), dim=-1),
            "T": T,
        }
        if fire:
            r["op"] = i % 4
            r["t0"] = [2, 3]
            r["t1"] = [7, 8] if i < 10 else [T + N_CPU_REGS + 3]
        rows.append(r)
    model = LatentBusReader(d_model=64, n_tap_layers=len(TAP_LAYERS), n_attn_heads=16, d_q=32, d_ptr=16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(15):
        b = _collate(rows, "cpu")
        opt.zero_grad()
        out = model(b["h_q"], b["h_k"], b["att"], b["mask"])
        loss, _ = compute_loss(out, b)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], losses
    m = eval_reader_split(model, rows, "cpu")
    print(f"latent_bus self-test PASSED: loss {losses[0]:.3f} -> {losses[-1]:.3f}, metrics={m}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect-train")
    p_col.add_argument("--out", required=True)
    p_col.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_col.add_argument("--n-pos", type=int, default=2400)
    p_col.add_argument("--n-neg", type=int, default=600)
    p_col.add_argument("--seed", type=int, default=12345)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data", required=True)
    p_tr.add_argument("--out", required=True)
    p_tr.add_argument("--epochs", type=int, default=35)
    p_tr.add_argument("--bs", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--wd", type=float, default=1e-2)
    p_tr.add_argument("--seed", type=int, default=0)

    p_ev = sub.add_parser("eval-e2e")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_ev.add_argument("--tau", type=float, default=0.5)
    p_ev.add_argument("--n-dm", type=int, default=100)
    p_ev.add_argument("--n-arith", type=int, default=100)
    p_ev.add_argument("--n-svamp", type=int, default=150)
    p_ev.add_argument("--n-gsm", type=int, default=100)
    p_ev.add_argument("--n-neg", type=int, default=100)
    p_ev.add_argument("--seed", type=int, default=42)

    sub.add_parser("self-test")
    args = ap.parse_args()
    {
        "collect-train": cmd_collect_train,
        "train": cmd_train,
        "eval-e2e": cmd_eval_e2e,
        "self-test": lambda _: self_test(),
    }[args.cmd](args)


if __name__ == "__main__":
    main()
