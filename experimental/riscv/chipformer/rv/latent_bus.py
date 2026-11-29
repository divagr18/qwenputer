"""Stage 1: Attention-First Latent Bus Reader + Synthetic Training Data + End-to-End RV32 Eval.

Key architectural principles (validated by Stage 1 v1 error analysis):
  1. Attention-First Pointers: Qwen3.5's 128 full-attention heads (layers 3,7,11,15,19,23,27,31)
     transfer cleanly across unseen word-problem styles, whereas high-capacity 2560-dim key
     projections overfit training templates. So operand selection uses ONLY Qwen's 128 attention
     heads (span-aggregated + per-token + antisymmetric head differences for operand order),
     preventing template memorization while keeping zero-shot transfer to SVAMP/GSM8K.
  2. Same-Span Suppression: when selecting arg1 != arg0 (CTX_PTR), tokens inside arg0's
     contiguous number span are masked so both slots never land on two digits of the same number.
  3. Typed Syscalls including SYS_EVAL_SPAN: handles binary (+, -, *, /) AND arbitrary multi-op
     expressions (a*b + c, a/b*c/d, ...) directly in compiled RV32 firmware (latent-bus.elf).
  4. Template-Disjoint Validation: validation holds out entire phrasing families so overfitting
     is caught immediately before touching held-out benchmarks.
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
    SYS_EVAL_SPAN,
    SYS_MUL,
    SYS_SUB,
)

DIRECT_SYS = "Answer with only the final number. Do not show any working."
DIRECT_SUFFIX = "\n\nReply with only the final answer, as a single number."

TAP_LAYERS = [12, 16, 19, 20, 23, 24, 27, 31]
KEY_LAYER_IDX = 3  # layer 20

SYSCALL_IDS = [SYS_ADD, SYS_SUB, SYS_MUL, SYS_DIV, SYS_EVAL_SPAN]
OP_TO_CLS = {"+": 0, "-": 1, "*": 2, "/": 3, "expr": 4}
CLS_TO_SYS = {0: SYS_ADD, 1: SYS_SUB, 2: SYS_MUL, 3: SYS_DIV, 4: SYS_EVAL_SPAN}
CLS_TO_OP = {0: "+", 1: "-", 2: "*", 3: "/", 4: "expr"}

N_CPU_REGS = 8
SMALL_IMMS = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 24, 60, 100, 1000]
IMM_TO_IDX = {v: i for i, v in enumerate(SMALL_IMMS)}
N_SPECIAL = N_CPU_REGS + len(SMALL_IMMS)


# ---------------------------------------------------------------------------
# Diverse synthetic training generator (template-grouped for honest OOD val)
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
        ("What is {b} less than {a}?", 1),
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

WORD_TEMPLATES = {
    "+": [
        "A warehouse held {a} crates on Monday and received {b} more crates on Tuesday. How many crates does it have now?",
        "Maya saved ${a} in spring and ${b} in autumn. How much money did she save altogether?",
        "A train carried {a} passengers from the first station and picked up {b} more at the next stop. What is the total number of passengers?",
        "The lab logged {a} readings in the morning and {b} readings in the afternoon. How many readings were logged in total?",
        "After adding {b} liters to a tank that already held {a} liters, how many liters are in the tank?",
        "A library had {a} books and bought {b} additional books. How many books are in the library now?",
        "There are {a} red marbles and {b} blue marbles in a jar. How many marbles are in the jar in all?",
        "A farmer harvested {a} kg of wheat from field A and {b} kg from field B. How many kg did the farmer harvest in total?",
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
        "A studio prints {a} posters per hour. How many posters will it print in {b} hours?",
        "Each packet contains {a} seeds. If Elena buys {b} packets, how many seeds does she have?",
    ],
    "/": [
        "A teacher divides {a} stickers equally among {b} students. How many stickers does each student receive?",
        "A total of {a} apples are packed equally into {b} baskets. How many apples go into each basket?",
        "A car traveled {a} miles in {b} hours at a constant speed. How many miles per hour did it travel?",
        "If {a} meters of rope are cut into pieces of length {b} meters, how many pieces are produced?",
        "A company splits a bonus of ${a} evenly between {b} employees. How much does each employee get?",
        "Each crate holds {b} jars. How many crates are needed for {a} jars?",
        "A baker arranges {a} muffins equally onto {b} trays. How many muffins are on each tray?",
        "A pump moves {a} liters of water over {b} minutes. How many liters per minute does it move?",
    ],
}

EXPR_WRAPPERS = [
    "Calculate {expr}.",
    "What is {expr}?",
    "Evaluate {expr}.",
    "Compute {expr} exactly.",
    "Work out {expr}.",
    "Find the value of {expr}.",
    "{expr} =",
]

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


def _make_multi_expr(rng: random.Random) -> str:
    kind = rng.randint(0, 4)
    if kind == 0:  # a + b + c or a - b + c
        ns = [_rand_num(rng, 0.25, 0.0, rng.choice([2, 5, 9])) for _ in range(rng.choice([3, 4]))]
        ops = [rng.choice(["+", "-"]) for _ in range(len(ns) - 1)]
        s = ns[0]
        for o, n in zip(ops, ns[1:]):
            s += f" {o} {n}"
        return s
    if kind == 1:  # a * b + c  or  a * b - c
        a = _rand_num(rng, 0.2, 0.0, rng.choice([2, 4, 6]))
        b = _rand_num(rng, 0.2, 0.0, rng.choice([2, 4]))
        c = _rand_num(rng, 0.2, 0.0, rng.choice([2, 5, 7]))
        return f"{a} * {b} {rng.choice(['+', '-'])} {c}"
    if kind == 2:  # a * b + c * d
        ns = [_rand_num(rng, 0.15, 0.0, rng.choice([2, 3, 4])) for _ in range(4)]
        return f"{ns[0]} * {ns[1]} {rng.choice(['+', '-'])} {ns[2]} * {ns[3]}"
    if kind == 3:  # a * b * c
        ns = [_rand_num(rng, 0.2, 0.0, rng.choice([2, 3, 4])) for _ in range(3)]
        return f"{ns[0]} * {ns[1]} * {ns[2]}"
    # rational chain like DM mul_div_multiple: ((-a)/b) * (c/d) / e
    k = rng.randint(3, 6)
    parts = []
    for _ in range(k):
        x = rng.randint(1, 30)
        if rng.random() < 0.35:
            x = -x
        parts.append(f"({x})" if x < 0 and rng.random() < 0.6 else str(x))
    s = parts[0]
    for p in parts[1:]:
        s += f" {rng.choice(['*', '/', '*', '/'])} {p}"
    return s


def make_train_examples(n_pos: int = 2400, n_neg: int = 600, seed: int = 12345) -> list[dict]:
    """Generate diverse training examples with template family IDs for template-disjoint val."""
    rng = random.Random(seed)
    examples: list[dict] = []

    for i in range(n_pos):
        r = rng.random()
        if r < 0.18:  # Multi-op expression -> SYS_EVAL_SPAN!
            expr = _make_multi_expr(rng)
            wi = rng.randrange(len(EXPR_WRAPPERS))
            q_core = EXPR_WRAPPERS[wi].format(expr=expr)
            examples.append({
                "id": f"train-expr-{seed}-{i}",
                "group": f"expr-{wi}",
                "fire": 1,
                "question": q_core,
                "op": "expr",
                "expr": expr,
            })
            continue
        if r < 0.28:  # SMALL_IMM
            ti = rng.randrange(len(IMM_TEMPLATES))
            tmpl, op, imm = IMM_TEMPLATES[ti]
            a_val = imm * rng.randint(2, 10 ** rng.randint(1, 5)) if op == "/" else rng.randint(2, 10 ** rng.randint(1, 6))
            a_str = str(a_val)
            q_core = tmpl.format(a=a_str)
            group = f"imm-{ti}"
            b_mode, b_str, b_imm = MODE_SMALL_IMM, None, imm
        else:
            op = ["+", "-", "*", "/"][i % 4]
            is_word = r < 0.68
            if is_word:
                ti = rng.randrange(len(WORD_TEMPLATES[op]))
                tmpl = WORD_TEMPLATES[op][ti]
                group = f"word-{op}-{ti}"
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
                ti = rng.randrange(len(DIRECT_TEMPLATES[op]))
                tmpl, _ = DIRECT_TEMPLATES[op][ti]
                group = f"dir-{op}-{ti}"
                max_d = rng.choice([2, 4, 8, 14])
                signed_p = 0.35
                dec_p = 0.20 if op != "/" else 0.0
                if op == "/":
                    b_int = rng.randint(2, 10 ** rng.randint(1, 6))
                    a_int = b_int * rng.randint(2, 10 ** rng.randint(1, 6)) if rng.random() < 0.6 else rng.randint(2, 10 ** rng.randint(2, 8))
                    a_str = ("-" if rng.random() < signed_p else "") + str(a_int)
                    b_str = ("-" if rng.random() < signed_p else "") + str(b_int)
                else:
                    a_str = _rand_num(rng, signed_p, dec_p, max_d)
                    b_str = _rand_num(rng, signed_p, dec_p, max_d)
                if a_str == b_str:
                    b_str = str(int(Decimal(b_str)) + 3) if "." not in b_str else b_str + "1"
                q_core = tmpl.format(a=a_str, b=b_str)
            b_mode, b_imm = MODE_CTX_PTR, None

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
            "group": group,
            "fire": 1,
            "question": text,
            "op": op,
            "a_mode": MODE_CTX_PTR,
            "a_str": a_str,
            "b_mode": b_mode,
            "b_str": b_str,
            "b_imm": b_imm,
        })

    for i in range(n_neg):
        ti = i % len(HARD_NEGATIVE_TEMPLATES)
        t = HARD_NEGATIVE_TEMPLATES[ti]
        q = t.format(a=rng.randint(10, 999999), b=rng.randint(10, 999999), yr=rng.randint(1950, 2025))
        examples.append({"id": f"train-neg-{seed}-{i}", "group": f"neg-{ti}", "fire": 0, "question": q})

    rng.shuffle(examples)
    return examples


# ---------------------------------------------------------------------------
# Attention-First Latent Bus Reader (~650k params — resists template overfit!)
# ---------------------------------------------------------------------------

def build_span_features(toks_user: list[str], att: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Build per-token span-aggregated attention [H, T] and span_id [T] (-1 if non-number token).

    Every token inside a signed number run gets the SUM of each head's attention over that run,
    matching the pointer signal that transferred across all held-out sources in Phase 0c/0d.
    Non-number tokens keep their own raw token attention (used for SYS_EVAL_SPAN boundaries).
    """
    H, T = att.shape
    span_att = att.clone()
    span_id = torch.full((T,), -1, dtype=torch.long)
    runs = signed_number_runs(toks_user)
    for rid, (st, en, _) in enumerate(runs):
        st_c, en_c = max(0, st), min(T - 1, en)
        if st_c <= en_c:
            mass = att[:, st_c:en_c + 1].sum(dim=1, keepdim=True)
            span_att[:, st_c:en_c + 1] = mass
            span_id[st_c:en_c + 1] = rid
    return span_att, span_id


class LatentBusReader(nn.Module):
    """Attention-First Latent Bus Reader (~650k params).

    - Operand pointers (arg0, arg1) read ONLY from Qwen's 128 full-attention heads (raw + span-summed
      attention mass + antisymmetric head differences), NEVER from raw 2560-dim token keys, so they
      cannot memorize training prompt wording and transfer cleanly OOD.
    - Operation/Syscall classifier reads heavily-regularized multi-layer query residual + attention-
      pooled operator features.
    - Decoupled Trigger Gate separates math vs hard negatives.
    """

    def __init__(
        self,
        d_model: int = 2560,
        n_tap_layers: int = len(TAP_LAYERS),
        n_attn_heads: int = 128,
        d_q: int = 192,
        n_ops: int = len(SYSCALL_IDS),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_tap = n_tap_layers
        self.n_heads = n_attn_heads
        self.n_ops = n_ops

        # 1. Learned layer mixer (heavy dropout for OOD op/gate generalization)
        self.q_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_tap_layers)])
        self.layer_weights = nn.Parameter(torch.zeros(n_tap_layers))
        self.q_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_q),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_q),
        )

        # 2. Pure attention-head features (style-invariant!)
        # Per token: [raw_att (128), log_span_att (128), is_num (1)] -> 257 dims
        self.att_raw_scale = nn.Parameter(torch.ones(1) * 10.0)
        self.span_norm = nn.LayerNorm(n_attn_heads)

        # Op head: layer-20 direct linear shortcut (Phase 0e proved strong wd linear transfers best!)
        # + attention-head summary over number/non-number tokens
        self.op_linear = nn.Linear(d_model, n_ops)
        self.op_mlp = nn.Sequential(
            nn.Linear(d_q + n_attn_heads + 4, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_ops),
        )

        # 3. Slot 0 scorer: pure attention-head linear weights + op-conditioned modulation (NO h_k!)
        # Separate head-weight profiles per op class (e.g. '-' vs '/' vs 'expr' boundary!)
        self.w_p0_span = nn.Linear(n_attn_heads, n_ops, bias=False)
        self.w_p0_raw = nn.Linear(n_attn_heads, n_ops, bias=False)
        self.b_p0_num = nn.Parameter(torch.zeros(n_ops))
        self.b_p0_pos = nn.Parameter(torch.zeros(n_ops))  # linear position bias (helps expr start!)
        self.spc0_head = nn.Linear(d_q + n_ops, N_SPECIAL)

        # 4. Slot 1 scorer: conditioned on op + arg0's attention profile (antisymmetric order!)
        self.w_p1_span = nn.Linear(n_attn_heads, n_ops, bias=False)
        self.w_p1_raw = nn.Linear(n_attn_heads, n_ops, bias=False)
        self.w_p1_diff = nn.Linear(n_attn_heads, n_ops, bias=False)  # log(span_att[j]) - log(span_att[a0])
        self.b_p1_num = nn.Parameter(torch.zeros(n_ops))
        self.b_p1_relpos = nn.Parameter(torch.zeros(n_ops))  # sign(pos[j] - pos[a0])
        self.b_p1_same_span = nn.Parameter(torch.full((n_ops,), -6.0))
        self.spc1_head = nn.Linear(d_q + n_ops, N_SPECIAL)

        # 5. Decoupled Trigger Gate
        self.gate_head = nn.Sequential(
            nn.Linear(d_q + 6, 96),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        h_q: torch.Tensor,       # [B, L, D]
        att: torch.Tensor,       # [B, H, T]  raw softmax attention
        span_att: torch.Tensor,  # [B, H, T]  span-summed attention
        span_id: torch.Tensor,   # [B, T]     int (-1 = non-number)
        mask: torch.Tensor,      # [B, T]     bool
    ) -> dict[str, torch.Tensor]:
        B, H, T = att.shape
        dev = att.device

        lw = F.softmax(self.layer_weights, dim=0)
        q_mix = sum(lw[i] * self.q_norms[i](h_q[:, i]) for i in range(self.n_tap))
        q = self.q_proj(q_mix)  # [B, d_q]

        att_t = att.transpose(1, 2)             # [B, T, H]
        satt_t = span_att.transpose(1, 2)       # [B, T, H]
        log_satt = self.span_norm(torch.log(satt_t.clamp(min=1e-5)))  # [B, T, H]
        is_num = (span_id >= 0).float()         # [B, T]

        # Global attention summary for op & gate
        n_nums = (span_id.max(dim=1, keepdim=True).values + 1).clamp(min=0).float()  # [B, 1]
        att_num_sum = (att_t * is_num.unsqueeze(-1)).sum(dim=1)  # [B, H]
        att_nonnum_sum = (att_t * (1.0 - is_num).unsqueeze(-1)).sum(dim=1).mean(dim=-1, keepdim=True)
        att_max = att_t.masked_fill(~mask.unsqueeze(-1), 0.0).max(dim=1).values  # [B, H]

        # --- Syscall / Op logits (predicted FIRST so pointers condition cleanly on op!) ---
        op_stats = torch.cat([
            n_nums / 10.0,
            (n_nums > 2).float(),
            att_nonnum_sum,
            att_max.max(dim=-1, keepdim=True).values,
        ], dim=-1)
        # Layer 20 normalized residual direct shortcut + MLP
        h20 = self.q_norms[KEY_LAYER_IDX](h_q[:, KEY_LAYER_IDX])
        op_logits = self.op_linear(h20) + 0.5 * self.op_mlp(torch.cat([q, att_num_sum, op_stats], dim=-1))
        op_p = F.softmax(op_logits, dim=-1)  # [B, n_ops]

        # Normalized token position [0, 1]
        lengths = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        pos = torch.arange(T, device=dev, dtype=torch.float32)[None, :] / lengths  # [B, T]

        # --- Slot 0 (pure attention-head pointer, conditioned on op_p) ---
        sc0_all = (
            self.w_p0_span(satt_t) * self.att_raw_scale
            + self.w_p0_raw(att_t) * self.att_raw_scale
            + is_num.unsqueeze(-1) * self.b_p0_num[None, None, :]
            + pos.unsqueeze(-1) * self.b_p0_pos[None, None, :]
        )  # [B, T, n_ops]
        s0_tok = torch.einsum("bto,bo->bt", sc0_all, op_p).masked_fill(~mask, -1e9)
        s0_spc = self.spc0_head(torch.cat([q, op_p], dim=-1))
        logits0 = torch.cat([s0_tok, s0_spc], dim=1)

        # Soft-pool Slot 0's span attention profile & span identity
        p0_all = F.softmax(logits0, dim=1)
        p0_tok = p0_all[:, :T]
        a0_log = torch.einsum("bt,bth->bh", p0_tok, log_satt)  # [B, H]
        pos0 = (p0_tok * pos).sum(dim=1, keepdim=True)         # [B, 1]

        # Soft indicator of whether token j shares Slot 0's span_id
        # (Exact argmax span during eval, soft expectation during train)
        top0_tok = s0_tok.argmax(dim=1)                        # [B]
        top0_sid = span_id.gather(1, top0_tok[:, None])        # [B, 1]
        same_span = ((span_id == top0_sid) & (top0_sid >= 0)).float()  # [B, T]

        # --- Slot 1 (antisymmetric attention-head difference + same-span suppression!) ---
        log_diff = log_satt - a0_log.unsqueeze(1)  # [B, T, H]
        rel_pos = torch.tanh(5.0 * (pos - pos0))   # [B, T] in (-1, +1)
        sc1_all = (
            self.w_p1_span(satt_t) * self.att_raw_scale
            + self.w_p1_raw(att_t) * self.att_raw_scale
            + self.w_p1_diff(log_diff)
            + is_num.unsqueeze(-1) * self.b_p1_num[None, None, :]
            + rel_pos.unsqueeze(-1) * self.b_p1_relpos[None, None, :]
            + same_span.unsqueeze(-1) * self.b_p1_same_span[None, None, :]
        )  # [B, T, n_ops]
        s1_tok = torch.einsum("bto,bo->bt", sc1_all, op_p).masked_fill(~mask, -1e9)
        s1_spc = self.spc1_head(torch.cat([q, op_p], dim=-1))
        logits1 = torch.cat([s1_tok, s1_spc], dim=1)

        # --- Decoupled Trigger Gate ---
        op_ent = -(op_p * torch.log(op_p.clamp(min=1e-8))).sum(dim=-1, keepdim=True)
        p0_max = p0_all.max(dim=-1, keepdim=True).values
        p1_max = F.softmax(logits1, dim=1).max(dim=-1, keepdim=True).values
        gate_in = torch.cat([
            q,
            op_ent,
            p0_max,
            p1_max,
            att_max.max(dim=-1, keepdim=True).values,
            att_max.topk(min(8, H), dim=-1).values.mean(dim=-1, keepdim=True),
            n_nums / 10.0,
        ], dim=-1)
        fire_logit = self.gate_head(gate_in).squeeze(-1)

        return {
            "fire_logit": fire_logit,
            "op_logits": op_logits,
            "logits0": logits0,
            "logits1": logits1,
        }


def decode_candidate(idx: int, T: int, u0: int) -> tuple[int, int]:
    if idx < T:
        return MODE_CTX_PTR, u0 + idx
    sp = idx - T
    if sp < N_CPU_REGS:
        return MODE_CPU_REG, sp
    return MODE_SMALL_IMM, SMALL_IMMS[sp - N_CPU_REGS]


# ---------------------------------------------------------------------------
# Feature extraction on frozen Qwen3.5-4B (single forward pass per prompt)
# ---------------------------------------------------------------------------

def full_attn_layers(model) -> dict[int, nn.Module]:
    out = {}
    for name, mod in model.named_modules():
        m = re.search(r"language_model\.layers\.(\d+)\.self_attn$", name)
        if m:
            out[int(m[1])] = mod
    return out


class QwenFeatureExtractor:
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
                self._cap[L] = w[0, :, row, u0:u1].float().half().cpu()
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
        h_q = torch.stack([hs[L][0, row] for L in TAP_LAYERS]).half().cpu()
        att = torch.cat([self._cap[L] for L in self.AL], dim=0)  # [128, T_user]
        self._cap.clear()
        toks_all = [self.tok.decode([t]) for t in ids]
        toks_user = toks_all[u0:u1]
        span_att, span_id = build_span_features(toks_user, att.float())
        return {
            "ids": ids,
            "toks_all": toks_all,
            "toks_user": toks_user,
            "u0": u0,
            "u1": u1,
            "h_q": h_q,
            "att": att,
            "span_att": span_att.half(),
            "span_id": span_id,
        }


def _match_operand_tokens(toks_user: list[str], val_str: str) -> list[int]:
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


def _match_expr_span(toks_user: list[str], expr: str) -> tuple[int, int] | None:
    """Locate start and end token indices of an expression substring inside toks_user."""
    full = ""
    tok_of_char = []
    for ti, s in enumerate(toks_user):
        full += s
        tok_of_char.extend([ti] * len(s))
    idx = full.find(expr)
    if idx < 0:
        return None
    return tok_of_char[idx], tok_of_char[idx + len(expr) - 1]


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
        T = feat["att"].shape[1]
        rec = {
            "id": ex["id"],
            "group": ex["group"],
            "fire": ex["fire"],
            "h_q": feat["h_q"],
            "att": feat["att"],
            "span_att": feat["span_att"],
            "span_id": feat["span_id"].to(torch.int16),
            "T": T,
        }
        if ex["fire"] == 1:
            if ex["op"] == "expr":
                sp = _match_expr_span(feat["toks_user"], ex["expr"])
                if sp is None:
                    skipped += 1
                    continue
                t0_idx, t1_idx = [sp[0]], [sp[1]]
            else:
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
        if (i + 1) % 250 == 0:
            print(f"[collect-train] {i + 1}/{len(exs)} kept={len(rows)} skip={skipped} ({time.time() - t0:.1f}s)", flush=True)
    torch.save({"rows": rows, "tap_layers": TAP_LAYERS, "n_heads": len(ext.AL) * 16}, out_path)
    print(f"[collect-train] saved {len(rows)} rows to {out_path} in {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Training LatentBusReader (Template-Disjoint Validation!)
# ---------------------------------------------------------------------------

def _collate(batch: list[dict], device: str) -> dict:
    B = len(batch)
    H = batch[0]["att"].shape[0]
    Tmax = max(x["T"] for x in batch)
    h_q = torch.stack([x["h_q"].float() for x in batch]).to(device)
    att = torch.zeros(B, H, Tmax, device=device)
    span_att = torch.zeros(B, H, Tmax, device=device)
    span_id = torch.full((B, Tmax), -1, dtype=torch.long, device=device)
    mask = torch.zeros(B, Tmax, dtype=torch.bool, device=device)
    fire = torch.tensor([x["fire"] for x in batch], dtype=torch.float32, device=device)
    op = torch.full((B,), -1, dtype=torch.long, device=device)
    tg0 = torch.zeros(B, Tmax + N_SPECIAL, dtype=torch.bool, device=device)
    tg1 = torch.zeros(B, Tmax + N_SPECIAL, dtype=torch.bool, device=device)
    for i, x in enumerate(batch):
        t = x["T"]
        att[i, :, :t] = x["att"].float()
        span_att[i, :, :t] = x["span_att"].float()
        span_id[i, :t] = x["span_id"].long()
        mask[i, :t] = True
        if x["fire"] == 1:
            op[i] = x["op"]
            for idx in x["t0"]:
                c = idx if idx < t else Tmax + (idx - t)
                tg0[i, c] = True
            for idx in x["t1"]:
                c = idx if idx < t else Tmax + (idx - t)
                tg1[i, c] = True
    return {
        "h_q": h_q, "att": att, "span_att": span_att, "span_id": span_id,
        "mask": mask, "fire": fire, "op": op, "tg0": tg0, "tg1": tg1, "Tmax": Tmax,
    }


def _multi_target_ce(logits: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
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
    return loss, {"fire": float(loss_fire.detach()), "op": float(loss_op.detach()),
                  "p0": float(loss_p0.detach()), "p1": float(loss_p1.detach())}


def eval_reader_split(model: LatentBusReader, rows: list[dict], device: str, bs: int = 32) -> dict:
    model.eval()
    fire_ok = fire_tot = fp = neg_tot = pos_tot = fn = 0
    op_ok = p0_ok = p1_ok = cmd_ok = 0
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            b = _collate(rows[i:i + bs], device)
            out = model(b["h_q"], b["att"], b["span_att"], b["span_id"], b["mask"])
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


def _template_disjoint_split(rows: list[dict], seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Hold out ~20% of phrasing template groups completely for OOD validation."""
    groups = sorted({r["group"] for r in rows})
    rng = random.Random(seed)
    by_prefix: dict[str, list[str]] = {}
    for g in groups:
        pref = g.rsplit("-", 1)[0]
        by_prefix.setdefault(pref, []).append(g)
    val_groups = set()
    for pref, gs in by_prefix.items():
        gs = list(gs)
        rng.shuffle(gs)
        k = max(1, len(gs) // 5)
        val_groups.update(gs[:k])
    tr = [r for r in rows if r["group"] not in val_groups]
    va = [r for r in rows if r["group"] in val_groups]
    return tr, va


def cmd_train(args) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = torch.load(args.data, weights_only=False)
    rows = data["rows"]
    tr, va = _template_disjoint_split(rows, seed=args.seed)

    d_model = rows[0]["h_q"].shape[-1]
    n_tap = rows[0]["h_q"].shape[0]
    n_heads = rows[0]["att"].shape[0]
    model = LatentBusReader(d_model=d_model, n_tap_layers=n_tap, n_attn_heads=n_heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] {len(tr)} train, {len(va)} template-disjoint OOD val | params={n_params:,} | dev={dev}", flush=True)

    # Strong weight decay on op_linear (Phase 0e proved wd=0.1 prevents op overfit!)
    hi_wd, lo_wd = [], []
    for name, p in model.named_parameters():
        if "op_linear" in name or "q_proj" in name or "op_mlp" in name:
            hi_wd.append(p)
        else:
            lo_wd.append(p)
    opt = torch.optim.AdamW([
        {"params": hi_wd, "weight_decay": args.wd},
        {"params": lo_wd, "weight_decay": 1e-3},
    ], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    rng = random.Random(args.seed)
    best_score, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(tr)
        tot_loss, steps = 0.0, 0
        for i in range(0, len(tr), args.bs):
            b = _collate(tr[i:i + args.bs], dev)
            opt.zero_grad()
            out = model(b["h_q"], b["att"], b["span_att"], b["span_id"], b["mask"])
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
                f"ep {ep:3d} | loss {tot_loss/steps:.3f} | OOD-val cmd={m['cmd_acc']*100:5.1f}% "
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
    print(f"[train] saved best checkpoint to {args.out} (OOD-val score={best_score:.4f})", flush=True)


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
            T = feat["att"].shape[1]
            h_q = feat["h_q"].float().unsqueeze(0).to(dev)
            att = feat["att"].float().unsqueeze(0).to(dev)
            span_att = feat["span_att"].float().unsqueeze(0).to(dev)
            span_id = feat["span_id"].long().unsqueeze(0).to(dev)
            mask = torch.ones(1, T, dtype=torch.bool, device=dev)

            ro = reader(h_q, att, span_att, span_id, mask)
            fire_prob = float(torch.sigmoid(ro["fire_logit"][0]))
            fired = fire_prob >= args.tau
            n_fired += int(fired)

            # Reuse base_direct from existing jsonl if --reuse-base is given (saves 5 mins!)
            base_text = None
            if args.reuse_base:
                ref_file = Path(args.reuse_base) / f"{src}.jsonl"
                if ref_file.exists():
                    if not hasattr(cmd_eval_e2e, "_base_cache"):
                        cmd_eval_e2e._base_cache = {}
                    if src not in cmd_eval_e2e._base_cache:
                        cmd_eval_e2e._base_cache[src] = {
                            json.loads(x)["id"]: json.loads(x)["base_text"]
                            for x in ref_file.read_text().splitlines()
                        }
                    base_text = cmd_eval_e2e._base_cache[src].get(p["id"])
            if base_text is None:
                ext.model.set_attn_implementation("sdpa")
                inp = torch.tensor([feat["ids"]], device=dev)
                gen_ids = ext.model.generate(inp, max_new_tokens=48, do_sample=False)[0, len(feat["ids"]):].tolist()
                base_text = ext.tok.decode(gen_ids, skip_special_tokens=True).strip()
                ext.model.set_attn_implementation("eager")

            latent_text = base_text
            cpu_info = None
            if fired:
                op_cls = int(ro["op_logits"][0].argmax())
                l0 = ro["logits0"][0]
                l1 = ro["logits1"][0].clone()
                c0 = int(l0.argmax())
                # Hard same-span suppression for binary ops when a0 is a CTX_PTR and there are >=2 numbers
                if op_cls != 4 and c0 < T:
                    sid0 = int(feat["span_id"][c0])
                    n_spans = int(feat["span_id"].max()) + 1
                    if sid0 >= 0 and n_spans >= 2:
                        same_mask = (feat["span_id"] == sid0).to(dev)
                        l1[:T] = l1[:T].masked_fill(same_mask, -1e9)
                c1 = int(l1.argmax())
                m0, v0 = decode_candidate(c0, T, feat["u0"])
                m1, v1 = decode_candidate(c1, T, feat["u0"])
                if op_cls == 4:  # SYS_EVAL_SPAN expects token range [v0 .. v1] with v0 <= v1
                    if v0 > v1:
                        v0, v1 = v1, v0
                    m0 = m1 = MODE_CTX_PTR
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
    exs = make_train_examples(50, 15, seed=7)
    assert len(exs) == 65
    torch.manual_seed(0)
    rows = []
    for i in range(16):
        T = random.Random(i).randint(12, 32)
        fire = 1 if i < 12 else 0
        att = torch.softmax(torch.randn(16, T), dim=-1)
        sid = torch.full((T,), -1, dtype=torch.int16)
        sid[2:4] = 0
        sid[7:9] = 1
        satt = att.clone()
        satt[:, 2:4] = att[:, 2:4].sum(dim=1, keepdim=True)
        satt[:, 7:9] = att[:, 7:9].sum(dim=1, keepdim=True)
        r = {"id": f"m{i}", "group": f"g-{i%4}", "fire": fire,
             "h_q": torch.randn(len(TAP_LAYERS), 64), "att": att, "span_att": satt, "span_id": sid, "T": T}
        if fire:
            r["op"] = i % 5
            r["t0"] = [2, 3]
            r["t1"] = [7, 8] if i < 10 else [T + N_CPU_REGS + 3]
        rows.append(r)
    model = LatentBusReader(d_model=64, n_tap_layers=len(TAP_LAYERS), n_attn_heads=16, d_q=32)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
    losses = []
    for _ in range(25):
        b = _collate(rows, "cpu")
        opt.zero_grad()
        out = model(b["h_q"], b["att"], b["span_att"], b["span_id"], b["mask"])
        loss, _ = compute_loss(out, b)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < losses[0], losses
    m = eval_reader_split(model, rows, "cpu")
    print(f"latent_bus v2 self-test PASSED: loss {losses[0]:.3f} -> {losses[-1]:.3f}, metrics={m}")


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
    p_tr.add_argument("--epochs", type=int, default=40)
    p_tr.add_argument("--bs", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--wd", type=float, default=0.1)
    p_tr.add_argument("--seed", type=int, default=0)

    p_ev = sub.add_parser("eval-e2e")
    p_ev.add_argument("--ckpt", required=True)
    p_ev.add_argument("--out", required=True)
    p_ev.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_ev.add_argument("--tau", type=float, default=0.5)
    p_ev.add_argument("--reuse-base", default="", help="reuse base_direct outputs from an earlier eval dir")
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
