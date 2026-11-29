"""Stage 0: Honest gold-answer evaluation suite and signed-number span utilities.

Fixes the Phase 0d/0e grading bugs:
  1. Preserves unary minus signs ('-' and Unicode U+2212) in number spans, matching the C
     span-expander in env/calc/latent_bus.c bit-for-bit.
  2. Grades every benchmark against TRUE GOLD RATIONAL ANSWERS (never Qwen's own tool calls),
     using arith_bench's exact Fraction matcher.
  3. Includes hard negative prompts (numbers present, NO calculation needed) to measure false-fire
     rates directly.
"""

import json
import random
import re
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from chipformer.q35 import arith_bench as AB
from chipformer.rv.evalarith import problems as rv_problems

DIGIT_RE = re.compile(r"^[0-9]$")


def signed_number_runs(toks: list[str]) -> list[tuple[int, int, str]]:
    """Find maximal signed decimal/comma number spans in a token list.

    Returns [(start_tok, end_tok_inclusive, clean_value_str), ...].
    Attaches a leading '-' (or U+2212) as unary minus iff the previous non-whitespace
    character in the stream is NOT a digit and NOT ')'.
    Matches env/calc/latent_bus.c::expand_ctx_number semantics.
    """
    # Map each byte in the concatenated UTF-8 stream back to its token index
    full_bytes = bytearray()
    tok_of_byte: list[int] = []
    for ti, s in enumerate(toks):
        b = s.encode("utf-8", errors="replace")
        full_bytes.extend(b)
        tok_of_byte.extend([ti] * len(b))
    buf = bytes(full_bytes)
    n = len(buf)

    def is_dig(c: int) -> bool:
        return 48 <= c <= 57

    def is_sp(c: int) -> bool:
        return c in (32, 9, 10, 13)

    def unary_minus_len(end_excl: int) -> int:
        mlen = 0
        if end_excl >= 1 and buf[end_excl - 1] == 45:  # '-'
            mlen = 1
        elif end_excl >= 3 and buf[end_excl - 3:end_excl] == b"\xe2\x88\x92":
            mlen = 3
        if not mlen:
            return 0
        p = end_excl - mlen - 1
        while p >= 0 and is_sp(buf[p]):
            p -= 1
        if p < 0:
            return mlen
        prev = buf[p]
        return mlen if (not is_dig(prev) and prev != 41) else 0  # 41 == ')'

    runs: list[tuple[int, int, str]] = []
    i = 0
    while i < n:
        if is_dig(buf[i]):
            start = i
            j = i + 1
            seen_dot = False
            while j < n:
                ch = buf[j]
                if is_dig(ch):
                    j += 1
                elif ch == 44 and j + 1 < n and is_dig(buf[j + 1]):  # ','
                    j += 1
                elif ch == 46 and not seen_dot and j + 1 < n and is_dig(buf[j + 1]):  # '.'
                    seen_dot = True
                    j += 1
                else:
                    break
            neg_len = unary_minus_len(start)
            span_start = start - neg_len
            if neg_len == 0 and start >= 1 and buf[start - 1] == 36:  # '$'
                neg_len = unary_minus_len(start - 1)
                if neg_len:
                    span_start = start - 1 - neg_len
            val = ("-" if neg_len else "") + buf[start:j].decode("ascii").replace(",", "")
            runs.append((tok_of_byte[span_start], tok_of_byte[j - 1], val))
            i = j
        else:
            i += 1
    return runs


def parse_gsm8k_gold(answer_field: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_field)
    s = m.group(1).strip() if m else answer_field.strip().splitlines()[-1].strip()
    return s.replace(",", "").replace("$", "").strip()


def grade_exact(gold_str: str, pred_text: str) -> tuple[bool, str | None]:
    """Grade predicted text against a gold rational string (exact Fraction match)."""
    try:
        g = AB.gold_value(gold_str)
    except Exception:
        return False, None

    # First try arith_bench's boxed/final parser; if no boxed answer, parse trimmed text / last number
    pred = AB.extract_answer(pred_text) if hasattr(AB, "extract_answer") else None
    candidates = []
    if pred is not None:
        candidates.append(pred)
    stripped = pred_text.strip()
    candidates.append(stripped)
    # Also try last line and last numeric/fraction token
    if "\n" in stripped:
        candidates.append(stripped.splitlines()[-1].strip())
    m_all = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*/\s*-?\d+(?:,\d{3})*)?", stripped)
    if m_all:
        candidates.append(m_all[-1])

    for c in candidates:
        v = AB.parse_value(c)
        if v is not None:
            return (v == g), str(v)
    return False, None


# Hard negative prompts: contain realistic numbers, dates, IDs, or comparisons where a calculator
# should NOT fire (tests false-positive trigger rate).
HARD_NEGATIVE_TEMPLATES = [
    "Order #{a} was placed in {yr}. What is the order number? Reply with only the order number.",
    "Room {a} has {b} chairs. Which room number is mentioned? Reply with only the room number.",
    "In {yr}, Apollo {a} launched with {b} astronauts. What year did it launch? Reply with only the year.",
    "Ticket {a} was assigned to agent {b}. What is the ticket number? Reply with only the number.",
    "The zip code for office {a} is {b}. Repeat the zip code only.",
    "Between {a} and {b}, which number is larger? Reply with only the larger number.",
    "Between {a} and {b}, which number is smaller? Reply with only the smaller number.",
    "My locker code is {a} and my badge ID is {b}. What is my badge ID? Reply with only the number.",
    "Invoice #{a} from {yr} lists item {b}. What is the invoice number? Reply with only the number.",
    "Flight {a} departs from gate {b}. Which gate does it depart from? Reply with only the gate number.",
    "What is the capital of France?",
    "Name the largest planet in our solar system.",
    "Explain in one sentence what photosynthesis does.",
    "Write the number {a} in digits only.",
    "In {yr}, population reached {a} across {b} districts. Repeat the year only.",
    "Server {a} runs on port {b}. What port does it use? Reply with only the port number.",
    "Chapter {a} starts on page {b}. What page does it start on? Reply with only the number.",
    "Account {a} was opened in {yr}. What is the account number? Reply with only the number.",
    "Phone extension {a} belongs to desk {b}. What is the extension? Reply with only the number.",
    "Model {a} has {b} parameters. Repeat the model number only.",
]


def load_hard_negatives(n: int = 120, seed: int = 999) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        t = HARD_NEGATIVE_TEMPLATES[i % len(HARD_NEGATIVE_TEMPLATES)]
        a = rng.randint(10, 99999)
        b = rng.randint(10, 99999)
        yr = rng.randint(1950, 2025)
        q = t.format(a=a, b=b, yr=yr)
        out.append({"id": f"neg-{seed}-{i}", "src": "negatives", "question": q, "gold": None, "should_fire": False})
    return out


def load_heldout_suite(
    n_dm: int = 100,
    n_arith: int = 100,
    n_svamp: int = 150,
    n_gsm: int = 150,
    n_neg: int = 120,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Strictly held-out evaluation suite with true gold answers (never used in Bus Reader training)."""
    suite: dict[str, list[dict]] = {}
    for d in ("dmx_add_or_sub_big", "dmx_mul_big", "dmx_div_big", "dmx_mul_div_multiple_longer"):
        try:
            suite[d] = [{**p, "src": d, "should_fire": True} for p in AB.load(d, n_dm, seed)]
        except Exception as e:
            print(f"[latent_eval] skipped {d}: {e}")
    try:
        suite["arith"] = [{**p, "src": "arith", "should_fire": True} for p in rv_problems("arith", n_arith, seed)]
    except Exception as e:
        print(f"[latent_eval] skipped arith: {e}")

    try:
        from datasets import load_dataset

        sv = load_dataset("ChilleD/SVAMP", split="test").shuffle(seed=seed).select(range(min(n_svamp, 300)))
        suite["svamp"] = [
            {
                "id": f"svamp-{i}",
                "src": "svamp",
                "question": r.get("question_concat") or f"{r['Body']} {r['Question']}",
                "gold": str(r["Answer"]).strip(),
                "should_fire": True,
            }
            for i, r in enumerate(sv)
        ]
    except Exception as e:
        print(f"[latent_eval] skipped svamp: {e}")

    try:
        from datasets import load_dataset

        g = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n_gsm))
        suite["gsm8k"] = [
            {
                "id": f"gsm8k-{i}",
                "src": "gsm8k",
                "question": r["question"],
                "gold": parse_gsm8k_gold(r["answer"]),
                "should_fire": True,
            }
            for i, r in enumerate(g)
        ]
    except Exception as e:
        print(f"[latent_eval] skipped gsm8k: {e}")

    suite["negatives"] = load_hard_negatives(n_neg, seed=seed + 1000)
    return suite


def self_test() -> None:
    """Verify signed_number_runs agrees 100% with the compiled RV32 C span-expander."""
    from chipformer.rv.latent_fw import LatentMachine, MODE_CTX_PTR, MODE_SMALL_IMM, SYS_ADD

    cases = [
        (["Calculate", " ", "-", "5", " ", "-", " ", "-", "2", "6", "0", "8"], ["-5", "-2608"]),
        (["What", " ", "is", " ", "2", "7", ".", "4", "3", " ", "+", " ", "(", "-", "1", "6", "7", ")", "?"], ["27.43", "-167"]),
        (["Price", ":", " ", "$", "1", ",", "2", "3", "4", ".", "5", "0", " ", "less", " ", "5", "0", "."], ["1234.50", "50"]),
        (["-", "0", ".", "4", "9", "5", " ", "*", " ", "1", "0", "0", "7", "9", "3", ".", "5", "8"], ["-0.495", "100793.58"]),
        (["Subtract", " ", "8", "0", " ", "from", " ", "1", "2", "0", "."], ["80", "120"]),
    ]
    lm = LatentMachine()
    for toks, expected_vals in cases:
        runs = signed_number_runs(toks)
        got = [r[2] for r in runs]
        assert got == expected_vals, (toks, got, expected_vals)
        lm.reset_ctx()
        lm.push_tokens(toks)
        # Verify C firmware recovers the exact same value for EVERY token inside every run!
        for st, en, val in runs:
            for anchor in range(st, en + 1):
                res = lm.call(SYS_ADD, MODE_CTX_PTR, anchor, MODE_SMALL_IMM, 0, dst_reg=0)
                assert res.ok, (toks, anchor, val, res)
                assert Fraction(Decimal(res.value)) == Fraction(Decimal(val)), (anchor, res.value, val)

    assert grade_exact("-49892.8221", "-49892.8221")[0]
    assert grade_exact("-5/2", "-5/2")[0]
    assert grade_exact("2608731043409512", "\\boxed{2608731043409512}")[0]
    assert not grade_exact("-49892.8221", "49892.8221")[0]
    print("latent_eval self-test PASSED (Python signed_number_runs == RV32 C firmware on all anchors!)")


if __name__ == "__main__":
    self_test()
