// Latent Bus RV32 firmware: memory-mapped syscall mailbox + passive CTX buffer + persistent
// exact-value registers r0..r7 + MMIO register bank.
//
// Memory map (fixed addresses inside 32 KB RV32 RAM, section .latentbus at 0x4000):
//   0x4000  cmd[8]        syscall_id, arg0_mode, arg0_val, arg1_mode, arg1_val, dst_reg, flags, ctx_len
//   0x4020  status[4]     err_code (0=OK, 1=ERR), out_len, mmio_last, call_count
//   0x4040  mmio[16]      16 x uint32_t MMIO device registers
//   0x4080  regs[8][128]  8 persistent exact-string result registers r0..r7
//   0x4480  ctx_off[1025] byte offset of each token 0..ctx_len inside ctx_bytes (uint16_t)
//   0x4C84  ctx_bytes[6144] raw UTF-8 bytes of the conversation tokens
//
// Modes:
//   0 = CTX_PTR   (expand signed/decimal/comma number around token index val in ctx_bytes)
//   1 = CPU_REG   (read exact string from regs[val & 7])
//   2 = SMALL_IMM (format signed 32-bit integer val)
//
// Syscalls:
//   0 = NOP
//   1 = ADD (+), 2 = SUB (-), 3 = MUL (*), 4 = DIV (/), 5 = FLOORDIV (//), 6 = MOD (%), 7 = POW (**), 8 = GCD
//   9 = EVAL_SPAN (copy tokens arg0_val..arg1_val verbatim from CTX into calc_in and evaluate)
//  16 = MMIO_WRITE (mmio[arg0_val & 15] = arg1_val)
//  17 = MMIO_READ  (format mmio[arg0_val & 15] into regs[dst_reg & 7])
#include <stddef.h>
#include <stdint.h>

#define LATENT_BUS 1
#define LBUS_MAX_TOKS 1024
#define LBUS_MAX_BYTES 6144
#define LBUS_REG_LEN 128

enum {
    SYS_NOP = 0,
    SYS_ADD = 1,
    SYS_SUB = 2,
    SYS_MUL = 3,
    SYS_DIV = 4,
    SYS_FLOORDIV = 5,
    SYS_MOD = 6,
    SYS_POW = 7,
    SYS_GCD = 8,
    SYS_EVAL_SPAN = 9,
    SYS_MMIO_WRITE = 16,
    SYS_MMIO_READ = 17,
};

enum {
    MODE_CTX_PTR = 0,
    MODE_CPU_REG = 1,
    MODE_SMALL_IMM = 2,
};

typedef struct {
    uint32_t cmd[8];
    uint32_t status[8];
    uint32_t mmio[16];
    char regs[8][LBUS_REG_LEN];
    uint16_t ctx_off[LBUS_MAX_TOKS + 1];
    uint16_t _pad;
    uint8_t ctx_bytes[LBUS_MAX_BYTES];
} latent_bus_t;

_Static_assert(offsetof(latent_bus_t, cmd) == 0x000, "cmd offset");
_Static_assert(offsetof(latent_bus_t, status) == 0x020, "status offset");
_Static_assert(offsetof(latent_bus_t, mmio) == 0x040, "mmio offset");
_Static_assert(offsetof(latent_bus_t, regs) == 0x080, "regs offset");
_Static_assert(offsetof(latent_bus_t, ctx_off) == 0x480, "ctx_off offset");
_Static_assert(offsetof(latent_bus_t, ctx_bytes) == 0xC84, "ctx_bytes offset");

volatile latent_bus_t lbus __attribute__((section(".latentbus")));

static int lout_pos;
static int lout_dst;
static uint32_t lout_flags;

static void latent_out_reset(void) {
    lout_pos = 0;
}

static void latent_out_putc(char c) {
    if (lout_pos < LBUS_REG_LEN - 1)
        lbus.regs[lout_dst][lout_pos++] = c;
}

static void latent_out_finish(int is_err);

#include "calc.c"

static void latent_out_finish(int is_err) {
    lbus.regs[lout_dst][lout_pos] = 0;
    lbus.status[0] = (uint32_t)is_err;
    lbus.status[1] = (uint32_t)lout_pos;
    if (lout_flags & 1u) {
        for (int i = 0; i < lout_pos; i++)
            rv_putchar(lbus.regs[lout_dst][i]);
        rv_putchar('\n');
    }
}

static int is_dig(uint8_t c) { return c >= '0' && c <= '9'; }
static int is_sp(uint8_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

// Is byte index `pos` a unary minus (or UTF-8 U+2212 minus)? Returns length in bytes (1 or 3)
// ending at `end_excl` (so minus occupies [end_excl - len .. end_excl - 1]), else 0.
static int unary_minus_len(const volatile uint8_t *buf, int end_excl) {
    int mlen = 0;
    if (end_excl >= 1 && buf[end_excl - 1] == '-') {
        mlen = 1;
    } else if (end_excl >= 3 && buf[end_excl - 3] == 0xE2 && buf[end_excl - 2] == 0x88 &&
               buf[end_excl - 1] == 0x92) {
        mlen = 3;
    }
    if (!mlen) return 0;
    int p = end_excl - mlen - 1;
    while (p >= 0 && is_sp(buf[p])) p--;
    if (p < 0) return mlen;
    uint8_t prev = buf[p];
    // Unary minus iff previous non-space char is NOT a digit and NOT ')'
    return (!is_dig(prev) && prev != ')') ? mlen : 0;
}

// Expand a signed decimal/comma-formatted number around token index `tok_idx` in CTX.
// Returns length written to `out` (>0) or -1 if no digit found around tok_idx.
static int expand_ctx_number(uint32_t tok_idx, char *out, int cap) {
    uint32_t ntok = lbus.cmd[7];
    if (ntok > LBUS_MAX_TOKS) ntok = LBUS_MAX_TOKS;
    if (tok_idx >= ntok) return -1;
    int total = (int)lbus.ctx_off[ntok];
    if (total > LBUS_MAX_BYTES) total = LBUS_MAX_BYTES;
    int lo = (int)lbus.ctx_off[tok_idx];
    int hi = (int)lbus.ctx_off[tok_idx + 1];
    if (lo < 0 || hi > total || lo >= hi) return -1;
    const volatile uint8_t *buf = lbus.ctx_bytes;

    // Locate an anchor digit inside [lo, hi), or allow token to be a leading '-' / '$' / '.'
    // immediately adjacent to a digit (common when pointer lands on the sign token).
    int pos = -1;
    for (int i = lo; i < hi; i++) {
        if (is_dig(buf[i])) {
            pos = i;
            break;
        }
    }
    if (pos < 0) {
        // Look right up to 3 bytes for a digit (handles pointer landing on '-' or '$')
        for (int i = hi; i < total && i < hi + 3; i++) {
            if (is_dig(buf[i])) {
                pos = i;
                break;
            }
            if (!is_sp(buf[i]) && buf[i] != '-' && buf[i] != '$' && buf[i] != '.') break;
        }
    }
    if (pos < 0) return -1;

    // Walk left across digits, decimal point, and thousands commas
    int start = pos;
    while (start > 0) {
        uint8_t prev = buf[start - 1];
        if (is_dig(prev)) {
            start--;
        } else if ((prev == ',' || prev == '.') && start >= 2 && is_dig(buf[start - 2])) {
            start--;
        } else {
            break;
        }
    }

    // Check for unary minus immediately before start (allowing optional space? No: only if
    // immediately adjacent, e.g. "-5", "-0.495", "(-5)", "-1,000").
    int neg = 0;
    if (unary_minus_len(buf, start) > 0) {
        neg = 1;
    } else if (start >= 1 && buf[start - 1] == '$' && unary_minus_len(buf, start - 1) > 0) {
        neg = 1;
    }

    // Walk right across digits, decimal point (at most one), and thousands commas
    int end = pos + 1;
    int seen_dot = 0;
    for (int i = start; i < end; i++)
        if (buf[i] == '.') seen_dot = 1;
    while (end < total) {
        uint8_t ch = buf[end];
        if (is_dig(ch)) {
            end++;
        } else if (ch == ',' && end + 1 < total && is_dig(buf[end + 1])) {
            end++;
        } else if (ch == '.' && !seen_dot && end + 1 < total && is_dig(buf[end + 1])) {
            seen_dot = 1;
            end++;
        } else {
            break;
        }
    }

    int w = 0;
    if (neg && w < cap - 1) out[w++] = '-';
    for (int i = start; i < end && w < cap - 1; i++) {
        uint8_t ch = buf[i];
        if (ch != ',') out[w++] = (char)ch;
    }
    out[w] = 0;
    return w > 0 ? w : -1;
}

static int fmt_i32(int32_t v, char *out, int cap) {
    char tmp[16];
    int n = 0, w = 0;
    uint32_t u;
    if (v < 0) {
        if (w < cap - 1) out[w++] = '-';
        u = (uint32_t)(-(int64_t)v);
    } else {
        u = (uint32_t)v;
    }
    do {
        tmp[n++] = (char)('0' + (u % 10));
        u /= 10;
    } while (u);
    while (n > 0 && w < cap - 1) out[w++] = tmp[--n];
    out[w] = 0;
    return w;
}

static int resolve_arg(uint32_t mode, uint32_t val, char *out, int cap) {
    if (mode == MODE_CTX_PTR) return expand_ctx_number(val, out, cap);
    if (mode == MODE_CPU_REG) {
        uint32_t r = val & 7u;
        int w = 0;
        while (w < cap - 1 && lbus.regs[r][w]) {
            out[w] = lbus.regs[r][w];
            w++;
        }
        out[w] = 0;
        return w > 0 ? w : -1;
    }
    if (mode == MODE_SMALL_IMM) return fmt_i32((int32_t)val, out, cap);
    return -1;
}

static int append_str(char *dst, int pos, int cap, const char *src) {
    while (*src && pos < cap - 1) dst[pos++] = *src++;
    dst[pos] = 0;
    return pos;
}

static void dispatch(void) {
    uint32_t sys = lbus.cmd[0];
    uint32_t m0 = lbus.cmd[1], v0 = lbus.cmd[2];
    uint32_t m1 = lbus.cmd[3], v1 = lbus.cmd[4];
    lout_dst = (int)(lbus.cmd[5] & 7u);
    lout_flags = lbus.cmd[6];
    lbus.status[3]++;

    if (sys == SYS_NOP) {
        lbus.status[0] = 0;
        lbus.status[1] = 0;
        return;
    }

    if (sys == SYS_MMIO_WRITE) {
        uint32_t reg = v0 & 15u;
        lbus.mmio[reg] = v1;
        lbus.status[2] = v1;
        lbus.status[0] = 0;
        lbus.status[1] = 0;
        return;
    }

    if (sys == SYS_MMIO_READ) {
        uint32_t reg = v0 & 15u;
        uint32_t val = lbus.mmio[reg];
        lbus.status[2] = val;
        char buf[16];
        int n = fmt_i32((int32_t)val, buf, sizeof buf);
        latent_out_reset();
        for (int i = 0; i < n; i++) latent_out_putc(buf[i]);
        latent_out_finish(0);
        return;
    }

    if (sys == SYS_EVAL_SPAN) {
        uint32_t ntok = lbus.cmd[7];
        if (ntok > LBUS_MAX_TOKS) ntok = LBUS_MAX_TOKS;
        if (v0 >= ntok || v1 >= ntok || v0 > v1) {
            latent_out_reset();
            for (const char *m = "error"; *m; m++) latent_out_putc(*m);
            latent_out_finish(1);
            return;
        }
        int b0 = (int)lbus.ctx_off[v0];
        int b1 = (int)lbus.ctx_off[v1 + 1];
        int w = 0;
        for (int i = b0; i < b1 && w < (int)sizeof calc_in - 1; i++) {
            uint8_t ch = lbus.ctx_bytes[i];
            if (ch == ',') continue;
            if (ch == 0xE2 && i + 2 < b1 && lbus.ctx_bytes[i + 1] == 0x88 && lbus.ctx_bytes[i + 2] == 0x92) {
                calc_in[w++] = '-';
                i += 2;
            } else if (ch != '\n' && ch != '\r') {
                calc_in[w++] = (char)ch;
            }
        }
        calc_in[w] = 0;
        calc_eval();
        return;
    }

    // Binary arithmetic syscalls 1..8
    char a0[96], a1[96];
    if (resolve_arg(m0, v0, a0, sizeof a0) <= 0 || resolve_arg(m1, v1, a1, sizeof a1) <= 0) {
        latent_out_reset();
        for (const char *m = "error"; *m; m++) latent_out_putc(*m);
        latent_out_finish(1);
        return;
    }

    int p = 0;
    if (sys == SYS_GCD) {
        p = append_str(calc_in, p, sizeof calc_in, "gcd(");
        p = append_str(calc_in, p, sizeof calc_in, a0);
        p = append_str(calc_in, p, sizeof calc_in, ",");
        p = append_str(calc_in, p, sizeof calc_in, a1);
        p = append_str(calc_in, p, sizeof calc_in, ")");
    } else {
        const char *op = 0;
        switch (sys) {
            case SYS_ADD: op = "+"; break;
            case SYS_SUB: op = "-"; break;
            case SYS_MUL: op = "*"; break;
            case SYS_DIV: op = "/"; break;
            case SYS_FLOORDIV: op = "//"; break;
            case SYS_MOD: op = "%"; break;
            case SYS_POW: op = "**"; break;
            default: op = 0; break;
        }
        if (!op) {
            latent_out_reset();
            for (const char *m = "error"; *m; m++) latent_out_putc(*m);
            latent_out_finish(1);
            return;
        }
        p = append_str(calc_in, p, sizeof calc_in, "(");
        p = append_str(calc_in, p, sizeof calc_in, a0);
        p = append_str(calc_in, p, sizeof calc_in, ")");
        p = append_str(calc_in, p, sizeof calc_in, op);
        p = append_str(calc_in, p, sizeof calc_in, "(");
        p = append_str(calc_in, p, sizeof calc_in, a1);
        p = append_str(calc_in, p, sizeof calc_in, ")");
    }
    calc_eval();
}

int main(void) {
    for (;;) {
        rv_ecall2(93, 0, 0, 0);  // park at HALT; each GO executes one latent syscall packet
        dispatch();
    }
}
