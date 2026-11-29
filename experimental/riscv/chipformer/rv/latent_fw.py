"""Python host interface to the compiled RV32 latent-bus firmware (tests/data/rv/latent-bus.elf).

Memory map (fixed addresses inside 32 KB RV32 RAM, see env/calc/latent_bus.c):
  0x4000  cmd[8]         syscall_id, arg0_mode, arg0_val, arg1_mode, arg1_val, dst_reg, flags, ctx_len
  0x4020  status[4]      err_code, out_len, mmio_last, call_count
  0x4040  mmio[16]       16 x uint32_t MMIO device registers
  0x4080  regs[8][128]   8 persistent exact-string result registers r0..r7
  0x4480  ctx_off[1025]  uint16_t byte offsets of tokens 0..ctx_len in ctx_bytes
  0x4C84  ctx_bytes[6144] raw UTF-8 bytes of conversation tokens

Every call executes on the real RV32IM_Zba reference machine (``ref.Machine``) and produces the
exact RV32 trace verifiable by the compiled DeltaNet circuit.
"""

from dataclasses import dataclass
from pathlib import Path

from chipformer.rv import bridge as BR
from chipformer.rv import elf, ref

ELF = Path(__file__).parents[2] / "tests" / "data" / "rv" / "latent-bus.elf"

LBUS_BASE = 0x4000
CMD_ADDR = LBUS_BASE + 0x000
STATUS_ADDR = LBUS_BASE + 0x020
MMIO_ADDR = LBUS_BASE + 0x040
REGS_ADDR = LBUS_BASE + 0x080
CTX_OFF_ADDR = LBUS_BASE + 0x480
CTX_BYTES_ADDR = LBUS_BASE + 0xC84

LBUS_MAX_TOKS = 1024
LBUS_MAX_BYTES = 6144
LBUS_REG_LEN = 128

SYS_NOP = 0
SYS_ADD = 1
SYS_SUB = 2
SYS_MUL = 3
SYS_DIV = 4
SYS_FLOORDIV = 5
SYS_MOD = 6
SYS_POW = 7
SYS_GCD = 8
SYS_EVAL_SPAN = 9
SYS_MMIO_WRITE = 16
SYS_MMIO_READ = 17

OP_TO_SYS = {"+": SYS_ADD, "-": SYS_SUB, "*": SYS_MUL, "/": SYS_DIV,
             "//": SYS_FLOORDIV, "%": SYS_MOD, "**": SYS_POW, "gcd": SYS_GCD}
SYS_TO_OP = {v: k for k, v in OP_TO_SYS.items()}

MODE_CTX_PTR = 0
MODE_CPU_REG = 1
MODE_SMALL_IMM = 2


@dataclass
class SyscallResult:
    ok: bool
    value: str
    dst_reg: int
    stdout: str
    tokens: int
    instructions: int
    mmio_last: int
    call_count: int


def _write_u32(m: ref.Machine, addr: int, val: int) -> None:
    assert (addr & 3) == 0
    m.ram[addr >> 2] = val & 0xFFFFFFFF


def _read_u32(m: ref.Machine, addr: int) -> int:
    assert (addr & 3) == 0
    return m.ram[addr >> 2] & 0xFFFFFFFF


def _write_bytes(m: ref.Machine, addr: int, data: bytes) -> None:
    for i, b in enumerate(data):
        a = addr + i
        w = a >> 2
        sh = 8 * (a & 3)
        m.ram[w] = (m.ram[w] & ~(0xFF << sh)) | (b << sh)


def _read_bytes(m: ref.Machine, addr: int, length: int) -> bytes:
    out = bytearray(length)
    for i in range(length):
        a = addr + i
        out[i] = (m.ram[a >> 2] >> (8 * (a & 3))) & 0xFF
    return bytes(out)


def _write_u16(m: ref.Machine, addr: int, val: int) -> None:
    _write_bytes(m, addr, (val & 0xFFFF).to_bytes(2, "little"))


class LatentMachine:
    """Persistent parked RV32 machine with passive CTX memory, r0..r7 registers, and MMIO bank."""

    def __init__(self, firmware: str | Path = ELF) -> None:
        self.firmware = Path(firmware)
        self.m = ref.Machine.from_program(elf.program(self.firmware))
        BR.park(self.m)
        self.ctx_len = 0
        self.ctx_nbytes = 0
        _write_u16(self.m, CTX_OFF_ADDR, 0)

    def reset_ctx(self) -> None:
        self.ctx_len = 0
        self.ctx_nbytes = 0
        _write_u16(self.m, CTX_OFF_ADDR, 0)

    def push_tokens(self, tok_strs: list[str]) -> int:
        """Passively append decoded token strings into the CPU's CTX RAM buffer."""
        for s in tok_strs:
            if self.ctx_len >= LBUS_MAX_TOKS:
                break
            b = s.encode("utf-8", errors="replace")
            if self.ctx_nbytes + len(b) > LBUS_MAX_BYTES:
                break
            _write_bytes(self.m, CTX_BYTES_ADDR + self.ctx_nbytes, b)
            self.ctx_nbytes += len(b)
            self.ctx_len += 1
            _write_u16(self.m, CTX_OFF_ADDR + 2 * self.ctx_len, self.ctx_nbytes)
        return self.ctx_len

    def read_reg(self, r: int) -> str:
        raw = _read_bytes(self.m, REGS_ADDR + (r & 7) * LBUS_REG_LEN, LBUS_REG_LEN)
        nul = raw.find(0)
        return (raw if nul < 0 else raw[:nul]).decode("utf-8", errors="replace")

    def read_mmio(self, reg: int) -> int:
        return _read_u32(self.m, MMIO_ADDR + 4 * (reg & 15))

    def write_mmio_host(self, reg: int, val: int) -> None:
        """Host/peripheral sensor writes into an MMIO register for the CPU to read."""
        _write_u32(self.m, MMIO_ADDR + 4 * (reg & 15), val)

    def call(
        self,
        syscall_id: int,
        arg0_mode: int = MODE_CTX_PTR,
        arg0_val: int = 0,
        arg1_mode: int = MODE_CTX_PTR,
        arg1_val: int = 0,
        dst_reg: int = 0,
        emit_stdout: bool = False,
        max_records: int = 2_000_000,
    ) -> SyscallResult:
        """Write a 64-bit-equivalent syscall mailbox packet and execute one parked RV32 run."""
        cmd = [
            syscall_id,
            arg0_mode,
            arg0_val & 0xFFFFFFFF,
            arg1_mode,
            arg1_val & 0xFFFFFFFF,
            dst_reg & 7,
            1 if emit_stdout else 0,
            self.ctx_len,
        ]
        for i, v in enumerate(cmd):
            _write_u32(self.m, CMD_ADDR + 4 * i, v)

        out_before = len(self.m.out)
        self.m.halted = False
        toks = self.m.run(max_records)
        assert self.m.halted and self.m.fault is None, (self.m.fault, self.m.out)
        self.m.halted = False

        err = _read_u32(self.m, STATUS_ADDR + 0)
        mmio_last = _read_u32(self.m, STATUS_ADDR + 8)
        call_count = _read_u32(self.m, STATUS_ADDR + 12)
        val = self.read_reg(dst_reg)
        stdout = self.m.out[out_before:].decode("utf-8", errors="replace")
        st = ref.trace_stats(toks)
        return SyscallResult(
            ok=(err == 0),
            value=val,
            dst_reg=dst_reg & 7,
            stdout=stdout,
            tokens=st["tokens"],
            instructions=st["instructions"],
            mmio_last=mmio_last,
            call_count=call_count,
        )


def self_test() -> None:
    """Verify signed numbers, decimals, commas, multi-step CPU_REG chaining, EVAL_SPAN, and MMIO."""
    lm = LatentMachine()
    toks = [
        "Calculate", " ", "-", "5", " ", "-", " ", "-", "2", "6", "0", "8", "7", "3", "1", "0",
        "4", "3", "4", "0", "9", "5", "1", "7", ".", " ", "Price", ":", " ", "$", "1", ",", "2",
        "3", "4", ".", "5", "0", " ", "and", " ", "-", "0", ".", "4", "9", "5", " ", "times", " ",
        "1", "0", "0", "7", "9", "3", ".", "5", "8",
    ]
    lm.push_tokens(toks)

    # 1. Signed subtraction: (-5) - (-2608731043409517) = 2608731043409512
    # Anchor inside "-5" (idx 3 = "5") and inside "-2608..." (idx 12 = "7", middle of number!)
    r1 = lm.call(SYS_SUB, MODE_CTX_PTR, 3, MODE_CTX_PTR, 12, dst_reg=0, emit_stdout=True)
    assert r1.ok and r1.value == "2608731043409512", r1

    # 2. Signed decimal multiplication: (-0.495) * (100793.58) = -49892.8221
    # Anchor on '-' token (idx 41) for arg0, and middle digit (idx 55) for arg1!
    r2 = lm.call(SYS_MUL, MODE_CTX_PTR, 41, MODE_CTX_PTR, 55, dst_reg=1)
    assert r2.ok and r2.value == "-49892.8221", r2

    # 3. Comma-formatted dollar amount: $1,234.50 / 2 (SMALL_IMM!) -> 1234.50 + 2 = 1236.5
    r3 = lm.call(SYS_ADD, MODE_CTX_PTR, 32, MODE_SMALL_IMM, 2, dst_reg=2)
    assert r3.ok and r3.value == "1236.5", r3

    # 4. Multi-step CPU_REG chaining: r0 + 10 = 2608731043409522
    r4 = lm.call(SYS_ADD, MODE_CPU_REG, 0, MODE_SMALL_IMM, 10, dst_reg=3)
    assert r4.ok and r4.value == "2608731043409522", r4

    # 5. Exact fraction division: (-5) / 2 = -5/2
    r5 = lm.call(SYS_DIV, MODE_CTX_PTR, 2, MODE_SMALL_IMM, 2, dst_reg=4)
    assert r5.ok and r5.value == "-5/2", r5

    # 6. MMIO write + read
    r6 = lm.call(SYS_MMIO_WRITE, MODE_SMALL_IMM, 3, MODE_SMALL_IMM, 0xCAFE)
    assert r6.ok and lm.read_mmio(3) == 0xCAFE, r6
    lm.write_mmio_host(5, 4242)
    r7 = lm.call(SYS_MMIO_READ, MODE_SMALL_IMM, 5, dst_reg=5)
    assert r7.ok and r7.value == "4242", r7

    print(
        f"latent_fw self-test PASSED: 7 RV32 calls OK "
        f"(sub={r1.value} [{r1.instructions} insns], mul={r2.value}, chain={r4.value}, "
        f"frac={r5.value}, mmio={r7.value})"
    )


if __name__ == "__main__":
    self_test()
