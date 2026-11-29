#!/bin/bash
# Build the latent-bus RV32 firmware (run in WSL): build_latent_bus.sh OUT
# Places calc_in at 0x100 and lbus mailbox + registers + CTX buffer at 0x4000.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ENV=$HERE/..
OUT=$(realpath "$1"); NAME=${2:-latent-bus}
PICO=/usr/lib/picolibc/riscv64-unknown-elf
GCC=riscv64-unknown-elf-gcc
MARCH=rv32im_zba
LIBGCC=$($GCC -march=rv32im -mabi=ilp32 -print-libgcc-file-name)
B=$(mktemp -d)
python3 "$HERE/gen_sled.py" "$B/sled.S"
cat > "$B/latent.ld" <<'EOF'
ENTRY(_start)
MEMORY
{
  RAM (rw) : ORIGIN = 0x100, LENGTH = 0x7F00
  DROM (r) : ORIGIN = 0x20000, LENGTH = 128K
  ROM (rx) : ORIGIN = 0x40000, LENGTH = 256K
}
SECTIONS
{
  .text : { *(.text.init) *(.text .text.*) } > ROM
  .rodata : {
    *(.rodata .rodata.* .srodata .srodata.*)
    *(.init_array .init_array.* .fini_array .fini_array.* .eh_frame .eh_frame_hdr)
  } > DROM
  .calcin : { *(.calcin) } > RAM
  .data : { *(.data .data.* .sdata .sdata.*) } > RAM
  .tdata : { __tls_base = .; *(.tdata .tdata.*) } > RAM
  .tbss : { *(.tbss .tbss.*) } > RAM
  .bss : {
    . = . + SIZEOF(.tbss);
    *(.bss .bss.* .sbss .sbss.*) *(COMMON)
    . = ALIGN(16);
    __heap_start = .;
  } > RAM
  __heap_end = 0x4000;
  .latentbus 0x4000 (NOLOAD) : {
    KEEP(*(.latentbus))
  } > RAM
  _end = .;
}
EOF
$GCC -march=$MARCH -mabi=ilp32 ${CFLAGS:--O2} -isystem "$PICO/include" -I"$ENV" -I"$HERE" \
  -nostdlib -nostartfiles -static -T"$B/latent.ld" -o "$OUT/$NAME.elf" \
  "$ENV/crt0.S" "$HERE/latent_bus.c" "$ENV/sys.c" "$B/sled.S" \
  -Wl,--start-group "$PICO/lib/release/rv32im/ilp32/libc.a" "$LIBGCC" -Wl,--end-group
riscv64-unknown-elf-size -A "$OUT/$NAME.elf" | grep -E '^\.(text|rodata|calcin|data|bss|latentbus)'
riscv64-unknown-elf-nm "$OUT/$NAME.elf" | grep -E ' (calc_in|lbus)$'
rm -rf "$B"
