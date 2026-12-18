#!/bin/sh
# xrc PowerPC differential test: tests.c built for the host and for big-endian PowerPC (ppc64: 64-bit ELFv2; ppc32:
# 32-bit, LITE; and the _vmx builds: G5 / G4 with AltiVec, the vector tests), the PowerPC builds translated by xrc and run by runner.c; the outputs compared with the host's.
# Jump tables forced (LLVM makes compare trees below 64 cases on PowerPC; MSVC for the Xbox 360 makes tables).
# Each twice: full register sync, and XRC_PPC_ABI=1 (the ABI's volatile registers dead across calls and returns).
#   sh run.sh [XRC]      (XRC: the xrc executable, default ../../xrc.exe; clang 18+ with the PowerPC target, ld.lld)
set -e
here=$(cd "$(dirname "$0")" && pwd)
XRC=${1:-$here/../../xrc.exe}
out=${OUT:-$here/out}
inc=$here/../../include
mkdir -p "$out"
winpath() { if command -v wslpath >/dev/null 2>&1 && case "$XRC" in *.exe) true;; *) false;; esac; then wslpath -m "$1"; else echo "$1"; fi; }
fail=0
for v in ppc64 ppc32 ppc64_abi ppc32_abi ppc64_vmx ppc32_vmx; do
	case $v in *_abi) export XRC_PPC_ABI=1 WSLENV=XRC_PPC_ABI;; *) export XRC_PPC_ABI=0 WSLENV=XRC_PPC_ABI;; esac
	A=-mno-altivec
	case $v in
	ppc64_vmx) T="--target=powerpc64-unknown-linux-gnu -mabi=elfv2 -mcpu=970"; L="-DVEC"; A=-maltivec;;
	ppc32_vmx) T="--target=powerpc-unknown-linux-gnu -mcpu=7400"; L="-DLITE -DVEC"; A=-maltivec;;
	ppc64*) T="--target=powerpc64-unknown-linux-gnu -mabi=elfv2 -mcpu=pwr4"; L="";;
	*) T="--target=powerpc-unknown-linux-gnu -mcpu=750"; L="-DLITE";;
	esac
	d=$out/$v
	rm -rf "$d"; mkdir -p "$d/gen"
	clang $T -O2 -mllvm -ppc-min-jump-table-entries=4 -ffp-contract=off -fno-math-errno -ffreestanding -fno-builtin $A -DPPC_GUEST $L -c "$here/tests.c" -o "$d/tests.o"
	clang $T -fuse-ld=lld -nostdlib -static -Wl,--image-base=0x10000000 -Wl,-e,_start "$d/tests.o" -o "$d/tests.elf"
	"$XRC" --exe "$(winpath "$d/tests.elf")" --all --out "$(winpath "$d/gen")" --report "$(winpath "$d/report.tsv")" > "$d/xrc.log"
	tail -n +1 "$d/xrc.log"
	clang -O1 -w -I"$inc" "$here/runner.c" "$d"/gen/*.c -fuse-ld=lld -o "$d/runner" -lm
	clang -O1 -w -ffp-contract=off -fno-math-errno -fuse-ld=lld $L "$here/native.c" -o "$d/native" -lm
	"$d/native" > "$d/native.txt"
	if "$d/runner" "$d/gen/image.bin" > "$d/xrc.txt" && cmp -s "$d/native.txt" "$d/xrc.txt"; then
		echo "$v: PASS ($(wc -l < "$d/native.txt") results)"
	else
		echo "$v: FAIL"; diff "$d/native.txt" "$d/xrc.txt" | head -20; fail=1
	fi
done
exit $fail
