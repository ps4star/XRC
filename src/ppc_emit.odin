package xrc

// PowerPC -> C: one function at a time (ppc_translate), for the Xbox 360's Xenon (64-bit PowerPC in 64-bit mode,
// 32-bit addresses) and big-endian PowerPC ELF programs (32-bit ones: CR0 of the low word -- ppc_elf64).
//
// A function is walked from its entry over its range (its .pdata / symbol size, else up to the next function): the
// instructions reached, the branch targets inside it (labels), the calls and the jumps out of it (tail calls). An
// indirect jump that reads a table (bctr after an indexed load: a switch) makes every instruction of the range a
// possible target -- a C switch over them, the default a tail call through the dispatcher. Then it is emitted twice:
// the first pass finds the registers it reads and writes, the second writes the C with them as locals -- loaded on
// entry, the written ones stored back before a call, a return or a tail call, all reloaded after a call (the callee
// may change any; XRC_PPC_ABI=1: the ABI's volatile registers dead across calls and returns).
//
// Supported: the integer, logical, rotate and shift instructions (32- and 64-bit, record forms, XER's carry), compares,
// condition-register logic, branches (all BO forms, CTR loops), loads and stores (all forms, byte-reversed, multiple,
// reservations), the FPU (single and double, fused multiply-add, conversions, compares, FPSCR moves), traps, sc, the
// cache and sync instructions (dcbz128), mfspr / mtspr of LR, CTR, XER, VRSAVE, the time base, VMX (AltiVec) and the
// Xbox 360's VMX128 (128 vector registers, its own encodings, the D3D packs). Not yet: the XO forms with OE (overflow),
// lswi / stswi (the function is reported as needing an override).

import "core:fmt"
import "core:slice"
import "core:strings"

Ppc_Xl :: struct {
	a, end:    u32,
	ok:        bool,
	reason:    string,
	nins:      int,
	b:         strings.Builder,
	reach:     map[u32]bool,
	order:     [dynamic]u32,
	labels:    map[u32]bool,
	all_lab:   bool, // a switch: every instruction a label
	tables:    map[u32][]u32, // a switch's bctr -> its targets (ppc_switch.odin)
	walked:    map[u32]bool, // the instructions the walk reached (all_lab adds the rest of the range)
	callees:   [dynamic]u32, // direct calls / tail calls to translations (their prototypes; the table's stubs)
	// the registers (pass 1 finds them; pass 2 declares, loads and stores them)
	used_r, wr_r: u32,
	used_f, wr_f: u32,
	used_cr, wr_cr: u8,
	used_s, wr_s: u8, // 1 lr, 2 ctr, 4 ca, 8 ov/so
	used_v, wr_v: u128, // the vector registers (VMX: v0-v31; VMX128: v0-v127)
	// XRC_PPC_STGROUP: straight-line stores off one base register checked once (sgrp: 1 the run's first, then 2;
	// srange: the first's offsets lo..hi, the bytes the run writes)
	sgrp:   map[u32]u8,
	srange: map[u32][2]i64,
	pass: int,
	// dirty tracking (ppc_dirty_on): the registers whose local may differ from PCtx here (cur), and at each label
	// (in_d: the union over the jumps to it); track while the passes that find them and the final one run
	cur:   Dirty,
	in_d:  map[u32]Dirty,
	track: bool,
	grew:  bool,
	// XRC_PPC_KFOLD: registers holding known constants here (kk / kvk bits; reset at labels, branches, calls)
	kr:  [32]u64,
	kk:  u32,
	kvb: [128][16]u8, // (guest byte order)
	kvk: u128,
	// XRC_PPC_NARROW: the GPRs the instruction being emitted writes as their low word only (ppc_narrow.odin)
	nw: u32,
	nr: u32, // (and those it reads as their low word only)
}

// XRC_PPC_KFOLD=0 off: constants through straight-line code (li / lis / addi / ori / oris / mr, and loads of them):
// a load from an address known at translation time in read-only data (a section neither writable nor code, not an
// import record) is its value -- `lis r11, X; lfs f0, Y(r11)` is a literal float, `lvx v6, r9` a literal vector --
// and vperm with a known mask (vsldoi, vpermwi: their immediates) a fixed shuffle (__builtin_shufflevector)
ppc_kfold := true
// XRC_PPC_NOPC=1: a return does not store its address in c->pc (only the runtime's logs read it; NORETCHECK builds)
ppc_nopc := false
// XRC_PPC_LR32=1: LR as its low word (a code address: 64-bit mode bl writes its high word 0, and a branch to an
// LR with a high word set would leave the 32-bit space) -- the context's high word stays 0, written as 32 bits
ppc_lr32 := false
// XRC_PPC_SP32=1: r1 likewise (the stack pointer: an address, its high word 0 -- the runtime starts it so)
ppc_sp32 := false
ppc_extern: map[u32]bool // (XRC_PPC_EXTERN: the runtime's functions)
ppc_n_kfold, ppc_n_kperm: int
// the bytes at [a, a + n) when they are constant (read-only data the image holds)
ppc_kconst :: proc(a: u32, n: u32) -> ([]u8, bool) {
	if !ppc_kfold || a + n < a {return nil, false}
	for imp in ppc_imports {if a < imp.addr + 16 && a + n > imp.addr {return nil, false}}
	for s in exe.secs {
		if a < s.base || a + n > s.base + s.rsize {continue}
		if s.chars & (Sec_Write | Sec_Exec) != 0 || s.chars & Sec_Read == 0 {return nil, false}
		b := exe_read(a, int(n))
		if len(b) != int(n) {return nil, false}
		return b, true
	}
	return nil, false
}
@(private = "file")
kbe :: proc(b: []u8) -> (v: u64) {for x in b {v = v << 8 | u64(x)}; return}
// a D-form / X-form address when its registers are known
@(private = "file")
kaddr :: proc(xl: ^Ppc_Xl, ra: u32, off: u64, rb: u32 = 99) -> (u32, bool) {
	v := off
	if ra != 0 {if xl.kk & (1 << ra) == 0 {return 0, false}; v += xl.kr[ra]}
	if rb != 99 {if xl.kk & (1 << rb) == 0 {return 0, false}; v += xl.kr[rb]}
	return u32(v), true
}
@(private = "file")
kset :: proc(xl: ^Ppc_Xl, n: u32, v: u64) {xl.kr[n] = v; xl.kk |= 1 << n}
// after an instruction: the constants it makes (its writes already cleared what they overwrote)
@(private = "file")
kfold_track :: proc(xl: ^Ppc_Xl, w: u32) {
	op := w >> 26
	rt, ra, rb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	simm := u64(i64(i16(w & 0xffff)))
	switch op {
	case 14: if ra == 0 {kset(xl, rt, simm)} else if xl.kk & (1 << ra) != 0 {kset(xl, rt, xl.kr[ra] + simm)}
	case 15:
		v := u64(i64(i32(u32(w & 0xffff) << 16)))
		if ra == 0 {kset(xl, rt, v)} else if xl.kk & (1 << ra) != 0 {kset(xl, rt, xl.kr[ra] + v)}
	case 24: if xl.kk & (1 << rt) != 0 {kset(xl, ra, xl.kr[rt] | u64(w & 0xffff))}
	case 25: if xl.kk & (1 << rt) != 0 {kset(xl, ra, xl.kr[rt] | u64(w & 0xffff) << 16)}
	case 31: if (w >> 1) & 0x3ff == 444 && rt == rb && xl.kk & (1 << rt) != 0 {kset(xl, ra, xl.kr[rt])}
	case 2, 3, 16, 17, 18, 19: xl.kk = 0; xl.kvk = 0
	}
}
// lvlx / lvrx from a known read-only address: their bytes (lvlx: ea up to the 16-byte block's end, at the left;
// lvrx: the block's start up to ea, at the right; zeros elsewhere) as a literal
@(private = "file")
kvlr :: proc(xl: ^Ppc_Xl, d, ra, rb: u32, right: bool) -> bool {
	if !ppc_kfold {return false}
	ka, kok := kaddr(xl, ra, 0, rb)
	if !kok {return false}
	k := ka & 15
	g: [16]u8
	if !right {
		b, ok := ppc_kconst(ka, 16 - k)
		if !ok {return false}
		for i in 0 ..< 16 - k {g[i] = b[i]}
	} else if k != 0 {
		b, ok := ppc_kconst(ka & ~u32(15), k)
		if !ok {return false}
		for i in 0 ..< k {g[16 - k + i] = b[i]}
	}
	pp(xl, "%s = %s; /* (read-only %s %08x) */", VW(xl, d), kvlit(g[:]), right ? "lvrx" : "lvlx", ka)
	ppc_n_kfold += 1
	copy(xl.kvb[d][:], g[:]); xl.kvk |= u128(1) << d
	return true
}
// a vector register's known value as a literal (lane j = the guest word 3 - j)
@(private = "file")
kvlit :: proc(b: []u8) -> string {
	return fmt.tprintf("(PVec){{0x%08xu, 0x%08xu, 0x%08xu, 0x%08xu}}", u32(kbe(b[12:16])), u32(kbe(b[8:12])), u32(kbe(b[4:8])), u32(kbe(b[0:4])))
}
// vperm with a known mask: guest r[i] = k < 16 ? a[k] : b[k - 16] (k = mask[i] & 31); host byte p = guest 15 - p
@(private = "file")
kvperm :: proc(xl: ^Ppc_Xl, d, a, b, m: u32) -> bool {
	if !ppc_kfold || xl.kvk & (u128(1) << m) == 0 {return false}
	sb := strings.builder_make(context.temp_allocator)
	for p in 0 ..< 16 {
		k := u32(xl.kvb[m][15 - p]) & 31
		fmt.sbprintf(&sb, ", %d", k < 16 ? 15 - k : 47 - k)
	}
	x, y := V(xl, a), V(xl, b)
	pp(xl, "%s = (PVec)__builtin_shufflevector((PV16)%s, (PV16)%s%s);", VW(xl, d), x, y, strings.to_string(sb))
	ppc_n_kperm += 1
	return true
}

// XRC_PPC_DIRTY=0 off: a sync stores only the registers changed since their local was last equal to PCtx (the
// function's entry, a reload after a call), not every register the function writes -- a forward dataflow over the
// function's jumps (a label: the union of what reaches it). Exact: no ABI assumption. Matters where a store is dear
// (32-bit hosts, JITs: the PS Vita in Vita3K); the C compiler can't drop them itself (guest stores may alias PCtx)
ppc_dirty_on := true
// XRC_PPC_RESTRICT=1: a translation's PCtx pointer restrict (it only reaches PCtx through it; guest memory never
// overlaps it): the C compiler may then keep registers across guest stores and drop stores of unchanged values
ppc_restrict := false
Dirty :: struct {r, f: u32, cr, s: u8, v: u128}
// XRC_PPC_WSUM=0 off: after a direct call to a translation only the registers that callee can change are reloaded --
// what it or anything it calls (directly, tail calls too) writes: a summary per function (ppc_wsum_add, from a first
// translation of every function), closed over the call graph (ppc_wsum_solve). A function reaching an indirect call or
// the dispatcher can change anything (all); an import changes r3 (the runtime's XRET). Exact: no ABI assumption.
ppc_wsum_on := true
// XRC_PPC_PROF=1: each translation keeps c->prof = its address while it runs (set on entry and after each call) -- a
// sampling profiler's exclusive position (a PCtx field only profiling headers have)
ppc_prof := false
// XRC_PPC_COVER=1: the first entry of each translation calls x_ppc_cover(c, address) (a static flag per function) --
// a first-use trace of the program, for finding where a boot stops progressing
ppc_cover := false
// XRC_PPC_COUNT=1 (a counting build): each instruction adds 1 to c->prof, each load / store also to c->nmem (PCtx
// fields of counting headers) -- the runtime's X360_RESVSTAT prints them per thread per second
ppc_count := false
// XRC_PPC_STACKBASE=1: loads / stores based on r1 (the stack) as PL32_S(...) etc. -- with a per-thread stack base
// (XRC_STK_DECL at each function's start: the Vita header's sb_ = c->sb, the stack one host block); the plain macros
// on headers without them (they #define the _S names to the plain ones)
ppc_stackbase := false
// XRC_PPC_NORETCHECK=1: no "if (c->pc != next) xrc_ppc_bad_return" after calls (a guest longjmp would go on unnoticed
// instead of stopping there; Vita3K: the check is a load + a block end after every call)
ppc_noretcheck := false
// XRC_PPC_STGROUP=1: a run of stores off the same base register in straight-line code (no label inside, the base not
// written in it, offsets within 64 KB) checks the guest memory's zero segments once, at its first store (PTOUCH2 on the
// run's first and last byte: both segments backed then), the stores themselves unchecked (PS32_N etc.). A segment can
// only gain memory, never lose it, so the check holds for the run. Vita: a store's check is a JIT block end (~6 ns)
ppc_stgroup := false

// a store the runs take: D / DS form, no update (op, its bytes; 0 = not one)
@(private = "file")
stg_store :: proc(w: u32) -> (n: i64, lo: i64) {
	op := w >> 26
	simm := i64(i16(w & 0xffff))
	switch op {
	case 36: return 4, simm
	case 38: return 1, simm
	case 44: return 2, simm
	case 52: return 4, simm
	case 54: return 8, simm
	case 47: return 4 * i64(32 - ((w >> 21) & 31)), simm
	case 62: if w & 3 == 0 {return 8, i64(i16(w & 0xfffc))}
	}
	return 0, 0
}

// the GPRs an instruction may write (a superset), and whether a run may go on past it (false: control flow, unknown)
@(private = "file")
stg_writes :: proc(w: u32) -> (m: u32, ok: bool) {
	op := w >> 26
	rt, ra := (w >> 21) & 31, (w >> 16) & 31
	switch op {
	case 7, 8, 12, 13, 14, 15: return 1 << rt, true
	case 10, 11, 59, 63, 4, 5, 6: return 0, true
	case 20, 21, 23, 24, 25, 26, 27, 28, 29, 30: return 1 << ra, true
	case 32, 34, 40, 42: return 1 << rt, true
	case 33, 35, 41, 43: return 1 << rt | 1 << ra, true
	case 46: m = 0; for r in rt ..< 32 {m |= 1 << r}; return m, true
	case 48, 50: return 0, true
	case 49, 51, 37, 39, 45, 53, 55: return 1 << ra, true
	case 36, 38, 44, 47, 52, 54: return 0, true
	case 58: return 1 << rt | (w & 3 == 1 ? 1 << ra : 0), true
	case 62: return (w & 3 == 1 ? 1 << ra : 0), true
	case 31: return 1 << rt | 1 << ra, true
	case 16: return 0, w & 1 == 0 // bc (not bcl): on, the way it falls through
	}
	return 0, false
}

// a store's macro suffix: _S (stack base), _N (a run's: unchecked; its first store checks the run's range first)
@(private = "file")
stg_k :: proc(xl: ^Ppc_Xl, a: u32, ra: u32) -> string {
	k := stk(ra)
	if k != "" || !ppc_stgroup {return k}
	g, ok := xl.sgrp[a]
	if !ok {return k}
	if g == 1 {
		r := xl.srange[a]
		pp(xl, "PTOUCH2(%s + (u64)%dll, %s + (u64)%dll);", R(xl, ra), r[0], R(xl, ra), r[1])
	}
	return "_N"
}

@(private = "file")
stg_plan :: proc(xl: ^Ppc_Xl) {
	xl.sgrp = make(map[u32]u8)
	xl.srange = make(map[u32][2]i64)
	if xl.all_lab {return}
	for k := 0; k < len(xl.order); k += 1 {
		head := xl.order[k]
		if head in xl.sgrp {continue}
		w, _ := ppc_word(head)
		n, lo := stg_store(w)
		ra := (w >> 16) & 31
		if n == 0 || ra == 0 || (ra == 1 && ppc_stackbase) {continue}
		hi := lo + n - 1
		members: [dynamic]u32
		defer delete(members)
		prev := head
		for j := k + 1; j < len(xl.order); j += 1 {
			pw, _ := ppc_word(prev)
			wm, ok := stg_writes(pw)
			if !ok || wm & (1 << ra) != 0 {break}
			ia := xl.order[j]
			if ia != prev + 4 || xl.labels[ia] {break}
			w2, _ := ppc_word(ia)
			n2, lo2 := stg_store(w2)
			if n2 != 0 && (w2 >> 16) & 31 == ra && !(ia in xl.sgrp) {
				nlo, nhi := min(lo, lo2), max(hi, lo2 + n2 - 1)
				if nhi - nlo < 0x10000 {lo, hi = nlo, nhi; append(&members, ia)}
			}
			prev = ia
		}
		if len(members) == 0 {continue}
		xl.sgrp[head] = 1
		xl.srange[head] = {lo, hi}
		for m in members {xl.sgrp[m] = 2}
	}
}
stk :: proc(ra: u32) -> string {return ppc_stackbase && ra == 1 ? "_S" : ""}
count_ins :: proc(xl: ^Ppc_Xl, w: u32) {
	op := w >> 26
	mem := (op >= 32 && op <= 55) || op == 58 || op == 62
	if op == 31 {
		MX :: []u32{23, 55, 87, 119, 279, 311, 343, 375, 21, 53, 341, 373, 151, 183, 215, 247, 407, 439, 149, 181, 534, 662, 790, 918, 535, 567, 599, 631, 663, 695, 727, 759, 983, 103, 231, 7, 39, 71, 135, 167, 199, 359, 487, 519, 551, 647, 679, 20, 150, 84, 214}
		xo := (w >> 1) & 0x3ff
		for x in MX {if x == xo {mem = true}}
	}
	pp(xl, mem ? "c->prof++; c->nmem++;" : "c->prof++;")
}
// XRC_PPC_MEMREG=rfcv (any of: r GPRs, f FPRs, c CR fields, v vector registers; 1 = all four): those registers are
// not locals but their PCtx fields themselves (#define r5 (c->r[5])) -- no copy in at entry, no stores before a call
// or return, no reloads after one. For hosts with few registers (ARM32: the 32 64-bit GPRs and 128 VMX128 registers
// were spilled to the stack anyway, after a copy from PCtx): with a restrict PCtx (XRC_PPC_RESTRICT=1) the C compiler
// still keeps them in host registers between calls. A loop then gets its compiler fence only when it is a pure wait
// (no store, no call: the fence would make it write back and reload them every iteration). LR, CTR, CA, SO stay locals.
ppc_memreg: Dirty
Wsum :: struct {d, rd: Dirty, all: bool} // (d: may change; rd: may read -- what it or its callees use, and LR)
ppc_wsum: map[u32]Wsum
ppc_wsum_calls: map[u32][]u32
// a function's own writes and its callees, from a translation of it (not ok: it can change anything)
ppc_wsum_add :: proc(a: u32, xl: ^Ppc_Xl) {
	w := Wsum{}
	if !xl.ok {w.all = true} else {
		s := strings.to_string(xl.b)
		w.d = Dirty{xl.wr_r, xl.wr_f, xl.wr_cr, xl.wr_s, xl.wr_v}
		w.rd = Dirty{xl.used_r, xl.used_f, xl.used_cr, xl.used_s | S_LR, xl.used_v}
		if strings.contains(s, "xrc_ppc_icall") || strings.contains(s, "xrc_ppc_call(") {w.all = true}
		// (an import reads any argument register -- and the runtime's may read more: treated as reading everything)
		if strings.contains(s, "xrc_ppc_import(") || strings.contains(s, "xrc_ppc_trap(") || strings.contains(s, "xrc_ppc_sc(") {
			w.d.r |= 1 << 3
			w.rd = Dirty{~u32(0), ~u32(0), ~u8(0), ~u8(0), ~u128(0)}
		}
		// (a hooked function: the runtime's hook reads and may write anything)
		if a in ppc_hooks {w.all = true}
		ppc_wsum_calls[a] = slice.clone(xl.callees[:])
	}
	ppc_wsum[a] = w
}
// closed over the calls (a callee with no summary: anything); returns the functions with a bounded one
ppc_wsum_solve :: proc() -> (bounded: int) {
	for changed := true; changed; {
		changed = false
		for a, &w in ppc_wsum {
			if w.all {continue}
			for t in ppc_wsum_calls[a] {
				tw, ok := ppc_wsum[t]
				if !ok || tw.all {w.all = true; changed = true; break}
				n := dirty_or(w.d, tw.d)
				if n != w.d {w.d = n; changed = true}
				nr := dirty_or(w.rd, tw.rd)
				if nr != w.rd {w.rd = nr; changed = true}
			}
		}
	}
	for _, w in ppc_wsum {if !w.all {bounded += 1}}
	return
}
@(private = "file")
dirty_or :: proc(a, b: Dirty) -> Dirty {return {a.r | b.r, a.f | b.f, a.cr | b.cr, a.s | b.s, a.v | b.v}}
// a jump to a label: what is dirty here reaches it
@(private = "file")
dirty_to :: proc(xl: ^Ppc_Xl, target: u32) {
	if !xl.track {return}
	d := xl.in_d[target]
	n := dirty_or(d, xl.cur)
	if n != d {xl.in_d[target] = n; xl.grew = true}
}

@(private = "file")
S_LR :: u8(1)
@(private = "file")
S_CTR :: u8(2)
@(private = "file")
S_CA :: u8(4)
@(private = "file")
S_SO :: u8(8)

@(private = "file")
pp :: proc(xl: ^Ppc_Xl, f: string, args: ..any) {
	strings.write_byte(&xl.b, '\t')
	fmt.sbprintf(&xl.b, f, ..args)
	strings.write_byte(&xl.b, '\n')
}

// register names, recording the use: R read, W written (a write is a use too: the local exists)
@(private = "file")
R :: proc(xl: ^Ppc_Xl, n: u32) -> string {
	xl.used_r |= 1 << n
	if xl.nr & (1 << n) != 0 || (n == 1 && ppc_sp32) {return fmt.tprintf("PR32(r%d)", n)}
	return fmt.tprintf("r%d", n)
}
@(private = "file")
W :: proc(xl: ^Ppc_Xl, n: u32) -> string {
	xl.used_r |= 1 << n; xl.wr_r |= 1 << n; xl.cur.r |= 1 << n; xl.kk &~= 1 << n
	if xl.nw & (1 << n) != 0 || (n == 1 && ppc_sp32) {return fmt.tprintf("PW32(r%d)", n)}
	return fmt.tprintf("r%d", n)
}
@(private = "file")
RZ :: proc(xl: ^Ppc_Xl, n: u32) -> string {return n == 0 ? "0" : R(xl, n)} // (D / X forms: RA 0 is zero)
@(private = "file")
F :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_f |= 1 << n; return fmt.tprintf("f%d", n)}
@(private = "file")
FW :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_f |= 1 << n; xl.wr_f |= 1 << n; xl.cur.f |= 1 << n; return fmt.tprintf("f%d", n)}
@(private = "file")
CR :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_cr |= 1 << n; return fmt.tprintf("cr%d", n)}
@(private = "file")
CRW :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_cr |= 1 << n; xl.wr_cr |= 1 << n; xl.cur.cr |= 1 << n; return fmt.tprintf("cr%d", n)}
@(private = "file")
V :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_v |= u128(1) << n; return fmt.tprintf("v%d", n)}
@(private = "file")
VW :: proc(xl: ^Ppc_Xl, n: u32) -> string {xl.used_v |= u128(1) << n; xl.wr_v |= u128(1) << n; xl.cur.v |= u128(1) << n; xl.kvk &~= u128(1) << n; return fmt.tprintf("v%d", n)}
@(private = "file")
SP :: proc(xl: ^Ppc_Xl, s: u8, write := false) -> string {
	xl.used_s |= s
	if write {xl.wr_s |= s; xl.cur.s |= s}
	switch s {
	case S_LR: return "lr"
	case S_CTR: return "ctr"
	case S_CA: return "ca"
	}
	return "so"
}

// the record form's CR0 from a result
@(private = "file")
rc0 :: proc(xl: ^Ppc_Xl, w: u32, res: string) {
	if w & 1 == 0 {return}
	pp(xl, "%s = %s(%s);", CRW(xl, 0), ppc_ca32 ? "PRC32" : "PRC", res)
}

ppc_mask64 :: proc(mb, me: u32) -> u64 {
	hi := ~u64(0) >> mb            // ones from mb (bit 0 the top) down
	lo := ~u64(0) << (63 - me)     // ones from the top to me
	return mb <= me ? hi & lo : hi | lo
}

// the carry's width: 64-bit mode (the Xbox 360, 64-bit ELF) out of bit 0; 32-bit mode out of bit 32
@(private = "file")
ADDC :: proc() -> string {return ppc_ca32 ? "p_addc3w" : "p_addc3"}

@(private = "file")
hex64 :: proc(v: u64) -> string {return fmt.tprintf("0x%xull", v)}

// ------------------------------------------------------------------------------------------------- sync
// What goes back into PCtx and comes out of it. Full: every register the function uses (traps, sc: the runtime may
// look at any). With XRC_PPC_ABI=1 (off by default: verified by examples/ppc-test, not yet on a real XEX) calls and
// returns follow the PowerPC ABI (Xbox 360 / ELF) all the way: a callee keeps r1, r2, r13-r31, f14-f31 and cr2-4 as
// it found them and the rest are dead across a call, so a call passes r1-r12 (the arguments, sp, TOC, r11 / r12),
// f1-f13 and LR, and takes back r3-r4 and f1-f4 (the results); a return passes back r3-r4, f1-f4. The non-volatile
// registers never leave the host's registers: a caller's stay in its locals across the call (the callee's own entry
// loads of them -- stale -- are only ever saved and restored by it). Needs the save / restore helpers inlined (the
// straight-line leaves, ppc_leaf: those that restore registers for their caller), and no setjmp / longjmp across
// translated frames. Vectors: always all of them.
Sync :: enum {Full, Call, After_Call, Ret}
ppc_abi := false

@(private = "file")
sync_masks :: proc(k: Sync) -> (r, f: u32, cr: u8, s: u8) {
	if !ppc_abi || k == .Full {return ~u32(0), ~u32(0), 0xff, 0xff}
	switch k {
	case .Call: return 0x1ffe, 0x3ffe, 0, S_LR // (r1-r12, f1-f13)
	case .After_Call: return 0x18, 0x1e, 0, 0  // (r3-r4, f1-f4)
	case .Ret: return 0x18, 0x1e, 0, 0
	case .Full:
	}
	return ~u32(0), ~u32(0), 0xff, 0xff
}

@(private = "file")
store_all :: proc(xl: ^Ppc_Xl, k := Sync.Full) {
	mr, mf, mc, ms := sync_masks(k)
	d := xl.track ? xl.cur : Dirty{xl.wr_r, xl.wr_f, xl.wr_cr, xl.wr_s, xl.wr_v}
	for n in 0 ..< u32(32) {if d.r & mr & ~ppc_memreg.r & (1 << n) != 0 {pp(xl, "c->r[%d] = r%d;", n, n)}}
	for n in 0 ..< u32(32) {if d.f & mf & ~ppc_memreg.f & (1 << n) != 0 {pp(xl, "c->f[%d] = f%d;", n, n)}}
	for n in 0 ..< u32(8) {if d.cr & mc & ~ppc_memreg.cr & (1 << n) != 0 {pp(xl, "c->cr[%d] = cr%d;", n, n)}}
	ws := d.s & ms
	if ws & S_LR != 0 {pp(xl, ppc_lr32 ? "PW32(c->lr) = lr;" : "c->lr = lr;")}
	if ws & S_CTR != 0 {pp(xl, "c->ctr = ctr;")}
	if ws & S_CA != 0 {pp(xl, "c->ca = ca;")}
	if ws & S_SO != 0 {pp(xl, "c->so = so;")}
	for n in 0 ..< u32(128) {if d.v & ~ppc_memreg.v & (u128(1) << n) != 0 {pp(xl, "c->v[%d] = v%d;", n, n)}} // (always: no ABI masks yet)
}

@(private = "file")
load_all :: proc(xl: ^Ppc_Xl, k := Sync.Full) {
	mr, mf, mc, ms := sync_masks(k)
	for n in 0 ..< u32(32) {if xl.used_r & mr & ~ppc_memreg.r & (1 << n) != 0 {pp(xl, "r%d = c->r[%d];", n, n)}}
	for n in 0 ..< u32(32) {if xl.used_f & mf & ~ppc_memreg.f & (1 << n) != 0 {pp(xl, "f%d = c->f[%d];", n, n)}}
	for n in 0 ..< u32(8) {if xl.used_cr & mc & ~ppc_memreg.cr & (1 << n) != 0 {pp(xl, "cr%d = c->cr[%d];", n, n)}}
	us := xl.used_s & ms
	if k == .After_Call {us &~= S_LR}
	if us & S_LR != 0 {pp(xl, ppc_lr32 ? "lr = PR32(c->lr);" : "lr = c->lr;")}
	if us & S_CTR != 0 {pp(xl, "ctr = c->ctr;")}
	if us & S_CA != 0 {pp(xl, "ca = c->ca;")}
	if us & S_SO != 0 {pp(xl, "so = c->so;")}
	for n in 0 ..< u32(128) {if xl.used_v & ~ppc_memreg.v & (u128(1) << n) != 0 {pp(xl, "v%d = c->v[%d];", n, n)}}
	// (reloaded: equal to PCtx again)
	xl.cur.r &~= xl.used_r & mr; xl.cur.f &~= xl.used_f & mf; xl.cur.cr &~= xl.used_cr & mc; xl.cur.s &~= us; xl.cur.v &~= xl.used_v
	// (ABI: the volatile registers are dead after a call -- nothing to pass on unless written again; the
	// non-volatile ones stay as they are for a full sync -- a trap, sc -- since callees never pass them back)
	if ppc_abi && k == .After_Call {
		xl.cur.r = (xl.wr_r & ~u32(0x1fff)) | (xl.used_r & 2) // (r14-r31; r1: PCtx has the callee's last sp)
		xl.cur.f = xl.wr_f & ~u32(0x3fff)  // (f14-f31)
		xl.cur.cr = xl.wr_cr & 0x1c        // (cr2-cr4)
	}
}

// after a call that can change only the registers in m (ppc_wsum): those of them the function uses reloaded; every
// other register's local equals PCtx (the call stored the changed ones, the callee left them) -- all clean but LR
// (its local is the return address; the callee may have left PCtx's otherwise)
// before a call to a function that reads at most m (ppc_wsum rd): only the dirty registers in m stored (LR always:
// the callee returns through it); the others stay dirty here (returned)
@(private = "file")
store_masked :: proc(xl: ^Ppc_Xl, m: Dirty) -> (kept: Dirty) {
	d := xl.cur
	for n in 0 ..< u32(32) {if d.r & m.r & ~ppc_memreg.r & (1 << n) != 0 {pp(xl, "c->r[%d] = r%d;", n, n)}}
	for n in 0 ..< u32(32) {if d.f & m.f & ~ppc_memreg.f & (1 << n) != 0 {pp(xl, "c->f[%d] = f%d;", n, n)}}
	for n in 0 ..< u32(8) {if d.cr & m.cr & ~ppc_memreg.cr & (1 << n) != 0 {pp(xl, "c->cr[%d] = cr%d;", n, n)}}
	ws := d.s & (m.s | S_LR)
	if ws & S_LR != 0 {pp(xl, ppc_lr32 ? "PW32(c->lr) = lr;" : "c->lr = lr;")}
	if ws & S_CTR != 0 {pp(xl, "c->ctr = ctr;")}
	if ws & S_CA != 0 {pp(xl, "c->ca = ca;")}
	if ws & S_SO != 0 {pp(xl, "c->so = so;")}
	for n in 0 ..< u32(128) {if d.v & m.v & ~ppc_memreg.v & (u128(1) << n) != 0 {pp(xl, "c->v[%d] = v%d;", n, n)}}
	return Dirty{d.r & ~m.r, d.f & ~m.f, d.cr & ~m.cr, d.s & ~(m.s | S_LR), d.v & ~m.v}
}
@(private = "file")
load_masked :: proc(xl: ^Ppc_Xl, m: Dirty, kept := Dirty{}) {
	for n in 0 ..< u32(32) {if xl.used_r & m.r & ~ppc_memreg.r & (1 << n) != 0 {pp(xl, "r%d = c->r[%d];", n, n)}}
	for n in 0 ..< u32(32) {if xl.used_f & m.f & ~ppc_memreg.f & (1 << n) != 0 {pp(xl, "f%d = c->f[%d];", n, n)}}
	for n in 0 ..< u32(8) {if xl.used_cr & m.cr & ~ppc_memreg.cr & (1 << n) != 0 {pp(xl, "cr%d = c->cr[%d];", n, n)}}
	us := xl.used_s & m.s & ~S_LR
	if us & S_CTR != 0 {pp(xl, "ctr = c->ctr;")}
	if us & S_CA != 0 {pp(xl, "ca = c->ca;")}
	if us & S_SO != 0 {pp(xl, "so = c->so;")}
	for n in 0 ..< u32(128) {if xl.used_v & m.v & ~ppc_memreg.v & (u128(1) << n) != 0 {pp(xl, "v%d = c->v[%d];", n, n)}}
	lr := xl.cur.s & S_LR
	// (kept: dirty, not stored before the call -- still dirty, unless the callee changed PCtx's: then reloaded above,
	// or not used here)
	xl.cur = Dirty{kept.r & ~m.r, kept.f & ~m.f, kept.cr & ~m.cr, kept.s & ~m.s, kept.v & ~m.v}
	xl.cur.s |= lr
}

// a call to a guest address: an import's thunk, a translation, or the dispatcher; then the return check and the reload
@(private = "file")
emit_call :: proc(xl: ^Ppc_Xl, target: u32, ret: u32) {
	pp(xl, "%s = 0x%08xu;", SP(xl, S_LR, true), ret)
	if body, mtlr, ok := ppc_leaf(target); ok && !mtlr && !(target >= xl.a && target < xl.end) {
		pp(xl, "/* inlined leaf %08x (%d instructions) */", target, len(body))
		for w, i in body {if ppc_count {count_ins(xl, w)}; if !emit_ins(xl, target + 4 * u32(i), w) {return}}
		return
	}
	ws, use_ws := Wsum{}, false
	if ppc_wsum_on && !ppc_abi && xl.track && ppc_is_fn(target) {
		if w, ok := ppc_wsum[target]; ok && !w.all {ws, use_ws = w, true}
	}
	kept: Dirty
	if use_ws {kept = store_masked(xl, ws.rd)} else {store_all(xl, .Call)}
	if k, ok := ppc_thunk[target]; ok {
		pp(xl, "c->pc = 0x%08xu; xrc_ppc_import(c, %d); /* %s #%d */", ret, k, ppc_imports[k].lib, ppc_imports[k].ordinal)
	} else if ppc_is_fn(target) {
		pp(xl, "pf_%08x(c);", target)
		append(&xl.callees, target)
	} else {
		pp(xl, "xrc_ppc_call(c, 0x%08xu);", target)
	}
	if !ppc_noretcheck {pp(xl, "if (c->pc != 0x%08xu) xrc_ppc_bad_return(c, 0x%08xu);", ret, ret)}
	if ppc_prof {pp(xl, "c->prof = 0x%08xu;", xl.a)}
	if ppc_wsum_on && !ppc_abi && xl.track {
		if _, imp := ppc_thunk[target]; imp {load_masked(xl, Dirty{r = 1 << 3}); return}
		if use_ws {load_masked(xl, ws.d, kept); return}
	}
	load_all(xl, .After_Call)
}

// Straight-line leaf functions, inlined into their calls (XRC_PPC_LEAF=0: never): code from the target to the first
// blr with no other branch and only loads, stores, addi / addis / ori / oris, mr, mflr / mtlr in it, at most 40
// instructions -- MSVC's register save / restore helpers above all (__savegprlr_N: std rN..r31 below r1 then stw r12;
// __restgprlr_N: the lds, lwz r12, mtlr r12, blr -- reached by b; __savefpr_N / __restfpr_N with stfd / lfd), which
// every Xbox 360 prologue and epilogue calls. A call inlines one without mtlr (it returns to the call); a tail jump
// inlines any, then returns through LR. Exact: the same instructions, emitted with the caller's locals, no sync.
ppc_leaf_on := true
// XRC_PPC_GLEAF=0 off: general leaves too -- any straight-line code but branches, traps, sc, mtspr (at most 16)
ppc_gleaf_on := true
ppc_n_tables, ppc_n_all_lab: int // (the report: switches decoded / left to every-instruction labels)
ppc_leaf_cache: map[u32]Ppc_Leaf
Ppc_Leaf :: struct {body: []u32, mtlr, ok: bool}

ppc_leaf :: proc(target: u32) -> (body: []u32, mtlr: bool, ok: bool) {
	if !ppc_leaf_on || target in ppc_thunk || target in ppc_extern {return}
	if c, have := ppc_leaf_cache[target]; have {return c.body, c.mtlr, c.ok}
	ws := make([dynamic]u32)
	res := Ppc_Leaf{}
	// up to 41 instructions; up to 160 when the body only saves / restores (li, the stores and loads, mflr / mtlr:
	// the Xbox 360's __savevmx_64 .. __restvmx_127 helpers -- li r11, -N; stvx128 vK, r11, r12 -- are that long)
	pure := true
	gen := false // (any other straight-line instruction: a general leaf -- getters, small helpers -- at most 16)
	scan: for k in u32(0) ..< 160 {
		w, okw := ppc_word(target + 4 * k)
		if !okw {break}
		if w == 0x4e800020 {res = {ws[:], res.mtlr, len(ws) > 0 && (len(ws) <= 41 || pure)}; break} // blr
		op := w >> 26
		switch op {
		case 32, 34, 36, 38, 40, 42, 44, 48, 50, 52, 54: // non-update loads / stores
		case 14: if (w >> 16) & 31 != 0 {pure = false} // addi (li: still a save / restore)
		case 15, 24, 25: pure = false // addis, ori(s)
		case 58, 62: if w & 3 == 3 || (op == 58 && w & 3 == 1) || (op == 62 && w & 3 != 0) {break scan} // ld lwa / std (no update forms)
		case 4: // VMX128 lvx128 / stvx128 / lvxl128 / stvxl128
			if w & 3 != 3 {break scan}
			switch (w >> 4) & 0x7f {
			case 0x0c, 0x1c, 0x2c, 0x3c:
			case: break scan
			}
		case 31:
			xo := (w >> 1) & 0x3ff
			spr := ((w >> 16) & 31) | ((w >> 11) & 31) << 5
			if xo == 444 && (w >> 21) & 31 == (w >> 11) & 31 && w & 1 == 0 {pure = false; break}  // mr
			if (xo == 339 || xo == 467) && spr == 8 {if xo == 467 {res.mtlr = true}; break} // mflr / mtlr
			if xo == 103 || xo == 359 || xo == 231 || xo == 487 {break} // lvx lvxl stvx stvxl
			if ppc_gleaf_on && xo != 4 && xo != 68 && xo != 467 {pure = false; gen = true; break} // (not tw, td, mtspr)
			break scan
		case 7, 8, 10, 11, 12, 13, 20, 21, 23, 26, 27, 28, 29, 30, 33, 35, 37, 39, 41, 43, 45, 49, 51, 53, 55, 59, 63:
			if !ppc_gleaf_on {break scan}
			pure = false; gen = true
		case:
			break scan
		}
		if k >= 41 && !pure {break scan}
		if gen && k >= 16 {break scan}
		append(&ws, w)
	}
	if !res.ok {delete(ws); res = {}}
	ppc_leaf_cache[target] = res
	return res.body, res.mtlr, res.ok
}

// a jump out of the function (a tail call): its target returns for us
@(private = "file")
emit_tail :: proc(xl: ^Ppc_Xl, target: u32) {
	if body, _, ok := ppc_leaf(target); ok && !(target >= xl.a && target < xl.end) {
		pp(xl, "/* inlined leaf %08x (%d instructions), then its return */", target, len(body))
		for w, i in body {if ppc_count {count_ins(xl, w)}; if !emit_ins(xl, target + 4 * u32(i), w) {return}}
		emit_ret(xl)
		return
	}
	store_all(xl, .Call)
	if k, ok := ppc_thunk[target]; ok {
		pp(xl, "c->pc = (u32)c->lr; xrc_ppc_import(c, %d); return; /* %s #%d */", k, ppc_imports[k].lib, ppc_imports[k].ordinal)
	} else if ppc_is_fn(target) {
		pp(xl, "pf_%08x(c); return;", target)
		append(&xl.callees, target)
	} else {
		pp(xl, "xrc_ppc_call(c, 0x%08xu); return;", target)
	}
}

@(private = "file")
emit_ret :: proc(xl: ^Ppc_Xl) {
	l := SP(xl, S_LR)
	store_all(xl, .Ret)
	if ppc_nopc {pp(xl, "return; /* (to %s) */", l)} else {pp(xl, "c->pc = (u32)%s; return;", l)}
}

// a branch to target: a goto inside the function, else a tail call. A backward goto (a loop edge) is a compiler
// memory fence first: guest memory is plain C memory, so without it a spin-wait loop on a load (another thread's
// store ends it) has its load hoisted and never ends -- the hardware reads memory every iteration
// a loop [target, from] that only reads: no store (or reservation, cache op), no call, no VMX, no sc -- a wait on memory
ppc_pure_loop :: proc(target, from: u32) -> bool {
	ST31 :: []u32{149, 150, 151, 181, 183, 214, 215, 247, 407, 439, 662, 663, 695, 727, 759, 918, 983, 1014, 135, 167, 199, 231, 487, 647, 679, 711, 54, 86, 246, 278, 470, 982}
	for a := target; a <= from; a += 4 {
		w, ok := ppc_word(a)
		if !ok {return false}
		op := w >> 26
		switch op {
		case 36 ..= 39, 44, 45, 47, 52 ..= 55, 62, 4, 17, 2, 3: return false
		case 16, 18: if w & 1 != 0 {return false}
		case 19: if w & 1 != 0 {return false}
		case 31:
			xo := (w >> 1) & 0x3ff
			for x in ST31 {if x == xo {return false}}
		}
	}
	return true
}

@(private = "file")
emit_goto :: proc(xl: ^Ppc_Xl, target: u32, from: u32) {
	if target >= xl.a && target < xl.end && xl.reach[target] {
		dirty_to(xl, target)
		if target <= from && (ppc_memreg == Dirty{} || ppc_pure_loop(target, from)) {pp(xl, "P_LOOP_FENCE(); goto L_%08x;", target)} else {pp(xl, "goto L_%08x;", target)}
	} else {emit_tail(xl, target)}
}

// bc's condition from BO / BI (the CTR decrement first, as its own statement)
@(private = "file")
bc_cond :: proc(xl: ^Ppc_Xl, bo, bi: u32) -> string {
	parts := make([dynamic]string, context.temp_allocator)
	if bo & 4 == 0 {
		c := SP(xl, S_CTR, true)
		pp(xl, "%s--;", c)
		append(&parts, ppc_elf64 && !ppc_ctr32 ? (bo & 2 != 0 ? "ctr == 0" : "ctr != 0") : (bo & 2 != 0 ? "(u32)ctr == 0" : "(u32)ctr != 0"))
	}
	if bo & 0x10 == 0 {
		f := CR(xl, bi >> 2)
		m := 8 >> (bi & 3)
		append(&parts, bo & 8 != 0 ? fmt.tprintf("(%s & %d)", f, m) : fmt.tprintf("!(%s & %d)", f, m))
	}
	if len(parts) == 0 {return "1"}
	return strings.join(parts[:], " && ", context.temp_allocator)
}

// --------------------------------------------------------------------------------------------- the walk
ppc_word :: proc(a: u32) -> (u32, bool) {
	b := exe_read(a, 4)
	if len(b) < 4 {return 0, false}
	return u32be(b, 0), true
}

// an indirect jump fed by a table: an indexed load among the few instructions before the bctr
@(private = "file")
is_switch :: proc(a: u32, lo: u32) -> bool {
	for k in u32(1) ..= 8 {
		p := a - 4 * k
		if p < lo {break}
		w, ok := ppc_word(p)
		if !ok {break}
		op, xo := w >> 26, (w >> 1) & 0x3ff
		if op == 31 && (xo == 23 || xo == 341 || xo == 21 || xo == 87 || xo == 279 || xo == 343) {return true} // lwzx lwax ldx lbzx lhzx lhax
		if op == 19 || op == 18 || op == 16 {break} // (a branch: another block)
	}
	return false
}

@(private = "file")
walk :: proc(xl: ^Ppc_Xl) -> bool {
	todo := make([dynamic]u32, context.temp_allocator)
	append(&todo, xl.a)
	for len(todo) > 0 {
		a := pop(&todo)
		if a < xl.a || a >= xl.end || a in xl.reach {continue}
		w, ok := ppc_word(a)
		if !ok {xl.reason = fmt.aprintf("no code at %08x", a); return false}
		xl.reach[a] = true
		op := w >> 26
		next := true
		switch op {
		case 18: // b
			li := u32(i32(w << 6) >> 6) & ~u32(3)
			t := (w & 2) != 0 ? li : a + li
			if w & 1 == 0 {
				next = false
				if t >= xl.a && t < xl.end {append(&todo, t); xl.labels[t] = true}
			}
		case 16: // bc
			bd := u32(i32(i16(w & 0xfffc)))
			t := (w & 2) != 0 ? bd : a + bd
			bo := (w >> 21) & 31
			if w & 1 == 0 && t >= xl.a && t < xl.end {append(&todo, t); xl.labels[t] = true}
			if w & 1 == 0 && bo & 0x14 == 0x14 {next = false}
		case 19:
			xo := (w >> 1) & 0x3ff
			bo := (w >> 21) & 31
			if (xo == 16 || xo == 528) && w & 1 == 0 && bo & 0x14 == 0x14 {
				next = false
				if xo == 528 {
					if ts, okt := ppc_jump_table(a, xl.a, xl.end); okt {
						xl.tables[a] = ts
						ppc_n_tables += 1
						for t in ts {append(&todo, t); xl.labels[t] = true}
					} else if is_switch(a, xl.a) {xl.all_lab = true; ppc_n_all_lab += 1}
				}
			}
		}
		if next {append(&todo, a + 4)}
	}
	for a in xl.reach {xl.walked[a] = true}
	if xl.all_lab { // (a switch: every word of the range that may be code is a target a table may reach)
		for p := xl.a; p < xl.end; p += 4 {
			if w, ok := ppc_word(p); ok && w >> 26 != 0 && w >> 26 != 1 {xl.reach[p] = true; xl.labels[p] = true}
		}
	}
	for a in xl.reach {append(&xl.order, a)}
	slice.sort(xl.order[:])
	return true
}

// ------------------------------------------------------------------------------------------- translate
ppc_walk :: proc(xl: ^Ppc_Xl) -> bool {return walk(xl)}

ppc_translate :: proc(a, size: u32) -> Ppc_Xl {
	xl := Ppc_Xl{a = a, end = a + max(size, 4)}
	xl.reach = make(map[u32]bool)
	xl.labels = make(map[u32]bool)
	xl.tables = make(map[u32][]u32)
	xl.walked = make(map[u32]bool)
	if !walk(&xl) {return xl}
	if ppc_stgroup {stg_plan(&xl)}
	xl.nins = len(xl.order)
	xl.in_d = make(map[u32]Dirty)
	// pass 1: the registers; then (dirty tracking) passes until the labels' dirty sets settle; pass 2: the C
	track := ppc_dirty_on && !xl.all_lab
	for pass := 1; pass <= 2; pass += 1 {
		xl.pass = pass
		strings.builder_reset(&xl.b)
		if xl.pass == 2 {clear(&xl.callees)}
		xl.grew = false
		xl.cur = {}
		xl.kk = 0; xl.kvk = 0
		ok := true
		prev_falls := false
		for ia, k in xl.order {
			if xl.labels[ia] || xl.all_lab {fmt.sbprintf(&xl.b, "L_%08x:;\n", ia)}
			if xl.labels[ia] || xl.all_lab || (k > 0 && !(prev_falls && xl.order[k - 1] + 4 == ia)) {xl.kk = 0; xl.kvk = 0}
			if xl.track {
				if k > 0 && !(prev_falls && xl.order[k - 1] + 4 == ia) {xl.cur = {}} // (reached by jumps only)
				if xl.labels[ia] {xl.cur = dirty_or(xl.cur, xl.in_d[ia])}
			}
			w, _ := ppc_word(ia)
			fmt.sbprintf(&xl.b, "\t/* %08x: %08x */\n", ia, w)
			if ppc_count {count_ins(&xl, w)}
			if ppc_narrow {m := ppc_narrow_mask(xl.a, ia); xl.nw = u32(m); xl.nr = u32(m >> 32)}
			eok := emit_ins(&xl, ia, w)
			if ppc_narrow_poison && eok {for n in u32(0) ..< 32 {if xl.nw & (1 << n) != 0 {pp(&xl, "PH32_AT(0x%08xu, r%d); /* (XRC_PPC_NARROW=2: a check) */", ia, n)}}}
			xl.nw = 0; xl.nr = 0
			if !eok || xl.reason != "" { // (reason set: an inlined leaf's instruction failed)
				if !xl.walked[ia] { // (a word all_lab took as maybe code: not an instruction after all -- a trap if reached)
					pp(&xl, "xrc_ppc_trap(c, 0x%08xu); return; /* not an instruction: %s */", ia, xl.reason)
					xl.reason = ""
					continue
				}
				xl.reason = fmt.aprintf("%s (%08x: %08x)", xl.reason, ia, w); ok = false; break
			}
			if ppc_kfold {kfold_track(&xl, w)}
			// falling through to an address not emitted next: a goto (or a tail call past the range's end)
			prev_falls = ppc_falls(w)
			if prev_falls {
				nx := ia + 4
				if k + 1 >= len(xl.order) || xl.order[k + 1] != nx {
					if nx >= xl.end || !xl.reach[nx] {emit_tail(&xl, nx)} else {dirty_to(&xl, nx); pp(&xl, "goto L_%08x;", nx)}
				}
			}
		}
		if !ok {return xl}
		// pass 1 again with tracking, until no label's set grew (they only grow: it ends); then pass 2 (tracking)
		if pass == 1 && track && (!xl.track || xl.grew) {xl.track = true; pass -= 1}
	}
	xl.ok = true
	return xl
}

// does control go on to the next instruction?
ppc_falls :: proc(w: u32) -> bool {
	op := w >> 26
	switch op {
	case 18: return w & 1 != 0
	case 16: return !(w & 1 == 0 && ((w >> 21) & 0x14) == 0x14)
	case 19:
		xo := (w >> 1) & 0x3ff
		if (xo == 16 || xo == 528) && ((w >> 21) & 0x14) == 0x14 && w & 1 == 0 {return false}
	}
	return true
}

// the C of a function: its prototypes, the locals, the body
ppc_append_function :: proc(sb: ^strings.Builder, xl: ^Ppc_Xl) {
	fmt.sbprintf(sb, "/* ---- %08x ---- */\n", xl.a)
	seen := make(map[u32]bool, context.temp_allocator)
	for t in xl.callees {
		if t in seen || t == xl.a {continue}
		seen[t] = true
		fmt.sbprintf(sb, "void pf_%08x(PCtx *c);\n", t)
	}
	if xl.a in ppc_hooks {fmt.sbprintf(sb, "void x_ppc_hook(PCtx *c, u32 a);\n")}
	fmt.sbprintf(sb, "void pf_%08x(PCtx *%sc) {{\n", xl.a, ppc_restrict ? "restrict " : "")
	// XRC_PPC_HOOKS=addr,...: a runtime call at the entry of each listed function (instrumentation)
	if xl.a in ppc_hooks {fmt.sbprintf(sb, "\tx_ppc_hook(c, 0x%08xu);\n", xl.a)}
	if ppc_cover {fmt.sbprintf(sb, "\t{{ static unsigned char seen; if (__builtin_expect(!seen, 0)) {{ void x_ppc_cover(PCtx *, u32); seen = 1; x_ppc_cover(c, 0x%08xu); }} }}\n", xl.a)}
	if ppc_stackbase {fmt.sbprintf(sb, "\tXRC_STK_DECL\n")}
	if ppc_prof {fmt.sbprintf(sb, "\tc->prof = 0x%08xu;\n", xl.a)}
	for n in 0 ..< u32(32) {if xl.used_r & ~ppc_memreg.r & (1 << n) != 0 {fmt.sbprintf(sb, "\tu64 r%d = c->r[%d];\n", n, n)}}
	for n in 0 ..< u32(32) {if xl.used_r & ppc_memreg.r & (1 << n) != 0 {fmt.sbprintf(sb, "#define r%d (c->r[%d])\n", n, n)}}
	for n in 0 ..< u32(32) {if xl.used_f & ~ppc_memreg.f & (1 << n) != 0 {fmt.sbprintf(sb, "\tdouble f%d = c->f[%d];\n", n, n)}}
	for n in 0 ..< u32(32) {if xl.used_f & ppc_memreg.f & (1 << n) != 0 {fmt.sbprintf(sb, "#define f%d (c->f[%d])\n", n, n)}}
	for n in 0 ..< u32(8) {if xl.used_cr & ~ppc_memreg.cr & (1 << n) != 0 {fmt.sbprintf(sb, "\tu32 cr%d = c->cr[%d];\n", n, n)}}
	for n in 0 ..< u32(8) {if xl.used_cr & ppc_memreg.cr & (1 << n) != 0 {fmt.sbprintf(sb, "#define cr%d (c->cr[%d])\n", n, n)}}
	if xl.used_s & S_LR != 0 {strings.write_string(sb, ppc_lr32 ? "\tu32 lr = PR32(c->lr);\n" : "\tu64 lr = c->lr;\n")}
	if xl.used_s & S_CTR != 0 {strings.write_string(sb, "\tu64 ctr = c->ctr;\n")}
	if xl.used_s & S_CA != 0 {strings.write_string(sb, "\tu32 ca = c->ca;\n")}
	if xl.used_s & S_SO != 0 {strings.write_string(sb, "\tu32 so = c->so;\n")}
	for n in 0 ..< u32(128) {if xl.used_v & ~ppc_memreg.v & (u128(1) << n) != 0 {fmt.sbprintf(sb, "\tPVec v%d = c->v[%d];\n", n, n)}}
	for n in 0 ..< u32(128) {if xl.used_v & ppc_memreg.v & (u128(1) << n) != 0 {fmt.sbprintf(sb, "#define v%d (c->v[%d])\n", n, n)}}
	strings.write_string(sb, strings.to_string(xl.b))
	strings.write_string(sb, "}\n")
	for n in 0 ..< u32(32) {if xl.used_r & ppc_memreg.r & (1 << n) != 0 {fmt.sbprintf(sb, "#undef r%d\n", n)}}
	for n in 0 ..< u32(32) {if xl.used_f & ppc_memreg.f & (1 << n) != 0 {fmt.sbprintf(sb, "#undef f%d\n", n)}}
	for n in 0 ..< u32(8) {if xl.used_cr & ppc_memreg.cr & (1 << n) != 0 {fmt.sbprintf(sb, "#undef cr%d\n", n)}}
	for n in 0 ..< u32(128) {if xl.used_v & ppc_memreg.v & (u128(1) << n) != 0 {fmt.sbprintf(sb, "#undef v%d\n", n)}}
	strings.write_string(sb, "\n")
}

// ------------------------------------------------------------------------------------------- instructions
@(private = "file")
fail_ins :: proc(xl: ^Ppc_Xl, what: string) -> bool {
	xl.reason = strings.clone(what)
	return false
}

emit_ins :: proc(xl: ^Ppc_Xl, a, w: u32) -> bool {
	op := w >> 26
	rt, ra, rb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	simm := i64(i16(w & 0xffff))
	uimm := u64(w & 0xffff)
	next := a + 4
	switch op {
	case 2, 3: // tdi, twi
		to := rt
		if op == 3 {pp(xl, "if (p_trap(%d, (s64)(s32)%s, %d)) {{", to, R(xl, ra), simm)} else {pp(xl, "if (p_trap(%d, (s64)%s, %d)) {{", to, R(xl, ra), simm)}
		sv := xl.cur; store_all(xl); pp(xl, "xrc_ppc_trap(c, 0x%08xu);", a); load_all(xl); pp(xl, "}}"); xl.cur = dirty_or(xl.cur, sv)
	case 4:
		return emit_vmx(xl, w)
	case 5, 6:
		return emit_vmx128(xl, w)
	case 1:
		return fail_ins(xl, "op 1")
	case 7: pp(xl, "%s = %s * (u64)%dll;", W(xl, rt), R(xl, ra), simm)
	case 8: pp(xl, "%s = %s(~%s, (u64)%dll, 1, &%s);", W(xl, rt), ADDC(), R(xl, ra), simm, SP(xl, S_CA, true))
	case 10, 11: // cmpli, cmpi
		bf, l := rt >> 2, rt & 1
		if op == 11 {
			if l != 0 {pp(xl, "%s = PCMPS64(%s, %dll);", CRW(xl, bf), R(xl, ra), simm)} else {pp(xl, "%s = PCMPS32(%s, %d);", CRW(xl, bf), R(xl, ra), simm)}
		} else {
			if l != 0 {pp(xl, "%s = PCMPU64(%s, %dull);", CRW(xl, bf), R(xl, ra), uimm)} else {pp(xl, "%s = PCMPU32(%s, %du);", CRW(xl, bf), R(xl, ra), uimm)}
		}
	case 12, 13: // addic, addic.
		pp(xl, "%s = %s(%s, (u64)%dll, 0, &%s);", W(xl, rt), ADDC(), R(xl, ra), simm, SP(xl, S_CA, true))
		if op == 13 {pp(xl, "%s = %s(%s);", CRW(xl, 0), ppc_ca32 ? "PRC32" : "PRC", R(xl, rt))}
	case 14: // addi
		if ra == 0 {pp(xl, "%s = (u64)%dll;", W(xl, rt), simm)} else {pp(xl, "%s = %s + (u64)%dll;", W(xl, rt), R(xl, ra), simm)}
	case 15: // addis
		v := i64(i32(u32(w & 0xffff) << 16))
		if ra == 0 {pp(xl, "%s = (u64)%dll;", W(xl, rt), v)} else {pp(xl, "%s = %s + (u64)%dll;", W(xl, rt), R(xl, ra), v)}
	case 16: // bc
		bo, bi := rt, ra
		bd := u32(i32(i16(w & 0xfffc)))
		t := (w & 2) != 0 ? bd : a + bd
		if w & 1 != 0 && bo & 0x14 == 0x14 && t == next { // (bcl 20,31,$+4: the PC into LR)
			pp(xl, "%s = 0x%08xu;", SP(xl, S_LR, true), next)
			return true
		}
		cond := bc_cond(xl, bo, bi)
		if w & 1 != 0 {
			sv := xl.cur; pp(xl, "if (%s) {{", cond); emit_call(xl, t, next); pp(xl, "}}"); xl.cur = dirty_or(xl.cur, sv)
		} else if cond == "1" {
			emit_goto(xl, t, a)
		} else {
			pp(xl, "if (%s) {{", cond); emit_goto(xl, t, a); pp(xl, "}}")
		}
	case 17: // sc
		pp(xl, "c->pc = 0x%08xu;", next)
		store_all(xl); pp(xl, "xrc_ppc_sc(c, 0x%08xu);", a); load_all(xl)
	case 18: // b, bl
		li := u32(i32(w << 6) >> 6) & ~u32(3)
		t := (w & 2) != 0 ? li : a + li
		if w & 1 != 0 {
			if t == next {pp(xl, "%s = 0x%08xu;", SP(xl, S_LR, true), next)} else {emit_call(xl, t, next)}
		} else {
			emit_goto(xl, t, a)
		}
	case 19: return emit_19(xl, a, w)
	case 20, 21, 23: // rlwimi, rlwinm, rlwnm
		sh, mb, me := rb, (w >> 6) & 31, (w >> 1) & 31
		m := ppc_mask64(mb + 32, me + 32)
		rot := op == 23 ? fmt.tprintf("PROTL32((u32)%s, (u32)%s & 31)", R(xl, rt), R(xl, rb)) : fmt.tprintf("PROTL32((u32)%s, %d)", R(xl, rt), sh)
		val := m >> 32 == 0 ? fmt.tprintf("(u64)(%s & 0x%xu)", rot, u32(m)) : fmt.tprintf("(PDUP32(%s) & %s)", rot, hex64(m))
		if op == 20 {pp(xl, "%s = %s | (%s & %s);", W(xl, ra), val, R(xl, ra), hex64(~m))} else {pp(xl, "%s = %s;", W(xl, ra), val)}
		rc0(xl, w, R(xl, ra))
	case 24:
		if w == 0x60000000 {return true} // (nop: ori 0,0,0)
		pp(xl, "%s = %s | %dull;", W(xl, ra), R(xl, rt), uimm)
	case 25: pp(xl, "%s = %s | %dull;", W(xl, ra), R(xl, rt), uimm << 16)
	case 26: pp(xl, "%s = %s ^ %dull;", W(xl, ra), R(xl, rt), uimm)
	case 27: pp(xl, "%s = %s ^ %dull;", W(xl, ra), R(xl, rt), uimm << 16)
	case 28: pp(xl, "%s = %s & %dull;", W(xl, ra), R(xl, rt), uimm); rc0(xl, w | 1, R(xl, ra))
	case 29: pp(xl, "%s = %s & %dull;", W(xl, ra), R(xl, rt), uimm << 16); rc0(xl, w | 1, R(xl, ra))
	case 30: return emit_30(xl, w)
	case 31: return emit_31(xl, a, w)
	case 32, 33, 34, 35, 40, 41, 42, 43, 46, 48, 49, 50, 51: // loads (D form)
		upd := op == 33 || op == 35 || op == 41 || op == 43 || op == 49 || op == 51
		if upd && ra == 0 {return fail_ins(xl, "load with update, RA 0")}
		ea := ra == 0 ? fmt.tprintf("(u64)%dll", simm) : fmt.tprintf("(%s + (u64)%dll)", R(xl, ra), simm)
		if upd {pp(xl, "{{ u64 ea_ = %s;", ea); ea = "ea_"}
		k := stk(ra)
		if !upd && op != 46 {
			if ka, kok := kaddr(xl, ra, u64(simm)); kok {
				n := u32(op == 34 ? 1 : op == 40 || op == 42 ? 2 : op == 50 ? 8 : 4)
				if b, bok := ppc_kconst(ka, n); bok {
					v := kbe(b)
					ppc_n_kfold += 1
					switch op {
					case 32, 34, 40: pp(xl, "%s = (u64)0x%xull; /* (read-only %08x) */", W(xl, rt), v, ka); kset(xl, rt, v)
					case 42: v = u64(i64(i16(u16(v)))); pp(xl, "%s = (u64)0x%xull; /* (read-only %08x) */", W(xl, rt), v, ka); kset(xl, rt, v)
					case 48: pp(xl, "%s = (double)p_u2f(0x%08xu); /* (read-only %08x) */", FW(xl, rt), u32(v), ka)
					case 50: pp(xl, "%s = p_u2d(0x%016xull); /* (read-only %08x) */", FW(xl, rt), v, ka)
					}
					return true
				}
			}
		}
		switch op {
		case 32, 33: pp(xl, "%s = (u64)PL32%s(%s);", W(xl, rt), k, ea)
		case 34, 35: pp(xl, "%s = (u64)PL8%s(%s);", W(xl, rt), k, ea)
		case 40, 41: pp(xl, "%s = (u64)PL16%s(%s);", W(xl, rt), k, ea)
		case 42, 43: pp(xl, "%s = (u64)(s64)(s16)PL16%s(%s);", W(xl, rt), k, ea)
		case 46: // lmw
			for r in rt ..< 32 {pp(xl, "%s = (u64)PL32%s(%s + %d);", W(xl, r), k, ea, 4 * (r - rt))}
		case 48, 49: pp(xl, "%s = PLFS%s(%s);", FW(xl, rt), k, ea)
		case 50, 51: pp(xl, "%s = PLFD%s(%s);", FW(xl, rt), k, ea)
		}
		if upd {pp(xl, "%s = ea_; }}", W(xl, ra))}
	case 36, 37, 38, 39, 44, 45, 47, 52, 53, 54, 55: // stores (D form)
		upd := op == 37 || op == 39 || op == 45 || op == 53 || op == 55
		if upd && ra == 0 {return fail_ins(xl, "store with update, RA 0")}
		ea := ra == 0 ? fmt.tprintf("(u64)%dll", simm) : fmt.tprintf("(%s + (u64)%dll)", R(xl, ra), simm)
		if upd {pp(xl, "{{ u64 ea_ = %s;", ea); ea = "ea_"}
		k := stg_k(xl, a, ra)
		switch op {
		case 36, 37: pp(xl, "PS32%s(%s, (u32)%s);", k, ea, R(xl, rt))
		case 38, 39: pp(xl, "PS8%s(%s, (u8)%s);", k, ea, R(xl, rt))
		case 44, 45: pp(xl, "PS16%s(%s, (u16)%s);", k, ea, R(xl, rt))
		case 47: for r in rt ..< 32 {pp(xl, "PS32%s(%s + %d, (u32)%s);", k, ea, 4 * (r - rt), R(xl, r))}
		case 52, 53: pp(xl, "PSFS%s(%s, %s);", k, ea, F(xl, rt))
		case 54, 55: pp(xl, "PSFD%s(%s, %s);", k, ea, F(xl, rt))
		}
		if upd {pp(xl, "%s = ea_; }}", W(xl, ra))}
	case 58, 62: // DS form: ld ldu lwa / std stdu
		ds := i64(i16(w & 0xfffc))
		sub := w & 3
		upd := sub == 1
		if upd && ra == 0 {return fail_ins(xl, "ldu / stdu, RA 0")}
		if (op == 58 && sub > 2) || (op == 62 && sub > 1) {return fail_ins(xl, fmt.tprintf("op %d ds %d", op, sub))}
		ea := ra == 0 ? fmt.tprintf("(u64)%dll", ds) : fmt.tprintf("(%s + (u64)%dll)", R(xl, ra), ds)
		if upd {pp(xl, "{{ u64 ea_ = %s;", ea); ea = "ea_"}
		k := op == 62 ? stg_k(xl, a, ra) : stk(ra)
		if op == 58 && !upd {
			if ka, kok := kaddr(xl, ra, u64(ds)); kok {
				if b, bok := ppc_kconst(ka, sub == 2 ? 4 : 8); bok {
					v := kbe(b)
					if sub == 2 {v = u64(i64(i32(u32(v))))}
					ppc_n_kfold += 1
					pp(xl, "%s = (u64)0x%xull; /* (read-only %08x) */", W(xl, rt), v, ka); kset(xl, rt, v)
					return true
				}
			}
		}
		if op == 58 {
			if sub == 2 {pp(xl, "%s = (u64)(s64)(s32)PL32%s(%s);", W(xl, rt), k, ea)} else {pp(xl, "%s = PL64%s(%s);", W(xl, rt), k, ea)}
		} else {
			pp(xl, "PS64%s(%s, %s);", k, ea, R(xl, rt))
		}
		if upd {pp(xl, "%s = ea_; }}", W(xl, ra))}
	case 59: return emit_fp(xl, w, true)
	case 63: return emit_fp(xl, w, false)
	case:
		return fail_ins(xl, fmt.tprintf("op %d", op))
	}
	return true
}

// op 19: branches to LR / CTR, CR logic, isync
@(private = "file")
emit_19 :: proc(xl: ^Ppc_Xl, a, w: u32) -> bool {
	xo := (w >> 1) & 0x3ff
	bt, ba, bb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	next := a + 4
	switch xo {
	case 0: // mcrf
		pp(xl, "%s = %s;", CRW(xl, bt >> 2), CR(xl, ba >> 2))
	case 16: // bclr
		cond := bc_cond(xl, bt, ba)
		sv := xl.cur
		if cond != "1" {pp(xl, "if (%s) {{", cond)}
		if w & 1 != 0 { // blrl: a call through LR
			pp(xl, "{{ u64 t_ = %s;", SP(xl, S_LR))
			pp(xl, "%s = 0x%08xu;", SP(xl, S_LR, true), next)
			store_all(xl, .Call)
			pp(xl, "xrc_ppc_icall(c, (u32)t_); }}")
			if !ppc_noretcheck {pp(xl, "if (c->pc != 0x%08xu) xrc_ppc_bad_return(c, 0x%08xu);", next, next)}
			if ppc_prof {pp(xl, "c->prof = 0x%08xu;", xl.a)}
			load_all(xl, .After_Call)
		} else {
			emit_ret(xl)
		}
		if cond != "1" {pp(xl, "}}"); xl.cur = dirty_or(xl.cur, sv)}
	case 528: // bcctr
		if bt & 4 == 0 {return fail_ins(xl, "bcctr decrementing CTR")}
		cond := bc_cond(xl, bt, ba)
		sv := xl.cur
		if cond != "1" {pp(xl, "if (%s) {{", cond)}
		ct := SP(xl, S_CTR)
		if w & 1 != 0 {
			pp(xl, "%s = 0x%08xu;", SP(xl, S_LR, true), next)
			store_all(xl, .Call)
			pp(xl, "xrc_ppc_icall(c, (u32)%s);", ct)
			if !ppc_noretcheck {pp(xl, "if (c->pc != 0x%08xu) xrc_ppc_bad_return(c, 0x%08xu);", next, next)}
			if ppc_prof {pp(xl, "c->prof = 0x%08xu;", xl.a)}
			load_all(xl, .After_Call)
		} else if ts, okt := xl.tables[a]; okt || xl.all_lab {
			pp(xl, "switch ((u32)%s) {{", ct)
			for t in (okt ? ts : xl.order[:]) {dirty_to(xl, t); pp(xl, "case 0x%08xu: goto L_%08x;", t, t)}
			pp(xl, "default:")
			store_all(xl, .Call)
			pp(xl, "xrc_ppc_icall(c, (u32)%s); return;", ct)
			pp(xl, "}}")
		} else {
			store_all(xl, .Call)
			pp(xl, "xrc_ppc_icall(c, (u32)%s); return;", ct)
		}
		if cond != "1" {pp(xl, "}}"); xl.cur = dirty_or(xl.cur, sv)}
	case 150: // isync: an acquire barrier after lwarx loops (P_SYNC: a real fence on weakly ordered hosts)
		pp(xl, "P_SYNC();")
	case 33, 129, 193, 225, 257, 289, 417, 449: // crnor crandc crxor crnand crand creqv crorc cror
		bit :: proc(xl: ^Ppc_Xl, n: u32) -> string {return fmt.tprintf("((%s >> %d) & 1)", CR(xl, n >> 2), 3 - (n & 3))}
		x, y := bit(xl, ba), bit(xl, bb)
		e: string
		switch xo {
		case 33: e = fmt.tprintf("!(%s | %s)", x, y)
		case 129: e = fmt.tprintf("(%s & !%s)", x, y)
		case 193: e = fmt.tprintf("(%s ^ %s)", x, y)
		case 225: e = fmt.tprintf("!(%s & %s)", x, y)
		case 257: e = fmt.tprintf("(%s & %s)", x, y)
		case 289: e = fmt.tprintf("!(%s ^ %s)", x, y)
		case 417: e = fmt.tprintf("(%s | !%s)", x, y)
		case 449: e = fmt.tprintf("(%s | %s)", x, y)
		}
		f := CRW(xl, bt >> 2)
		sh := 3 - (bt & 3)
		pp(xl, "%s = (%s & ~%du) | ((u32)(%s) << %d);", f, f, 1 << sh, e, sh)
	case:
		return fail_ins(xl, fmt.tprintf("op 19 xo %d", xo))
	}
	return true
}

// op 30: the 64-bit rotates (MD / MDS forms)
@(private = "file")
emit_30 :: proc(xl: ^Ppc_Xl, w: u32) -> bool {
	rs, ra, rb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	sh := ((w >> 11) & 31) | ((w & 2) << 4)
	mbe := ((w >> 6) & 31) | (w & 0x20)
	xo3 := (w >> 2) & 7
	s := R(xl, rs)
	switch xo3 {
	case 0: pp(xl, "%s = PROTL64(%s, %d) & %s;", W(xl, ra), s, sh, hex64(ppc_mask64(mbe, 63)))   // rldicl
	case 1: pp(xl, "%s = PROTL64(%s, %d) & %s;", W(xl, ra), s, sh, hex64(ppc_mask64(0, mbe)))    // rldicr
	case 2: pp(xl, "%s = PROTL64(%s, %d) & %s;", W(xl, ra), s, sh, hex64(ppc_mask64(mbe, 63 - sh))) // rldic
	case 3: // rldimi
		m := ppc_mask64(mbe, 63 - sh)
		pp(xl, "%s = (PROTL64(%s, %d) & %s) | (%s & %s);", W(xl, ra), s, sh, hex64(m), R(xl, ra), hex64(~m))
	case 4:
		xo4 := (w >> 1) & 15
		if xo4 == 8 {pp(xl, "%s = PROTL64(%s, (u32)%s & 63) & %s;", W(xl, ra), s, R(xl, rb), hex64(ppc_mask64(mbe, 63)))} else if xo4 == 9 {pp(xl, "%s = PROTL64(%s, (u32)%s & 63) & %s;", W(xl, ra), s, R(xl, rb), hex64(ppc_mask64(0, mbe)))} else {return fail_ins(xl, fmt.tprintf("op 30 xo %d", xo4))}
	case:
		return fail_ins(xl, fmt.tprintf("op 30 xo %d", xo3))
	}
	rc0(xl, w, R(xl, ra))
	return true
}

// op 31: the X / XO / XS forms
@(private = "file")
emit_31 :: proc(xl: ^Ppc_Xl, a, w: u32) -> bool {
	rt, ra, rb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	xo := (w >> 1) & 0x3ff
	xo9 := (w >> 1) & 0x1ff
	pr := ppc_ca32 ? "PRC32" : "PRC"
	// XO forms (arithmetic, RT = f(RA, RB)): the OE bit apart
	switch xo9 {
	case 8, 9, 10, 11, 40, 73, 75, 104, 136, 138, 200, 202, 232, 233, 234, 235, 266, 457, 459, 489, 491:
		if w & 0x400 != 0 {return fail_ins(xl, fmt.tprintf("op 31 xo %d with OE (overflow)", xo9))}
		d, x, y := W(xl, rt), R(xl, ra), R(xl, rb)
		ca := ""
		switch xo9 {
		case 8, 10, 136, 138, 200, 202, 232, 234: ca = SP(xl, S_CA, true)
		}
		switch xo9 {
		case 266: pp(xl, "%s = %s + %s;", d, x, y)
		case 40: pp(xl, "%s = %s - %s;", d, y, x)
		case 104: pp(xl, "%s = -%s;", d, x)
		case 10: pp(xl, "%s = %s(%s, %s, 0, &%s);", d, ADDC(), x, y, ca)
		case 8: pp(xl, "%s = %s(~%s, %s, 1, &%s);", d, ADDC(), x, y, ca)
		case 138: pp(xl, "%s = %s(%s, %s, %s, &%s);", d, ADDC(), x, y, ca, ca)
		case 136: pp(xl, "%s = %s(~%s, %s, %s, &%s);", d, ADDC(), x, y, ca, ca)
		case 202: pp(xl, "%s = %s(%s, 0, %s, &%s);", d, ADDC(), x, ca, ca)
		case 234: pp(xl, "%s = %s(%s, ~0ull, %s, &%s);", d, ADDC(), x, ca, ca)
		case 200: pp(xl, "%s = %s(~%s, 0, %s, &%s);", d, ADDC(), x, ca, ca)
		case 232: pp(xl, "%s = %s(~%s, ~0ull, %s, &%s);", d, ADDC(), x, ca, ca)
		case 235: pp(xl, "%s = (u64)((s64)(s32)%s * (s64)(s32)%s);", d, x, y)
		case 233: pp(xl, "%s = %s * %s;", d, x, y)
		case 75: pp(xl, "%s = p_mulhw(%s, %s);", d, x, y)
		case 11: pp(xl, "%s = p_mulhwu(%s, %s);", d, x, y)
		case 73: pp(xl, "%s = p_mulhd(%s, %s);", d, x, y)
		case 9: pp(xl, "%s = p_mulhdu(%s, %s);", d, x, y)
		case 491: pp(xl, "%s = p_divw(%s, %s);", d, x, y)
		case 459: pp(xl, "%s = p_divwu(%s, %s);", d, x, y)
		case 489: pp(xl, "%s = p_divd(%s, %s);", d, x, y)
		case 457: pp(xl, "%s = p_divdu(%s, %s);", d, x, y)
		}
		rc0(xl, w, d)
		return true
	}
	if (w >> 2) & 0x1ff == 413 { // sradi (XS form)
		sh := rb | ((w & 2) << 4)
		pp(xl, "%s = p_sradi(%s, %d, &%s);", W(xl, ra), R(xl, rt), sh, SP(xl, S_CA, true))
		rc0(xl, w, R(xl, ra))
		return true
	}
	ea := ra == 0 ? R(xl, rb) : fmt.tprintf("(%s + %s)", R(xl, ra), R(xl, rb))
	switch xo {
	case 0, 32: // cmp, cmpl
		bf, l := rt >> 2, rt & 1
		k := xo == 0 ? (l != 0 ? "PCMPS64" : "PCMPS32") : (l != 0 ? "PCMPU64" : "PCMPU32")
		pp(xl, "%s = %s(%s, %s);", CRW(xl, bf), k, R(xl, ra), R(xl, rb))
	case 4, 68: // tw, td
		if xo == 4 {pp(xl, "if (p_trap(%d, (s64)(s32)%s, (s64)(s32)%s)) {{", rt, R(xl, ra), R(xl, rb))} else {pp(xl, "if (p_trap(%d, (s64)%s, (s64)%s)) {{", rt, R(xl, ra), R(xl, rb))}
		sv := xl.cur; store_all(xl); pp(xl, "xrc_ppc_trap(c, 0x%08xu);", a); load_all(xl); pp(xl, "}}"); xl.cur = dirty_or(xl.cur, sv)
	case 19: // mfcr / mfocrf
		pp(xl, "%s = PCR_JOIN(%s, %s, %s, %s, %s, %s, %s, %s);", W(xl, rt), CR(xl, 0), CR(xl, 1), CR(xl, 2), CR(xl, 3), CR(xl, 4), CR(xl, 5), CR(xl, 6), CR(xl, 7))
	case 144: // mtcrf / mtocrf
		crm := (w >> 12) & 0xff
		s := R(xl, rt)
		for i in u32(0) ..< 8 {if crm & (0x80 >> i) != 0 {pp(xl, "%s = (u32)(%s >> %d) & 15;", CRW(xl, i), s, 28 - 4 * i)}}
	case 20: pp(xl, "%s = p_lwarx(c, %s);", W(xl, rt), ea)
	case 84: pp(xl, "%s = p_ldarx(c, %s);", W(xl, rt), ea)
	case 150: pp(xl, "%s = (p_stwcx(c, %s, (u32)%s) ? 2u : 0u);", CRW(xl, 0), ea, R(xl, rt))
	case 214: pp(xl, "%s = (p_stdcx(c, %s, %s) ? 2u : 0u);", CRW(xl, 0), ea, R(xl, rt))
	// loads / stores, indexed (the u forms: RA updated)
	case 87, 119, 279, 311, 343, 375, 23, 55, 341, 373, 21, 53, 790, 534, 532, 535, 567, 599, 631:
		upd := xo == 119 || xo == 311 || xo == 375 || xo == 55 || xo == 373 || xo == 53 || xo == 567 || xo == 631
		if upd {if ra == 0 {return fail_ins(xl, "indexed load with update, RA 0")}; pp(xl, "{{ u64 ea_ = %s;", ea); ea = "ea_"}
		switch xo {
		case 87, 119: pp(xl, "%s = (u64)PL8(%s);", W(xl, rt), ea)
		case 279, 311: pp(xl, "%s = (u64)PL16(%s);", W(xl, rt), ea)
		case 343, 375: pp(xl, "%s = (u64)(s64)(s16)PL16(%s);", W(xl, rt), ea)
		case 23, 55: pp(xl, "%s = (u64)PL32(%s);", W(xl, rt), ea)
		case 341, 373: pp(xl, "%s = (u64)(s64)(s32)PL32(%s);", W(xl, rt), ea)
		case 21, 53: pp(xl, "%s = PL64(%s);", W(xl, rt), ea)
		case 790: pp(xl, "%s = (u64)PL16R(%s);", W(xl, rt), ea)
		case 534: pp(xl, "%s = (u64)PL32R(%s);", W(xl, rt), ea)
		case 532: pp(xl, "%s = PL64R(%s);", W(xl, rt), ea)
		case 535, 567: pp(xl, "%s = PLFS(%s);", FW(xl, rt), ea)
		case 599, 631: pp(xl, "%s = PLFD(%s);", FW(xl, rt), ea)
		}
		if upd {pp(xl, "%s = ea_; }}", W(xl, ra))}
	case 215, 247, 407, 439, 151, 183, 149, 181, 918, 662, 660, 663, 695, 727, 759, 983:
		upd := xo == 247 || xo == 439 || xo == 183 || xo == 181 || xo == 695 || xo == 759
		if upd {if ra == 0 {return fail_ins(xl, "indexed store with update, RA 0")}; pp(xl, "{{ u64 ea_ = %s;", ea); ea = "ea_"}
		switch xo {
		case 215, 247: pp(xl, "PS8(%s, (u8)%s);", ea, R(xl, rt))
		case 407, 439: pp(xl, "PS16(%s, (u16)%s);", ea, R(xl, rt))
		case 151, 183: pp(xl, "PS32(%s, (u32)%s);", ea, R(xl, rt))
		case 149, 181: pp(xl, "PS64(%s, %s);", ea, R(xl, rt))
		case 918: pp(xl, "PS16(%s, __builtin_bswap16((u16)%s));", ea, R(xl, rt))
		case 662: pp(xl, "PS32(%s, __builtin_bswap32((u32)%s));", ea, R(xl, rt))
		case 660: pp(xl, "PS64(%s, __builtin_bswap64(%s));", ea, R(xl, rt))
		case 663, 695: pp(xl, "PSFS(%s, %s);", ea, F(xl, rt))
		case 727, 759: pp(xl, "PSFD(%s, %s);", ea, F(xl, rt))
		case 983: pp(xl, "PS32(%s, (u32)p_d2u(%s));", ea, F(xl, rt)) // stfiwx
		}
		if upd {pp(xl, "%s = ea_; }}", W(xl, ra))}
	// logical (RA = f(RS, RB))
	case 28, 60, 444, 412, 316, 476, 124, 284, 24, 536, 792, 824, 27, 539, 794, 26, 58, 954, 922, 986:
		d, s := W(xl, ra), R(xl, rt)
		switch xo {
		case 28: pp(xl, "%s = %s & %s;", d, s, R(xl, rb))
		case 60: pp(xl, "%s = %s & ~%s;", d, s, R(xl, rb))
		case 444: if rt == rb {pp(xl, "%s = %s;", d, s)} else {pp(xl, "%s = %s | %s;", d, s, R(xl, rb))}
		case 412: pp(xl, "%s = %s | ~%s;", d, s, R(xl, rb))
		case 316: pp(xl, "%s = %s ^ %s;", d, s, R(xl, rb))
		case 476: pp(xl, "%s = ~(%s & %s);", d, s, R(xl, rb))
		case 124: pp(xl, "%s = ~(%s | %s);", d, s, R(xl, rb))
		case 284: pp(xl, "%s = ~(%s ^ %s);", d, s, R(xl, rb))
		case 24: pp(xl, "%s = p_slw(%s, %s);", d, s, R(xl, rb))
		case 536: pp(xl, "%s = p_srw(%s, %s);", d, s, R(xl, rb))
		case 792: pp(xl, "%s = p_sraw(%s, %s, &%s);", d, s, R(xl, rb), SP(xl, S_CA, true))
		case 824: pp(xl, "%s = p_srawi(%s, %d, &%s);", d, s, rb, SP(xl, S_CA, true))
		case 27: pp(xl, "%s = p_sld(%s, %s);", d, s, R(xl, rb))
		case 539: pp(xl, "%s = p_srd(%s, %s);", d, s, R(xl, rb))
		case 794: pp(xl, "%s = p_srad(%s, %s, &%s);", d, s, R(xl, rb), SP(xl, S_CA, true))
		case 26: pp(xl, "%s = (u64)p_clz32((u32)%s);", d, s)
		case 58: pp(xl, "%s = (u64)p_clz64(%s);", d, s)
		case 954: pp(xl, "%s = (u64)(s64)(s8)%s;", d, s)
		case 922: pp(xl, "%s = (u64)(s64)(s16)%s;", d, s)
		case 986: pp(xl, "%s = (u64)(s64)(s32)%s;", d, s)
		}
		rc0(xl, w, d)
	case 339, 371: // mfspr, mftb
		spr := ((w >> 16) & 31) | ((w >> 11) & 31) << 5
		d := W(xl, rt)
		switch spr {
		case 1: pp(xl, "%s = (u64)(%s << 31 | c->ov << 30 | %s << 29);", d, SP(xl, S_SO), SP(xl, S_CA))
		case 8: pp(xl, "%s = %s;", d, SP(xl, S_LR))
		case 9: pp(xl, "%s = %s;", d, SP(xl, S_CTR))
		case 256: pp(xl, "%s = c->vrsave;", d)
		case 268: pp(xl, "%s = xrc_ppc_timebase();", d)
		case 269: pp(xl, "%s = xrc_ppc_timebase() >> 32;", d)
		case: return fail_ins(xl, fmt.tprintf("mfspr %d", spr))
		}
	case 467: // mtspr
		spr := ((w >> 16) & 31) | ((w >> 11) & 31) << 5
		s := R(xl, rt)
		switch spr {
		case 1: pp(xl, "%s = (u32)(%s >> 31) & 1; c->ov = (u32)(%s >> 30) & 1; %s = (u32)(%s >> 29) & 1;", SP(xl, S_SO, true), s, s, SP(xl, S_CA, true), s)
		case 8: pp(xl, "%s = %s;", SP(xl, S_LR, true), s)
		case 9: pp(xl, "%s = %s;", SP(xl, S_CTR, true), s)
		case 256: pp(xl, "c->vrsave = (u32)%s;", s)
		case: return fail_ins(xl, fmt.tprintf("mtspr %d", spr))
		}
	case 83: pp(xl, "%s = c->msr;", W(xl, rt))
	case 146, 178: pp(xl, "c->msr = (u32)%s;", R(xl, rt))
	case 598, 854: // sync / lwsync / ptesync, eieio: memory barriers (P_SYNC: dmb on ARM, a compiler fence on x86)
		pp(xl, "P_SYNC();")
	case 54, 86, 246, 278, 470, 982, 342, 374, 822: // dcbst dcbf dcbtst dcbt dcbi icbi dst dstst dss
	case 1014: // dcbz (Xenon: 32 bytes, dcbz128 with bit 10; the Cell PPU's cache line -- PS3 -- is 128 bytes)
		pp(xl, "p_dcbz(%s, %d);", ea, ppc_ps3 || (w >> 21) & 1 != 0 ? 128 : 32)
	// VMX loads and stores (lvebx / lvehx / lvewx: as lvx, their other elements undefined; the l forms' LRU hint none)
	case 6: pp(xl, "%s = pv_lvsl(%s);", VW(xl, rt), ea)
	case 38: pp(xl, "%s = pv_lvsr(%s);", VW(xl, rt), ea)
	case 7, 39, 71, 103, 359:
		if ka, kok := kaddr(xl, ra, 0, rb); kok {
			if b, bok := ppc_kconst(ka & ~u32(15), 16); bok {
				pp(xl, "%s = %s; /* (read-only %08x) */", VW(xl, rt), kvlit(b), ka & ~u32(15)); ppc_n_kfold += 1
				copy(xl.kvb[rt][:], b); xl.kvk |= u128(1) << rt
				return true
			}
		}
		pp(xl, "%s = pv_lvx(%s);", VW(xl, rt), ea)
	case 135: pp(xl, "pv_stvebx(%s, %s);", ea, V(xl, rt))
	case 167: pp(xl, "pv_stvehx(%s, %s);", ea, V(xl, rt))
	case 199: pp(xl, "pv_stvewx(%s, %s);", ea, V(xl, rt))
	case 231, 487: pp(xl, "pv_stvx(%s, %s);", ea, V(xl, rt))
	case 519, 775: if !kvlr(xl, rt, ra, rb, false) {pp(xl, "%s = pv_lvlx(%s);", VW(xl, rt), ea)}
	case 551, 807: if !kvlr(xl, rt, ra, rb, true) {pp(xl, "%s = pv_lvrx(%s);", VW(xl, rt), ea)}
	case 647, 903: pp(xl, "pv_stvlx(%s, %s);", ea, V(xl, rt))
	case 679, 935: pp(xl, "pv_stvrx(%s, %s);", ea, V(xl, rt))
	case:
		return fail_ins(xl, fmt.tprintf("op 31 xo %d", xo))
	}
	return true
}

// ops 59 (single) and 63 (double): the A forms by their 5-bit XO (18..31), the rest by the 10-bit one
@(private = "file")
emit_fp :: proc(xl: ^Ppc_Xl, w: u32, single: bool) -> bool {
	ft, fa, fb, fc := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, (w >> 6) & 31
	xo5 := (w >> 1) & 31
	if xo5 >= 18 {
		e: string
		switch xo5 {
		case 18: e = fmt.tprintf("%s / %s", F(xl, fa), F(xl, fb))
		case 20: e = fmt.tprintf("%s - %s", F(xl, fa), F(xl, fb))
		case 21: e = fmt.tprintf("%s + %s", F(xl, fa), F(xl, fb))
		case 22: e = fmt.tprintf("sqrt(%s)", F(xl, fb))
		case 23: if single {return fail_ins(xl, "op 59 xo 23")}; e = fmt.tprintf("%s >= 0.0 ? %s : %s", F(xl, fa), F(xl, fc), F(xl, fb))
		case 24: e = fmt.tprintf("1.0 / %s", F(xl, fb)) // fres
		case 25: e = fmt.tprintf("%s * %s", F(xl, fa), F(xl, fc))
		case 26: e = fmt.tprintf("1.0 / sqrt(%s)", F(xl, fb)) // frsqrte
		case 28: e = fmt.tprintf("fma(%s, %s, -%s)", F(xl, fa), F(xl, fc), F(xl, fb))
		case 29: e = fmt.tprintf("fma(%s, %s, %s)", F(xl, fa), F(xl, fc), F(xl, fb))
		case 30: e = fmt.tprintf("-fma(%s, %s, -%s)", F(xl, fa), F(xl, fc), F(xl, fb))
		case 31: e = fmt.tprintf("-fma(%s, %s, %s)", F(xl, fa), F(xl, fc), F(xl, fb))
		case: return fail_ins(xl, fmt.tprintf("op %d xo %d", single ? 59 : 63, xo5))
		}
		if single {pp(xl, "%s = p_fsingle(%s);", FW(xl, ft), e)} else {pp(xl, "%s = %s;", FW(xl, ft), e)}
	} else {
		if single {return fail_ins(xl, fmt.tprintf("op 59 xo %d", (w >> 1) & 0x3ff))}
		xo := (w >> 1) & 0x3ff
		switch xo {
		case 0, 32: pp(xl, "%s = p_fcmp(%s, %s);", CRW(xl, ft >> 2), F(xl, fa), F(xl, fb))
		case 12: pp(xl, "%s = p_fsingle(%s);", FW(xl, ft), F(xl, fb))
		case 14, 15: pp(xl, "%s = p_u2d(p_fctiw(%s, %d));", FW(xl, ft), F(xl, fb), xo == 15 ? 1 : 0)
		case 814, 815: pp(xl, "%s = p_u2d(p_fctid(%s, %d));", FW(xl, ft), F(xl, fb), xo == 815 ? 1 : 0)
		case 846: pp(xl, "%s = (double)(s64)p_d2u(%s);", FW(xl, ft), F(xl, fb))
		case 40: pp(xl, "%s = -%s;", FW(xl, ft), F(xl, fb))
		case 72: pp(xl, "%s = %s;", FW(xl, ft), F(xl, fb))
		case 136: pp(xl, "%s = -fabs(%s);", FW(xl, ft), F(xl, fb))
		case 264: pp(xl, "%s = fabs(%s);", FW(xl, ft), F(xl, fb))
		case 583: pp(xl, "%s = p_u2d((u64)c->fpscr);", FW(xl, ft))
		case 711: // mtfsf: the fields FM selects
			fm := (w >> 17) & 0xff
			m: u32 = 0
			for i in u32(0) ..< 8 {if fm & (0x80 >> i) != 0 {m |= 0xf0000000 >> (4 * i)}}
			pp(xl, "c->fpscr = (c->fpscr & ~0x%08xu) | ((u32)p_d2u(%s) & 0x%08xu);", m, F(xl, fb), m)
		case 134: // mtfsfi
			bf, imm := ft >> 2, (w >> 12) & 15
			pp(xl, "c->fpscr = (c->fpscr & ~0x%08xu) | 0x%08xu;", u32(0xf0000000) >> (4 * bf), imm << (28 - 4 * bf))
		case 38: pp(xl, "c->fpscr |= 0x%08xu;", u32(0x80000000) >> ft)
		case 70: pp(xl, "c->fpscr &= ~0x%08xu;", u32(0x80000000) >> ft)
		case 64: pp(xl, "%s = (c->fpscr >> %d) & 15;", CRW(xl, ft >> 2), 28 - 4 * (fa >> 2))
		case: return fail_ins(xl, fmt.tprintf("op 63 xo %d", xo))
		}
	}
	if w & 1 != 0 {pp(xl, "%s = (c->fpscr >> 28) & 15;", CRW(xl, 1))} // (a record form: CR1 from FPSCR's exception summary)
	return true
}

// ------------------------------------------------------------------------------------------------- VMX (op 4)
// The standard VMX (AltiVec) instructions, as the helpers of xrc_ppc.h (pv_<name>): VA forms (xo 32..47, three
// sources), the compares (VC: xo 10 bits, Rc in bit 10: CR6), the VX forms (xo 11 bits). Not yet: VMX128 (the Xbox
// 360's encodings of op 4 with its 128 registers, ops 5 and 6) -- reported as needing an override.
Vx_Form :: enum u8 {AB, B, BU, SI}
Vx_Op :: struct {name: string, form: Vx_Form}

ppc_vx_ops: map[u32]Vx_Op
ppc_vc_ops: map[u32]string

@(private = "file")
vmx_tables :: proc() {
	if len(ppc_vx_ops) > 0 {return}
	ab := [?]struct {xo: u32, n: string} {
		{0, "vaddubm"}, {64, "vadduhm"}, {128, "vadduwm"}, {384, "vaddcuw"}, {512, "vaddubs"}, {576, "vadduhs"}, {640, "vadduws"},
		{768, "vaddsbs"}, {832, "vaddshs"}, {896, "vaddsws"}, {1024, "vsububm"}, {1088, "vsubuhm"}, {1152, "vsubuwm"},
		{1408, "vsubcuw"}, {1536, "vsububs"}, {1600, "vsubuhs"}, {1664, "vsubuws"}, {1792, "vsubsbs"}, {1856, "vsubshs"},
		{1920, "vsubsws"}, {2, "vmaxub"}, {66, "vmaxuh"}, {130, "vmaxuw"}, {258, "vmaxsb"}, {322, "vmaxsh"}, {386, "vmaxsw"},
		{514, "vminub"}, {578, "vminuh"}, {642, "vminuw"}, {770, "vminsb"}, {834, "vminsh"}, {898, "vminsw"}, {1026, "vavgub"},
		{1090, "vavguh"}, {1154, "vavguw"}, {1282, "vavgsb"}, {1346, "vavgsh"}, {1410, "vavgsw"}, {4, "vrlb"}, {68, "vrlh"},
		{132, "vrlw"}, {260, "vslb"}, {324, "vslh"}, {388, "vslw"}, {452, "vsl"}, {516, "vsrb"}, {580, "vsrh"}, {644, "vsrw"},
		{708, "vsr"}, {772, "vsrab"}, {836, "vsrah"}, {900, "vsraw"}, {1028, "vand"}, {1092, "vandc"}, {1156, "vor"},
		{1220, "vxor"}, {1284, "vnor"}, {1036, "vslo"}, {1100, "vsro"}, {10, "vaddfp"}, {74, "vsubfp"}, {1034, "vmaxfp"},
		{1098, "vminfp"}, {12, "vmrghb"}, {76, "vmrghh"}, {140, "vmrghw"}, {268, "vmrglb"}, {332, "vmrglh"}, {396, "vmrglw"},
		{14, "vpkuhum"}, {78, "vpkuwum"}, {142, "vpkuhus"}, {206, "vpkuwus"}, {270, "vpkshus"}, {334, "vpkswus"},
		{398, "vpkshss"}, {462, "vpkswss"}, {782, "vpkpx"}, {8, "vmuloub"}, {72, "vmulouh"}, {264, "vmulosb"},
		{328, "vmulosh"}, {520, "vmuleub"}, {584, "vmuleuh"}, {776, "vmulesb"}, {840, "vmulesh"}, {1544, "vsum4ubs"},
		{1800, "vsum4sbs"}, {1608, "vsum4shs"}, {1672, "vsum2sws"}, {1928, "vsumsws"},
	}
	for e in ab {ppc_vx_ops[e.xo] = {e.n, .AB}}
	b := [?]struct {xo: u32, n: string} {
		{266, "vrefp"}, {330, "vrsqrtefp"}, {394, "vexptefp"}, {458, "vlogefp"}, {522, "vrfin"}, {586, "vrfiz"}, {650, "vrfip"},
		{714, "vrfim"}, {526, "vupkhsb"}, {590, "vupkhsh"}, {654, "vupklsb"}, {718, "vupklsh"}, {846, "vupkhpx"}, {974, "vupklpx"},
	}
	for e in b {ppc_vx_ops[e.xo] = {e.n, .B}}
	bu := [?]struct {xo: u32, n: string} {{778, "vcfux"}, {842, "vcfsx"}, {906, "vctuxs"}, {970, "vctsxs"}, {524, "vspltb"}, {588, "vsplth"}, {652, "vspltw"}}
	for e in bu {ppc_vx_ops[e.xo] = {e.n, .BU}}
	ppc_vx_ops[780] = {"vspltisb", .SI}; ppc_vx_ops[844] = {"vspltish", .SI}; ppc_vx_ops[908] = {"vspltisw", .SI}
	vc := [?]struct {xo: u32, n: string} {
		{6, "vcmpequb"}, {70, "vcmpequh"}, {134, "vcmpequw"}, {198, "vcmpeqfp"}, {454, "vcmpgefp"}, {518, "vcmpgtub"}, {582, "vcmpgtuh"},
		{646, "vcmpgtuw"}, {710, "vcmpgtfp"}, {774, "vcmpgtsb"}, {838, "vcmpgtsh"}, {902, "vcmpgtsw"}, {966, "vcmpbfp"},
	}
	for e in vc {ppc_vc_ops[e.xo] = e.n}
}

@(private = "file")
emit_vmx :: proc(xl: ^Ppc_Xl, w: u32) -> bool {
	vmx_tables()
	if w & 3 == 3 { // VMX128 loads and stores (op 4, VX128_1), before anything else as Xenia decodes them
		key := (w >> 4) & 0x7f
		vd := ((w >> 21) & 31) | ((w >> 2) & 3) << 5
		ra, rb := (w >> 16) & 31, (w >> 11) & 31
		ea := ra == 0 ? R(xl, rb) : fmt.tprintf("(%s + %s)", R(xl, ra), R(xl, rb))
		switch key {
		case 0x00: pp(xl, "%s = pv_lvsl(%s);", VW(xl, vd), ea); return true
		case 0x04: pp(xl, "%s = pv_lvsr(%s);", VW(xl, vd), ea); return true
		case 0x08, 0x0c, 0x2c: // lvewx128 lvx128 lvxl128
			if ka, kok := kaddr(xl, ra, 0, rb); kok {
				if b, bok := ppc_kconst(ka & ~u32(15), 16); bok {
					pp(xl, "%s = %s; /* (read-only %08x) */", VW(xl, vd), kvlit(b), ka & ~u32(15)); ppc_n_kfold += 1
					copy(xl.kvb[vd][:], b); xl.kvk |= u128(1) << vd
					return true
				}
			}
			pp(xl, "%s = pv_lvx(%s);", VW(xl, vd), ea); return true
		case 0x18: pp(xl, "pv_stvewx(%s, %s);", ea, V(xl, vd)); return true
		case 0x1c, 0x3c: pp(xl, "pv_stvx(%s, %s);", ea, V(xl, vd)); return true
		case 0x40, 0x60: if !kvlr(xl, vd, ra, rb, false) {pp(xl, "%s = pv_lvlx(%s);", VW(xl, vd), ea)}; return true
		case 0x44, 0x64: if !kvlr(xl, vd, ra, rb, true) {pp(xl, "%s = pv_lvrx(%s);", VW(xl, vd), ea)}; return true
		case 0x50, 0x70: pp(xl, "pv_stvlx(%s, %s);", ea, V(xl, vd)); return true
		case 0x54, 0x74: pp(xl, "pv_stvrx(%s, %s);", ea, V(xl, vd)); return true
		}
	}
	vd, va, vb, vc := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31, (w >> 6) & 31
	xo6 := w & 0x3f
	if xo6 >= 32 && xo6 <= 47 {
		switch xo6 {
		case 43:
			if !kvperm(xl, vd, va, vb, vc) {pp(xl, "%s = pv_vperm(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vb), V(xl, vc))}
		case 32, 33, 34, 36, 37, 38, 39, 40, 41, 42:
			names := [?]string{"vmhaddshs", "vmhraddshs", "vmladduhm", "", "vmsumubm", "vmsummbm", "vmsumuhm", "vmsumuhs", "vmsumshm", "vmsumshs", "vsel", "vperm"}
			pp(xl, "%s = pv_%s(%s, %s, %s);", VW(xl, vd), names[xo6 - 32], V(xl, va), V(xl, vb), V(xl, vc))
		case 44:
			if ppc_kfold { // guest r[i] = (a:b)[i + sh]: host p from a's p - sh, else b's 16 + p - sh
				sh := (w >> 6) & 15
				sb := strings.builder_make(context.temp_allocator)
				for p in u32(0) ..< 16 {fmt.sbprintf(&sb, ", %d", p >= sh ? p - sh : 32 + p - sh)}
				x, y := V(xl, va), V(xl, vb)
				pp(xl, "%s = (PVec)__builtin_shufflevector((PV16)%s, (PV16)%s%s);", VW(xl, vd), x, y, strings.to_string(sb))
			} else {pp(xl, "%s = pv_vsldoi(%s, %s, %d);", VW(xl, vd), V(xl, va), V(xl, vb), (w >> 6) & 15)}
		case 46: pp(xl, "%s = pv_vmaddfp(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vc), V(xl, vb))
		case 47: pp(xl, "%s = pv_vnmsubfp(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vc), V(xl, vb))
		case: return fail_ins(xl, fmt.tprintf("vmx va xo %d", xo6))
		}
		return true
	}
	if n, ok := ppc_vc_ops[w & 0x3ff]; ok {
		d := VW(xl, vd)
		pp(xl, "%s = pv_%s(%s, %s);", d, n, V(xl, va), V(xl, vb))
		if w & 0x400 != 0 {pp(xl, "%s = %s(%s);", CRW(xl, 6), n == "vcmpbfp" ? "pv_cr6b" : "pv_cr6", d)}
		return true
	}
	xo := w & 0x7ff
	switch xo {
	case 1540: pp(xl, "%s = pv_mfvscr(c->vscr);", VW(xl, vd)); return true
	case 1604: pp(xl, "c->vscr = pv_mtvscr(%s);", V(xl, vb)); return true
	}
	op, ok := ppc_vx_ops[xo]
	if !ok {
		if (w >> 4) & 1 != 0 { // vsldoi128 (VX128_5: SH in bits 6-9)
			pp(xl, "%s = pv_vsldoi(%s, %s, %d);", VW(xl, vx_d(w)), V(xl, vx_a(w)), V(xl, vx_b(w)), (w >> 6) & 15)
			return true
		}
		return fail_ins(xl, fmt.tprintf("vmx op 4 xo %d", xo))
	}
	switch op.form {
	case .AB: pp(xl, "%s = pv_%s(%s, %s);", VW(xl, vd), op.name, V(xl, va), V(xl, vb))
	case .B: pp(xl, "%s = pv_%s(%s);", VW(xl, vd), op.name, V(xl, vb))
	case .BU: pp(xl, "%s = pv_%s(%s, %d);", VW(xl, vd), op.name, V(xl, vb), va)
	case .SI: pp(xl, "%s = pv_%s(%d);", VW(xl, vd), op.name, i32(va << 27) >> 27)
	}
	return true
}

// ------------------------------------------------------------------------------------------------ VMX128 (ops 5, 6)
// The Xbox 360's VMX128: 128 vector registers, its own encodings (decoded as Xenia does: its ppc_opcode_lookup_gen.cc,
// the field layouts of its ppc_decode_data.h) on the helpers of the standard set, and vpkd3d128 / vupkd3d128 (the D3D
// vertex formats: pv_vpkd3d / pv_vupkd3d, after Xenia's x64 sequences).
vx_d :: #force_inline proc(w: u32) -> u32 {return ((w >> 21) & 31) | ((w >> 2) & 3) << 5}
vx_a :: #force_inline proc(w: u32) -> u32 {return ((w >> 16) & 31) | ((w >> 5) & 1) << 5 | ((w >> 10) & 1) << 6}
vx_b :: #force_inline proc(w: u32) -> u32 {return ((w >> 11) & 31) | (w & 3) << 5}

@(private = "file")
emit_vmx128 :: proc(xl: ^Ppc_Xl, w: u32) -> bool {
	op := w >> 26
	vd, va, vb := vx_d(w), vx_a(w), vx_b(w)
	ab :: proc(xl: ^Ppc_Xl, name: string, d, a, b: u32) {pp(xl, "%s = pv_%s(%s, %s);", VW(xl, d), name, V(xl, a), V(xl, b))}
	if op == 5 {
		if (w >> 9) & 1 == 0 && (w >> 4) & 1 == 0 { // vperm128 (VX128_2: VC in bits 6-8)
			if !kvperm(xl, vd, va, vb, (w >> 6) & 7) {pp(xl, "%s = pv_vperm(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vb), V(xl, (w >> 6) & 7))}
			return true
		}
		key := ((w >> 6) & 15) << 2 | (w >> 4) & 1
		switch key {
		case 0b000001: ab(xl, "vaddfp", vd, va, vb)
		case 0b000101: ab(xl, "vsubfp", vd, va, vb)
		case 0b001001: ab(xl, "vmulfp", vd, va, vb)
		case 0b001101: pp(xl, "%s = pv_vmaddfp(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vb), V(xl, vd))   // vD = vA*vB + vD
		case 0b010001: pp(xl, "%s = pv_vmaddfp(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vd), V(xl, vb))   // vD = vA*vD + vB
		case 0b010101: pp(xl, "%s = pv_vnmsubfp(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vb), V(xl, vd))  // -(vA*vB - vD)
		case 0b011001: ab(xl, "vmsum3fp", vd, va, vb)
		case 0b011101: ab(xl, "vmsum4fp", vd, va, vb)
		case 0b100000: ab(xl, "vpkshss", vd, va, vb)
		case 0b100001: ab(xl, "vand", vd, va, vb)
		case 0b100100: ab(xl, "vpkshus", vd, va, vb)
		case 0b100101: ab(xl, "vandc", vd, va, vb)
		case 0b101000: ab(xl, "vpkswss", vd, va, vb)
		case 0b101001: ab(xl, "vnor", vd, va, vb)
		case 0b101100: ab(xl, "vpkswus", vd, va, vb)
		case 0b101101: ab(xl, "vor", vd, va, vb)
		case 0b110000: ab(xl, "vpkuhum", vd, va, vb)
		case 0b110001: ab(xl, "vxor", vd, va, vb)
		case 0b110100: ab(xl, "vpkuhus", vd, va, vb)
		case 0b110101: pp(xl, "%s = pv_vsel(%s, %s, %s);", VW(xl, vd), V(xl, va), V(xl, vb), V(xl, vd))      // vC = vD
		case 0b111000: ab(xl, "vpkuwum", vd, va, vb)
		case 0b111001: ab(xl, "vslo", vd, va, vb)
		case 0b111100: ab(xl, "vpkuwus", vd, va, vb)
		case 0b111101: ab(xl, "vsro", vd, va, vb)
		case: return fail_ins(xl, fmt.tprintf("vmx128 op 5 key %d", key))
		}
		return true
	}
	// op 6
	uimm := (w >> 16) & 31
	if ((w >> 9) & 3) << 5 | (w >> 4) & 3 == 0b0100001 { // vpermwi128 (VX128_P)
		pp(xl, "%s = pv_vpermwi(%s, %d);", VW(xl, vd), V(xl, vb), uimm | ((w >> 6) & 7) << 5)
		return true
	}
	switch ((w >> 8) & 7) << 4 | (w >> 4) & 3 {
	case 0b1100001: // vpkd3d128 (VX128_4: IMM = type << 2 | pack, z the shift)
		pp(xl, "%s = pv_vpkd3d(%s, %s, %d, %d);", VW(xl, vd), V(xl, vd), V(xl, vb), uimm, (w >> 6) & 3)
		return true
	case 0b1110001: // vrlimi128 (VX128_4: IMM bits 16-20, z bits 6-7)
		pp(xl, "%s = pv_vrlimi(%s, %s, %d, %d);", VW(xl, vd), V(xl, vd), V(xl, vb), uimm, (w >> 6) & 3)
		return true
	}
	b1 :: proc(xl: ^Ppc_Xl, name: string, d, b: u32) {pp(xl, "%s = pv_%s(%s);", VW(xl, d), name, V(xl, b))}
	bu :: proc(xl: ^Ppc_Xl, name: string, d, b, u: u32) {pp(xl, "%s = pv_%s(%s, %d);", VW(xl, d), name, V(xl, b), u)}
	switch (w >> 4) & 0x7f {
	case 0b0100011: bu(xl, "vctsxs", vd, vb, uimm); return true  // vcfpsxws128
	case 0b0100111: bu(xl, "vctuxs", vd, vb, uimm); return true  // vcfpuxws128
	case 0b0101011: bu(xl, "vcfsx", vd, vb, uimm); return true   // vcsxwfp128
	case 0b0101111: bu(xl, "vcfux", vd, vb, uimm); return true   // vcuxwfp128
	case 0b0110011: b1(xl, "vrfim", vd, vb); return true
	case 0b0110111: b1(xl, "vrfin", vd, vb); return true
	case 0b0111011: b1(xl, "vrfip", vd, vb); return true
	case 0b0111111: b1(xl, "vrfiz", vd, vb); return true
	case 0b1100011: b1(xl, "vrefp", vd, vb); return true
	case 0b1100111: b1(xl, "vrsqrtefp", vd, vb); return true
	case 0b1101011: b1(xl, "vexptefp", vd, vb); return true
	case 0b1101111: b1(xl, "vlogefp", vd, vb); return true
	case 0b1110011: bu(xl, "vspltw", vd, vb, uimm); return true
	case 0b1110111: pp(xl, "%s = pv_vspltisw(%d);", VW(xl, vd), i32(uimm << 27) >> 27); return true
	case 0b1111111: pp(xl, "%s = pv_vupkd3d(%s, %d);", VW(xl, vd), V(xl, vb), uimm); return true // vupkd3d128
	}
	cmp_names := [5]string{"vcmpeqfp", "vcmpgefp", "vcmpgtfp", "vcmpbfp", "vcmpequw"}
	if k := (w >> 7) & 7; (w >> 4) & 1 == 0 && k <= 4 { // the compares (VX128_R: Rc in bit 6)
		d := VW(xl, vd)
		pp(xl, "%s = pv_%s(%s, %s);", d, cmp_names[k], V(xl, va), V(xl, vb))
		if (w >> 6) & 1 != 0 {pp(xl, "%s = %s(%s);", CRW(xl, 6), k == 3 ? "pv_cr6b" : "pv_cr6", d)}
		return true
	}
	switch ((w >> 6) & 15) << 2 | (w >> 4) & 1 {
	case 0b000101: ab(xl, "vrlw", vd, va, vb)
	case 0b001101: ab(xl, "vslw", vd, va, vb)
	case 0b010101: ab(xl, "vsraw", vd, va, vb)
	case 0b011101: ab(xl, "vsrw", vd, va, vb)
	case 0b101000: ab(xl, "vmaxfp", vd, va, vb)
	case 0b101100: ab(xl, "vminfp", vd, va, vb)
	case 0b110000: ab(xl, "vmrghw", vd, va, vb)
	case 0b110100: ab(xl, "vmrglw", vd, va, vb)
	case 0b111000: b1(xl, va == 0x60 ? "vupkhsh" : "vupkhsb", vd, vb) // (VA 0x60: the halfword form, as Xenia has it)
	case 0b111100: b1(xl, va == 0x60 ? "vupklsh" : "vupklsb", vd, vb)
	case: return fail_ins(xl, fmt.tprintf("vmx128 op 6 %08x", w))
	}
	return true
}
