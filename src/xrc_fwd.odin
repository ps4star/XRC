package xrc

// ---- stack-slot store-to-load forwarding (x_fwd_plan) ----
// Guest memory stays authoritative: every store is still made. A dword store to a slot of the function's own frame (a
// constant offset from its entry esp, or from the 16-aligned esp after `and esp, -2^k`) also copies the value to a C
// local s_<offset>; a later dword read of the same slot reads the local instead of memory when every path to it has
// the slot's value there (a forward "available" data flow, intersection at joins). clang -O1 has no GVN and no DSE:
// it forwards within straight-line code only, and never across a join or a call.
// What kills a slot (its local no longer known to equal memory):
//   - a write of any other size / form that may overlap it (x87, SSE, partial-register stores, string ops, push);
//   - a call: the slots below the caller's esp and the callee's argument bytes (its ret N, or the caller's `add esp, n`
//     right after a cdecl call); everything when the callee's stack effect is unknown (indirect, import, unbalanced);
//   - an esp / ebp-relative write at an unknown offset: everything.
// A function whose frame address escapes (lea r, [esp + d]; mov r, esp; push esp; esp / the frame's ebp read in any
// other way) may have its slots written through pointers: then calls, writes through any non-frame address, and loop
// heads (where another thread may have run: preemption) kill everything as well.
// XRC_FWD (frame-slot store-to-load forwarding): on by default for FINAL FANTASY XIII since 2026-12-17 (X_FWD_DEFAULT; =0 off), off for
// other games (=1 on). XRC_FWD_RANGE=lo-hi (hex): only functions starting there (bisect). XRC_FWD_VERIFY=1:
// each forwarded read reads memory too and reports a difference (XRC_FWDV in the page header: xrc_fwd_bad).
// XRC_DSE (default as XRC_FWD): a frame store that the same straight-line run overwrites (same slot, same size) before anything could read
// it -- no memory access, call or label in between -- is dropped.

import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import x86 "core:rexcode/isa/x86"

x_fwd_state := -1
x_fwd_verify := false
x_dse_on := false
// XRC_FRAME_BASE (default as XRC_FWD; items 1+2): a frame access at a known offset (esp- or ebp-relative, x_fwd_plan's positions) is
// addressed from one value, the entry esp (x_e0; after `and esp, -2^k`: the aligned esp, x_ea1), not from the current
// r_esp / r_ebp -- reloaded ones (ebp after a callee not known to keep it) included. XRC_FRAME_VERIFY=1: each such
// address is compared with the old one (XRC_FBV: xrc_fb_bad)
x_fb_on := false
// XRC_INL_FWD (2026-12-17; default on for FF13 with XRC_FWD, =0 off): XRC_FWD / XRC_DSE / XRC_FRAME_BASE in inlined bodies too -- the callee's own
// locals and x_e0 declared at the top of its block (x_inline_site), shadowing the caller's
x_inl_fwd := false
// XRC_FWD_SSE (2026-12-17; default on for FF13 with XRC_FWD, =0 off): movss / movd dword stores of an xmm register to a frame slot forwarded too, and
// movss loads from one (xrc_fp.odin through x_val / x_store)
x_fwd_sse := false
// XRC_FWD_FAV (2026-12-17; default on for FF13 with XRC_FWD, =0 off): accesses through a register known to hold a frame address keyed (x_fwd_plan 2b)
x_fwd_fav := false
// XRC_FWD_VEC (2026-12-17; default on for FF13 with XRC_FWD, =0 off): 16-byte frame slots too -- movaps / movups / movdqa / movdqu stores of an
// xmm register forwarded to the same-size loads of the slot (an X128 local; xrc_fp.odin)
x_fwd_vec := false
// XRC_FWD_LDGEN (2026-12-17; default 2 -- block-local -- for FF13 with XRC_FWD): a dword load of a slot (mov r32 / movss / movd xmm) sets its local too,
// so a later load of the slot reads the local (not only after a store)
x_fwd_ldgen := false
x_fwd_ldalu := false // (XRC_FWD_LDGEN_ALU, default on with LDGEN, =0 off: cmp / test / add ... reads load-gen too; fwd_ldgen_ok)
x_fwd_pp := false // (XRC_FWD_PP=1: push r32 / pop r32 through the slots; off: 2026-12-17 xmb 28 faster / 54 slower, real runs lost 5 of 6 pairs)
x_fwd_ldloc := false // (XRC_FWD_LDGEN=2: a load's local only within its basic block -- local CSE, short live ranges)
x_fb_verify := false
// XRC_GDSE (2026-12-17, codegen idea 1; default on for FF13 with XRC_DSE, =0 off) -- xmb 2026-12-17: 11147 stores (536 before),
// 0 mismatches over 2489 pure fns, changed-code -0.61% (59 faster / 15 slower); verify.sh bat + field 0 mismatches.: dead frame stores by liveness -- a
// dword `mov [frame], r/imm` whose slot no path reads before it is overwritten or the function leaves is dropped
// (x_gdse below). Only frames whose address never escapes, without SEH / C++ EH (fs: accesses, the CRT's frame
// helpers): no reader the CFG does not show.
x_gdse_on := false
x_gdse_fwd := false // (XRC_GDSE_FWD: a load forwarded from a slot's local reads no memory -- a store only such loads read sets its local only)
x_gdse_poison := false // (XRC_GDSE_POISON=1, a test: a local-only store writes 0xdeadbeef to its memory -- a reader the liveness missed gets garbage)
x_gdse_pp := false // (XRC_GDSE_PP: push r32 / pop r32 pairs through the slots (XRC_FWD_PP) where the push's memory is dead -- a pop forwarded from its local is no memory read)
x_gdse_pp_inl := false // (XRC_GDSE_PP=2: only in inlined bodies -- short live ranges)
@(thread_local)
x_fwd_inl_body: bool // (an inline candidate's translation, xrc.odin)
@(thread_local)
x_pp_now: bool // (XRC_FWD_PP in the plan being made)
x_gdse_retn := false // (XRC_GDSE_RETN: at `ret n` the n argument bytes are below the caller's esp -- dead like the frame; live from E+4+n)
x_gdse_sub := false // (XRC_GDSE_SUB: byte / word mov stores too)
x_gdse_xmm := false // (XRC_GDSE_XMM: movss / movd / movq / movsd / movaps / movups / movdqa / movdqu stores of an xmm register too)
x_fwd_lo: u32 = 0
x_fwd_hi: u32 = 0xffffffff

x_fwd_init :: proc() {
	if x_fwd_state >= 0 {return}
	// (default: X_CAT_A_DEFAULT -- off; =1 on, =0 off either way)
	dflt := X_CAT_A_DEFAULT && x_game_ff13()
	dfwd := X_FWD_DEFAULT && (x_game_ff13() || x_game_ff132() || x_game_lr() || os.get_env("XRC_FWD_ALL", context.temp_allocator) == "1") // (XRC_FWD, XRC_DSE, XRC_FRAME_BASE: on for FF13 since 2026-12-17, XIII-2 and LIGHTNING RETURNS since 2026-12-18; XRC_FWD_ALL=1: these defaults for any game -- a test)
	on :: proc(name: string, dflt: bool) -> bool {
		v := os.get_env(name, context.temp_allocator)
		return v == "1" || (dflt && v != "0")
	}
	x_fwd_state = on("XRC_FWD", dfwd) ? 1 : 0
	x_fwd_verify = os.get_env("XRC_FWD_VERIFY", context.temp_allocator) == "1"
	x_dse_on = on("XRC_DSE", dfwd)
	x_fb_on = on("XRC_FRAME_BASE", dfwd)
	x_gdse_on = on("XRC_GDSE", dfwd) && x_dse_on
	x_gdse_fwd = on("XRC_GDSE_FWD", dfwd) && x_gdse_on && x_fwd_state == 1 && !x_fwd_verify // (not with XRC_FWD_VERIFY: it reads memory for forwarded loads)
	// (default since 2026-12-18: 122,066 FF13 stores keep only their local; xmb -9.59% over 1190 changed fns, 879 faster / 48
	// slower, 0 mismatches -- also with XRC_GDSE_POISON=1 (0xdeadbeef into each such store's memory) in xmb and whole-game
	// battle + field runs; bench battle 6.25 vs 6.24 ms, noise)
	x_gdse_poison = os.get_env("XRC_GDSE_POISON", context.temp_allocator) == "1"
	{
		ppv := os.get_env("XRC_GDSE_PP", context.temp_allocator)
		x_gdse_pp = x_gdse_fwd && (ppv == "1" || ppv == "2") // (it turns XRC_FWD_PP on, below)
		x_gdse_pp_inl = x_gdse_pp && ppv == "2"
	}
	x_gdse_retn = on("XRC_GDSE_RETN", dfwd) && x_gdse_on // (default since 2026-12-18: +109 dead, +284 local-only stores; xmb x3 -0.18% pooled, 0 slower, 0 mismatches; verify + poisoned battle / field clean)
	x_gdse_sub = on("XRC_GDSE_SUB", dfwd) && x_gdse_on // (default with XRC_GDSE since 2026-12-18: +1201 stores, xmb -1.83% over 37 changed fns, 26 faster / 3 slower, 0 mismatches; verify bat+field 0)
	x_gdse_xmm = on("XRC_GDSE_XMM", dfwd) && x_gdse_on // (default with XRC_GDSE since 2026-12-18: xmb 0 mismatches, the 1 timed fn -2.5%; verify bat+field 0)
	x_inl_fwd = on("XRC_INL_FWD", dfwd) && x_fwd_state == 1 // (default with XRC_FWD since 2026-12-17: xmb changed-code -0.15%, 0 mismatches)
	{ // (XRC_FWD_LDGEN: default 2 for FF13 since 2026-12-17 -- xmb -0.21% over 316 changed fns, 160 faster / 29 slower,
	  // 0 mismatches; =1 the whole-function form, +0.06%: longer live ranges; =0 off)
		lv := os.get_env("XRC_FWD_LDGEN", context.temp_allocator)
		x_fwd_ldgen = (lv == "1" || lv == "2" || (dfwd && lv != "0")) && x_fwd_state == 1
		x_fwd_ldloc = x_fwd_ldgen && lv != "1"
		x_fwd_ldalu = x_fwd_ldgen && os.get_env("XRC_FWD_LDGEN_ALU", context.temp_allocator) != "0" // (default since 2026-12-17: xmb -0.51% over 10 changed fns, 0 mismatches)
	}
	x_fwd_pp = on("XRC_FWD_PP", false) && x_fwd_state == 1
	if x_gdse_pp {x_fwd_pp = true} // (XRC_GDSE_PP; =2: x_pp_now only in inline bodies, x_fwd_plan)
	x_fwd_vec = on("XRC_FWD_VEC", dfwd) && x_fwd_state == 1 // (default since 2026-12-17: 0 mismatches over ~31k sites; xmb -0.42% over the 3 hot fns it touches)
	x_fwd_fav = on("XRC_FWD_FAV", dfwd) && x_fwd_state == 1 // (default since 2026-12-17: xmb -4.48% over 37 changed fns, 0 mismatches)
	x_fwd_sse = on("XRC_FWD_SSE", dfwd) && x_fwd_state == 1 // (default since 2026-12-17: xmb changed-code -12.5% over 53 fns, with XRC_INL_FWD -2.66%)
	x_fb_verify = os.get_env("XRC_FRAME_VERIFY", context.temp_allocator) == "1"
	if v := os.get_env("XRC_FWD_RANGE", context.temp_allocator); v != "" {
		if d := strings.index_byte(v, '-'); d > 0 {
			lo, ok1 := strconv.parse_uint(v[:d], 16)
			hi, ok2 := strconv.parse_uint(v[d + 1:], 16)
			if ok1 && ok2 {x_fwd_lo, x_fwd_hi = u32(lo), u32(hi)}
		}
	}
}

// Category A of the 12-09 codegen pass (XRC_FWD, XRC_DSE, XRC_FRAME_BASE, XRC_CC_LIVE) on by default for FF13?
// Off: not a clear win. Without PGO, battle -2.5 / -3.0 % (busy machine), -1.3 % and -0.15 % (quiet), field -1.1 / -1.6 /
// 0 / +0.3 %; with PGO (how releases are built) battle -0.3 %, field +1.3 % (slower, every pair). A relink of the same
// objects alone moved battle 1.2 %. All four are verified (XRC_FWD_VERIFY, XRC_FRAME_VERIFY, XRC_CC_POISON, the verify
// modes) in the battle and field windows only. true: on for the FF13 override set (x_game_ff13); other games need =1.
X_CAT_A_DEFAULT :: false
// 2026-12-17: XRC_FWD + XRC_DSE on by default for FF13, after the fwd_rw fix (a load no longer kills its own slot:
// forwarded reads 176k -> 276k). Micro A/B (tools/xmb, cg_b19 vs cg_fwd2): 568 functions timed, 0 mismatches,
// call-weighted -1.73% (99 faster, 28 slower). XRC_FWD_VERIFY build, battle + field 900 frames each: 0 FWD MISMATCH.
// XRC_FRAME_BASE too (08:20): on top of FWD+DSE (cg_fwd2 vs cg_catA2) 702 timed, 0 mismatches, -0.98%; XRC_FRAME_VERIFY
// build (1.05M checks) battle + field: 0 FRAME MISMATCH, 0 FWD MISMATCH. XRC_CC_LIVE stays off. =0 turns each off.
X_FWD_DEFAULT :: true

// the FF13 override set (--override "Final Fantasy XIII"): the game the switches were measured with
x_game_ff13 :: proc() -> bool {
	for s in ([3]string{"Final Fantasy XIII", "Final Fantasy XIII/", "Final Fantasy XIII\\"}) {if strings.has_suffix(OVERRIDE_DIR, s) {return true}}
	return false
}

// the XIII-2 override set (--override "Final Fantasy XIII-2", not its test variants): the frame passes on since 2026-12-18
// -- verify (XRC_FWD_VERIFY + XRC_FRAME_VERIFY) and XRC_GDSE_POISON runs through the first battle and the QTE cinematics
// after it (game s 0-560) clean; 4 pinned pairs of battle benches all faster, main CPU about -7%
x_game_ff132 :: proc() -> bool {
	for s in ([3]string{"Final Fantasy XIII-2", "Final Fantasy XIII-2/", "Final Fantasy XIII-2\\"}) {if strings.has_suffix(OVERRIDE_DIR, s) {return true}}
	return false
}

// the LIGHTNING RETURNS override set (--override "Lightning Returns"): the frame passes on since 2026-12-18 -- verify and
// XRC_GDSE_POISON runs from New Game into gameplay (game s 0-480) clean; main thread within noise (opening and gameplay,
// 4 + 3 pinned pairs), kept for the per-function micro A/B wins measured on FF13
x_game_lr :: proc() -> bool {
	for s in ([3]string{"Lightning Returns", "Lightning Returns/", "Lightning Returns\\"}) {if strings.has_suffix(OVERRIDE_DIR, s) {return true}}
	return false
}

// the C of the instruction being emitted (x_val / x_store): the local its dword frame read / store goes through
@(thread_local)
x_fwd_ld_name: string
@(thread_local)
x_fwd_st_name: string
@(thread_local)
x_fwd_st_only: bool // (XRC_GDSE_FWD: this store sets its local only -- its memory is dead)
@(thread_local)
x_fwd_ls_name: string // (XRC_FWD_LDGEN: this instruction's load also sets the slot's local)
@(thread_local)
x_fwd_ld_addr: u32
@(thread_local)
x_fb_expr: string

// a position in the frame: b 0 = entry esp + o, 1 = the aligned esp (after `and esp, -align`) + o, 2 = unknown
Fwd_Pos :: struct {
	b: u8,
	o: i32,
}
FWD_UNK :: Fwd_Pos{2, 0}

Fwd_Plan :: struct {
	ld:    []i32,   // per instruction: the slot its dword read comes from (-1: memory)
	st:    []i32,   // per instruction: the slot its dword store also sets (-1: none)
	ls:    []i32,   // per instruction: the slot its dword load also sets (XRC_FWD_LDGEN; -1: none)
	dse:   []bool,  // per instruction: its store is dead (XRC_DSE)
	sto:   []bool,  // per instruction: its store's memory is dead, its local is not (XRC_GDSE_FWD: the local only)
	names: []string,
	vec:   []bool,  // per slot: a 16-byte one (XRC_FWD_VEC: X128 local)
	used:  []bool,
	base:  []Fwd_Pos, // per instruction: its memory operand's frame position (b 2: none) -- XRC_FRAME_BASE
	align_at: []bool, // per instruction: the `and esp` after which x_ea1 is esp
	e0_used, ea1_used: bool,
}

@(private = "file")
fwd_add :: proc(p: Fwd_Pos, d: i32) -> Fwd_Pos {return p.b == 2 ? FWD_UNK : Fwd_Pos{p.b, p.o + d}}

@(private = "file")
fwd_is_frame_reg :: proc(r: x86.Register) -> int {return x_stk_reg(r)} // 0 esp, 1 ebp (32 / 16-bit), else -1

// the operand indices the instruction writes / reads (union over its forms; no forms: everything)
@(private = "file")
fwd_rw :: proc(i: ^Rx_Ins) -> (wr, rd: u8, mem_w: bool) {
	mn := i.inst.mnemonic
	er := x86.ENCODE_RUNS[u16(mn)]
	if er.count == 0 {return 0xf, 0xf, true}
	for c in x86.CLOBBER_FORMS[er.start:][:er.count] {
		for k in 0 ..< 4 {
			if k in c.written {wr |= 1 << u8(k)}
			if k in c.read {rd |= 1 << u8(k)}
		}
		if c.writes_mem {mem_w = true}
	}
	return
}

// the overlap test of two frame ranges (positions in possibly different bases: the aligned base is within
// [entry + e_and - (align - 1), entry + e_and])
@(private = "file")
fwd_overlap :: proc(a: Fwd_Pos, asz: i32, b: Fwd_Pos, bsz: i32, e_and: i32, align: i32) -> bool {
	lo :: proc(p: Fwd_Pos, e_and, align: i32) -> i64 {return p.b == 0 ? i64(p.o) : i64(p.o) + i64(e_and) - i64(align - 1)}
	hi :: proc(p: Fwd_Pos, sz, e_and: i32) -> i64 {return p.b == 0 ? i64(p.o) + i64(sz) : i64(p.o) + i64(e_and) + i64(sz)}
	if a.b == b.b {return i64(a.o) < i64(b.o) + i64(bsz) && i64(b.o) < i64(a.o) + i64(asz)}
	return lo(a, e_and, align) < hi(b, bsz, e_and) && lo(b, e_and, align) < hi(a, asz, e_and)
}

// per instruction: its frame access (x_fwd_plan step 2)
Fwd_Acc :: struct {
	pos:      Fwd_Pos,
	sz:       i32,
	kind:     u8, // 0 none, 1 keyed frame access, 2 frame access at an unknown offset, 3 non-frame access
	w:        bool,
	r:        bool,
	gen:      bool, // a dword store through x_store (the whitelist)
	kill_all: bool,
	push:     i32,  // bytes an implicit push writes at esp - push
	call_k:   i32,  // a call: the argument bytes above esp it may write (-1: everything)
	is_call:  bool,
	ebp_base: bool, // (a non-frame access with ebp as its base)
	via:      bool, // (XRC_FWD_FAV: a frame access through a register known to hold a frame address)
	cp:       bool, // (in a copy run)
	vec:      bool, // (XRC_FWD_VEC: movaps / movups / movdqa / movdqu between an xmm register and memory)
}

x_fwd_plan :: proc(xl: ^Xlat, ins: []Rx_Ins, entry: u32, size: u32) -> (plan: Fwd_Plan, ok: bool) {
	x_pp_now = x_fwd_pp && (!x_gdse_pp_inl || x_fwd_inl_body)
	x_fwd_init()
	if x_fwd_state != 1 && !x_dse_on && !x_fb_on {return}
	if entry < x_fwd_lo || entry > x_fwd_hi {return}
	n := len(ins)
	if n == 0 || ins[0].addr != entry {return}
	if entry in cfg_prologs || entry in cfg_epilogs {return} // (the CRT's frame helpers work on their caller's frame)
	ta := context.temp_allocator
	f: X_Stk_Fn
	{
		context.allocator = ta
		f = stk_decode_ins(ins, entry, size) // (the same instructions: not decoded again)
	}
	if !f.ok || len(f.ops) != n {return}

	// 1. esp / ebp positions before each instruction, and whether ebp may hold a frame address
	E := make([]Fwd_Pos, n, ta)
	B := make([]Fwd_Pos, n, ta)
	BF := make([]bool, n, ta)
	seen := make([]bool, n, ta)
	e_and: i32 = 0
	align: i32 = 0
	// (one alignment per function: its esp offset and mask)
	for &i in ins {
		if i.inst.mnemonic == .AND && i.inst.operand_count == 2 && i.inst.ops[0].kind == .REGISTER && i.inst.ops[0].reg == x86.ESP && i.inst.ops[1].kind == .IMMEDIATE {
			m := i32(u32(i.inst.ops[1].immediate))
			if m >= 0 || (-m) & (-m - 1) != 0 || align != 0 {align = -1} else {align = -m}
		}
	}
	work := make([dynamic]i32, 0, 64, ta)
	E[0], B[0], BF[0], seen[0] = {0, 0}, FWD_UNK, false, true
	append(&work, 0)
	for len(work) > 0 {
		k := pop(&work)
		e, b, bf := E[k], B[k], BF[k]
		op := f.ops[k]
		i := &ins[k]
		if i.inst.mnemonic == .AND && i.inst.operand_count == 2 && i.inst.ops[0].kind == .REGISTER && i.inst.ops[0].reg == x86.ESP && i.inst.ops[1].kind == .IMMEDIATE {
			if align > 0 && e.b == 0 {
				if e_and == 0 || e_and == e.o {e_and = e.o; e = {1, 0}} else {e = FWD_UNK}
			} else {e = FWD_UNK}
		} else {
			switch op.k {
			case .None, .Ret, .Tail, .Fail:
			case .Adj: e = fwd_add(e, op.arg)
			case .Esp_Unk: e = FWD_UNK
			case .Ebp_Unk:
				// (a whole new value -- mov / movzx / pop: not a frame address unless one escaped; anything else, and ebp
				// derived from itself (and ebp, -16): still maybe one)
				mn0 := i.inst.mnemonic
				b, bf = FWD_UNK, !(mn0 == .MOV || mn0 == .MOVZX || mn0 == .MOVSX || mn0 == .POP)
			case .Both_Unk: e, b, bf = FWD_UNK, FWD_UNK, true
			case .Ebp_Esp: b, bf = fwd_add(e, op.arg), true
			case .Esp_Ebp: e = fwd_add(b, op.arg)
			case .Leave: e, b, bf = fwd_add(b, 4), FWD_UNK, false
			case .Pro: e, b, bf = FWD_UNK, fwd_add(e, op.arg), true
			case .Pop_Ebp: e, b, bf = fwd_add(e, op.arg), FWD_UNK, false
			case .Ebp_Adj: b = fwd_add(b, op.arg)
			case .Call:
				nn, okn := x_stk_n[op.tgt]
				e = okn && x_stk_on ? fwd_add(e, nn) : FWD_UNK
			}
		}
		for s in f.succ[f.start[k]:f.start[k + 1]] {
			if !seen[s] {
				E[s], B[s], BF[s], seen[s] = e, b, bf, true
				append(&work, s)
				continue
			}
			ne, nb, nbf := E[s], B[s], BF[s] || bf
			if ne != e {ne = FWD_UNK}
			if nb != b {nb = FWD_UNK}
			if ne != E[s] || nb != B[s] || nbf != BF[s] {
				E[s], B[s], BF[s] = ne, nb, nbf
				append(&work, s)
			}
		}
	}

	// 2. per instruction: its frame access (position, size, read / written), escapes, calls
	Acc :: Fwd_Acc
	acc := make([]Acc, n, ta)
	escaped := false
	copy_skip := 0
	for &i, k in ins {
		a := &acc[k]
		if !seen[k] {continue}
		mn := i.inst.mnemonic
		nops := int(i.inst.operand_count)
		ops := i.inst.ops
		wr, rd, mem_w := fwd_rw(&i)
		sc := stk_class(&i)
		// escapes: esp / a frame ebp read as a value
		{
			allowed := false
			#partial switch sc.k {
			case .Adj, .Ebp_Esp, .Esp_Ebp, .Ebp_Adj, .Leave, .Pop_Ebp: allowed = true
			}
			#partial switch mn {
			case .CMP, .TEST, .PUSH, .POP: allowed = allowed || (mn != .PUSH)
			case .AND: allowed = nops == 2 && ops[0].kind == .REGISTER && fwd_is_frame_reg(ops[0].reg) >= 0 && ops[1].kind == .IMMEDIATE // (and esp, -16)
			}
			for q in 0 ..< nops {
				o := ops[q]
				if o.kind == .REGISTER {
					fr := fwd_is_frame_reg(o.reg)
					if fr == 0 || (fr == 1 && BF[k]) {
						if q < 4 && (rd & (1 << u8(q))) != 0 && !allowed {escaped = true}
						if mn == .PUSH || mn == .XCHG {escaped = true}
					}
				} else if o.kind == .MEMORY {
					if x86.mem_has_index(o.mem) {
						ix := fwd_is_frame_reg(x86.mem_index(o.mem))
						if ix == 0 || (ix == 1 && BF[k]) {escaped = true}
					}
					if mn == .LEA && x86.mem_has_base(o.mem) {
						fb := fwd_is_frame_reg(x86.mem_base(o.mem))
						if (fb == 0 || (fb == 1 && BF[k])) && !(sc.k == .Adj || sc.k == .Ebp_Esp || sc.k == .Esp_Ebp || sc.k == .Ebp_Adj) {escaped = true}
					}
				}
			}
		}
		if i.xop == .MOVD_ST && i.modrm >> 6 == 3 {escaped = true} // (movd r, mm: a write of esp / ebp, unknown anyway)
		// the memory operand
		mi := -1
		for q in 0 ..< nops {if ops[q].kind == .MEMORY {mi = q; break}}
		if mi >= 0 && mn != .LEA && mn != .NOP && !(i.xop == .None && mn == .NOP) {
			m := ops[mi].mem
			a.sz = i32(ops[mi].size)
			if a.sz <= 0 || a.sz > 16 {a.sz = 16}
			if x87_is(&i) || i.xop != .None {a.sz = max(a.sz, 10)} // (an x87 / MMX size the decoder may not give: 10 covers them)
			if i.xop != .None {
				a.r = true
				a.w = i.xop == .MOVQ_ST || i.xop == .MOVD_ST || i.xop == .STMXCSR || i.xop == .UD
			} else {
				a.r = true
				a.w = mi < 4 && (wr & (1 << u8(mi))) != 0
				// (a form that writes memory: conservative -- but only for a destination memory operand. fwd_rw unions the
				// forms of the mnemonic, and every MOV has a store form: without the mi == 0 test each load `mov r, [slot]`
				// counted as a write of its slot and killed it, so only the first read after a store was forwarded. A
				// source memory operand written (xchg r, m) has its own bit in wr.)
				if mem_w && !a.w && mi == 0 && !(mn == .PUSH) {a.w = true}
			}
			if m.segment == 5 || m.segment == 6 {
				a.kind = 3
			} else {
				fb := x86.mem_has_base(m) ? fwd_is_frame_reg(x86.mem_base(m)) : -1
				if fb == 0 || (fb == 1 && BF[k]) {
					base := fb == 0 ? E[k] : B[k]
					if x86.mem_has_index(m) || base.b == 2 {a.kind = 2} else {a.kind = 1; a.pos = fwd_add(base, m.disp)}
				} else {
					a.kind = 3
					a.ebp_base = fb == 1
				}
			}
			if mn == .POP || mn == .PUSH && a.w {a.kill_all = true} // (pop [mem]: its address after the pop)
			// (bt* m, r: the bit offset reaches past the dword -- an access at an unknown offset)
			if (mn == .BT || mn == .BTS || mn == .BTR || mn == .BTC) && nops == 2 && ops[1].kind != .IMMEDIATE && a.kind == 1 {a.kind = 2}
		}
		// implicit frame writes
		#partial switch mn {
		case .PUSH, .PUSHF, .PUSHFD: a.push = i.p66 ? 2 : 4
		case .ENTER: a.kill_all = true
		case:
			// (pusha / anything else that moves esp in a way not modelled: everything)
			if (sc.k == .Esp_Unk || sc.k == .Both_Unk) && mn != .AND && mn != .POP {a.kill_all = true}
		case .CALL:
			a.is_call = true
			a.call_k = -1
			if nops > 0 && ops[0].kind == .RELATIVE {
				t := rx_rel_target(&i, 0)
				if t == i.addr + i.len {a.is_call = false; a.push = 4} else if nn, okn := x_stk_n[t]; okn && x_stk_on {
					if nn > 0 {a.call_k = nn} else if k + 1 < n {
						nx := &ins[k + 1]
						if nx.inst.mnemonic == .ADD && nx.inst.operand_count == 2 && nx.inst.ops[0].kind == .REGISTER && nx.inst.ops[0].reg == x86.ESP && nx.inst.ops[1].kind == .IMMEDIATE {
							a.call_k = i32(u32(nx.inst.ops[1].immediate))
							if a.call_k < 0 || a.call_k > 0x1000 {a.call_k = -1}
						} else if nx.inst.mnemonic == .POP && nx.inst.operand_count == 1 && nx.inst.ops[0].kind == .REGISTER && fwd_is_frame_reg(nx.inst.ops[0].reg) < 0 {
							a.call_k = 4
						} else {
							a.call_k = -1 // (cdecl, its arguments popped later or never: not known)
						}
					}
				}
			}
		case .MOVS, .MOVSB, .MOVSW, .MOVSD, .STOS, .STOSB, .STOSW, .STOSD:
			if i.xop == .None && !(mn == .MOVSD && nops == 2) {a.kind = 3; a.w = true; a.sz = 16} // (edi: a frame address only if it escaped)
		case .INT, .INT3, .SYSENTER, .SYSCALL, .IRETD: a.kill_all = true
		}
		// XRC_FWD_PP: push r32 a keyed dword store of its slot, pop r32 a keyed read (xrc.odin PUSH / POP)
		if x_pp_now && i.xop == .None && !i.p66 && nops == 1 && ops[0].kind == .REGISTER && x86.reg_class(ops[0].reg) == x86.REG_GPR32 && E[k].b != 2 {
			hw := x86.reg_hw(ops[0].reg)
			if hw != 4 && hw != 5 {
				if mn == .PUSH {a.kind, a.pos, a.sz, a.w, a.r, a.gen = 1, fwd_add(E[k], -4), 4, true, false, true}
				if mn == .POP {a.kind, a.pos, a.sz, a.r = 1, E[k], 4, true}
			}
		}
		// whitelisted dword stores (through x_store)
		if a.kind == 1 && a.w && a.sz == 4 && mi == 0 {
			#partial switch mn {
			case .MOV, .ADD, .SUB, .AND, .OR, .XOR, .ADC, .SBB, .INC, .DEC, .NOT, .NEG: a.gen = !i.p66 && ops[0].size == 4
			case .MOVSS, .MOVD: a.gen = x_fwd_sse && i.xop == .None && ops[0].size == 4 && nops == 2 && ops[1].kind == .REGISTER // (XRC_FWD_SSE: movss / movd m32, xmm through x_store, xrc_fp.odin)
			}
		}
		if x_fwd_vec && i.xop == .None && nops == 2 && a.sz == 16 {
			#partial switch mn {
			case .MOVAPS, .MOVUPS, .MOVDQA, .MOVDQU, .MOVAPD, .MOVUPD:
				is_xr :: proc(o: x86.Operand) -> bool {return o.kind == .REGISTER && x86.reg_class(o.reg) == x86.REG_XMM}
				a.vec = (ops[0].kind == .MEMORY && is_xr(ops[1])) || (is_xr(ops[0]) && ops[1].kind == .MEMORY)
			}
		}
		// copy runs (x_copy_emit: neither x_val nor x_store)
		if copy_skip > 0 {
			copy_skip -= 1
			a.cp = true
			a.gen = false
			a.r = false
		} else if cn := x_copy_run(xl, ins, k); cn > 0 {
			copy_skip = 2 * cn - 1
			a.cp = true
			a.gen = false
			a.r = false
		}
	}

	// 2b. XRC_FWD_FAV: the registers (and dword spill slots) known to hold a frame address -- lea r, [ebp - x] and
	// copies of it --, so an access through one is a keyed frame access, not an unknown one (which, the frame
	// escaped, killed every slot: `lea ecx, [ebp - 0x30]; mov [ebp - 0x90], ecx; ... mov edx, [ebp - 0x90];
	// mov [edx], eax` in 00517a40). A forward data flow; calls and anything not modelled make a register unknown.
	if x_fwd_fav && escaped {
		FAV_NT :: 16
		Fav :: struct {r: [8]Fwd_Pos, v: [FAV_NT]Fwd_Pos}
		tpos := make([dynamic]Fwd_Pos, 0, FAV_NT, ta) // (the spill slots: mov [frame], r32 positions)
		for &i, k in ins {
			a := &acc[k]
			if a.kind == 1 && a.w && a.sz == 4 && i.inst.mnemonic == .MOV && i.inst.operand_count == 2 && i.inst.ops[1].kind == .REGISTER && x86.reg_class(i.inst.ops[1].reg) == x86.REG_GPR32 {
				have := false
				for t in tpos {if t == a.pos {have = true}}
				if !have && len(tpos) < FAV_NT {append(&tpos, a.pos)}
			}
		}
		S := make([]Fav, n, ta)
		fs := make([]bool, n, ta)
		unk: Fav
		for q in 0 ..< 8 {unk.r[q] = FWD_UNK}
		for q in 0 ..< FAV_NT {unk.v[q] = FWD_UNK}
		S[0], fs[0] = unk, true
		res := make([]Fwd_Pos, n, ta) // (per instruction: the resolved frame position of its kind-3 access)
		for k in 0 ..< n {res[k] = FWD_UNK}
		wl := make([dynamic]i32, 0, 64, ta)
		append(&wl, 0)
		for len(wl) > 0 {
			k := int(pop(&wl))
			st := S[k]
			i := &ins[k]
			a := &acc[k]
			mn := i.inst.mnemonic
			nops := int(i.inst.operand_count)
			ops := i.inst.ops
			// the access's position: keyed, or resolved through a register
			apos := FWD_UNK
			akind := a.kind
			if a.kind == 1 {apos = a.pos} else if a.kind == 3 && !a.cp && !a.kill_all && !fwd_mem_implicit(i) && x87_is(i) == false && i.xop == .None {
				for q in 0 ..< nops {
					if ops[q].kind != .MEMORY || mn == .LEA {continue}
					m := ops[q].mem
					if m.segment == 5 || m.segment == 6 || x86.mem_has_index(m) || !x86.mem_has_base(m) {break}
					if sz := ops[q].size; !(sz == 1 || sz == 2 || sz == 4 || sz == 8 || sz == 16) || i32(sz) != a.sz {break} // (only an access whose size is all it touches)
					br := x86.mem_base(m)
					if x86.reg_class(br) != x86.REG_GPR32 {break}
					hw := int(x86.reg_hw(br))
					if hw == 4 || hw == 5 || st.r[hw].b == 2 {break}
					apos = fwd_add(st.r[hw], m.disp)
					akind = 1
					break
				}
				res[k] = apos
			}
			// spill slots
			if a.kill_all || a.is_call || (a.w && (akind == 2 || akind == 3)) {
				for q in 0 ..< FAV_NT {st.v[q] = FWD_UNK}
			} else if a.w && akind == 1 {
				for t, q in tpos {
					if fwd_overlap(t, 4, apos, a.sz, e_and, align) {
						st.v[q] = FWD_UNK
						if t == apos && a.sz == 4 && mn == .MOV && nops == 2 && ops[1].kind == .REGISTER && x86.reg_class(ops[1].reg) == x86.REG_GPR32 {
							hw := int(x86.reg_hw(ops[1].reg))
							st.v[q] = hw == 4 ? E[k] : hw == 5 ? B[k] : st.r[hw]
						}
					}
				}
			}
			if a.push > 0 {
				if E[k].b == 2 {for q in 0 ..< FAV_NT {st.v[q] = FWD_UNK}} else {
					pp := fwd_add(E[k], -a.push)
					for t, q in tpos {if fwd_overlap(t, 4, pp, a.push, e_and, align) {st.v[q] = FWD_UNK}}
				}
			}
			// registers
			nv := FWD_UNK
			set := -1
			if nops == 2 && ops[0].kind == .REGISTER && x86.reg_class(ops[0].reg) == x86.REG_GPR32 && !i.p66 && i.xop == .None {
				d := int(x86.reg_hw(ops[0].reg))
				#partial switch mn {
				case .LEA:
					m := ops[1].mem
					if m.segment == 0 && x86.mem_has_base(m) && !x86.mem_has_index(m) && x86.reg_class(x86.mem_base(m)) == x86.REG_GPR32 {
						hw := int(x86.reg_hw(x86.mem_base(m)))
						bv := hw == 4 ? E[k] : hw == 5 ? B[k] : st.r[hw]
						nv, set = fwd_add(bv, m.disp), d
					}
				case .MOV:
					if ops[1].kind == .REGISTER && x86.reg_class(ops[1].reg) == x86.REG_GPR32 {
						hw := int(x86.reg_hw(ops[1].reg))
						nv, set = hw == 4 ? E[k] : hw == 5 ? B[k] : st.r[hw], d
					} else if ops[1].kind == .MEMORY && akind == 1 && a.sz == 4 {
						set = d
						for t, q in tpos {if t == apos {nv = st.v[q]}}
					}
				case .ADD, .SUB:
					if ops[1].kind == .IMMEDIATE {
						dd := i32(u32(ops[1].immediate))
						if mn == .SUB {dd = -dd}
						nv, set = fwd_add(st.r[d], dd), d
					}
				}
			}
			wm := fav_writes(i)
			if a.is_call || a.kill_all || mn == .CALL {wm = 0xff}
			for q in 0 ..< 8 {if wm & (1 << u8(q)) != 0 {st.r[q] = FWD_UNK}}
			if set >= 0 && set != 4 && set != 5 {st.r[set] = nv}
			st.r[4], st.r[5] = FWD_UNK, FWD_UNK
			for s in f.succ[f.start[k]:f.start[k + 1]] {
				if !fs[s] {
					S[s], fs[s] = st, true
					append(&wl, s)
					continue
				}
				o := S[s]
				ch := false
				for q in 0 ..< 8 {if o.r[q] != st.r[q] && o.r[q].b != 2 {o.r[q] = FWD_UNK; ch = true}}
				for q in 0 ..< FAV_NT {if o.v[q] != st.v[q] && o.v[q].b != 2 {o.v[q] = FWD_UNK; ch = true}}
				if ch {S[s] = o; append(&wl, s)}
			}
		}
		// the resolved accesses: keyed (the dword store whitelist as above)
		for k in 0 ..< n {
			a := &acc[k]
			if !seen[k] || !fs[k] || a.kind != 3 || res[k].b == 2 {continue}
			a.kind, a.pos, a.via = 1, res[k], true
			i := &ins[k]
			mn := i.inst.mnemonic
			ops := i.inst.ops
			if a.w && a.sz == 4 && i.inst.operand_count >= 1 && ops[0].kind == .MEMORY {
				#partial switch mn {
				case .MOV, .ADD, .SUB, .AND, .OR, .XOR, .ADC, .SBB, .INC, .DEC, .NOT, .NEG: a.gen = !i.p66 && ops[0].size == 4
				case .MOVSS, .MOVD: a.gen = x_fwd_sse && i.xop == .None && ops[0].size == 4 && i.inst.operand_count == 2 && ops[1].kind == .REGISTER
				}
			}
		}
	}

	// 3. the slots: every keyed dword read or gen store
	slot_of := make(map[Fwd_Pos]i32, 64, ta)
	vslot_of := make(map[Fwd_Pos]i32, 16, ta) // (XRC_FWD_VEC: the 16-byte slots, by position)
	slots := make([dynamic]Fwd_Pos, 0, 64, ta)
	ssz := make([dynamic]i32, 0, 64, ta)
	for &a in acc {
		if a.kind == 1 && a.sz == 4 {
			if _, have := slot_of[a.pos]; !have {
				slot_of[a.pos] = i32(len(slots))
				append(&slots, a.pos)
				append(&ssz, 4)
			}
		} else if a.kind == 1 && a.vec && !a.cp {
			if _, have := vslot_of[a.pos]; !have {
				vslot_of[a.pos] = i32(len(slots))
				append(&slots, a.pos)
				append(&ssz, 16)
			}
		}
	}
	ns := len(slots)
	if x_fb_on {
		plan.base = make([]Fwd_Pos, n, ta)
		plan.align_at = make([]bool, n, ta)
		for k in 0 ..< n {
			plan.base[k] = FWD_UNK
			a := &acc[k]
			mn := ins[k].inst.mnemonic
			if seen[k] && a.kind == 1 && !a.via && mn != .PUSH && mn != .POP && !(ins[k].inst.ops[0].kind == .MEMORY && ins[k].inst.ops[0].mem.segment != 0) {
				plan.base[k] = a.pos
				if a.pos.b == 0 {plan.e0_used = true} else {plan.ea1_used = true}
			}
			if mn == .AND && seen[k] && E[k].b == 0 && k + 1 < n && align > 0 && ins[k].inst.ops[0].kind == .REGISTER && ins[k].inst.ops[0].reg == x86.ESP {plan.align_at[k] = true}
		}
		ok = true
	}
	if ns == 0 {return}
	nb := x_fwd_ldloc ? 2 * ns : ns // (XRC_FWD_LDGEN=2: bits ns.. the load-made availability, cleared at block ends)
	nw := (nb + 63) / 64
	// kill masks per instruction
	kill := make([]u64, n * nw, ta)
	gen := make([]i32, n, ta)
	killall := make([]bool, n, ta)
	lgen := make([]bool, n, ta) // (XRC_FWD_LDGEN: the gen is a load's)
	setbit :: proc(m: []u64, s: int) {m[s >> 6] |= 1 << u64(s & 63)}
	for &a, k in acc {
		gen[k] = -1
		if !seen[k] {continue}
		km := kill[k * nw:][:nw]
		ka := a.kill_all
		if a.w {
			switch a.kind {
			case 1:
				for p, s in slots {if fwd_overlap(p, ssz[s], a.pos, a.sz, e_and, align) {setbit(km, s)}}
				if a.gen {gen[k] = slot_of[a.pos]} else if a.vec && !a.cp && mi_is0(&ins[k]) {gen[k] = vslot_of[a.pos]}
			case 2: ka = true
			case 3:
				if escaped {ka = true}
				// (through the caller's ebp -- never this frame's -- the caller's area: our return address and arguments)
				if a.ebp_base {for p, s in slots {if p.b == 0 && p.o >= 0 {setbit(km, s)}}}
			}
		}
		if x_fwd_ldgen && !a.w && a.r && a.kind == 1 && a.sz == 4 && !a.cp && fwd_ldgen_ok(&ins[k]) {gen[k] = slot_of[a.pos]; lgen[k] = true}
		if a.push > 0 {
			if E[k].b == 2 {ka = true} else {
				pp := fwd_add(E[k], -a.push)
				for p, s in slots {if fwd_overlap(p, ssz[s], pp, a.push, e_and, align) {setbit(km, s)}}
			}
		}
		if a.is_call {
			if escaped || a.call_k < 0 || E[k].b == 2 {ka = true} else {
				// (below esp and the argument bytes: everything under esp + k)
				for p, s in slots {
					if p.b == E[k].b {
						if p.o < E[k].o + a.call_k {setbit(km, s)}
					} else if fwd_overlap(p, ssz[s], Fwd_Pos{E[k].b, E[k].o - 0x10000000}, 0x10000000 + a.call_k, e_and, align) {
						setbit(km, s)
					}
				}
			}
		}
		killall[k] = ka
		if x_fwd_ldloc {for q in 0 ..< ns {if km[q >> 6] & (1 << u64(q & 63)) != 0 {setbit(km, q + ns)}}}
	}
	// preds of a loop head (escaped: another thread may have run there)
	loophead := make([]bool, n, ta)
	if escaped {
		for k in 0 ..< n {for s in f.succ[f.start[k]:f.start[k + 1]] {if int(s) <= k {loophead[s] = true}}}
	}

	// 4. the available data flow (in: intersection over predecessors; top before a block is reached)
	IN := make([]u64, n * nw, ta)
	inset := make([]bool, n, ta)
	out := make([]u64, nw, ta)
	inset[0] = true
	work2 := make([dynamic]i32, 0, 64, ta)
	append(&work2, 0)
	queued := make([]bool, n, ta)
	queued[0] = true
	for len(work2) > 0 {
		k := int(pop(&work2))
		queued[k] = false
		inm := IN[k * nw:][:nw]
		if killall[k] || loophead[k] {
			for w in 0 ..< nw {out[w] = 0}
			if loophead[k] {for w in 0 ..< nw {inm[w] = 0}}
		} else {
			km := kill[k * nw:][:nw]
			for w in 0 ..< nw {out[w] = inm[w] &~ km[w]}
		}
		if gen[k] >= 0 {setbit(out, int(gen[k]) + (x_fwd_ldloc && lgen[k] ? ns : 0))}
		if x_fwd_ldloc {
			sc := f.succ[f.start[k]:f.start[k + 1]]
			if len(sc) != 1 || int(sc[0]) != k + 1 || (k + 1 < n && ins[k + 1].addr in xl.labels) {
				for q in ns ..< 2 * ns {out[q >> 6] &~= 1 << u64(q & 63)}
			}
		}
		for s in f.succ[f.start[k]:f.start[k + 1]] {
			sm := IN[int(s) * nw:][:nw]
			changed := false
			if !inset[s] {
				inset[s] = true
				for w in 0 ..< nw {sm[w] = out[w]}
				changed = true
			} else {
				for w in 0 ..< nw {
					v := sm[w] & out[w]
					if v != sm[w] {sm[w] = v; changed = true}
				}
			}
			if changed && !queued[s] {queued[s] = true; append(&work2, s)}
		}
	}

	// 5. the plan
	if plan.base == nil {plan.base = make([]Fwd_Pos, n, ta); for k in 0 ..< n {plan.base[k] = FWD_UNK}; plan.align_at = make([]bool, n, ta)}
	plan.ld = make([]i32, n, ta)
	plan.st = make([]i32, n, ta)
	plan.ls = make([]i32, n, ta)
	plan.dse = make([]bool, n, ta)
	plan.names = make([]string, ns, ta)
	plan.used = make([]bool, ns, ta)
	plan.vec = make([]bool, ns, ta)
	for p, s in slots {
		bp := p.b == 1 ? "a" : ""
		if ssz[s] == 16 {bp = p.b == 1 ? "va" : "v"; plan.vec[s] = true}
		plan.names[s] = p.o < 0 ? fmt.aprintf("s_%sm%d", bp, -p.o, allocator = ta) : fmt.aprintf("s_%s%d", bp, p.o, allocator = ta)
	}
	for k in 0 ..< n {
		plan.ld[k], plan.st[k], plan.ls[k] = -1, -1, -1
		if !seen[k] || !inset[k] || x_fwd_state != 1 {continue}
		a := &acc[k]
		if a.kind == 1 && ((a.sz == 4 && a.r) || (a.vec && !a.cp && !a.w)) {
			s := a.sz == 4 ? slot_of[a.pos] : vslot_of[a.pos]
			inm := IN[k * nw:][:nw]
			av := inm[s >> 6] & (1 << u64(s & 63)) != 0
			if x_fwd_ldloc && !av {q := int(s) + ns; av = inm[q >> 6] & (1 << u64(q & 63)) != 0}
			if !loophead[k] && av {plan.ld[k] = s; plan.used[s] = true}
		}
		if gen[k] >= 0 {if lgen[k] {if plan.ld[k] < 0 {plan.ls[k] = gen[k]}} else {plan.st[k] = gen[k]}}
	}
	// XRC_FWD_WHY=addr: per instruction, the access, the kill-all, and whether its slot was available (a diagnostic)
	if wv := os.get_env("XRC_FWD_WHY", context.temp_allocator); wv != "" {
		if wa, okw := strconv.parse_uint(wv, 16); okw && u32(wa) == entry {
			for k in 0 ..< n {
				a := &acc[k]
				av := false
				if a.kind == 1 && a.sz == 4 {s := slot_of[a.pos]; av = IN[k * nw + (int(s) >> 6)] & (1 << u64(s & 63)) != 0}
				fmt.printf("xrc fwd %08x: kind %d pos %v sz %d r %v w %v gen %d killall %v loophead %v inset %v avail %v ld %d st %d escaped %v\n", ins[k].addr, a.kind, a.pos, a.sz, a.r, a.w, gen[k], killall[k], loophead[k], inset[k], av, plan.ld[k], plan.st[k], escaped)
			}
		}
	}
	// a store's local is only worth setting when some read uses it
	for k in 0 ..< n {if plan.st[k] >= 0 && !plan.used[plan.st[k]] {plan.st[k] = -1}}
	for k in 0 ..< n {if plan.ls[k] >= 0 && !plan.used[plan.ls[k]] {plan.ls[k] = -1}}
	// XRC_DSE: a frame dword MOV store overwritten by the next frame dword MOV store to the same slot, with only
	// register-only instructions (no memory access, no call, no label, no flags-reading tricks) in between
	if x_dse_on {
		for k in 0 ..< n {
			a := &acc[k]
			if !(a.kind == 1 && !a.via && a.w && a.sz == 4 && ins[k].inst.mnemonic == .MOV && mi_is0(&ins[k])) {continue}
			for j := k + 1; j < n && j < k + 16; j += 1 {
				if ins[j].addr in xl.labels {break}
				b := &acc[j]
				jm := ins[j].inst.mnemonic
				if jm == .DIV || jm == .IDIV || jm == .INT || jm == .INT3 || jm == .UD2 || jm == .POP || jm == .LEAVE {break}
				if fwd_mem_implicit(&ins[j]) {break} // (string ops, xlat ...: memory without a memory operand)
				if b.is_call || b.kill_all || b.push > 0 || ins[j].inst.mnemonic == .CALL || rx_is_jcc(ins[j].inst.mnemonic) || rx_is_branch_end(ins[j].inst.mnemonic) {break}
				hm := false
				for q in 0 ..< int(ins[j].inst.operand_count) {if ins[j].inst.ops[q].kind == .MEMORY && ins[j].inst.mnemonic != .LEA {hm = true}}
				if x87_is(&ins[j]) || ins[j].xop != .None {hm = true}
				if hm {
					if b.kind == 1 && b.pos == a.pos && b.sz == 4 && ins[j].inst.mnemonic == .MOV && mi_is0(&ins[j]) && E[j] == E[k] {plan.dse[k] = true}
					break
				}
			}
			if plan.dse[k] {plan.st[k] = -1}
		}
	}
	if x_gdse_on && !escaped {x_gdse(xl, ins, entry, size, &f, acc[:], seen, E, B, e_and, align, &plan)}
	ok = true
	return
}

// the general registers (by hw number, bit 0 eax .. 7 edi) an instruction may write: register operands of any size,
// implicit writes, xchg / xadd / cmpxchg both operands, movd r, mm (XRC_FWD_FAV)
@(private = "file")
fav_writes :: proc(i: ^Rx_Ins) -> (w: u8) {
	mn := i.inst.mnemonic
	er := x86.ENCODE_RUNS[u16(mn)]
	if er.count == 0 {return 0xff}
	bit :: proc(r: x86.Register) -> u8 {
		cl := x86.reg_class(r)
		hw := x86.reg_hw(r)
		switch cl {
		case x86.REG_GPR32, x86.REG_GPR16: return hw < 8 ? 1 << hw : 0
		case x86.REG_GPR8: return hw < 4 ? 1 << hw : hw < 8 ? (1 << hw) | (1 << (hw - 4)) : 0 // (4..7: ah..bh or spl..dil -- both)
		case x86.REG_GPR8H: return 1 << (hw & 3)
		}
		return 0
	}
	for c in x86.CLOBBER_FORMS[er.start:][:er.count] {
		for k in 0 ..< int(i.inst.operand_count) {
			if k < 4 && k in c.written && i.inst.ops[k].kind == .REGISTER {w |= bit(i.inst.ops[k].reg)}
		}
		if .RAX in c.implicit_wr {w |= 1 << 0}
		if .RCX in c.implicit_wr {w |= 1 << 1}
		if .RDX in c.implicit_wr {w |= 1 << 2}
		if .RBX in c.implicit_wr {w |= 1 << 3}
		if .RSP in c.implicit_wr {w |= 1 << 4}
		if .RBP in c.implicit_wr {w |= 1 << 5}
		if .RSI in c.implicit_wr {w |= 1 << 6}
		if .RDI in c.implicit_wr {w |= 1 << 7}
	}
	if (mn == .XCHG || mn == .XADD || mn == .CMPXCHG) && i.inst.operand_count == 2 {
		for k in 0 ..< 2 {if i.inst.ops[k].kind == .REGISTER {w |= bit(i.inst.ops[k].reg)}}
	}
	if mn == .CMPXCHG || mn == .CMPXCHG8B {w |= 1 | 4} // (eax / edx: the compare's old value)
	if i.xop != .None {
		if i.modrm >> 6 == 3 {w |= 1 << (i.modrm & 7)} // (movd r, mm and other MMX forms naming a register: whatever they are)
	}
	return
}

// the loads whose emission always evaluates x_val of the memory operand once (XRC_FWD_LDGEN): mov r32, [m];
// movss / movd xmm, [m] (xrc_fp.odin)
@(private = "file")
fwd_ldgen_ok :: proc(i: ^Rx_Ins) -> bool {
	if i.xop != .None || i.inst.operand_count != 2 {return false}
	// (alu, xrc.odin: `u32 _a = (x_val op0), _b = (x_val op1)` first thing, whatever follows -- a read-only memory operand
	// of these is evaluated once, unconditionally; XRC_FWD_LDGEN_ALU=0 leaves them out)
	#partial switch i.inst.mnemonic {
	case .CMP, .TEST, .ADD, .SUB, .AND, .OR, .XOR:
		if !x_fwd_ldalu || i.p66 {return false}
		o0, o1 := i.inst.ops[0], i.inst.ops[1]
		if o0.kind == .MEMORY {return i.inst.mnemonic == .CMP || i.inst.mnemonic == .TEST} // (a destination: only the read-only two)
		return o0.kind == .REGISTER && x86.reg_class(o0.reg) == x86.REG_GPR32 && o1.kind == .MEMORY && o1.size == 4
	}
	if i.inst.ops[0].kind != .REGISTER || i.inst.ops[1].kind != .MEMORY {return false}
	#partial switch i.inst.mnemonic {
	case .MOV: return !i.p66 && x86.reg_class(i.inst.ops[0].reg) == x86.REG_GPR32
	case .MOVSS: return x_fwd_sse && x86.reg_class(i.inst.ops[0].reg) == x86.REG_XMM && i.inst.ops[1].size == 4
	case .MOVD: return x86.reg_class(i.inst.ops[0].reg) == x86.REG_XMM && i.inst.ops[1].size == 4
	}
	return false
}

@(private = "file")
fwd_mem_implicit :: proc(i: ^Rx_Ins) -> bool {
	#partial switch i.inst.mnemonic {
	case .MOVS, .MOVSB, .MOVSW, .STOS, .STOSB, .STOSW, .STOSD, .LODS, .LODSB, .LODSW, .LODSD, .SCAS, .SCASB, .SCASW, .SCASD,
	     .CMPS, .CMPSB, .CMPSW, .XLAT, .XLATB, .PUSHF, .PUSHFD, .POPF, .POPFD, .ENTER, .CALL, .RET:
		return true
	case .MOVSD, .CMPSD: return i.inst.operand_count == 0 // (the string forms; the SSE ones have operands)
	case .NOP: return false
	}
	if i.inst.mnemonic == .NOP {return false}
	er := x86.ENCODE_RUNS[u16(i.inst.mnemonic)]
	return er.count == 0 // (not in the table: not known)
}

@(private = "file")
mi_is0 :: proc(i: ^Rx_Ins) -> bool {return i.inst.operand_count == 2 && i.inst.ops[0].kind == .MEMORY && i.inst.ops[1].kind != .MEMORY}

// the declarations of the locals the plan uses
x_fwd_decl :: proc(plan: ^Fwd_Plan) -> string {
	sb := strings.builder_make(context.temp_allocator)
	first := true
	for nm, s in plan.names {
		if !plan.used[s] || plan.vec[s] {continue}
		strings.write_string(&sb, first ? "    u32 " : ", ")
		fmt.sbprintf(&sb, "%s = 0", nm)
		first = false
	}
	if !first {strings.write_string(&sb, ";\n")}
	first = true
	for nm, s in plan.names {
		if !plan.used[s] || !plan.vec[s] {continue}
		strings.write_string(&sb, first ? "    X128 " : ", ")
		fmt.sbprintf(&sb, "%s = {{0}}", nm)
		first = false
	}
	if !first {strings.write_string(&sb, ";\n")}
	return strings.to_string(sb)
}

// XRC_GDSE: dead frame dword stores by a backward liveness data flow over the slots of x_fwd_plan's candidate stores
// (`mov [frame], r32 / imm32` at a known position). A slot is read (live) by any other access that overlaps it, by
// pop / popf / popad (at esp) and leave (at ebp), by a call's argument bytes (all slots for a call whose argument count
// is not known), and at a way out of the function -- ret, a tail jump, a jump out of it -- everything at or above esp
// (the return address, the arguments: the caller's). Anything not modelled (an access at an unknown frame offset, a
// kill-all, a size the decoder does not give, an exit with esp unknown) reads every slot. The caller guarantees the
// frame never escapes (no pointer to it: no reader the flow does not see -- another thread, a callee through a
// pointer); frames with SEH / C++ EH are left alone (a handler reads the locals after a fault or a throw).
@(private = "file")
x_gdse :: proc(xl: ^Xlat, ins: []Rx_Ins, entry: u32, size: u32, f: ^X_Stk_Fn, acc: []Fwd_Acc, seen: []bool, E, B: []Fwd_Pos, e_and, align: i32, plan: ^Fwd_Plan) {
	n := len(ins)
	ta := context.temp_allocator
	for &i, k in ins {
		if !seen[k] {continue}
		for q in 0 ..< int(i.inst.operand_count) {
			if i.inst.ops[q].kind == .MEMORY && (i.inst.ops[q].mem.segment == 5 || i.inst.ops[q].mem.segment == 6) {return} // (fs: / gs: -- SEH)
		}
		if i.inst.mnemonic == .CALL && i.inst.operand_count > 0 && i.inst.ops[0].kind == .RELATIVE {
			t := rx_rel_target(&i, 0)
			if t in cfg_prologs || t in cfg_epilogs {return} // (__SEH_prolog4, __EH_prolog3 ...: EH, and they work on this frame)
		}
	}
	// the candidates and their slots
	cand := make([dynamic]Fwd_Pos, 0, 64, ta)
	csz := make([dynamic]i32, 0, 64, ta)
	cidx := make([]i32, n, ta)
	for k in 0 ..< n {
		cidx[k] = -1
		a := &acc[k]
		i := &ins[k]
		if !seen[k] || plan.dse[k] || a.cp || a.via || a.kind != 1 || !a.w || i.xop != .None {continue}
		sz: i32 = 0
		if a.sz == 4 && i.inst.mnemonic == .MOV && mi_is0(i) && !i.p66 && i.inst.ops[0].size == 4 {sz = 4}
		if sz == 0 && x_gdse_pp && x_pp_now && i.inst.mnemonic == .PUSH && a.sz == 4 && a.gen && plan.st[k] >= 0 {sz = 4} // (XRC_GDSE_PP)
		if sz == 0 && x_gdse_sub && i.inst.mnemonic == .MOV && mi_is0(i) && (i.inst.ops[0].size == 1 || i.inst.ops[0].size == 2) && a.sz == i32(i.inst.ops[0].size) {sz = a.sz}
		if sz == 0 && x_gdse_xmm && i.inst.operand_count == 2 && i.inst.ops[0].kind == .MEMORY && i.inst.ops[1].kind == .REGISTER && x86.reg_class(i.inst.ops[1].reg) == x86.REG_XMM {
			osz := i32(i.inst.ops[0].size)
			#partial switch i.inst.mnemonic {
			case .MOVSS, .MOVD: if osz == 4 {sz = 4}
			case .MOVQ, .MOVSD, .MOVLPS, .MOVLPD: if osz == 8 {sz = 8}
			case .MOVAPS, .MOVUPS, .MOVDQA, .MOVDQU, .MOVAPD, .MOVUPD: if osz == 16 {sz = 16}
			}
		}
		if sz == 0 {continue}
		s := -1
		for c, q in cand {if c == a.pos && csz[q] == sz {s = q; break}}
		if s < 0 {
			if len(cand) >= 1024 {continue}
			s = len(cand)
			append(&cand, a.pos)
			append(&csz, sz)
		}
		cidx[k] = i32(s)
	}
	nc := len(cand)
	if nc == 0 {return}
	cw := (nc + 63) / 64
	mark :: proc(m: []u64, cand: []Fwd_Pos, csz: []i32, p: Fwd_Pos, sz: i32, e_and, align: i32) {
		for c, s in cand {if fwd_overlap(c, csz[s], p, sz, e_and, align) {m[s >> 6] |= 1 << u64(s & 63)}}
	}
	GEN := make([]u64, n * cw, ta)
	EXIT := make([]u64, n * cw, ta)
	ALL := make([]bool, n, ta)  // (reads every slot)
	XALL := make([]bool, n, ta) // (leaves with every slot live)
	ABOVE :: i32(0x10000000)
	for k in 0 ..< n {
		if !seen[k] {continue}
		a := &acc[k]
		i := &ins[k]
		mn := i.inst.mnemonic
		gm := GEN[k * cw:][:cw]
		if a.kill_all || a.kind == 2 {ALL[k] = true}
		// (XRC_GDSE_FWD: this read comes from the slot's local, not memory -- only where the emission is known to read the
		// memory operand through x_val alone (fwd_ldgen_ok's list) or a 16-byte load into an xmm register (xrc_fp.odin);
		// other instructions with a planned local may still read memory: 48 xmb mismatches 2026-12-18 without this)
		fwd_ld := x_gdse_fwd && len(plan.ld) > 0 && plan.ld[k] >= 0 && !a.w && (fwd_ldgen_ok(&ins[k]) || (a.vec && a.sz == 16 && ins[k].inst.ops[0].kind == .REGISTER))
		if x_gdse_pp && x_pp_now && mn == .POP && len(plan.ld) > 0 && plan.ld[k] >= 0 && !i.p66 {fwd_ld = true} // (XRC_GDSE_PP: xrc.odin POP reads the local alone)
		if a.kind == 1 && cidx[k] < 0 && !fwd_ld {
			osz: i32 = -1
			for q in 0 ..< int(i.inst.operand_count) {if i.inst.ops[q].kind == .MEMORY {osz = i32(i.inst.ops[q].size); break}}
			if osz <= 0 || osz > 16 || a.pos.b == 2 {ALL[k] = true} else {mark(gm, cand[:], csz[:], a.pos, max(a.sz, osz), e_and, align)}
		}
		#partial switch mn {
		case .POP, .POPF, .POPFD:
			nb: i32 = i.p66 ? 2 : 4
			if fwd_ld {break}
			if E[k].b == 2 {ALL[k] = true} else {mark(gm, cand[:], csz[:], E[k], nb, e_and, align)}
		case .LEAVE:
			if B[k].b == 2 {ALL[k] = true} else {mark(gm, cand[:], csz[:], B[k], 4, e_and, align)}
		case .CALL:
			if a.is_call {
				if a.call_k < 0 || E[k].b == 2 {ALL[k] = true} else if a.call_k > 0 {mark(gm, cand[:], csz[:], E[k], a.call_k, e_and, align)}
			}
		}
		// ways out
		sc := f.succ[f.start[k]:f.start[k + 1]]
		out := false
		if len(sc) == 0 {
			#partial switch f.ops[k].k {
			case .Ret, .Tail: out = true
			case: XALL[k] = true
			}
		}
		if (rx_is_jcc(mn) || mn == .JMP) && i.inst.operand_count > 0 {
			if i.inst.ops[0].kind == .RELATIVE {
				t := rx_rel_target(i, 0)
				if t < entry || t >= entry + size {out = true}
			} else if len(sc) == 0 {XALL[k] = true}
		}
		if out {
			ep := E[k]
			if x_gdse_retn && mn == .RET && i.inst.operand_count > 0 && i.inst.ops[0].kind == .IMMEDIATE && ep.b != 2 {
				if nr := i32(i.inst.ops[0].immediate & 0xffff); nr > 0 && nr <= 0x400 {ep = fwd_add(ep, 4 + nr)} // (XRC_GDSE_RETN)
			}
			if ep.b == 2 {XALL[k] = true} else {mark(EXIT[k * cw:][:cw], cand[:], csz[:], ep, ABOVE, e_and, align)}
		}
	}
	// backward to a fixed point: IN = ALL ? every slot : (OUT - this store's slot) | GEN; OUT = EXIT | the successors' IN
	IN := make([]u64, n * cw, ta)
	OUT := make([]u64, cw, ta)
	full := make([]u64, cw, ta)
	for s in 0 ..< nc {full[s >> 6] |= 1 << u64(s & 63)}
	conv := false
	for pass := 0; pass < 200; pass += 1 {
		ch := false
		for k := n - 1; k >= 0; k -= 1 {
			if !seen[k] {continue}
			im := IN[k * cw:][:cw]
			if ALL[k] {
				for w in 0 ..< cw {if im[w] != full[w] {im[w] = full[w]; ch = true}}
				continue
			}
			if XALL[k] {copy(OUT, full)} else {copy(OUT, EXIT[k * cw:][:cw])}
			for s in f.succ[f.start[k]:f.start[k + 1]] {
				sm := IN[int(s) * cw:][:cw]
				for w in 0 ..< cw {OUT[w] |= sm[w]}
			}
			if c := cidx[k]; c >= 0 {OUT[c >> 6] &~= 1 << u64(c & 63)}
			gm := GEN[k * cw:][:cw]
			for w in 0 ..< cw {
				v := OUT[w] | gm[w]
				if v != im[w] {im[w] = v; ch = true}
			}
		}
		if !ch {conv = true; break}
	}
	if !conv {return}
	// a candidate store whose slot is not live after it: dead
	for k in 0 ..< n {
		c := cidx[k]
		if c < 0 {continue}
		if XALL[k] {continue}
		copy(OUT, EXIT[k * cw:][:cw])
		for s in f.succ[f.start[k]:f.start[k + 1]] {
			sm := IN[int(s) * cw:][:cw]
			for w in 0 ..< cw {OUT[w] |= sm[w]}
		}
		if OUT[c >> 6] & (1 << u64(c & 63)) == 0 {
			if x_gdse_fwd && plan.st[k] >= 0 {
				if len(plan.sto) == 0 {plan.sto = make([]bool, n, ta)}
				plan.sto[k] = true // (forwarded loads read its local)
				continue
			}
			plan.dse[k] = true
			plan.st[k] = -1
		}
	}
}
