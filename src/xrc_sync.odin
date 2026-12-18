package xrc

import "base:intrinsics"
import "core:fmt"
import "core:os"
import "core:strconv"
import "core:strings"
import x86 "core:rexcode/isa/x86"

// Trimmed register syncs around calls and returns (xrc.h XRC_SM_ / XRC_FM_).
//
// A translated function keeps the guest registers in C locals (r_eax ...). A call stores all eight to XCtx before
// (the callee reads them there) and loads all eight back after; a return stores all eight. Most of that is not
// needed: a register the function has not changed since XCtx last had it is there already, and one that is written
// (or goes into another call) before it is read again need not be loaded. x_sync_plan works that out per function,
// over its control flow graph, from the C each instruction became:
//   - dirty (forward): the registers whose local may differ from XCtx -- written since the entry or the last call.
//     A call or return stores only those (x_sm_). After a call none is: XCtx has what the callee left.
//   - live (backward): the registers whose local is read before being written. A call loads only those back (x_fm_);
//     the others' locals are stale until written, which is fine as nothing reads them -- and nothing stores them:
//     a stale local is never dirty (a call's store reads the local, so it counts as a read, and the call before it
//     then loads it).
// An instruction's C reads a register where it names it, and writes it where it assigns it (r_x = / op= / ++ / &r_x /
// SET8L(r_x ...)); a write kills (makes dead) only for instructions that overwrite the whole register whatever they
// do (mov / movzx / movsx / lea / pop to a 32-bit register). Anything else that syncs registers itself -- an
// inlined body, a tail call, a devirtualized or cookie-guarded call, XRC_INL_PREEMPT, two calls in one instruction --
// keeps the full sync (the file-scope enum): it reads every local and leaves every register dirty.
// The masks go in a block's own enum around the macro: `{ enum { x_sm_ = .., x_fm_ = .. }; XCALLDK(...); }`.
// XRC_SYNC_TRIM=0: none (every call and return syncs everything, as before).

X_SYNC_ALL :: u8(0x7f)

x_sync_on: int = -1
x_sync_inl: bool // (XRC_SYNC_INL, default on: a call-free inlined body is plain code to the plan -- x_sync_inl_ok)
x_sync_lo, x_sync_hi: u32
x_sync_sites, x_sync_st_saved, x_sync_ld_saved, x_sync_st_all, x_sync_ld_all: int

// hw register number -> mask bit (esp: none, always synced)
x_sync_bit :: proc(hw: int) -> u8 {
	B := [8]u8{1, 2, 4, 8, 0, 0x10, 0x20, 0x40}
	return hw >= 0 && hw < 8 ? B[hw] : 0
}

x_sync_idc :: proc(c: u8) -> bool {return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_'}

// the registers this C reads and writes
x_sync_scan :: proc(t: string) -> (rd, wr: u8) {
	NAMES := [7]string{"r_eax", "r_ecx", "r_edx", "r_ebx", "r_ebp", "r_esi", "r_edi"}
	for k := 0; k + 5 <= len(t); k += 1 {
		if t[k] != 'r' || t[k + 1] != '_' || t[k + 2] != 'e' {continue}
		if k > 0 && x_sync_idc(t[k - 1]) {continue}
		if k + 5 < len(t) && x_sync_idc(t[k + 5]) {continue}
		bit: u8 = 0
		for nm, q in NAMES {if t[k:k + 5] == nm {bit = 1 << u8(q); break}}
		if bit == 0 {continue}
		isw, isr := false, true
		j := k + 5
		for j < len(t) && t[j] == ' ' {j += 1}
		if j < len(t) && t[j] == '=' && (j + 1 >= len(t) || t[j + 1] != '=') {
			isw, isr = true, false
		} else if j + 1 < len(t) && t[j + 1] == '=' && strings.index_byte("+-*/%&|^", t[j]) >= 0 {
			isw = true
		} else if j + 2 < len(t) && t[j + 2] == '=' && (t[j:j + 2] == "<<" || t[j:j + 2] == ">>") {
			isw = true
		} else if j + 1 < len(t) && ((t[j] == '+' && t[j + 1] == '+') || (t[j] == '-' && t[j + 1] == '-')) {
			isw = true
		}
		p := k - 1
		for p >= 0 && t[p] == ' ' {p -= 1}
		if p >= 0 && t[p] == '&' && !(p > 0 && t[p - 1] == '&') {isw = true}
		if p >= 1 && ((t[p] == '+' && t[p - 1] == '+') || (t[p] == '-' && t[p - 1] == '-')) {isw = true}
		if p >= 0 && t[p] == '(' {
			for m in ([3]string{"SET8L", "SET8H", "SET16"}) {if strings.has_suffix(t[:p], m) {isw = true}}
		}
		if isw {wr |= bit}
		if isr {rd |= bit}
	}
	if strings.index_byte(t, 'X') >= 0 && (x_contains(t, "XRC_DIV(") || x_contains(t, "XRC_IDIV(")) {rd |= 1 | 4; wr |= 1 | 4}
	return
}

x_sync_count :: proc(t, w: string) -> int {return strings.count(t, w)}

// x_sync_plan's look at an instruction's C in one pass (what the strings.count / strings.contains calls there found:
// a third of the translation's time when it was those): its calls and returns, and whether something in it makes it
// opaque. pre: it has "XRC_INL_PREEMPT() goto" (the caller then takes the slow way, which edits the text first)
x_sync_classify :: proc(t: string) -> (ncall, nret: int, opaque, pre: bool) {
	for q := 0; q < len(t); q += 1 {
		r := t[q:]
		switch t[q] {
		case 'X':
			if len(r) < 4 || (r[1] != 'C' && r[1] != 'R') {continue}
			if strings.has_prefix(r, "XCALL") || strings.has_prefix(r, "XC_(") || strings.has_prefix(r, "XCD_(") ||
			   strings.has_prefix(r, "XCDK_(") || strings.has_prefix(r, "XCRDK_(") {ncall += 1}
			else if strings.has_prefix(r, "XRC_") {
				r4 := r[4:]
				if strings.has_prefix(r4, "RETURN") {nret += 1}
				else if strings.has_prefix(r4, "INL_") {
					opaque = true
					if strings.has_prefix(r4, "INL_PREEMPT() goto") {pre = true}
				} else if strings.has_prefix(r4, "SPILL") || strings.has_prefix(r4, "FILL") {opaque = true}
			}
		case '/': if len(r) > 3 && r[3] == 'i' && strings.has_prefix(r, "/* inlined") {opaque = true}
		case 'x': if len(r) > 2 && r[1] == '_' && r[2] == 'd' && strings.has_prefix(r, "x_dv_") {opaque = true}
		case '_': if len(r) > 2 && r[1] == 'a' && r[2] == ' ' && strings.has_prefix(r, "_a != _b") {opaque = true}
		case 'c': if q + 3 < len(t) && t[q + 1] == '-' && t[q + 2] == '>' && t[q + 3] == 'e' {opaque = true}
		}
	}
	return
}

// (2026-12-11) an instruction whose C holds an inlined body that is no sync point: the body makes no call and no return
// of its own, its returns are unchecked (XRC_INL_RET(n, 0x0u, ..): the check's slow path, which stores every local, is
// not compiled), and nothing else in it is opaque (no c-> register, spill, fill or devirtualized call). Then the plan
// treats it as any other instruction -- reading the registers its C names, writing the ones it assigns, killing none
// (a union over the body's paths: conservative) -- where it used to make every register live before it and dirty
// after it (full syncs at the calls and the return around every inlined site; measured with tools/xmb: inlined leaves
// were slower than calls in the functions that had them, the trimmed syncs lost).
x_sync_inl_ok :: proc(t: string) -> bool {
	if !x_sync_inl || !strings.contains(t, "/* inlined") {return false}
	for q := 0; q < len(t); {
		i := strings.index(t[q:], "XRC_INL_")
		if i < 0 {break}
		r := t[q + i:]
		if !strings.has_prefix(r, "XRC_INL_RET(") {return false}
		cm := strings.index_byte(r, ',')
		if cm < 0 || !strings.has_prefix(r[cm + 1:], " 0x0u,") {return false}
		q += i + 8
	}
	u, _ := x_replace_all(t, "/* inlined", "/* inl", context.temp_allocator)
	u, _ = x_replace_all(u, "XRC_INL_RET(", "XRC_IRET(", context.temp_allocator)
	ncall, nret, opq, _ := x_sync_classify(u)
	return ncall == 0 && nret == 0 && !opq
}

// the end of the macro call starting at `at` (its name): past the ')' matching its '(' and the ';' after
x_sync_macro_end :: proc(t: string, at: int) -> (int, bool) {
	o := strings.index_byte(t[at:], '(')
	if o < 0 {return 0, false}
	d := 0
	for q := at + o; q < len(t); q += 1 {
		if t[q] == '(' {d += 1} else if t[q] == ')' {
			d -= 1
			if d == 0 {
				e := q + 1
				if e < len(t) && t[e] == ';' {e += 1}
				return e, true
			}
		}
	}
	return 0, false
}

// the callee-saved registers an XCALL*DK keeps (its last argument: the ones it may change, bits ebx esi edi ebp)
x_sync_kept :: proc(t: string, at, end: int) -> u8 {
	name_end := at + strings.index_byte(t[at:], '(')
	name := t[at:name_end]
	if !strings.has_suffix(name, "DK") {return 0}
	cl := strings.last_index_byte(t[at:end], ')')
	cm := strings.last_index_byte(t[at:at + cl], ',')
	if cl < 0 || cm < 0 {return 0}
	v, ok := strconv.parse_int(strings.trim_space(t[at + cm + 1:at + cl]))
	if !ok {return 0}
	m := u8(v)
	kept: u8 = 0
	if m & 1 == 0 {kept |= 8}     // ebx
	if m & 2 == 0 {kept |= 0x20}  // esi
	if m & 4 == 0 {kept |= 0x40}  // edi
	if m & 8 == 0 {kept |= 0x10}  // ebp
	return kept
}

X_Sync_Kind :: enum u8 {Plain, Opaque, Call, Ret}

// (the switches, looked up once: before the translation threads start)
x_sync_init :: proc() {
	if x_sync_on >= 0 {return}
	x_sync_on = os.get_env("XRC_SYNC_TRIM", context.temp_allocator) == "0" ? 0 : 1
	x_sync_inl = os.get_env("XRC_SYNC_INL", context.temp_allocator) == "1" // (2026-12-12: off by default again -- see xrc.odin x_ipl_leafmax; XRC_SYNC_INL=1 on)
	// XRC_SYNC_RANGE=lo-hi (hex): only the functions starting there (bisecting a wrong trim)
	x_sync_hi = 0xffffffff
	if v := os.get_env("XRC_SYNC_RANGE", context.temp_allocator); v != "" {
		if d := strings.index_byte(v, '-'); d > 0 {
			lo, ok1 := strconv.parse_uint(v[:d], 16)
			hi, ok2 := strconv.parse_uint(v[d + 1:], 16)
			if ok1 && ok2 {x_sync_lo, x_sync_hi = u32(lo), u32(hi)}
		}
	}
}

x_sync_plan :: proc(xl: ^Xlat, ins: []Rx_Ins, spans: [][2]int, entry: u32) {
	x_sync_init()
	if x_sync_on == 0 {return}
	if entry < x_sync_lo || entry > x_sync_hi {return}
	n := len(ins)
	if n == 0 || len(spans) != n {return}
	ta := context.temp_allocator
	buf := string(xl.b.buf[:])
	kind := make([]X_Sync_Kind, n, ta)
	rd := make([]u8, n, ta)     // Plain: the reads; Call / Ret: before the macro
	wr := make([]u8, n, ta)     // Plain: the writes; Call / Ret: before the macro
	rd2 := make([]u8, n, ta)    // Call: after the macro
	wr2 := make([]u8, n, ta)
	kill := make([]u8, n, ta)
	kept := make([]u8, n, ta)
	mat := make([]int, n, ta)   // Call / Ret: where the macro starts, and ends
	mend := make([]int, n, ta)
	rk := make([]bool, n, ta)    // Call: an XCALLRDK (eax is its result: in the local, not in XCtx -- dirty after it)
	idx := make(map[u32]i32, n, ta)
	for &i, k in ins {idx[i.addr] = i32(k)}

	for &i, k in ins {
		t := buf[spans[k][0]:spans[k][1]]
		ncall, nret, opq, pre := x_sync_classify(t)
		if pre {
			// (a back edge's XRC_INL_PREEMPT is no sync point: it stores every local only on its rare path, where a stale one is
			// harmless -- a register whose local is stale is one this function does not read again -- and loads nothing)
			t, _ = x_replace_all(t, "XRC_INL_PREEMPT() ", "", context.temp_allocator)
			ncall, nret, opq, _ = x_sync_classify(t)
		}
		if (ncall + nret > 1 || opq) && !(ncall + nret == 0 && x_sync_inl_ok(t)) {
			kind[k] = .Opaque
			continue
		}
		if ncall + nret == 1 {
			// (only an instruction's own call or ret, which are unconditional: anything else keeps the full sync)
			if (ncall == 1 && i.inst.mnemonic != .CALL) || (nret == 1 && i.inst.mnemonic != .RET) {kind[k] = .Opaque; continue}
			at := ncall == 1 ? x_index(t, "XCALL") : x_index(t, "XRC_RETURN")
			if at < 0 {kind[k] = .Opaque; continue}
			e, ok := x_sync_macro_end(t, at)
			if !ok {kind[k] = .Opaque; continue}
			kind[k] = ncall == 1 ? .Call : .Ret
			if ncall == 1 && strings.has_prefix(t[at:], "XCALLRDK(") {rk[k] = true}
			mat[k], mend[k] = at, e
			rd[k], wr[k] = x_sync_scan(t[:at])
			// (the macro's own arguments are read before its stores: XCALL(r_esi) -- the target)
			ra, wa := x_sync_scan(t[at:e])
			rd[k] |= ra
			wr[k] |= wa
			rd2[k], wr2[k] = x_sync_scan(t[e:])
			if nret == 1 && xl.dabi {rd[k] |= 1} // (an xd_ function returns its eax local)
			if rk[k] {rd[k] |= 6} // (XCALLRDK passes the ecx and edx locals: they must be right there)
			if ncall == 1 {kept[k] = x_sync_kept(t, at, e)}
			continue
		}
		rd[k], wr[k] = x_sync_scan(t)
		m := i.inst.mnemonic
		if (m == .MOV || m == .MOVZX || m == .MOVSX || m == .LEA || m == .POP) && i.inst.operand_count >= 1 && i.inst.ops[0].kind == .REGISTER &&
		   x86.reg_class(i.inst.ops[0].reg) == x86.REG_GPR32 {
			kill[k] = x_sync_bit(int(x86.reg_hw(i.inst.ops[0].reg))) & wr[k]
		}
	}

	x_tph_add(8)
	// edges: each instruction's C falls into the next one's (more edges than the code has is only conservative), and
	// its gotos to the instructions' labels
	succ := make([dynamic][2]i32, 0, 2 * n, ta)
	for k in 0 ..< n {
		if k + 1 < n {append(&succ, [2]i32{i32(k), i32(k + 1)})}
		t := buf[spans[k][0]:spans[k][1]]
		for q := 0; q + 15 <= len(t); q += 1 {
			if t[q] != 'g' || !strings.has_prefix(t[q:], "goto L_") {continue}
			h := t[q + 7:q + 15]
			if q + 15 < len(t) && x_sync_idc(t[q + 15]) {continue} // (an inlined body's own label: L_xxxxxxxx_site)
			v, ok := strconv.parse_uint(h, 16)
			if !ok {continue}
			if j, okj := idx[u32(v)]; okj {append(&succ, [2]i32{i32(k), j})}
		}
	}
	ent := i32(0)
	if j, ok := idx[entry]; ok {ent = j}
	// (the edges as lists per instruction, its predecessors and its successors: the dataflow below visits the
	// instructions in order and takes each one's inputs as they are now -- a fixed point in a few rounds (one more than
	// the loops nest), where a round that updated the edges in a pass of their own moved facts one instruction a round
	// (quadratic: half the translation's time))
	pc := make([]i32, n + 1, ta)
	sc := make([]i32, n + 1, ta)
	for e in succ {pc[e[1] + 1] += 1; sc[e[0] + 1] += 1}
	for k in 0 ..< n {pc[k + 1] += pc[k]; sc[k + 1] += sc[k]}
	pl := make([]i32, len(succ), ta)
	sl := make([]i32, len(succ), ta)
	{
		pf := make([]i32, n, ta)
		sf := make([]i32, n, ta)
		for e in succ {
			pl[pc[e[1]] + pf[e[1]]] = e[0]; pf[e[1]] += 1
			sl[sc[e[0]] + sf[e[0]]] = e[1]; sf[e[0]] += 1
		}
	}

	x_tph_add(9)
	// dirty: forward
	din := make([]u8, n, ta)
	dout := make([]u8, n, ta)
	// (an xd_ function gets ecx and edx in arguments: their locals are not in XCtx at its entry -- dirty there)
	XD_P :: u8(6)
	if xl.dabi {din[ent] = XD_P}
	for changed := true; changed; {
		changed = false
		for k in 0 ..< n {
			iv := din[k]
			for q in pc[k] ..< pc[k + 1] {iv |= dout[pl[q]]}
			din[k] = iv
			o: u8
			switch kind[k] {
			case .Plain: o = iv | wr[k]
			case .Opaque: o = X_SYNC_ALL
			case .Call: o = wr2[k] | (rk[k] ? 1 : 0)
			case .Ret: o = X_SYNC_ALL
			}
			if o != dout[k] {dout[k] = o; changed = true}
		}
	}
	// (otherwise the entry's dirty set is empty: the locals are loaded from XCtx -- every din starts so)
	// an xd_ function's ecx / edx that its own code never writes (on any way to a return) are not stored there: XCtx
	// already has them wherever its caller reads them back (XCALLRDK stores them first then, and the wrapper passes
	// XCtx's) -- may-written, forward
	mw := make([]u8, n, ta)
	mwo := make([]u8, n, ta)
	if xl.dabi {
		for changed := true; changed; {
			changed = false
			for k in 0 ..< n {
				iv := mw[k]
				for q in pc[k] ..< pc[k + 1] {iv |= mwo[pl[q]]}
				mw[k] = iv
				o: u8
				switch kind[k] {
				case .Plain: o = iv | wr[k]
				case .Opaque: o = X_SYNC_ALL
				case .Call: o = iv | wr[k] | wr2[k]
				case .Ret: o = iv | wr[k]
				}
				if o != mwo[k] {mwo[k] = o; changed = true}
			}
		}
	}

	// live: backward
	lin := make([]u8, n, ta)
	lout := make([]u8, n, ta)
	sm := make([]u8, n, ta)
	fm := make([]u8, n, ta)
	for changed := true; changed; {
		changed = false
		for k := n - 1; k >= 0; k -= 1 {
			ov := lout[k]
			for q in sc[k] ..< sc[k + 1] {ov |= lin[sl[q]]}
			lout[k] = ov
			v: u8
			switch kind[k] {
			case .Plain: v = rd[k] | (lout[k] &~ kill[k])
			case .Opaque: v = X_SYNC_ALL
			case .Call:
				sm[k] = din[k] | wr[k]
				fm[k] = rd2[k] | lout[k]
				v = rd[k] | sm[k] | (fm[k] & kept[k])
			case .Ret:
				sm[k] = din[k] | wr[k]
				// (an xd_ function stores ecx / edx at its returns like any dirty register: XCtx has them after XCALLRDK, which
				// does not store them -- the game relies on registers a callee keeps, also caller-saved ones: whole-program
				// code generation; leaving a passed register unstored crashed 11-23)
				v = rd[k] | sm[k]
			}
			if v != lin[k] {lin[k] = v; changed = true}
		}
	}

	x_tph_add(10)
	// the masks into the C
	any := false
	for k in 0 ..< n {if (kind[k] == .Call && (sm[k] != X_SYNC_ALL || fm[k] != X_SYNC_ALL)) || (kind[k] == .Ret && sm[k] != X_SYNC_ALL) {any = true; break}}
	if !any {return}
	nb := strings.builder_make(0, len(buf) + 64 * n)
	strings.write_string(&nb, buf[:spans[0][0]])
	for k in 0 ..< n {
		t := buf[spans[k][0]:spans[k][1]]
		if kind[k] != .Call && kind[k] != .Ret {strings.write_string(&nb, t); continue}
		f := kind[k] == .Call ? fm[k] : X_SYNC_ALL
		intrinsics.atomic_add(&x_sync_sites, 1)
		intrinsics.atomic_add(&x_sync_st_all, 7)
		intrinsics.atomic_add(&x_sync_st_saved, 7 - int(intrinsics.count_ones(sm[k] & X_SYNC_ALL)))
		if kind[k] == .Call {
			intrinsics.atomic_add(&x_sync_ld_all, int(intrinsics.count_ones(X_SYNC_ALL &~ kept[k])))
			intrinsics.atomic_add(&x_sync_ld_saved, int(intrinsics.count_ones(X_SYNC_ALL &~ kept[k] &~ f)))
		}
		strings.write_string(&nb, t[:mat[k]])
		fmt.sbprintf(&nb, "{{ enum {{ x_sm_ = 0x%x, x_fm_ = 0x%x }}; ", sm[k], f)
		strings.write_string(&nb, t[mat[k]:mend[k]])
		strings.write_string(&nb, " }")
		strings.write_string(&nb, t[mend[k]:])
	}
	strings.write_string(&nb, buf[spans[n - 1][1]:])
	strings.builder_destroy(&xl.b)
	xl.b = nb
}
