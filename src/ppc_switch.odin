package xrc

import "core:fmt"

// PowerPC jump tables: the targets of a `bctr` that a switch reaches, found by running the code before it for every
// index its bound allows (XRC_PPC_TABLES=0: never, every instruction of the function a possible target as before).
//
// The bound: a `cmplwi / cmpldi crN, rI, N` shortly before the bctr, then a conditional branch away on rI > N (bgt) or
// rI >= N (bge) -- the default case. The code from a few instructions before that compare to the bctr is then evaluated
// (a small interpreter: the integer ALU, the rotates, the loads from the image; any other instruction, branch or
// unknown input gives up) with rI = 0..N: CTR's value each time is a target. MSVC's absolute tables (lis / addi,
// rlwinm, lwzx, mtctr), its byte / halfword offset tables (lbzx / lhzx, scaled and added to a base), clang's relative
// ones (TOC load, lwax, add) all come out of the same run. Every target must be inside the function; otherwise the old
// way is kept.

ppc_tables_on := true
ppc_tables_debug := false // XRC_PPC_TABLES=debug: why a switch was not decoded (stdout)

@(private = "file")
nope :: proc(a: u32, why: string, args: ..any) -> ([]u32, bool) {
	if ppc_tables_debug {fmt.printf("xrc: switch at %08x not decoded: ", a); fmt.printf(why, ..args); fmt.println()}
	return nil, false
}

@(private = "file")
Ev :: struct {
	r:     [32]u64,
	known: u32,
	ctr:   u64,
	ctr_k: bool,
	lr:    u64, // (bcl 20,31,$+4 then mflr: 32-bit PIC code's own address)
	lr_k:  bool,
}

@(private = "file")
ev_get :: proc(e: ^Ev, n: u32) -> (u64, bool) {return e.r[n], e.known & (1 << n) != 0}
@(private = "file")
ev_set :: proc(e: ^Ev, n: u32, v: u64, k: bool) {
	// (ELF: r2 is the TOC whatever the prologue computes it from -- the ABI's; the entry's r12 is not known here)
	if n == 2 && ppc_toc != 0 {e.r[2] = u64(ppc_toc); e.known |= 4; return}
	e.r[n] = ppc_elf64 ? v : u64(u32(v))
	if k {e.known |= 1 << n} else {e.known &~= 1 << n}
}

@(private = "file")
ev_load :: proc(ea: u64, size: int, signed: bool) -> (u64, bool) {
	b := exe_read(u32(ea), size)
	if len(b) < size {return 0, false}
	switch size {
	case 1: return signed ? u64(i64(i8(b[0]))) : u64(b[0]), true
	case 2: v := u16be(b, 0); return signed ? u64(i64(i16(v))) : u64(v), true
	case 4: v := u32be(b, 0); return signed ? u64(i64(i32(v))) : u64(v), true
	case 8: return u64be(b, 0), true
	}
	return 0, false
}

// one instruction: false if it is not one the interpreter knows (a give-up)
@(private = "file")
ev_ins :: proc(e: ^Ev, w: u32, p: u32) -> bool {
	if w == 0x429f0005 {e.lr, e.lr_k = u64(p + 4), true; return true} // bcl 20,31,$+4
	op := w >> 26
	rt, ra, rb := (w >> 21) & 31, (w >> 16) & 31, (w >> 11) & 31
	simm := u64(i64(i16(w & 0xffff)))
	uimm := u64(w & 0xffff)
	base :: proc(e: ^Ev, ra: u32) -> (u64, bool) {if ra == 0 {return 0, true}; return ev_get(e, ra)}
	switch op {
	case 10, 11: // compares: no register written
	case 7: v, k := ev_get(e, ra); ev_set(e, rt, v * simm, k)
	case 14: v, k := base(e, ra); ev_set(e, rt, v + simm, k)
	case 15: v, k := base(e, ra); ev_set(e, rt, v + (simm << 16), k)
	case 24: v, k := ev_get(e, rt); ev_set(e, ra, v | uimm, k)
	case 25: v, k := ev_get(e, rt); ev_set(e, ra, v | (uimm << 16), k)
	case 26: v, k := ev_get(e, rt); ev_set(e, ra, v ~ uimm, k)
	case 28: v, k := ev_get(e, rt); ev_set(e, ra, v & uimm, k)
	case 21: // rlwinm
		v, k := ev_get(e, rt)
		sh, mb, me := rb, (w >> 6) & 31, (w >> 1) & 31
		x := u32(v)
		rot := sh == 0 ? x : (x << sh) | (x >> (32 - sh))
		m := ppc_mask64(mb + 32, me + 32)
		ev_set(e, ra, m >> 32 == 0 ? u64(rot) & m : (u64(rot) * 0x100000001) & m, k)
	case 30: // rldicl / rldicr
		v, k := ev_get(e, rt)
		sh := ((w >> 11) & 31) | ((w & 2) << 4)
		mbe := ((w >> 6) & 31) | (w & 0x20)
		rot := sh == 0 ? v : (v << sh) | (v >> (64 - sh))
		switch (w >> 2) & 7 {
		case 0: ev_set(e, ra, rot & ppc_mask64(mbe, 63), k)
		case 1: ev_set(e, ra, rot & ppc_mask64(0, mbe), k)
		case 2: ev_set(e, ra, rot & ppc_mask64(mbe, 63 - sh), k) // rldic
		case: return false
		}
	case 32, 34, 40, 42: // lwz lbz lhz lha
		a, k := base(e, ra)
		v, ok := ev_load(a + simm, op == 32 ? 4 : op == 34 ? 1 : 2, op == 42)
		ev_set(e, rt, v, k && ok)
	case 58: // ld / lwa
		if w & 3 == 1 || w & 3 == 3 {return false}
		a, k := base(e, ra)
		v, ok := ev_load(a + u64(i64(i16(w & 0xfffc))), w & 3 == 2 ? 4 : 8, w & 3 == 2)
		ev_set(e, rt, v, k && ok)
	case 31:
		xo := (w >> 1) & 0x3ff
		x, kx := ev_get(e, ra)
		y, ky := ev_get(e, rb)
		bx, kbx := base(e, ra)
		switch xo {
		case 266: ev_set(e, rt, x + y, kx && ky)
		case 40: ev_set(e, rt, y - x, kx && ky)
		case 235: ev_set(e, rt, u64(i64(i32(x)) * i64(i32(y))), kx && ky)
		case 444: s, ks := ev_get(e, rt); ev_set(e, ra, s | y, ks && ky)
		case 28: s, ks := ev_get(e, rt); ev_set(e, ra, s & y, ks && ky)
		case 986: s, ks := ev_get(e, rt); ev_set(e, ra, u64(i64(i32(s))), ks)
		case 24: s, ks := ev_get(e, rt); ev_set(e, ra, y & 32 != 0 ? 0 : u64(u32(s) << (y & 31)), ks && ky) // slw
		case 23, 341, 279, 343, 87, 21: // lwzx lwax lhzx lhax lbzx ldx
			size := xo == 23 || xo == 341 ? 4 : xo == 279 || xo == 343 ? 2 : xo == 87 ? 1 : 8
			v, ok := ev_load(bx + y, size, xo == 341 || xo == 343)
			ev_set(e, rt, v, kbx && ky && ok)
		case 339: // mfspr: LR only
			spr := ((w >> 16) & 31) | ((w >> 11) & 31) << 5
			if spr != 8 {return false}
			ev_set(e, rt, e.lr, e.lr_k)
		case 467: // mtspr: CTR only
			spr := ((w >> 16) & 31) | ((w >> 11) & 31) << 5
			if spr != 9 {return false}
			e.ctr, e.ctr_k = ev_get(e, rt)
		case: return false
		}
	case: return false
	}
	return true
}

// the targets of the bctr at `a` in the function lo..hi (sorted, unique)
ppc_jump_table :: proc(a, lo, hi: u32) -> ([]u32, bool) {
	if !ppc_tables_on {return nil, false}
	// the bound: the branch to the default (bc on CRn's GT, taken if true; or on LT, taken if false), then its compare
	bc_at, cmp_at: u32
	rI, n: u32
	limit: u32
	found := false
	for k in u32(1) ..= 24 {
		if a < lo + 4 * k {break}
		p := a - 4 * k
		w, _ := ppc_word(p)
		op := w >> 26
		if bc_at == 0 {
			if op == 16 && w & 1 == 0 {
				bo, bi := (w >> 21) & 31, (w >> 16) & 31
				if bo == 12 && bi & 3 == 1 {bc_at = p; limit = 0} else if bo == 4 && bi & 3 == 0 {bc_at = p; limit = 1} else {return nope(a, "bc %08x at %08x is not a bound", w, p)}
				continue
			}
			if op == 16 || op == 18 || op == 19 {return ppc_jump_table_rel(a, lo, hi, 0, fmt.tprintf("a branch at %08x before any bound", p))}
			continue
		}
		// the compare writing that CR field
		bw, _ := ppc_word(bc_at)
		bf := ((bw >> 16) & 31) >> 2
		if op == 10 && (w >> 23) & 7 == bf {
			cmp_at, rI, n = p, (w >> 16) & 31, w & 0xffff
			found = true
			break
		}
		if op == 16 || op == 18 || op == 19 {return ppc_jump_table_rel(a, lo, hi, 0, fmt.tprintf("a branch at %08x before the compare", p))}
	}
	if !found || n == 0 || n > 4096 {return ppc_jump_table_rel(a, lo, hi, 0, fmt.tprintf("no bound (found %v, n %d)", found, n))}
	if limit == 1 {n -= 1} // (bge: the index below N)
	// the prefix (back to a branch, at most 12 instructions) and the window (the compare to the bctr, without the bc)
	start := cmp_at
	for k in u32(1) ..= 16 {
		if cmp_at < lo + 4 * k {break}
		w, _ := ppc_word(cmp_at - 4 * k)
		op := w >> 26
		if (op == 16 && w != 0x429f0005) || op == 18 || op == 19 {break}
		start = cmp_at - 4 * k
	}
	targets := make(map[u32]bool, context.temp_allocator)
	for i in u32(0) ..= n {
		e: Ev
		if ppc_toc != 0 {ev_set(&e, 2, u64(ppc_toc), true)}
		for p := start; p < a; p += 4 {
			if p == bc_at {continue}
			w, _ := ppc_word(p)
			if p == cmp_at {
				ev_set(&e, rI, u64(i), true)
				continue
			}
			okev := ev_ins(&e, w, p)
			if ppc_tables_debug && i == 0 {fmt.printf("  %08x %08x ok %v known %08x r2 %x r5 %x r6 %x ctr %x/%v\n", p, w, okev, e.known, e.r[2], e.r[5], e.r[6], e.ctr, e.ctr_k)}
			if !okev {
				if p < cmp_at {e.known = 0; ev_set(&e, 2, 0, false); continue} // (the prefix: what it wrote unknown)
				ev_unknown(&e, w) // (a store, an FP op ...: the registers it may write unknown; CTR's check below decides)
			}
		}
		if !e.ctr_k {return ppc_jump_table_rel(a, lo, hi, n + 1, fmt.tprintf("CTR unknown (index %d)", i))}
		t := u32(e.ctr)
		if t < lo || t >= hi || t & 3 != 0 {return nope(a, "target %08x outside %08x..%08x (index %d)", t, lo, hi, i)}
		targets[t] = true
	}
	out := make([dynamic]u32)
	for t in targets {append(&out, t)}
	slice_sort_u32(out[:])
	return out[:], true
}

// an instruction the interpreter does not run: what it may write unknown (rD / rA; lmw: rD..r31)
@(private = "file")
ev_unknown :: proc(e: ^Ev, w: u32) {
	rt, ra := (w >> 21) & 31, (w >> 16) & 31
	if w >> 26 == 46 {for r in rt ..< 32 {ev_set(e, r, 0, false)}; return}
	ev_set(e, rt, 0, false)
	ev_set(e, ra, 0, false)
}

// the relative-table idiom without a usable bound or index (the bound's compare on a copy of the index, before a call,
// or in another block): lwzx/lwax rT, rI, rB [extsw rT] add rT, rT, rB mtctr rT bctr, with rB a known constant (lis /
// addi). Its entries are offsets from rB: `count` of them (the bound's, 0: not known -- a table right after the bctr
// then ends where the first target after it begins; one elsewhere at the first entry that leaves the function)
@(private = "file")
ppc_jump_table_rel :: proc(a, lo, hi, count: u32, why: string) -> ([]u32, bool) {
	if a < lo + 16 {return nope(a, "%s", why)}
	w1, _ := ppc_word(a - 4)
	if w1 & 0xfc1fffff != 0x7c0903a6 {return nope(a, "%s; no mtctr before the bctr", why)}
	rT := (w1 >> 21) & 31
	p := a - 8
	w2, _ := ppc_word(p)
	if w2 >> 26 != 31 || (w2 >> 1) & 0x1ff != 266 || (w2 >> 21) & 31 != rT {return nope(a, "%s; no add before the mtctr", why)}
	x, y := (w2 >> 16) & 31, (w2 >> 11) & 31
	p -= 4
	w3, _ := ppc_word(p)
	if w3 >> 26 == 31 && (w3 >> 1) & 0x3ff == 986 && (w3 >> 21) & 31 == rT && (w3 >> 16) & 31 == rT {p -= 4; w3, _ = ppc_word(p)} // extsw
	xo := (w3 >> 1) & 0x3ff
	if w3 >> 26 != 31 || (xo != 23 && xo != 341) || (w3 >> 21) & 31 != rT {return nope(a, "%s; no lwzx before the add", why)}
	la, lb := (w3 >> 16) & 31, (w3 >> 11) & 31
	rB: u32
	switch {
	case (x == rT && (y == la || y == lb)): rB = y
	case (y == rT && (x == la || x == lb)): rB = x
	case: return nope(a, "%s; the add's base is not the load's", why)
	}
	// rB's value: the instructions before the load (back to a branch, at most 16), run with everything else unknown
	start := p
	for k in u32(1) ..= 16 {
		if p < lo + 4 * k {break}
		w, _ := ppc_word(p - 4 * k)
		op := w >> 26
		if (op == 16 && w != 0x429f0005) || op == 18 || op == 19 {break}
		start = p - 4 * k
	}
	e: Ev
	if ppc_toc != 0 {ev_set(&e, 2, u64(ppc_toc), true)}
	for q := start; q < p; q += 4 {
		w, _ := ppc_word(q)
		if !ev_ins(&e, w, q) {ev_unknown(&e, w)}
	}
	bv, bk := ev_get(&e, rB)
	if !bk {return nope(a, "%s; the table's base r%d is not known", why, rB)}
	base := u32(bv)
	inline := base == a + 4
	targets := make(map[u32]bool, context.temp_allocator)
	first_after := hi // (the first target after the table: an inline table ends there)
	n := count != 0 ? count : 1024
	for i in u32(0) ..< n {
		at := base + 4 * i
		if count == 0 && inline && at >= first_after {break}
		b := exe_read(at, 4)
		if len(b) < 4 {if count != 0 || i == 0 {return nope(a, "%s; the table at %08x cannot be read", why, base)}; break}
		t := u32(i64(base) + i64(i32(u32be(b, 0))))
		if t < lo || t >= hi || t & 3 != 0 {
			if count != 0 || i == 0 {return nope(a, "%s; entry %d of the table at %08x goes to %08x, outside %08x..%08x", why, i, base, t, lo, hi)}
			break
		}
		if inline && t >= at + 4 && t < first_after {first_after = t}
		targets[t] = true
	}
	if count == 0 && !inline {return nope(a, "%s; a table at %08x away from the bctr, without a bound", why, base)}
	out := make([dynamic]u32)
	for t in targets {append(&out, t)}
	slice_sort_u32(out[:])
	if ppc_tables_debug {fmt.printf("xrc: switch at %08x decoded as a relative table at %08x: %d targets (%s)\n", a, base, len(out), why)}
	return out[:], true
}

@(private = "file")
slice_sort_u32 :: proc(s: []u32) {
	for i in 1 ..< len(s) {
		v := s[i]
		j := i - 1
		for j >= 0 && s[j] > v {s[j + 1] = s[j]; j -= 1}
		s[j + 1] = v
	}
}
