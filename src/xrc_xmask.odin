package xrc

import "core:fmt"
import "core:os"
import "core:strings"

// Per-call-site xmm sync (XRC_XMASK; the globals and the reasoning: x_xm_on in xrc.odin; xrc.h XCALLM*S).
//
// A function that uses SSE keeps the guest xmm registers it names in locals (X[k]) and, around every direct call,
// stored all of them to c->x and loaded them all back (XRC_XOUT_ / XRC_XIN_). The callee can only touch the c->x
// registers its own text names (X[k] at its entry and returns, XI[k] of the functions inlined into it, c->x[k]
// itself) or those of what it calls in turn: everything else the caller keeps in the local is unchanged across the
// call, so the store and the load of it can go. The masks are per function, transitively over the direct calls; a
// function that calls anything else (the dispatcher, indirect calls, an override not listed as xmm-free, a target
// that is not a translation) is 0xff -- unknown, every register as before.

// the direct call macros (as x_translate writes them, before the xmm renaming) and the index of their fn argument
X_XM_DIRECT :: [?]struct {name: string, fn_arg: int} {
	{"XCALLD(", 1}, {"XCALLXD(", 3}, {"XCALLDK(", 1}, {"XCALLXDK(", 3}, {"XCALLRDK(", 1},
	{"XCD_(", 1}, {"XCDK_(", 1}, {"XCRDK_(", 1}, // (the loop-local copies, xrc.odin x_copy: XCALLD... renamed)
}
// the calls through the dispatcher (any target: unknown)
X_XM_DISPATCH :: [?]string{"XCALL(", "XCALLX(", "XC_("}

x_xm_init :: proc(ir: bool) {
	x_xm_on = !ir && os.get_env("XRC_XMASK", context.temp_allocator) != "0"
	if !x_xm_on {return}
	x_xm_abi = os.get_env("XRC_XMASK_ABI", context.temp_allocator) == "1"
	if x_xm_abi {fmt.printf("xrc: XRC_XMASK_ABI: calls to computed targets move no xmm register\n")}
	hf := table_path("xmm_free.txt")
	if hf != "" && os.exists(hf) {
		if txt, ok := read_text(hf); ok {
			for line in strings.split_lines_iterator(&txt) {
				t := strings.trim_space(line)
				if i := strings.index_byte(t, '#'); i >= 0 {t = strings.trim_space(t[:i])}
				// ADDR [MASK]: the registers it reads or writes (hex; none when left out)
				fs := strings.fields(t, context.temp_allocator)
				if len(fs) == 0 {continue}
				ms := len(fs) > 1 ? fs[1] : ""
				if a, okx := hex_u32(fs[0]); okx {
					m: u32 = 0
					if ms != "" {mv, okm := hex_u32(ms); if !okm || mv > 0xff {fmt.printf("xrc: xmm_free.txt: bad mask in %q\n", t); continue}; m = mv}
					x_xm_free[a] = u8(m)
				}
			}
		}
	}
}

// the end of a macro call's arguments: the index of the ')' matching the '(' at body[open]
x_xm_close_paren :: proc(body: string, open: int) -> int {
	depth := 0
	for i := open; i < len(body); i += 1 {
		switch body[i] {
		case '(': depth += 1
		case ')':
			depth -= 1
			if depth == 0 {return i}
		}
	}
	return -1
}

// argument k (0-based, trimmed) of the macro arguments args (commas at depth 0)
x_xm_arg :: proc(args: string, k: int) -> string {
	depth, n, from := 0, 0, 0
	for i := 0; i <= len(args); i += 1 {
		if i == len(args) || (args[i] == ',' && depth == 0) {
			if n == k {return strings.trim_space(args[from:i])}
			n += 1
			from = i + 1
			continue
		}
		switch args[i] {
		case '(': depth += 1
		case ')': depth -= 1
		}
	}
	return ""
}

// XCALL( / XCALLX( at body[open] ('('): whether its target (the first argument) is computed -- not a constant 0x..u
x_xm_computed :: proc(body: string, open: int) -> bool {
	pe := x_xm_close_paren(body, open)
	if pe < 0 {return false}
	t := x_xm_arg(body[open + 1:pe], 0)
	return t != "" && !strings.has_prefix(t, "0x")
}

// a callee name xd_XXXXXXXX / xf_XXXXXXXX / xo_XXXXXXXX: its kind ('d' / 'f' / 'o', 0: something else) and address
x_xm_fn :: proc(fn: string) -> (u8, u32) {
	if len(fn) != 11 || fn[2] != '_' || fn[0] != 'x' {return 0, 0}
	a, ok := hex_u32(fn[3:])
	if !ok {return 0, 0}
	switch fn[1] {
	case 'd', 'f', 'o': return fn[1], a
	}
	return 0, 0
}

// the footprint of a function's body (before the xmm renaming): the registers named, its direct callees, unknowns
x_xm_scan :: proc(xl: ^Xlat, body: string) {
	named: u8 = 0
	for q := 0; q + 3 < len(body); q += 1 {
		ch := body[q]
		if ch == 'X' {
			// X[k] / XI[k]
			if body[q + 1] == '[' && q + 3 < len(body) && body[q + 2] >= '0' && body[q + 2] <= '7' && body[q + 3] == ']' {named |= 1 << (body[q + 2] - '0')}
			if body[q + 1] == 'I' && q + 4 < len(body) && body[q + 2] == '[' && body[q + 3] >= '0' && body[q + 3] <= '7' && body[q + 4] == ']' {named |= 1 << (body[q + 3] - '0')}
			if body[q + 1] != 'C' {continue} // (every name below starts XC)
			for d in X_XM_DISPATCH {
				if !strings.has_prefix(body[q:], d) {continue}
				// (XRC_XMASK_ABI: a computed target's call moves nothing, so it adds nothing to the caller's mask)
				if x_xm_abi && d != "XC_(" && x_xm_computed(body, q + len(d) - 1) {continue}
				xl.xm_unknown = true
			}
			for d in X_XM_DIRECT {
				if !strings.has_prefix(body[q:], d.name) {continue}
				open := q + len(d.name) - 1
				pe := x_xm_close_paren(body, open)
				if pe < 0 {xl.xm_unknown = true; break}
				kind, a := x_xm_fn(x_xm_arg(body[open + 1:pe], d.fn_arg))
				switch kind {
				case 'd', 'f': append(&xl.xm_callees, a)
				case 'o': if m, okf := x_xm_free[a]; okf {named |= m} else {xl.xm_unknown = true}
				case: xl.xm_unknown = true
				}
				break
			}
		} else if ch == 'c' && strings.has_prefix(body[q:], "c->x") {
			// c->x[k]; any other use of c->x (its address taken): unknown
			r := body[q + 4:]
			if len(r) >= 3 && r[0] == '[' && r[1] >= '0' && r[1] <= '7' && r[2] == ']' {named |= 1 << (r[1] - '0')} else if len(r) > 0 && (r[0] == '[' || r[0] == ' ' || r[0] == ')' || r[0] == ',' || r[0] == ';') {xl.xm_unknown = true}
		}
	}
	xl.xm_named = named
}

// the call trees' masks: each translated function's own footprint, or-ed with its callees' until nothing changes
// (a callee that is not a translation, or unknown: 0xff)
x_xm_close :: proc(recs: []X_Fn_Rec) {
	clear(&x_xm)
	for r in recs {if r.ok {x_xm[r.a] = r.xm_unknown ? 0xff : r.xm_named}}
	for rounds := 0; ; rounds += 1 {
		changed := false
		for r in recs {
			if !r.ok {continue}
			m := x_xm[r.a]
			if m == 0xff {continue}
			for cal in r.xm_callees {
				cm, ok := x_xm[cal]
				m |= ok ? cm : 0xff
				if m == 0xff {break}
			}
			if m != x_xm[r.a] {x_xm[r.a] = m; changed = true}
		}
		if !changed {
			n, n_ff, n_0 := 0, 0, 0
			for _, m in x_xm {n += 1; if m == 0xff {n_ff += 1} else if m == 0 {n_0 += 1}}
			fmt.printf("xrc: xmm masks: %d functions, %d touch no xmm register, %d unknown (%d rounds)\n", n, n_0, n_ff, rounds + 1)
			break
		}
	}
}

// a page held back for the masks (x_page_job with x_xm_on): XRC_XM_<addr> -> its mask, then written as usual
x_page_xm_flush :: proc(i: int) {
	j := &x_jobs[i]
	pg := strings.builder_make(0, len(j.text) + len(j.text) / 32 + 64)
	t := j.text
	from := 0
	P :: "XRC_XM_"
	for {
		k := x_index(t[from:], P)
		if k < 0 {break}
		k += from
		strings.write_string(&pg, t[from:k])
		m: u8 = 0xff
		if k + len(P) + 8 <= len(t) {
			if a, ok := hex_u32(t[k + len(P):k + len(P) + 8]); ok {
				if v, okm := x_xm[a]; okm {m = v}
			}
		}
		fmt.sbprintf(&pg, "0x%02xu", m)
		from = k + len(P) + 8
	}
	strings.write_string(&pg, t[from:])
	delete(j.text)
	j.text = ""
	j.changed, j.line = x_flush_page_rec(x_job_out, j.page, &pg)
	strings.builder_destroy(&pg)
}
