package xrc

// xrc --isa ppc (or an XEX2 / PowerPC PE / big-endian PowerPC ELF given to --exe): the PowerPC driver.
//
//   xrc --exe FILE [--all | --list FILE] --out DIR [--report FILE] [--table FILE]
//
// The functions: the file's own (.pdata, symbols), the entry point, and every direct call's target in the code (bl).
// Each is translated (ppc_emit.odin) into DIR's page files (page_XXXX.c, a 64 KB page of guest addresses each, as x86's;
// the shared x_flush_page_rec writes them), and the table (DIR/xrc_ppc_table.c, or --table): every function by address
// (xrc_ppc_fns, sorted, for the runtime's dispatcher), a stub for each one not translated (xrc_ppc_missing: its reason
// in the report), the imports (xrc_ppc_imports) and the entry point. The report: a line per function, as x86's.

import "core:fmt"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"

ppc_fn_set: map[u32]bool

ppc_is_fn :: proc(a: u32) -> bool {return a in ppc_fn_set}

// a heuristic start's word before it (pw) ends the code before (blr, b, padding); after a bctr only when the start
// itself looks like a function (mflr r12, or a virtual-call thunk's lwz rX, 0(r3)) -- else it is likely a switch's
// case or table
ppc_hooks: map[u32]bool

ppc_after_end :: proc(pw, tw: u32) -> bool {
	if pw == 0 || pw == 0x4e800020 || (pw >> 26 == 18 && pw & 1 == 0) {return true}
	// after bctr only function-like first words (a case label rarely starts so): mflr r12, a load through r3
	// (vcall and member-getter thunks: lwz rX,d(r3)) or a this-adjusting addi r3,r3,d
	if pw == 0x4e800420 {return tw == 0x7d8802a6 || (tw & 0xfc1f0000) == 0x80030000 || (tw & 0xffff0000) == 0x38630000}
	return false
}
// ppc_after_end_at: ppc_after_end plus, after bctr, a 3-word global getter `lis rX,hi; lwz/lfs/addi r3|f1,lo(rX); blr`
ppc_after_end_at :: proc(t: u32) -> bool {
	tw, _ := ppc_word(t)
	pw, _ := ppc_word(t - 4)
	if ppc_after_end(pw, tw) {return true}
	if pw != 0x4e800420 {return false}
	// a vcall thunk: lwz rX,d(rN) (N = an argument register), then only mr / lwz / addi / mtctr, ending in bctr
	if tw >> 26 == 32 && (tw >> 16) & 31 >= 3 && (tw >> 16) & 31 <= 10 {
		for k in u32(1) ..= 10 {
			w, ok := ppc_word(t + 4 * k)
			if !ok {return false}
			if w == 0x4e800420 || (w >> 26 == 18 && w & 1 == 0) {return true}
			op := w >> 26
			is_mr := op == 31 && (w >> 1) & 0x3ff == 444 && (w >> 21) & 31 == (w >> 11) & 31
			is_mtctr := (w & 0xfc1fffff) == 0x7c0903a6
			if !(is_mr || is_mtctr || op == 32 || op == 14) {return false}
		}
		return false
	}
	if tw >> 26 != 15 || (tw >> 16) & 31 != 0 {return false}
	w2, ok2 := ppc_word(t + 4)
	w3, ok3 := ppc_word(t + 8)
	if !ok2 || !ok3 || w3 != 0x4e800020 {return false}
	op2 := w2 >> 26
	return (op2 == 32 || op2 == 48 || op2 == 14) && (w2 >> 21) & 31 <= 3 && (w2 >> 16) & 31 == (tw >> 21) & 31
}

cmd_xrc_ppc :: proc(args: []string) -> int {
	list, out, report, table := "", "", "", ""
	for i := 0; i < len(args); i += 1 {
		switch args[i] {
		case "--list", "--out", "--report", "--table", "--matched":
			if i + 1 >= len(args) {fmt.eprintf("xrc: %s needs a value\n", args[i]); return 2}
		}
		switch args[i] {
		case "--list": i += 1; list = args[i]
		case "--all":
		case "--out": i += 1; out = args[i]
		case "--report": i += 1; report = args[i]
		case "--table": i += 1; table = args[i]
		case "--matched": i += 1 // (x86's; not used here yet)
		case: fmt.eprintf("xrc: unknown option %s (xrc --help)\n", args[i]); return 2
		}
	}
	if EXE_PATH == "" {fmt.eprintln("xrc: --exe FILE is required"); return 2}
	if out == "" {fmt.eprintln("xrc: --out DIR is required"); return 2}
	if !ppc_load(EXE_PATH) {return 2}
	ppc_abi = os.get_env("XRC_PPC_ABI", context.temp_allocator) == "1"
	ppc_leaf_on = os.get_env("XRC_PPC_LEAF", context.temp_allocator) != "0"
	ppc_gleaf_on = os.get_env("XRC_PPC_GLEAF", context.temp_allocator) != "0"
	ppc_dirty_on = os.get_env("XRC_PPC_DIRTY", context.temp_allocator) != "0"
	ppc_restrict = os.get_env("XRC_PPC_RESTRICT", context.temp_allocator) == "1"
	ppc_wsum_on = os.get_env("XRC_PPC_WSUM", context.temp_allocator) != "0"
	ppc_prof = os.get_env("XRC_PPC_PROF", context.temp_allocator) == "1"
	ppc_cover = os.get_env("XRC_PPC_COVER", context.temp_allocator) == "1"
	ppc_count = os.get_env("XRC_PPC_COUNT", context.temp_allocator) == "1"
	ppc_stackbase = os.get_env("XRC_PPC_STACKBASE", context.temp_allocator) == "1"
	ppc_noretcheck = os.get_env("XRC_PPC_NORETCHECK", context.temp_allocator) == "1"
	ppc_stgroup = os.get_env("XRC_PPC_STGROUP", context.temp_allocator) == "1"
	ppc_kfold = os.get_env("XRC_PPC_KFOLD", context.temp_allocator) != "0"
	ppc_nopc = os.get_env("XRC_PPC_NOPC", context.temp_allocator) == "1"
	ppc_lr32 = os.get_env("XRC_PPC_LR32", context.temp_allocator) == "1"
	ppc_sp32 = os.get_env("XRC_PPC_SP32", context.temp_allocator) == "1"
	{
		m := os.get_env("XRC_PPC_MEMREG", context.temp_allocator)
		if m == "1" {m = "rfcv"}
		if strings.contains(m, "r") {ppc_memreg.r = ~u32(0)}
		if strings.contains(m, "f") {ppc_memreg.f = ~u32(0)}
		if strings.contains(m, "c") {ppc_memreg.cr = ~u8(0)}
		if strings.contains(m, "v") {ppc_memreg.v = ~u128(0)}
	}
	ppc_tables_on = os.get_env("XRC_PPC_TABLES", context.temp_allocator) != "0"
	ppc_tables_debug = os.get_env("XRC_PPC_TABLES", context.temp_allocator) == "debug"
	ppc_leaf_cache = make(map[u32]Ppc_Leaf)
	ppc_hooks = make(map[u32]bool)
	for h in strings.split(os.get_env("XRC_PPC_HOOKS", context.temp_allocator), ",", context.temp_allocator) {
		v, ok := strconv.parse_u64_of_base(strings.trim_space(h), 16)
		if ok {ppc_hooks[u32(v)] = true}
	}
	// XRC_PPC_EXTERN=addr,...: functions the runtime provides (pf_<addr>: CRT memcpy / memset done natively); they
	// stay in the function table, are never inlined, and count as changing / reading anything
	ppc_extern = make(map[u32]bool)
	for h in strings.split(os.get_env("XRC_PPC_EXTERN", context.temp_allocator), ",", context.temp_allocator) {
		v, ok := strconv.parse_u64_of_base(strings.trim_space(h), 16)
		if ok {ppc_extern[u32(v)] = true}
	}
	fmt.printf("xrc: %s, code %08x..%08x, entry %08x (PowerPC)\n", exe.what, exe.text_lo, exe.text_hi, exe.entry)

	// the functions
	ppc_fn_set = make(map[u32]bool)
	for a in exe.syms {if a >= exe.text_lo && a < exe.text_hi && a & 3 == 0 {ppc_fn_set[a] = true}}
	if exe.entry != 0 {ppc_fn_set[exe.entry] = true}
	nfound := 0
	for p := exe.text_lo; p + 4 <= exe.text_hi; p += 4 {
		w, ok := ppc_word(p)
		if !ok || w >> 26 != 18 || w & 1 == 0 {continue}
		li := u32(i32(w << 6) >> 6) & ~u32(3)
		t := (w & 2) != 0 ? li : p + li
		if t == p + 4 || t < exe.text_lo || t >= exe.text_hi || t in ppc_fn_set || t in ppc_thunk {continue}
		ppc_fn_set[t] = true
		nfound += 1
	}
	// the strong starts (.pdata, symbols, the entry, direct calls) bound the functions' sizes; the heuristic ones below
	// only add translations (a heuristic start inside a function with no .pdata must not cut it short)
	strong := make([dynamic]u32)
	for a in ppc_fn_set {append(&strong, a)}
	slice.sort(strong[:])
	// functions only data points at (vtables, static-constructor lists, callbacks): an aligned word in a data section
	// that points into code outside every .pdata function's range, right after an unconditional end (blr, bctr, b,
	// padding) -- case labels inside a function are within its range, so are never taken for starts
	ranges := make([dynamic][2]u32)
	for a, sz in exe.syms {if sz > 0 {append(&ranges, [2]u32{a, a + sz})}}
	slice.sort_by(ranges[:], proc(x, y: [2]u32) -> bool {return x[0] < y[0]})
	in_range :: proc(rs: [][2]u32, a: u32) -> bool {
		lo, hi := 0, len(rs)
		for lo < hi {m := (lo + hi) / 2; if rs[m][0] <= a {lo = m + 1} else {hi = m}}
		return lo > 0 && a < rs[lo - 1][1]
	}
	ndata := 0
	// (the PS3: function pointers are .opd descriptors, all already starts -- the heuristics only add junk; =1 forces them)
	if dp := os.get_env("XRC_PPC_DATAPTRS", context.temp_allocator); dp != "0" && (!ppc_ps3 || dp == "1") {
		// two rounds: the second takes vtable slots whose neighbours the first found
		for round in 0 ..< 2 {
		for s in exe.secs {
			if s.chars & Sec_Exec != 0 {continue}
			for p := s.base; p + 4 <= s.base + min(s.vsize, s.rsize); p += 4 {
				b := exe_read(p, 4)
				if len(b) < 4 {break}
				t := u32be(b, 0)
				if t & 3 != 0 || t < exe.text_lo || t >= exe.text_hi || t in ppc_fn_set || t in ppc_thunk {continue}
				if in_range(ranges[:], t) {continue}
				tw, ok := ppc_word(t)
				if !ok || tw == 0 {continue}
				ends := ppc_after_end_at(t)
				if !ends {
					// a vtable slot: right after an unconditional end, next to a word pointing at a known function
					// (jump-table entries sit next to case labels, which are never starts)
					pw, _ := ppc_word(t - 4)
					if !(pw == 0 || pw == 0x4e800020 || pw == 0x4e800420 || (pw >> 26 == 18 && pw & 1 == 0)) {continue}
					nb := false
					for q in ([2]u32{p - 4, p + 4}) {
						bb := exe_read(q, 4)
						if len(bb) == 4 {v := u32be(bb, 0); if v != t && v in ppc_fn_set {nb = true}}
					}
					if !nb {continue}
				}
				ppc_fn_set[t] = true
				ndata += 1
			}
		}
		}
		// addresses the code builds (lis rX, hi then addi / ori rY, rX, lo within a few instructions): callbacks
		{
			hi_val: [32]u32
			hi_at: [32]u32
			for p := exe.text_lo; p + 4 <= exe.text_hi; p += 4 {
				w, ok := ppc_word(p)
				if !ok {continue}
				op := w >> 26
				rd, ra := (w >> 21) & 31, (w >> 16) & 31
				if op == 15 && ra == 0 {hi_val[rd] = w << 16; hi_at[rd] = p; continue} // lis
				if (op == 14 || op == 24) && ra != 0 && hi_at[ra] != 0 && p - hi_at[ra] <= 32 {
					t := op == 14 ? hi_val[ra] + u32(i32(i16(u16(w & 0xffff)))) : hi_val[ra] | (w & 0xffff)
					if !(t & 3 != 0 || t < exe.text_lo || t >= exe.text_hi || t in ppc_fn_set || t in ppc_thunk || in_range(ranges[:], t)) {
						tw, _ := ppc_word(t)
						if tw != 0 && ppc_after_end_at(t) {
							ppc_fn_set[t] = true
							ndata += 1
						}
					}
				}
			}
		}
		// the gaps between .pdata functions: code there is functions without unwind data (leaves, thunks); every
		// address after an unconditional end is a (weak) start
		for p := exe.text_lo + 4; p + 4 <= exe.text_hi; p += 4 {
			if p in ppc_fn_set || p in ppc_thunk || in_range(ranges[:], p) {continue}
			tw, ok := ppc_word(p)
			if !ok || tw == 0 {continue}
			if !ppc_after_end_at(p) {continue}
			ppc_fn_set[p] = true
			ndata += 1
		}
		ndata += ppc_tail_starts(ranges[:])
	} else if ppc_ps3 {
		// (the PS3: only the tail jumps below -- static constructors' thunks branch into the middle of the code before)
		ndata += ppc_tail_starts(ranges[:])
	}
	if false {
		for p := exe.text_lo; p + 4 <= exe.text_hi; p += 4 {
			w, ok := ppc_word(p)
			if !ok || w >> 26 != 18 || w & 1 != 0 {continue}
			li := u32(i32(w << 6) >> 6) & ~u32(3)
			t := (w & 2) != 0 ? li : p + li
			if t < exe.text_lo || t >= exe.text_hi || t in ppc_fn_set || t in ppc_thunk || in_range(ranges[:], t) {continue}
			tw, _ := ppc_word(t)
			if tw == 0 || !ppc_after_end_at(t) {continue}
			ppc_fn_set[t] = true
			ndata += 1
		}
	}
	starts := make([dynamic]u32)
	for a in ppc_fn_set {append(&starts, a)}
	slice.sort(starts[:])
	fmt.printf("xrc: %d functions (%d from direct calls, %d from data pointers)\n", len(starts), nfound, ndata)
	addrs := starts[:]
	if list != "" {
		mm := make(map[u32]bool)
		if !addr_list(list, &mm) {return 2}
		sel := make([dynamic]u32)
		for a in starts {if a in mm {append(&sel, a)}}
		addrs = sel[:]
	}

	// translate, page by page
	os.make_directory(out)
	rpt := strings.builder_make()
	strings.write_string(&rpt, "address\tstatus\tnins\treason\n")
	ok_list := make([dynamic]u32)
	bad := make(map[u32]string)
	reasons := make(map[string]int)
	page_sb := strings.builder_make()
	manifest := strings.builder_make()
	cur_page := ~u32(0)
	nchanged := 0
	flush :: proc(out: string, page: u32, sb: ^strings.Builder, manifest: ^strings.Builder, nchanged: ^int) {
		if page == ~u32(0) {return}
		changed, line := x_flush_page_rec(out, page, sb)
		if changed {nchanged^ += 1}
		strings.write_string(manifest, line)
	}
	fn_size :: proc(a: u32, strong: []u32) -> u32 {
		size := exe.syms[a] or_else 0
		// (no size, or one past the next function's start with no size of its own: up to that start)
		next := exe.text_hi
		{
			i, _ := slice.binary_search(strong, a + 1)
			for i < len(strong) && strong[i] <= a {i += 1}
			if i < len(strong) {next = strong[i]}
		}
		if size == 0 {size = next - a}
		if a + size > exe.text_hi {size = exe.text_hi - a}
		return size
	}
	// XRC_PPC_NARROW=1 (the Xbox 360): writes whose high word nothing reads (ppc_narrow.odin)
	if nv := os.get_env("XRC_PPC_NARROW", context.temp_allocator); (nv == "1" || nv == "2") && ppc_ca32 && ppc_ctr32 && !ppc_abi {
		ppc_narrow_poison = nv == "2" // (before the solve: it frees the temp allocator, nv's too)
		sizes := make([]u32, len(addrs))
		for a, i in addrs {sizes[i] = fn_size(a, strong[:])}
		ppc_narrow_solve(addrs[:], sizes)
		ppc_narrow = true
	}
	// the write summaries (ppc_emit.odin ppc_wsum): every function translated once first, its output dropped
	if ppc_wsum_on && !ppc_abi {
		ppc_wsum_on = false
		for a in addrs {
			if a in ppc_extern {ppc_wsum[a] = Wsum{all = true}; continue}
			xl := ppc_translate(a, fn_size(a, strong[:]))
			ppc_wsum_add(a, &xl)
			strings.builder_destroy(&xl.b)
			for _, ts in xl.tables {delete(ts)}
			delete(xl.tables); delete(xl.walked); delete(xl.reach); delete(xl.labels); delete(xl.order); delete(xl.callees)
			free_all(context.temp_allocator)
		}
		nb := ppc_wsum_solve()
		fmt.printf("xrc: write summaries: %d of %d functions change a bounded set of registers\n", nb, len(addrs))
		ppc_wsum_on = true
	}
	for a, k in addrs {
		if a in ppc_extern {
			if a >> 16 != cur_page {
				flush(out, cur_page, &page_sb, &manifest, &nchanged)
				cur_page = a >> 16
			}
			fmt.sbprintf(&page_sb, "/* ---- %08x: the runtime's (XRC_PPC_EXTERN) ---- */\n", a)
			append(&ok_list, a)
			fmt.sbprintf(&rpt, "%08x\textern\t0\t\n", a)
			continue
		}
		size := fn_size(a, strong[:])
		xl := ppc_translate(a, size)
		if xl.ok {
			if a >> 16 != cur_page {
				flush(out, cur_page, &page_sb, &manifest, &nchanged)
				cur_page = a >> 16
			}
			ppc_append_function(&page_sb, &xl)
			append(&ok_list, a)
			fmt.sbprintf(&rpt, "%08x\tok\t%d\t\n", a, xl.nins)
		} else {
			why := xl.reason != "" ? xl.reason : "?"
			bad[a] = strings.clone(why)
			// (the reason's kind: "vmx op 4", "op 31 xo 123" ...)
			reasons[strings.clone(why)] += 1
			fmt.sbprintf(&rpt, "%08x\tneeds-override\t%d\t%s\n", a, xl.nins, why)
		}
		strings.builder_destroy(&xl.b)
		for _, ts in xl.tables {delete(ts)}
		delete(xl.tables); delete(xl.walked); delete(xl.reach); delete(xl.labels); delete(xl.order); delete(xl.callees)
		free_all(context.temp_allocator)
		_ = k
	}
	flush(out, cur_page, &page_sb, &manifest, &nchanged)
	_ = os.write_entire_file(fmt.tprintf("%s/pages.txt", out), transmute([]u8)strings.to_string(manifest))

	// the table
	tb := strings.builder_make()
	fmt.sbprintf(&tb, "/* xrc PowerPC table: %s (%s). Generated; do not edit. */\n#include \"xrc_ppc.h\"\n\n", EXE_PATH, exe.what)
	strings.write_string(&tb, "void xrc_ppc_missing(PCtx *c, u32 addr);\n")
	for a in ok_list {fmt.sbprintf(&tb, "void pf_%08x(PCtx *c);\n", a)}
	strings.write_string(&tb, "\n/* the functions not translated (the report says why): the runtime's xrc_ppc_missing */\n")
	for a in addrs {if why, isbad := bad[a]; isbad {fmt.sbprintf(&tb, "void pf_%08x(PCtx *c) {{ xrc_ppc_missing(c, 0x%08xu); }} /* %s */\n", a, a, why)}}
	strings.write_string(&tb, "\nconst PFn xrc_ppc_fns[] = {\n")
	for a in addrs {fmt.sbprintf(&tb, "\t{{0x%08xu, pf_%08x}},\n", a, a)}
	fmt.sbprintf(&tb, "\t{{0, 0}}\n}};\nconst u32 xrc_ppc_nfns = %d;\n\n", len(addrs))
	strings.write_string(&tb, "const PImport xrc_ppc_imports[] = {\n")
	for im in ppc_imports {fmt.sbprintf(&tb, "\t{{0x%08xu, \"%s\", %d}},\n", im.addr, im.lib, im.ordinal)}
	fmt.sbprintf(&tb, "\t{{0, 0, 0}}\n}};\nconst u32 xrc_ppc_nimports = %d;\n", len(ppc_imports))
	fmt.sbprintf(&tb, "const u32 xrc_ppc_entry = 0x%08xu;\nconst u32 xrc_ppc_toc = 0x%08xu;\n", exe.entry, ppc_toc)
	// the image's sections (the runtime loads them at their addresses)
	strings.write_string(&tb, "const struct { u32 base, vsize, raw, rsize; } xrc_ppc_secs[] = {\n")
	for s in exe.secs {fmt.sbprintf(&tb, "\t{{0x%08xu, 0x%xu, 0x%xu, 0x%xu}},\n", s.base, s.vsize, s.raw, s.rsize)}
	fmt.sbprintf(&tb, "}};\nconst u32 xrc_ppc_nsecs = %d;\n", len(exe.secs))
	tpath := table != "" ? table : fmt.tprintf("%s/xrc_ppc_table.c", out)
	_ = os.write_entire_file(tpath, transmute([]u8)strings.to_string(tb))
	if exe.format != .ELF || true {
		// (the image itself, as the runtime maps it: the XEX's decrypted, decompressed basefile; a file's own bytes)
		_ = os.write_entire_file(fmt.tprintf("%s/image.bin", out), exe.data)
	}
	if report != "" {_ = os.write_entire_file(report, transmute([]u8)strings.to_string(rpt))}

	fmt.printf("xrc: %d / %d functions translated (%d page files changed)\n", len(ok_list), len(addrs), nchanged)
	fmt.printf("xrc: %d jump tables decoded, %d switches left to every-instruction labels\n", ppc_n_tables, ppc_n_all_lab)
	if ppc_kfold {fmt.printf("xrc: %d loads of read-only constants folded, %d vperm with a known mask\n", ppc_n_kfold, ppc_n_kperm)}
	if len(bad) > 0 {
		Rc :: struct {why: string, n: int}
		rs := make([dynamic]Rc)
		for w, n in reasons {append(&rs, Rc{w, n})}
		slice.sort_by(rs[:], proc(x, y: Rc) -> bool {return x.n > y.n})
		fmt.printf("xrc: %d need an override; the most common reasons:\n", len(bad))
		for r, i in rs {if i < 12 {fmt.printf("  %6d  %s\n", r.n, r.why)}}
	}
	return 0
}

// tail jumps (b, no link) to code outside every .pdata range, after an unconditional end: functions too (a compiler's
// tail call into a leaf with no .pdata of its own); how many were added
ppc_tail_starts :: proc(ranges: [][2]u32) -> int {
	in_range :: proc(rs: [][2]u32, a: u32) -> bool {
		lo, hi := 0, len(rs)
		for lo < hi {m := (lo + hi) / 2; if rs[m][0] <= a {lo = m + 1} else {hi = m}}
		return lo > 0 && a < rs[lo - 1][1]
	}
	n := 0
	for p := exe.text_lo; p + 4 <= exe.text_hi; p += 4 {
		w, ok := ppc_word(p)
		if !ok || w >> 26 != 18 || w & 1 != 0 {continue}
		li := u32(i32(w << 6) >> 6) & ~u32(3)
		t := (w & 2) != 0 ? li : p + li
		if t < exe.text_lo || t >= exe.text_hi || t in ppc_fn_set || t in ppc_thunk || in_range(ranges, t) {continue}
		tw, _ := ppc_word(t)
		if tw == 0 || !ppc_after_end_at(t) {continue}
		ppc_fn_set[t] = true
		n += 1
	}
	return n
}
