package xrc

// The guest instruction sets (2026-12-12). xrc is split into what every guest shares and what each one has of its own:
//
//   shared (any ISA)   the executable's sections (data.odin Exe: PE / ELF / Mach-O / raw, and ppc_load.odin's XEX2 /
//                      big-endian ELF / PowerPC PE), the function map (funcs / fstarts), the 64 KB page files and their
//                      manifest (x_flush_page_rec), the parallel page jobs (x_par_run), the report and the dispatch
//                      table, the game folder (xrc.cfg, overrides.tsv, the hand-written routines)
//   per ISA            the decoder, the function walk, the C emitter and its analyses, the runtime header the pages
//                      include, the context type and the function prefix
//
// x86 (i386: the original guest, xrc.odin and the rest) and PowerPC (ppc_*.odin: the Xbox 360's Xenon -- 64-bit
// PowerPC, 32-bit addresses, VMX128 -- and big-endian PowerPC ELF programs). The ISA comes from the file (isa_detect)
// or --isa; each has its own driver (cmd_xrc, cmd_xrc_ppc) over the shared parts.

import "core:fmt"

Isa :: enum {X86, PPC}

Isa_Info :: struct {
	name:   string, // "x86", "ppc"
	desc:   string, // in the page files' first line
	header: string, // the runtime header the pages include
	ctx:    string, // the guest context's C type
	prefix: string, // a translation's C name: <prefix><addr>
}

ISA_INFO := [Isa]Isa_Info {
	.X86 = {name = "x86", desc = "x86->C", header = "xrc.h", ctx = "XCtx", prefix = "xf_"},
	.PPC = {name = "ppc", desc = "PowerPC->C", header = "xrc_ppc.h", ctx = "PCtx", prefix = "pf_"},
}

// the guest's ISA (set by main before the driver runs)
x_isa: Isa = .X86

isa_info :: #force_inline proc() -> ^Isa_Info {return &ISA_INFO[x_isa]}

// the ISA a file holds, from its header: an XEX2 (Xbox 360), a PE for PowerPC (machine 0x1f2, the XEX's basefile), a
// big-endian PowerPC ELF (EM_PPC 20 / EM_PPC64 21); anything else is x86's (its loaders say what they cannot read)
isa_detect :: proc(d: []u8) -> Isa {
	if len(d) >= 4 && string(d[:4]) == "XEX2" {return .PPC}
	if len(d) >= 0x40 && d[0] == 'M' && d[1] == 'Z' {
		pe := int(u32le(d, 0x3c))
		if pe + 6 <= len(d) && string(d[pe:pe + 4]) == "PE\x00\x00" && u16le(d, pe + 4) == 0x1f2 {return .PPC}
	}
	if len(d) >= 20 && d[0] == 0x7f && d[1] == 'E' && d[2] == 'L' && d[3] == 'F' && d[5] == 2 {
		m := u16(d[18]) << 8 | u16(d[19])
		if m == 20 || m == 21 {return .PPC}
	}
	return .X86
}

isa_parse :: proc(s: string) -> (Isa, bool) {
	switch s {
	case "x86", "i386", "x86_32": return .X86, true
	case "ppc", "powerpc", "xenon", "xbox360", "x360": return .PPC, true
	}
	return .X86, false
}

// a page file's first lines (the hot pages: xrc_layout.odin, x86 only)
isa_page_header :: proc(page: u32) -> string {
	info := isa_info()
	if page >= X_HOT_PAGE {
		return fmt.tprintf("/* hot page %d: %s (xrc), the profile's hot functions (xrc_layout.odin). Generated; do not edit. */\n#define XRC_PAGE 1\n#include \"%s\"\n", page - X_HOT_PAGE, info.desc, info.header)
	}
	return fmt.tprintf("/* page %04x0000: %s (xrc). Generated; do not edit. */\n#define XRC_PAGE 1\n#include \"%s\"\n", page, info.desc, info.header)
}
