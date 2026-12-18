package xrc

// PowerPC executables into the shared Exe (data.odin): a big-endian PowerPC ELF (32-bit EM_PPC, 64-bit EM_PPC64 --
// ELFv1's function descriptors, ELFv2's local entry points), a PowerPC PE (machine 0x1f2), and the Xbox 360's XEX2:
// its headers, the basefile decrypted (AES-128: the session key from the XEX's own, under the console's key -- not
// built in: XRC_XEX_KEY or data/xex_key.txt, 32 hex digits; none tries the development kits' all-zero key) and
// decompressed (none, "basic": data and zero runs, "normal": LZX, ppc_lzx.odin), the PE inside it as the memory image,
// its import records (xboxkrnl.exe / xam.xex ordinals: ppc_imports) and .pdata's function table (the functions'
// starts and lengths: exe.syms).

import "core:crypto/aes"
import "core:crypto/legacy/sha1"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:strings"

u16be :: #force_inline proc(b: []u8, o: int) -> u16 {return u16(b[o]) << 8 | u16(b[o + 1])}
u64be :: #force_inline proc(b: []u8, o: int) -> u64 {return u64(u32be(b, o)) << 32 | u64(u32be(b, o + 4))}

Ppc_Import :: struct {
	addr:    u32,    // the record: a thunk (kind 1: code the runtime replaces) or a variable slot (kind 0)
	lib:     string, // "xboxkrnl.exe", "xam.xex", ...
	ordinal: u32,
	kind:    u32,
}
ppc_imports: [dynamic]Ppc_Import
ppc_thunk: map[u32]int // a thunk's address -> its index in ppc_imports
ppc_elf64 := false     // a 64-bit ELF / the Xbox 360 (64-bit mode: CR0 of the whole register); 32-bit ELF: of the low word
ppc_ctr32 := false     // the Xbox 360: bc's CTR test on the low word (titles count loops in 64-bit registers whose high
                       // word is not clean; as Xenia, which truncates CTR to 32 bits there)
// carries (addic, addc/adde/addze/addme, subfic, subfc/subfe/...) out of the low word: 32-bit ELFs and the Xbox 360,
// whose titles rely on it -- compiler idioms like addic/subfe "x != 0" after a wrapping rlwinm (upper word set) give
// the 32-bit answer on Xenon (Xenia computes CA the same way); a 64-bit ELF carries out of the whole register
ppc_ca32 := false
ppc_pdata_lo, ppc_pdata_hi: u32 // (.pdata: not a table of function pointers -- ppc_narrow.odin)
ppc_toc: u32           // ELF: .TOC. (r2), for the test driver's log only

ppc_load :: proc(p: string) -> bool {
	d, ok := read_file(p)
	if !ok {fmt.eprintf("xrc: cannot read %s\n", p); return false}
	exe.data = d
	exe.syms = make(map[u32]u32)
	exe.names = make(map[u32]string)
	ppc_thunk = make(map[u32]int)
	if len(d) >= 4 && string(d[:4]) == "XEX2" {return load_xex(d)}
	if len(d) >= 0x40 && d[0] == 'M' && d[1] == 'Z' {return load_pe_ppc(d, false, 0)}
	if len(d) >= 52 && d[0] == 0x7f && d[1] == 'E' {return load_elf_ppc(d)}
	fmt.eprintf("xrc: %s is not an XEX2, a PowerPC PE or a big-endian PowerPC ELF\n", p)
	return false
}

// ------------------------------------------------------------------------------------------------ ELF (big-endian)
load_elf_ppc :: proc(d: []u8) -> bool {
	exe.format = .ELF
	cls := d[4]
	if d[5] != 2 {fmt.eprintln("xrc: the ELF file is not big-endian"); return false}
	mach := u16be(d, 18)
	if mach != 20 && mach != 21 {fmt.eprintln("xrc: the ELF file is not PowerPC (EM_PPC / EM_PPC64)"); return false}
	is64 := cls == 2
	ppc_elf64 = is64
	ppc_ca32 = !is64
	flags: u32
	entry: u64
	phoff, shoff: int
	phent, phnum, shent, shnum, shstr: int
	if is64 {
		entry = u64be(d, 24); phoff = int(u64be(d, 32)); shoff = int(u64be(d, 40)); flags = u32be(d, 48)
		phent = int(u16be(d, 54)); phnum = int(u16be(d, 56)); shent = int(u16be(d, 58)); shnum = int(u16be(d, 60)); shstr = int(u16be(d, 62))
	} else {
		entry = u64(u32be(d, 24)); phoff = int(u32be(d, 28)); shoff = int(u32be(d, 32)); flags = u32be(d, 36)
		phent = int(u16be(d, 42)); phnum = int(u16be(d, 44)); shent = int(u16be(d, 46)); shnum = int(u16be(d, 48)); shstr = int(u16be(d, 50))
	}
	elfv2 := is64 && flags & 3 == 2
	exe.what = is64 ? (elfv2 ? "ELF PowerPC64 (ELFv2)" : "ELF PowerPC64 (ELFv1)") : "ELF PowerPC (32-bit)"
	secs := make([dynamic]Pe_Sec)
	for i in 0 ..< phnum {
		o := phoff + i * phent
		if o + phent > len(d) {break}
		typ, pflags: u32
		off, va, fsz, msz: u64
		if is64 {
			typ = u32be(d, o); pflags = u32be(d, o + 4); off = u64be(d, o + 8); va = u64be(d, o + 16); fsz = u64be(d, o + 32); msz = u64be(d, o + 40)
		} else {
			typ = u32be(d, o); off = u64(u32be(d, o + 4)); va = u64(u32be(d, o + 8)); fsz = u64(u32be(d, o + 16)); msz = u64(u32be(d, o + 20)); pflags = u32be(d, o + 24)
		}
		if typ != 1 || msz == 0 {continue}
		if va + msz > 0x1_0000_0000 {fmt.eprintf("xrc: a segment at %x is above 4 GB (guest addresses are 32-bit)\n", va); return false}
		add_sec(&secs, u32(va), u32(msz), u32(off), u32(fsz), pflags & 1 != 0, pflags & 2 != 0)
	}
	finish_secs(secs)
	exe.entry = u32(entry)
	// the sections: .opd (ELFv1's descriptors), the symbols
	sh_name :: proc(d: []u8, shoff, shent, shstr, i: int, is64: bool) -> string {
		so := shoff + shstr * shent
		stroff := is64 ? int(u64be(d, so + 24)) : int(u32be(d, so + 16))
		return cstr(d, stroff + int(u32be(d, shoff + i * shent)))
	}
	opd_lo, opd_hi: u32
	for i in 0 ..< shnum {
		if shoff == 0 || shoff + (i + 1) * shent > len(d) {break}
		o := shoff + i * shent
		if sh_name(d, shoff, shent, shstr, i, is64) == ".opd" {
			addr := is64 ? u32(u64be(d, o + 16)) : u32be(d, o + 12)
			size := is64 ? u32(u64be(d, o + 32)) : u32be(d, o + 20)
			opd_lo, opd_hi = addr, addr + size
		}
	}
	for i in 0 ..< shnum {
		if shoff == 0 || shoff + (i + 1) * shent > len(d) {break}
		o := shoff + i * shent
		if u32be(d, o + 4) != 2 {continue} // SHT_SYMTAB
		off := is64 ? int(u64be(d, o + 24)) : int(u32be(d, o + 16))
		size := is64 ? int(u64be(d, o + 32)) : int(u32be(d, o + 20))
		link := int(u32be(d, o + 24 + (is64 ? 16 : 0)))
		lo := shoff + link * shent
		stro := is64 ? int(u64be(d, lo + 24)) : int(u32be(d, lo + 16))
		esz := is64 ? 24 : 16
		for k := 0; k + esz <= size; k += esz {
			s := off + k
			name_o := int(u32be(d, s))
			info, other: u8
			value, ssize: u64
			if is64 {info = d[s + 4]; other = d[s + 5]; value = u64be(d, s + 8); ssize = u64be(d, s + 16)} else {value = u64(u32be(d, s + 4)); ssize = u64(u32be(d, s + 8)); info = d[s + 12]; other = d[s + 13]}
			name := cstr(d, stro + name_o)
			if name == ".TOC." {ppc_toc = u32(value)}
			if info & 15 != 2 || value == 0 {continue} // STT_FUNC
			a := u32(value)
			if is64 && !elfv2 && a >= opd_lo && a < opd_hi { // ELFv1: the descriptor's first doubleword is the code
				if b := exe_read(a, 8); len(b) == 8 {a = u32(u64be(b, 0))}
				if ssize == 0 {ssize = 4}
			}
			exe.syms[a] = u32(ssize)
			exe.names[a] = strings.clone(name)
			if elfv2 { // (ELFv2: the local entry -- what direct calls reach -- a function of its own too)
				v := (other >> 5) & 7
				if loc := u32(((1 << v) >> 2) << 2); loc != 0 && u64(loc) < ssize {
					exe.syms[a + loc] = u32(ssize) - loc
					exe.names[a + loc] = fmt.aprintf("%s@local", name)
				}
			}
		}
	}
	if is64 && d[7] == 0x66 {load_ps3(d, shoff, shent, shnum, entry)}
	return true
}

// The PlayStation 3 (OS/ABI 0x66, CellOS Lv-2; a decrypted SELF -- tools/unself): 64-bit mode with 32-bit
// addresses, stripped. Function descriptors are 8 bytes (code, TOC) in an .opd the entry points into: every one is a
// function start. The code is the executable sections only (the R+X segment carries .rodata too). Imports are
// ordinary code (.sceStub.text: load a descriptor the loader put in .sceFStub, bctr) the runtime resolves by NID.
ppc_ps3 := false
ppc_ps3_entry_desc: u32

load_ps3 :: proc(d: []u8, shoff, shent, shnum: int, entry: u64) {
	ppc_ps3 = true
	exe.what = "ELF PowerPC64 (PlayStation 3)"
	lo, hi := ~u32(0), u32(0)
	opd_lo, opd_hi: u32
	for i in 1 ..< shnum {
		o := shoff + i * shent
		if o + shent > len(d) {break}
		fl := u64be(d, o + 8)
		addr := u32(u64be(d, o + 16))
		size := u32(u64be(d, o + 32))
		if fl & 4 != 0 && size != 0 {lo = min(lo, addr); hi = max(hi, addr + size)}
		if u64(addr) <= entry && entry < u64(addr) + u64(size) {opd_lo, opd_hi = addr, addr + size}
	}
	if hi > lo {exe.text_lo, exe.text_hi = lo, hi}
	ppc_ps3_entry_desc = u32(entry)
	n := 0
	for a := opd_lo; a + 8 <= opd_hi; a += 8 {
		b := exe_read(a, 8)
		if len(b) < 8 {break}
		f := u32be(b, 0)
		if f < exe.text_lo || f >= exe.text_hi || f & 3 != 0 {continue}
		if f not_in exe.syms {exe.syms[f] = 0; n += 1}
		if a == u32(entry) {exe.entry = f; ppc_toc = u32be(b, 4)}
	}
	fmt.printf("xrc: PS3: code %08x..%08x, .opd %08x..%08x (%d functions), entry descriptor %08x -> %08x, TOC %08x\n",
		exe.text_lo, exe.text_hi, opd_lo, opd_hi, n, u32(entry), exe.entry, ppc_toc)
}

// ------------------------------------------------------------------------------------------------ PE (PowerPC)
// image: d is the memory image (an XEX's basefile: each section at its virtual address in it), else the file
load_pe_ppc :: proc(d: []u8, image: bool, load_base: u32) -> bool {
	exe.format = .PE
	pe := int(u32le(d, 0x3c))
	if pe + 0xf8 > len(d) || u32le(d, pe) != 0x4550 {fmt.eprintln("xrc: not a PE image (no PE header)"); return false}
	if u16le(d, pe + 4) != 0x1f2 {fmt.eprintf("xrc: the PE image is not PowerPC (machine %x, not 1f2)\n", u16le(d, pe + 4)); return false}
	ppc_elf64 = true // (the Xbox 360: 64-bit mode)
	ppc_ctr32 = true
	ppc_ca32 = true
	nsec := int(u16le(d, pe + 6))
	optsz := int(u16le(d, pe + 20))
	base := load_base != 0 ? load_base : u32le(d, pe + 24 + 28)
	if exe.entry == 0 {exe.entry = base + u32le(d, pe + 24 + 16)}
	if exe.what == "" {exe.what = "PE PowerPC (Xbox 360)"}
	secs := make([dynamic]Pe_Sec)
	sh := pe + 24 + optsz
	pdata_va, pdata_size: u32
	for i in 0 ..< nsec {
		o := sh + 40 * i
		name := cstr(d[o:o + 8], 0)
		vsize, va, rsize, raw, chars := u32le(d, o + 8), u32le(d, o + 12), u32le(d, o + 16), u32le(d, o + 20), u32le(d, o + 36)
		if image {raw, rsize = va, vsize}
		if vsize == 0 {vsize = rsize}
		append(&secs, Pe_Sec{base + va, vsize, raw, rsize, chars})
		if chars & Sec_Write != 0 {append(&exe.writable, [2]u32{(base + va) & ~u32(PAGE - 1), (base + va + vsize + PAGE - 1) & ~u32(PAGE - 1)})}
		if name == ".pdata" {pdata_va, pdata_size = base + va, vsize; ppc_pdata_lo, ppc_pdata_hi = base + va, base + va + vsize}
	}
	exe.secs = secs[:]
	exe.lo = base
	for s in exe.secs {
		exe.hi = max(exe.hi, s.base + max(s.vsize, s.rsize))
		if s.chars & Sec_Exec != 0 {
			if exe.text_hi == 0 {exe.text_lo = s.base}
			exe.text_lo = min(exe.text_lo, s.base)
			exe.text_hi = max(exe.text_hi, s.base + s.vsize)
		}
	}
	exe.hi = (exe.hi + PAGE - 1) & ~u32(PAGE - 1)
	// .pdata (the Xbox 360's compact form, 8 bytes, big-endian): BeginAddress; then PrologLength:8 FunctionLength:22
	// (instructions) ThirtyTwoBit:1 ExceptionFlag:1 from the low bit up
	if pdata_size != 0 {
		n := 0
		for k := u32(0); k + 8 <= pdata_size; k += 8 {
			b := exe_read(pdata_va + k, 8)
			if len(b) < 8 {break}
			begin, w := u32be(b, 0), u32be(b, 4)
			if begin == 0 {continue}
			if begin < exe.lo {begin += base} // (an RVA after all)
			flen := ((w >> 8) & 0x3fffff) * 4
			if begin < exe.text_lo || begin >= exe.text_hi || flen == 0 {continue}
			exe.syms[begin] = flen
			n += 1
		}
		fmt.printf("xrc: .pdata: %d functions\n", n)
	}
	if exe.entry != 0 && !(exe.entry in exe.syms) {exe.syms[exe.entry] = 0}
	return true
}

// ------------------------------------------------------------------------------------------------ XEX2
XEX_KEY_ZERO :: [16]u8{}

load_xex :: proc(d: []u8) -> bool {
	if len(d) < 0x18 {fmt.eprintln("xrc: XEX2 too short"); return false}
	pe_off := int(u32be(d, 0x08))
	sec_off := int(u32be(d, 0x10))
	nhdr := int(u32be(d, 0x14))
	entry, img_base: u32
	ffi_off, imp_off := -1, -1
	for i in 0 ..< nhdr {
		o := 0x18 + 8 * i
		if o + 8 > len(d) {break}
		key, val := u32be(d, o), u32be(d, o + 4)
		switch key {
		case 0x00010100: entry = val           // ENTRY_POINT
		case 0x00010201: img_base = val        // IMAGE_BASE_ADDRESS
		case 0x000003ff: ffi_off = int(val)    // FILE_FORMAT_INFO
		case 0x000103ff: imp_off = int(val)    // IMPORT_LIBRARIES
		}
	}
	if sec_off + 0x184 > len(d) || pe_off > len(d) {fmt.eprintln("xrc: XEX2: bad header offsets"); return false}
	image_size := int(u32be(d, sec_off + 0x4))
	load_addr := u32be(d, sec_off + 0x110)
	if img_base == 0 {img_base = load_addr}
	file_key := d[sec_off + 0x150:sec_off + 0x160]
	enc, comp := u16(0), u16(0)
	if ffi_off >= 0 {enc, comp = u16be(d, ffi_off + 4), u16be(d, ffi_off + 6)}
	// the encryption: the session key is the XEX's own key decrypted (AES-128-ECB) under the console's; the data
	// AES-128-CBC with a zero IV. The given key first, then the development kits' zero key; the right one makes a PE.
	img: []u8
	if enc == 1 {
		ck, have := xex_console_key()
		keys := make([dynamic][16]u8, context.temp_allocator)
		if have {append(&keys, ck)}
		append(&keys, XEX_KEY_ZERO)
		for k, ki in keys {
			kk := k
			if im, ok := xex_unpack(d, d[pe_off:], kk[:], file_key, ffi_off, image_size, comp); ok {img = im; break}
			if ki == 0 && have {fmt.eprintln("xrc: XEX2: the given key does not decrypt it; trying the zero key")}
		}
		if img == nil {
			if !have {fmt.eprintln("xrc: XEX2: encrypted, and no console key given (XRC_XEX_KEY or data/xex_key.txt); the zero key does not decrypt it")}
			return false
		}
	} else {
		ok: bool
		if img, ok = xex_unpack(d, d[pe_off:], nil, nil, ffi_off, image_size, comp); !ok {return false}
	}
	exe.data = img
	exe.entry = entry
	exe.what = "XEX2 (Xbox 360)"
	if !load_pe_ppc(img, true, img_base) {return false}
	if imp_off >= 0 {xex_imports(d, imp_off)}
	return true
}

// the basefile from the XEX's data: decrypted under key (nil: not encrypted), then unpacked; ok when it is a PE image
xex_unpack :: proc(d, raw, key, file_key: []u8, ffi_off, image_size: int, comp: u16) -> (img: []u8, ok: bool) {
	data := raw
	if key != nil {
		dec := make([]u8, len(raw))
		xex_decrypt(key, file_key, raw, dec)
		data = dec
	}
	img = make([]u8, image_size)
	switch comp {
	case 0: // none
		copy(img, data)
	case 1: // basic: (data size, zero size) blocks
		nb := (int(u32be(d, ffi_off)) - 8) / 8
		src, dst := 0, 0
		for b in 0 ..< nb {
			ds, zs := int(u32be(d, ffi_off + 8 + 8 * b)), int(u32be(d, ffi_off + 8 + 8 * b + 4))
			if src + ds > len(data) || dst + ds + zs > len(img) {fmt.eprintln("xrc: XEX2: basic compression block out of range"); return nil, false}
			copy(img[dst:], data[src:src + ds])
			src += ds; dst += ds + zs
		}
	case 2: // normal: a chain of blocks (each: the next one's size and hash, then chunks of LZX data)
		window := u32be(d, ffi_off + 8)
		bsize := int(u32be(d, ffi_off + 12))
		want := d[ffi_off + 16:ffi_off + 36] // each block's SHA-1 (in the one before it): a wrong key fails here, quietly
		packed := make([dynamic]u8)
		pos := 0
		for bsize != 0 {
			if pos + bsize > len(data) {return nil, false}
			blk := data[pos:pos + bsize]
			got: [20]u8
			{
				h: sha1.Context
				sha1.init(&h)
				sha1.update(&h, blk)
				sha1.final(&h, got[:])
			}
			if mem.compare(got[:], want) != 0 {return nil, false}
			want = blk[4:24]
			next := int(u32be(blk, 0))
			p := 24
			for p + 2 <= len(blk) {
				cs := int(u16be(blk, p))
				p += 2
				if cs == 0 || p + cs > len(blk) {break}
				append(&packed, ..blk[p:p + cs])
				p += cs
			}
			pos += bsize
			bsize = next
		}
		wb := u32(15)
		for (u32(1) << wb) < window && wb < 21 {wb += 1}
		if !lzx_decompress(packed[:], img, wb) {fmt.eprintln("xrc: XEX2: LZX decompression failed (a wrong key, if encrypted?)"); return nil, false}
	case:
		fmt.eprintf("xrc: XEX2: compression %d (delta patch?) not supported\n", comp)
		return nil, false
	}
	if len(img) < 2 || img[0] != 'M' || img[1] != 'Z' {return nil, false}
	return img, true
}

// the console's key: XRC_XEX_KEY (32 hex digits) or the game folder's data/xex_key.txt; else the zero key
xex_console_key :: proc() -> (k: [16]u8, given: bool) {
	s := os.get_env("XRC_XEX_KEY", context.temp_allocator)
	if s == "" {if t, ok := read_text(table_path("xex_key.txt")); ok {s = t}}
	s = strings.trim_space(s)
	if len(s) != 32 {return}
	for i in 0 ..< 16 {
		hv := 0
		for j in 0 ..< 2 {
			c := s[2 * i + j]
			v := c >= '0' && c <= '9' ? int(c - '0') : c >= 'a' && c <= 'f' ? int(c - 'a' + 10) : c >= 'A' && c <= 'F' ? int(c - 'A' + 10) : -1
			if v < 0 {return k, false}
			hv = hv * 16 + v
		}
		k[i] = u8(hv)
	}
	return k, true
}

xex_decrypt :: proc(console_key, file_key, src, dst: []u8) -> bool {
	session: [16]u8
	ecb: aes.Context_ECB
	aes.init_ecb(&ecb, console_key)
	aes.decrypt_ecb(&ecb, session[:], file_key)
	aes.reset_ecb(&ecb)
	aes.init_ecb(&ecb, session[:])
	iv: [16]u8
	n := len(src) &~ 15
	for o := 0; o < n; o += 16 {
		blk: [16]u8
		aes.decrypt_ecb(&ecb, blk[:], src[o:o + 16])
		for i in 0 ..< 16 {dst[o + i] = blk[i] ~ iv[i]}
		copy(iv[:], src[o:o + 16])
	}
	copy(dst[n:], src[n:])
	aes.reset_ecb(&ecb)
	return true
}

// IMPORT_LIBRARIES: size, the string table (size, count, the names), then each library: size, digest (20), id,
// version, min version, name index (u16), count (u16), count record addresses. A record's word: type in the top byte
// (0 a variable, 1 a function's thunk), the ordinal in the low 16 bits.
xex_imports :: proc(d: []u8, off: int) {
	total := int(u32be(d, off))
	st_size, st_count := int(u32be(d, off + 4)), int(u32be(d, off + 8))
	names := make([dynamic]string)
	p := off + 12
	for _ in 0 ..< st_count {
		s := cstr(d, p)
		append(&names, strings.clone(s))
		p += len(s) + 1
		for (p - (off + 12)) % 4 != 0 && p < off + 12 + st_size {p += 1}
	}
	p = off + 12 + st_size
	nthunk := 0
	for p + 0x28 <= off + total {
		lsize := int(u32be(d, p))
		if lsize <= 0 {break}
		ni, cnt := int(u16be(d, p + 0x24)), int(u16be(d, p + 0x26))
		lib := ni < len(names) ? names[ni] : "?"
		for k in 0 ..< cnt {
			ra := u32be(d, p + 0x28 + 4 * k)
			b := exe_read(ra, 4)
			if len(b) < 4 {continue}
			w := u32be(b, 0)
			imp := Ppc_Import{addr = ra, lib = lib, ordinal = w & 0xffff, kind = w >> 24}
			if imp.kind == 1 {ppc_thunk[ra] = len(ppc_imports); nthunk += 1}
			append(&ppc_imports, imp)
		}
		p += lsize
	}
	fmt.printf("xrc: XEX2 imports: %d records (%d function thunks) from %d libraries\n", len(ppc_imports), nthunk, st_count)
}
