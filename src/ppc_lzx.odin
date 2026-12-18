package xrc

// LZX decompression (Microsoft's LZ77 + Huffman format, as the Xbox 360's XEX "normal" compression uses it: one
// stream of 32 KB frames, the window 2^15..2^21; the decoder of libmspack's lzxd.c in behaviour, written anew): verbatim,
// aligned-offset and uncompressed blocks, the pretree-coded length deltas kept from block to block, the three repeated
// offsets, the 16-bit realignment after each frame, and the E8 call translation when the stream asks for it.
//
// Not yet checked against a real XEX's data (none on this machine): a wrong result shows as the basefile not starting
// with "MZ" (load_xex says so).

LZX_MIN_MATCH :: 2
LZX_NUM_CHARS :: 256
LZX_PRETREE_N :: 20
LZX_ALIGNED_N :: 8
LZX_LENGTH_N :: 249
LZX_FRAME :: 32768

Lzx_Bits :: struct {
	src:  []u8,
	pos:  int,
	buf:  u64, // bits, the next one at the top of the low `left` bits
	left: u32,
}

@(private = "file")
lzx_fill :: #force_inline proc(b: ^Lzx_Bits) {
	for b.left <= 48 {
		w: u64 = 0
		if b.pos + 1 < len(b.src) {w = u64(b.src[b.pos]) | u64(b.src[b.pos + 1]) << 8} else if b.pos < len(b.src) {w = u64(b.src[b.pos])}
		b.pos += 2
		b.buf = b.buf << 16 | w
		b.left += 16
	}
}

@(private = "file")
lzx_peek :: #force_inline proc(b: ^Lzx_Bits, n: u32) -> u32 {
	if n == 0 {return 0}
	lzx_fill(b)
	return u32((b.buf >> (b.left - n)) & ((u64(1) << n) - 1))
}

@(private = "file")
lzx_read :: #force_inline proc(b: ^Lzx_Bits, n: u32) -> u32 {
	if n == 0 {return 0}
	v := lzx_peek(b, n)
	b.left -= n
	return v
}

// a canonical Huffman code: decoded a bit at a time against each length's first code (lengths 1..16)
Lzx_Tree :: struct {
	count: [17]u16,
	first: [17]u32,
	index: [17]u16,
	sym:   []u16,
	ok:    bool,
}

@(private = "file")
lzx_build :: proc(t: ^Lzx_Tree, lens: []u8) {
	t.count = {}
	if len(t.sym) < len(lens) {t.sym = make([]u16, len(lens))}
	for l in lens {if l > 16 {t.ok = false; return}; t.count[l] += 1}
	t.count[0] = 0
	code: u32 = 0
	idx: u16 = 0
	for l in 1 ..= 16 {
		code = (code + u32(t.count[l - 1])) << 1 if l > 1 else 0
		t.first[l] = code
		t.index[l] = idx
		idx += t.count[l]
	}
	// (the symbols in code order: by length, then by value)
	pos: [17]u16
	for l in 1 ..= 16 {pos[l] = t.index[l]}
	for l, s in lens {if l != 0 {t.sym[pos[l]] = u16(s); pos[l] += 1}}
	t.ok = idx > 0
}

@(private = "file")
lzx_sym :: proc(b: ^Lzx_Bits, t: ^Lzx_Tree) -> (int, bool) {
	code: u32 = 0
	for l in 1 ..= 16 {
		code |= lzx_read(b, 1)
		if c := u32(t.count[l]); c != 0 && code - t.first[l] < c {return int(t.sym[u32(t.index[l]) + code - t.first[l]]), true}
		code <<= 1
	}
	return 0, false
}

// lengths first..last-1 of a tree, as deltas from the previous block's (mod 17), through a pretree read here
@(private = "file")
lzx_read_lens :: proc(b: ^Lzx_Bits, lens: []u8, first, last: int) -> bool {
	pl: [LZX_PRETREE_N]u8
	for i in 0 ..< LZX_PRETREE_N {pl[i] = u8(lzx_read(b, 4))}
	pt: Lzx_Tree
	lzx_build(&pt, pl[:])
	defer delete(pt.sym)
	x := first
	for x < last {
		z, ok := lzx_sym(b, &pt)
		if !ok {return false}
		switch z {
		case 17:
			y := int(lzx_read(b, 4)) + 4
			for _ in 0 ..< y {if x < last {lens[x] = 0; x += 1}}
		case 18:
			y := int(lzx_read(b, 5)) + 20
			for _ in 0 ..< y {if x < last {lens[x] = 0; x += 1}}
		case 19:
			y := int(lzx_read(b, 1)) + 4
			z2, ok2 := lzx_sym(b, &pt)
			if !ok2 {return false}
			v := int(lens[x]) - z2
			if v < 0 {v += 17}
			for _ in 0 ..< y {if x < last {lens[x] = u8(v); x += 1}}
		case:
			v := int(lens[x]) - z
			if v < 0 {v += 17}
			lens[x] = u8(v)
			x += 1
		}
	}
	return true
}

lzx_decompress :: proc(src: []u8, out: []u8, window_bits: u32) -> bool {
	// position slots: their extra bits and bases
	nslots := window_bits == 21 ? 50 : window_bits == 20 ? 42 : int(window_bits) * 2
	extra: [64]u32
	base: [64]u32
	{
		j: u32 = 0
		for i := 0; i < 64; i += 2 {extra[i] = j; extra[i + 1] = j; if i != 0 && j < 17 {j += 1}}
		acc: u32 = 0
		for i in 0 ..< 64 {base[i] = acc; acc += u32(1) << extra[i]}
	}
	maintree_n := LZX_NUM_CHARS + nslots * 8
	main_lens := make([]u8, maintree_n)
	len_lens := make([]u8, LZX_LENGTH_N)
	defer {delete(main_lens); delete(len_lens)}
	mt, lt, at: Lzx_Tree
	defer {delete(mt.sym); delete(lt.sym); delete(at.sym)}
	b := Lzx_Bits{src = src}
	r0, r1, r2: u32 = 1, 1, 1
	// the stream's header: the E8 translation (1 bit; then its file size, 32 bits)
	e8 := lzx_read(&b, 1) != 0
	e8_size: u32
	if e8 {e8_size = lzx_read(&b, 16) << 16; e8_size |= lzx_read(&b, 16)}
	block_type: u32 = 0
	block_left := 0
	opos := 0
	for opos < len(out) {
		frame_end := min(opos + LZX_FRAME, len(out))
		for opos < frame_end {
			if block_left == 0 {
				block_type = lzx_read(&b, 3)
				hi := lzx_read(&b, 16)
				lo := lzx_read(&b, 8)
				block_left = int(hi << 8 | lo)
				switch block_type {
				case 2: // aligned: the aligned-offset tree, then as verbatim
					al: [LZX_ALIGNED_N]u8
					for i in 0 ..< LZX_ALIGNED_N {al[i] = u8(lzx_read(&b, 3))}
					lzx_build(&at, al[:])
					fallthrough
				case 1:
					if !lzx_read_lens(&b, main_lens, 0, LZX_NUM_CHARS) {return false}
					if !lzx_read_lens(&b, main_lens, LZX_NUM_CHARS, maintree_n) {return false}
					lzx_build(&mt, main_lens)
					if !lzx_read_lens(&b, len_lens, 0, LZX_LENGTH_N) {return false}
					lzx_build(&lt, len_lens)
				case 3: // uncompressed: realigned to the next 16 bits (16 more when already there), R0..R2 (little-endian), the bytes
					consumed := b.pos * 8 - int(b.left)
					consumed = consumed % 16 != 0 ? (consumed + 15) / 16 * 16 : consumed + 16
					b.pos = consumed / 8
					b.left = 0
					b.buf = 0
					if b.pos + 12 > len(b.src) {return false}
					r0 = u32le(b.src, b.pos); r1 = u32le(b.src, b.pos + 4); r2 = u32le(b.src, b.pos + 8)
					b.pos += 12
				case:
					return false
				}
			}
			run := min(block_left, frame_end - opos)
			if block_type == 3 {
				if b.pos + run > len(b.src) {return false}
				copy(out[opos:], b.src[b.pos:b.pos + run])
				b.pos += run
				opos += run
				block_left -= run
				if block_left == 0 && (b.pos & 1) != 0 {b.pos += 1} // (the pad byte after an odd block)
				continue
			}
			end := opos + run
			for opos < end {
				s, ok := lzx_sym(&b, &mt)
				if !ok {return false}
				if s < LZX_NUM_CHARS {out[opos] = u8(s); opos += 1; continue}
				s -= LZX_NUM_CHARS
				mlen := s & 7
				if mlen == 7 {
					l, okl := lzx_sym(&b, &lt)
					if !okl {return false}
					mlen += l
				}
				mlen += LZX_MIN_MATCH
				slot := s >> 3
				off: u32
				switch slot {
				case 0: off = r0
				case 1: off = r1; r1 = r0; r0 = off
				case 2: off = r2; r2 = r0; r0 = off
				case:
					eb := extra[slot]
					off = base[slot] - 2
					if block_type == 2 && eb >= 3 {
						off += lzx_read(&b, eb - 3) << 3
						a, oka := lzx_sym(&b, &at)
						if !oka {return false}
						off += u32(a)
					} else {
						off += lzx_read(&b, eb)
					}
					r2 = r1; r1 = r0; r0 = off
				}
				if int(off) > opos || opos + mlen > len(out) {return false}
				for k in 0 ..< mlen {out[opos + k] = out[opos - int(off) + k]}
				opos += mlen
			}
			block_left -= run + (opos - end) // (a match past the run: from the block too)
			if opos > frame_end {return false} // (a match across the frame's end)
		}
		// the frame done: the input realigned to 16 bits
		if b.left & 15 != 0 {b.left -= b.left & 15}
	}
	// the E8 translation (call instructions' absolute targets back to relative), each frame of the first 1 GB -- after
	// all of it is decoded: the output is the matches' window, which holds the bytes untranslated
	if e8 && e8_size != 0 {
		for fs := 0; fs < len(out) && fs < 0x40000000; fs += LZX_FRAME {
			fe := min(fs + LZX_FRAME, len(out))
			if fe - fs <= 10 {continue}
			for i := fs; i < fe - 10; {
				if out[i] != 0xe8 {i += 1; continue}
				abs := i32(u32le(out, i + 1))
				cur := i32(i)
				if abs >= -cur && abs < i32(e8_size) {put32(out, i + 1, u32(abs >= 0 ? abs - cur : abs + i32(e8_size)))}
				i += 5
			}
		}
	}
	return true
}
