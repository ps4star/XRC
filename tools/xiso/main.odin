// xiso: lists / extracts the files of an Xbox / Xbox 360 disc image (XDVDFS). Read-only on the image.
//   xiso list ISO                      every file: size, path
//   xiso extract ISO OUTDIR [PATH...]  the files (all, or the given paths, e.g. default.xex) under OUTDIR
// The game partition is found by its volume descriptor ("MICROSOFT*XBOX*MEDIA" at sector 32 of the partition): at the
// image's start (an extracted XISO), or the XGD1 / XGD2 / XGD3 offsets of a full (Redump) image. A directory is a
// binary tree of entries (left / right child offsets in 4-byte units, start sector, size, attributes, name); an entry
// never crosses a 2048-byte sector -- 0xffff fills the rest.
package xiso

import "core:fmt"
import "core:os"
import "core:strings"

SECTOR :: 2048
PARTS :: [?]i64{0, 0xfd90000, 0x2080000, 0x18300000} // (XGD2, XGD3, XGD1)

Entry :: struct {
	path:   string,
	sector: u32,
	size:   u32,
	dir:    bool,
}

iso: ^os.File
part: i64
entries: [dynamic]Entry

read :: proc(off: i64, n: int) -> []u8 {
	b := make([]u8, n)
	got, err := os.read_at(iso, b, off)
	if err != nil || got != n {fmt.eprintfln("xiso: read %d bytes at %x failed", n, off); os.exit(1)}
	return b
}
u16le :: proc(b: []u8, o: int) -> u32 {return u32(b[o]) | u32(b[o + 1]) << 8}
u32le :: proc(b: []u8, o: int) -> u32 {return u32(b[o]) | u32(b[o + 1]) << 8 | u32(b[o + 2]) << 16 | u32(b[o + 3]) << 24}

walk_dir :: proc(sector, size: u32, prefix: string, depth: int) {
	if size == 0 || depth > 32 {return}
	d := read(part + i64(sector) * SECTOR, int(size))
	seen := make(map[int]bool, context.temp_allocator)
	visit :: proc(d: []u8, off: int, prefix: string, depth: int, seen: ^map[int]bool) {
		if off < 0 || off + 14 > len(d) || off in seen {return}
		seen[off] = true
		left, right := u16le(d, off), u16le(d, off + 2)
		if left == 0xffff {return}
		sec, sz := u32le(d, off + 4), u32le(d, off + 8)
		attr, nl := d[off + 12], int(d[off + 13])
		if off + 14 + nl > len(d) {return}
		name := string(d[off + 14:off + 14 + nl])
		path := prefix == "" ? strings.clone(name) : strings.concatenate({prefix, "/", name})
		if left != 0 {visit(d, int(left) * 4, prefix, depth, seen)}
		is_dir := attr & 0x10 != 0
		append(&entries, Entry{path, sec, sz, is_dir})
		if is_dir {walk_dir(sec, sz, path, depth + 1)}
		if right != 0 {visit(d, int(right) * 4, prefix, depth, seen)}
	}
	visit(d, 0, prefix, depth, &seen)
}

main :: proc() {
	args := os.args[1:]
	if len(args) < 2 || (args[0] != "list" && args[0] != "extract") || (args[0] == "extract" && len(args) < 3) {
		fmt.eprintln("usage: xiso list ISO | xiso extract ISO OUTDIR [PATH...]")
		os.exit(2)
	}
	err: os.Error
	iso, err = os.open(args[1])
	if err != nil {fmt.eprintfln("xiso: %s: %v", args[1], err); os.exit(1)}
	total, _ := os.file_size(iso)
	found := false
	for p in PARTS {
		if p + 33 * SECTOR > total {continue}
		v := read(p + 32 * SECTOR, SECTOR)
		if string(v[:20]) == "MICROSOFT*XBOX*MEDIA" && string(v[0x7ec:0x800]) == "MICROSOFT*XBOX*MEDIA" {
			part = p
			found = true
			fmt.eprintfln("xiso: game partition at %x; root directory sector %d, %d bytes", p, u32le(v, 20), u32le(v, 24))
			walk_dir(u32le(v, 20), u32le(v, 24), "", 0)
			break
		}
	}
	if !found {fmt.eprintln("xiso: no XDVDFS volume descriptor found"); os.exit(1)}
	if args[0] == "list" {
		for e in entries {fmt.printfln("%12d  %s%s", e.size, e.path, e.dir ? "/" : "")}
		return
	}
	out := args[2]
	want := args[3:]
	n := 0
	for e in entries {
		if e.dir {continue}
		if len(want) > 0 {
			ok := false
			for w in want {if strings.equal_fold(w, e.path) {ok = true}}
			if !ok {continue}
		}
		dst := strings.concatenate({out, "/", e.path})
		if slash := strings.last_index_byte(dst, '/'); slash > 0 {os.make_directory_all(dst[:slash])}
		f, cerr := os.create(dst)
		if cerr != nil {fmt.eprintfln("xiso: %s: %v", dst, cerr); os.exit(1)}
		CH :: 8 << 20
		buf := make([]u8, CH)
		for done := i64(0); done < i64(e.size); {
			k := min(i64(CH), i64(e.size) - done)
			got, rerr := os.read_at(iso, buf[:k], part + i64(e.sector) * SECTOR + done)
			if rerr != nil || i64(got) != k {fmt.eprintfln("xiso: reading %s failed", e.path); os.exit(1)}
			os.write(f, buf[:k])
			done += k
		}
		os.close(f)
		n += 1
	}
	fmt.eprintfln("xiso: %d files extracted to %s", n, out)
}
