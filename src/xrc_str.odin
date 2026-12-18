package xrc

// Substring search for the translator's text passes (an instruction's C, a function's, a page's): core:strings' index
// is Rabin-Karp, a hash per byte and a setup per call -- 10-15% of a whole translation went there. These find the
// first byte with index_byte (SIMD) and compare; the same results.

import "base:runtime"
import "core:strings"

x_index :: proc "contextless" (s, sub: string) -> int {
	n := len(sub)
	if n == 0 {return 0}
	if n > len(s) {return -1}
	c := sub[0]
	last := len(s) - n
	for i := 0; i <= last; {
		k := strings.index_byte(s[i:last + 1], c)
		if k < 0 {return -1}
		i += k
		if s[i:i + n] == sub {return i}
		i += 1
	}
	return -1
}

x_contains :: #force_inline proc "contextless" (s, sub: string) -> bool {return x_index(s, sub) >= 0}

// strings.replace_all's contract (s itself, false, when old is not in it); old must not be empty
x_replace_all :: proc(s, old, new: string, allocator := context.allocator) -> (string, bool) {
	k := x_index(s, old)
	if k < 0 || len(old) == 0 {return s, false}
	b := strings.builder_make(0, len(s) + max(len(new) - len(old), 0) * 4 + 16, allocator)
	from := 0
	for k >= 0 {
		strings.write_string(&b, s[from:from + k])
		strings.write_string(&b, new)
		from += k + len(old)
		k = x_index(s[from:], old)
	}
	strings.write_string(&b, s[from:])
	return strings.to_string(b), true
}

_ :: runtime

// keys in ascending order, made of a few ascending runs (rx_function's instructions: each a straight decoded stretch):
// the runs merged pairwise, O(n log runs) -- slice.sort (smoothsort) took 5% of a translation
x_sort_runs_u64 :: proc(keys: []u64) {
	n := len(keys)
	if n < 2 {return}
	starts := make([dynamic]int, 0, 16, context.temp_allocator)
	append(&starts, 0)
	for k in 1 ..< n {if keys[k] < keys[k - 1] {append(&starts, k)}}
	if len(starts) == 1 {return}
	append(&starts, n)
	tmp := make([]u64, n, context.temp_allocator)
	src, dst := keys, tmp
	for len(starts) > 2 {
		ns := make([dynamic]int, 0, len(starts) / 2 + 2, context.temp_allocator)
		r := 0
		for r + 1 < len(starts) {
			lo := starts[r]
			if r + 2 >= len(starts) { // (a run left over: copied)
				copy(dst[lo:starts[r + 1]], src[lo:starts[r + 1]])
				append(&ns, lo)
				r += 1
				continue
			}
			mid, hi := starts[r + 1], starts[r + 2]
			i, j, o := lo, mid, lo
			for i < mid && j < hi {
				if src[j] < src[i] {dst[o] = src[j]; j += 1} else {dst[o] = src[i]; i += 1}
				o += 1
			}
			for i < mid {dst[o] = src[i]; i += 1; o += 1}
			for j < hi {dst[o] = src[j]; j += 1; o += 1}
			append(&ns, lo)
			r += 2
		}
		append(&ns, n)
		starts = ns
		src, dst = dst, src
	}
	if raw_data(src) != raw_data(keys) {copy(keys, src)}
}
