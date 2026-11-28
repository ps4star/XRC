/* The game's compression, native: its zlib 1.1.4 (statically linked, 2002) replaced at its entry points by zlib 1.3.1
 * (src/runtime/host_zlib.c, native 64-bit / ARM64 code) and libdeflate (host_libdeflate.c: a stream given whole), on
 * the game's own z_stream structures.
 *
 * The game's users of zlib (found from its calls; nothing else calls into its zlib):
 *   00828e90  the "ZDecode" thread (FileController.cpp): the streamed resources, decoded as their compressed pieces
 *             arrive from the reader -- into the resource's buffer, or 64 KB at a time to a callback
 *   00421ec0  a whole buffer at once (inflate with Z_FINISH)
 * 00421e00 (compress, level 9: deflate with Z_FINISH) is called by nothing in this exe: the deflate overrides below are
 * unreachable here (kept with the others: they are zlib's entry points).
 * Entry points (cdecl, as zlib's; inflateInit_ 00c70980 and deflateInit_ 00c6e330 are inlined into their callers,
 * which then call the *Init2_ ones):
 *   00c70810 inflateInit2_(strm, windowBits, version, stream_size)    00c709a0 inflate(strm, flush)    00c707a0 inflateEnd(strm)
 *   00c6e360 deflateInit2_(strm, level, method, windowBits, memLevel, strategy, version, stream_size)
 *   00c6ea00 deflate(strm, flush)    00c6eeb0 deflateEnd(strm)
 *
 * The guest z_stream (1.1.4, 32-bit, 0x38 bytes): next_in 0, avail_in 4, total_in 8, next_out 0c, avail_out 10,
 * total_out 14, msg 18, state 1c, zalloc 20, zfree 24, opaque 28, data_type 2c, adler 30, reserved 34. Its `state`
 * (opaque to the callers) holds a tag of the native stream (ZTAG | index); the guest buffers are used in place
 * (xrc_mem + address), and after each call the counters and pointers are written back as zlib 1.1.4 would.
 * A stream whose state is no tag of ours (XRC_ZLIB=old: the original code, to compare) goes to the translation, so
 * both can never mix on one stream.
 * inflateInit2 only checks windowBits (as zlib's does); zlib's own state (~7 KB, zeroed) is made at the first inflate
 * call that needs zlib -- most streams never do (libdeflate has them whole).
 *
 * inflate gives up the GIL for its work (only the caller's buffers and the stream's own native state are touched: the
 * other guest threads go on meanwhile -- the main thread no longer waits for the loader's decompression to get a turn),
 * but not for a small call: input and output both under ZSMALL (64 KB), or a first call whose input is (libdeflate
 * decodes the game's few-KB cache blocks in microseconds; a GIL hand-over under contention costs 0.2-4 ms) -- an output
 * of more than ZSMALL there is decoded again without the GIL.
 *
 * XRC_ZLIB_STATS=1 (tools builds): every 5 s that zlib worked, the streams, calls, bytes in / out and time, how many
 * streams had all of their input in their first call, the decodes made again (a buffer too small), the streams over our
 * buffers' budget, and the decodes that kept the GIL. */
#define Z_PREFIX
#define Z_SOLO
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <pthread.h>
#include "xrc.h"
#include "xrc_rt.h"
#include "zlib/zlib.h"
#include "libdeflate/libdeflate.h"

#define ZTAG 0x7a000000u
#define ZMAX 256
#define ZSMALL (64u << 10)               /* (a call under it keeps the GIL: above) */
#define LD_BUDGET ((size_t)128 << 20)    /* (the libdeflate path's buffers, all the streams' at once: below) */
typedef struct {
	z_stream s;
	int used, deflating, wb;
	int zinit; /* (inflate: zlib's state made -- put off until a call needs zlib) */
	/* the libdeflate path: the stream decoded whole at its first call (fast), its output kept here when the game's buffer
	 * was smaller (pend: handed out as it asks; pend_res its part of ld_held), and `held` bytes of its input not yet
	 * reported consumed (below) */
	int fast;
	unsigned char *pend;
	size_t pend_n, pend_at, pend_res;
	u32 held, tin, tout, adler;
} ZS;
static ZS zs[ZMAX];
static pthread_mutex_t zs_lock = PTHREAD_MUTEX_INITIALIZER;

static voidpf z_alloc(voidpf op, uInt n, uInt sz) { (void)op; return calloc(n, sz); }
static void z_free(voidpf op, voidpf p) { (void)op; free(p); }

/* XRC_ZLIB=old: the game's own zlib 1.1.4 (translated); XRC_ZLIB=zlib: zlib 1.3.1 only (no libdeflate) */
static int zmode = -1; /* 0 libdeflate + zlib, 1 zlib, 2 old */
static int mode(void) {
	if (zmode < 0) { const char *e = xrc_getenv("XRC_ZLIB"); zmode = e && !strcmp(e, "old") ? 2 : e && !strcmp(e, "zlib") ? 1 : 0; }
	return zmode;
}
static int use_old(void) { return mode() == 2; }
static ZS *zs_of(u32 strm) {
	u32 t = strm ? M32(strm + 0x1c) : 0;
	if ((t & 0xff000000u) != ZTAG || (t & 0xffffffu) >= ZMAX || !zs[t & 0xffffffu].used) return 0;
	return &zs[t & 0xffffffu];
}
static ZS *zs_new(u32 strm, int deflating) {
	int k;
	pthread_mutex_lock(&zs_lock);
	for (k = 0; k < ZMAX && zs[k].used; k++) {}
	if (k < ZMAX) { memset(&zs[k], 0, sizeof zs[k]); zs[k].used = 1; zs[k].deflating = deflating; }
	pthread_mutex_unlock(&zs_lock);
	if (k == ZMAX) return 0;
	zs[k].s.zalloc = z_alloc;
	zs[k].s.zfree = z_free;
	M32(strm + 0x1c) = ZTAG | (u32)k;
	return &zs[k];
}
static void zs_drop(u32 strm, ZS *z) {
	pthread_mutex_lock(&zs_lock);
	z->used = 0;
	pthread_mutex_unlock(&zs_lock);
	M32(strm + 0x1c) = 0;
}
/* the guest's buffers into the native stream, and back */
static void zs_in(ZS *z, u32 strm) {
	z->s.next_in = xrc_mem + M32(strm + 0x00);
	z->s.avail_in = M32(strm + 0x04);
	z->s.next_out = xrc_mem + M32(strm + 0x0c);
	z->s.avail_out = M32(strm + 0x10);
}
static void zs_out(ZS *z, u32 strm) {
	M32(strm + 0x00) = (u32)(z->s.next_in - xrc_mem);
	M32(strm + 0x04) = z->s.avail_in;
	M32(strm + 0x08) = (u32)z->s.total_in;
	M32(strm + 0x0c) = (u32)(z->s.next_out - xrc_mem);
	M32(strm + 0x10) = z->s.avail_out;
	M32(strm + 0x14) = (u32)z->s.total_out;
	M32(strm + 0x18) = 0; /* msg: none (the callers print the code) */
	M32(strm + 0x2c) = (u32)z->s.data_type;
	M32(strm + 0x30) = (u32)z->s.adler;
}
static void ret(XCtx *c, int v) { c->eax = (u32)v; xrc_cdecl_ret(c); }
/* the GIL through an inflate call: *g 1 held (kept while the call is small), 2 given up here (taken again at its end) */
static void gil_drop(int *g) { if (*g == 1) { xrc_gil_release(); *g = 2; } }
static void gil_back(int g) { if (g == 2) xrc_gil_acquire(); }

/* ---------------------------------------------------------------- statistics (XRC_ZLIB_STATS=1, tools builds) */
static int stats = -1;
static unsigned long long st_streams, st_calls, st_in, st_out, st_ns, st_whole, st_fast, st_fast_buf, st_miss, st_miss_ns, st_redo, st_big, st_kept, st_t0;
static unsigned long long wall_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec; }
static unsigned long long now_ns(void) { struct timespec ts; clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts); /* (this thread's CPU time: no wait for the GIL counted) */ return (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec; }
static int st_on(void) {
	if (stats < 0) stats = xrc_tool_env("XRC_ZLIB_STATS") != 0;
	return stats;
}
/* one of the libdeflate path's counters (st_redo, st_big) */
static void st_add(unsigned long long *v, unsigned long long n) {
	if (!n || !st_on()) return;
	pthread_mutex_lock(&zs_lock);
	*v += n;
	pthread_mutex_unlock(&zs_lock);
}
/* kind: 0 zlib / the original, 1 libdeflate (whole into the game's buffer), 2 libdeflate (whole, through our buffer),
 * 3 libdeflate tried and given up (the stream comes in pieces, or is over the budget: zlib then; ns: the time lost);
 * kept: a decode made with the GIL kept */
static void st_note(unsigned long long ns, unsigned long long in, unsigned long long out, int first, int whole, int kind, int kept) {
	if (!st_on()) return;
	pthread_mutex_lock(&zs_lock);
	if (kind == 3) { st_miss++; st_miss_ns += ns; st_ns += ns; }
	else { st_calls++; st_in += in; st_out += out; st_ns += ns; st_streams += first; st_whole += first && whole; st_fast += kind == 1; st_fast_buf += kind == 2; st_kept += kept != 0; }
	if (!st_t0) st_t0 = wall_ns();
	if (wall_ns() - st_t0 > 5000000000ull) {
		xrc_log("xrc: zlib%s (last %.1f s): %llu streams (%llu whole in their first call; libdeflate %llu + %llu through a buffer, "
		        "%llu decodes made again, %llu over the %u MB budget, %llu tried in vain %.1f ms), %llu inflate calls (%llu decodes kept the GIL), "
		        "%.1f MB in -> %.1f MB out, %.1f ms CPU (%.0f MB/s out)\n",
		        mode() == 2 ? " 1.1.4 (XRC_ZLIB=old)" : mode() == 1 ? " 1.3.1 only (XRC_ZLIB=zlib)" : "", (double)(wall_ns() - st_t0) / 1e9,
		        st_streams, st_whole, st_fast, st_fast_buf, st_redo, st_big, (unsigned)(LD_BUDGET >> 20), st_miss, st_miss_ns / 1e6, st_calls, st_kept,
		        st_in / 1048576.0, st_out / 1048576.0, st_ns / 1e6, st_ns ? st_out / 1048576.0 / (st_ns / 1e9) : 0.0);
		st_streams = st_calls = st_in = st_out = st_ns = st_whole = st_fast = st_fast_buf = st_miss = st_miss_ns = st_redo = st_big = st_kept = 0;
		st_t0 = wall_ns();
	}
	pthread_mutex_unlock(&zs_lock);
}

/* ---------------------------------------------------------------- the libdeflate path
 * At a stream's first inflate call, libdeflate tries to decode all of it from the input given (most of the game's
 * streams come whole: its resources read in one piece). Into the game's output buffer if it fits; else into a buffer of
 * ours, then handed out as the game asks (the ZDecode thread takes 64 KB at a time). A stream whose input comes in
 * pieces fails there (truncated) and goes to zlib from the start -- nothing was reported consumed.
 * Until the last of the output has been handed out, the stream's last input bytes (its adler32 trailer) are not
 * reported consumed: the ZDecode thread waits for the next piece of input as soon as avail_in is 0, which zlib, too,
 * only lets happen at the very end.
 * Our buffers: LD_BUDGET (128 MB) for all the streams' at once -- a stream whose output would take more goes to zlib
 * (streaming: no buffer). A buffer's size is first guessed from the input and the last such stream's output / input
 * (ld_ratio), and doubled while too small (each try a decode from the start: st_redo). */
static size_t ld_held;        /* (the bytes of our buffers, tries included) */
static unsigned ld_ratio = 4; /* (the last buffered stream's output / input, rounded up: 4..64) */
static int ld_reserve(size_t n) {
	size_t h = __atomic_load_n(&ld_held, __ATOMIC_RELAXED);
	do {
		if (n > LD_BUDGET - h) return 0;
	} while (!__atomic_compare_exchange_n(&ld_held, &h, h + n, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
	return 1;
}
static void ld_unreserve(size_t n) { if (n) __atomic_sub_fetch(&ld_held, n, __ATOMIC_RELAXED); }
static void ld_pend_free(ZS *z) {
	free(z->pend);
	ld_unreserve(z->pend_res);
	z->pend = 0;
	z->pend_n = z->pend_at = z->pend_res = 0;
}
static _Thread_local struct libdeflate_decompressor *ld;
static enum libdeflate_result ld_run(ZS *z, const void *in, size_t n_in, void *out, size_t n_out, size_t *iu, size_t *ou) {
	return z->wb > 0 ? libdeflate_zlib_decompress_ex(ld, in, n_in, out, n_out, iu, ou) : libdeflate_deflate_decompress_ex(ld, in, n_in, out, n_out, iu, ou);
}
/* the whole output into a buffer of ours (z->pend; *iu: the input the stream took) -- 0: over the budget, no memory, or
 * not decodable whole (zlib then) */
static int ld_buffered(ZS *z, const unsigned char *in, size_t n_in, size_t n_out, size_t *iu) {
	size_t q = __atomic_load_n(&ld_ratio, __ATOMIC_RELAXED), cap = n_in * (q + q / 4 + 1), ou = 0;
	unsigned long long redo = 0;
	if (cap < n_out * 2) cap = n_out * 2; /* (the output is more than the game's buffer) */
	if (cap < ((size_t)1 << 20)) cap = (size_t)1 << 20;
	if (cap > LD_BUDGET) cap = LD_BUDGET;
	for (;;) {
		unsigned char *b;
		enum libdeflate_result r;
		if (!ld_reserve(cap)) { st_add(&st_redo, redo); st_add(&st_big, 1); return 0; }
		if (!(b = (unsigned char *)malloc(cap))) { ld_unreserve(cap); st_add(&st_redo, redo); return 0; }
		r = ld_run(z, in, n_in, b, cap, iu, &ou);
		if (r == LIBDEFLATE_SUCCESS) {
			if (cap - ou >= ((size_t)1 << 20)) { /* (the guess's unused part given back) */
				unsigned char *nb = (unsigned char *)realloc(b, ou ? ou : 1);
				if (nb) { b = nb; ld_unreserve(cap - ou); cap = ou; }
			}
			z->pend = b;
			z->pend_n = ou;
			z->pend_at = 0;
			z->pend_res = cap;
			q = n_in ? (ou + n_in - 1) / n_in : 4;
			__atomic_store_n(&ld_ratio, (unsigned)(q < 4 ? 4 : q > 64 ? 64 : q), __ATOMIC_RELAXED);
			st_add(&st_redo, redo);
			return 1;
		}
		free(b);
		ld_unreserve(cap);
		if (r != LIBDEFLATE_INSUFFICIENT_SPACE || cap >= LD_BUDGET) {
			st_add(&st_redo, redo);
			if (r == LIBDEFLATE_INSUFFICIENT_SPACE) st_add(&st_big, 1);
			return 0;
		}
		cap = cap > LD_BUDGET / 2 ? LD_BUDGET : cap * 2;
		redo++;
	}
}
/* hands out what is pending into the game's buffer; the return code as zlib's (in_used: this call reported input
 * consumed -- progress, as output is) */
static int ld_serve(ZS *z, u32 strm, int flush, int in_used) {
	u32 o = M32(strm + 0x0c), n = M32(strm + 0x10);
	size_t k = z->pend_n - z->pend_at;
	if (k > n) k = n;
	if (k) memcpy(xrc_mem + o, z->pend + z->pend_at, k);
	z->pend_at += k;
	z->tout += (u32)k;
	M32(strm + 0x0c) = o + (u32)k;
	M32(strm + 0x10) = n - (u32)k;
	M32(strm + 0x14) = z->tout;
	if (z->pend_at < z->pend_n) return (k == 0 && !in_used) || flush == Z_FINISH ? Z_BUF_ERROR : Z_OK;
	/* all of it out: the input held back is consumed now */
	M32(strm + 0x00) += z->held;
	M32(strm + 0x04) -= z->held;
	z->tin += z->held;
	z->held = 0;
	M32(strm + 0x08) = z->tin;
	ld_pend_free(z);
	return Z_STREAM_END;
}
/* the first call: 1 if libdeflate took the stream (*rv: inflate's return), 0 to go to zlib. The GIL (*gil, gil_drop):
 * kept for a small input as long as the output is at most ZSMALL, else given up */
static int ld_first(ZS *z, u32 strm, int flush, int *rv, int *kind, int *gil) {
	const unsigned char *in = xrc_mem + M32(strm + 0x00);
	size_t n_in = M32(strm + 0x04), n_out = M32(strm + 0x10), try_out = n_out, iu = 0, ou = 0;
	enum libdeflate_result r;
	if (!ld && !(ld = libdeflate_alloc_decompressor())) return 0;
	if (*gil == 1 && n_in < ZSMALL) { if (try_out > ZSMALL) try_out = ZSMALL; } /* (with the GIL: ZSMALL out at most) */
	else gil_drop(gil);
	r = ld_run(z, in, n_in, xrc_mem + M32(strm + 0x0c), try_out, &iu, &ou);
	if (r == LIBDEFLATE_INSUFFICIENT_SPACE && try_out < n_out) { /* (more than ZSMALL: again, without the GIL) */
		gil_drop(gil);
		st_add(&st_redo, 1);
		r = ld_run(z, in, n_in, xrc_mem + M32(strm + 0x0c), n_out, &iu, &ou);
	}
	if (r == LIBDEFLATE_INSUFFICIENT_SPACE) { /* (whole, but more than the game's buffer: into ours) */
		gil_drop(gil);
		if (!ld_buffered(z, in, n_in, n_out, &iu)) return 0;
	} else if (r != LIBDEFLATE_SUCCESS)
		return 0;
	z->fast = 1;
	z->adler = z->wb > 0 && iu >= 4 ? (u32)in[iu - 4] << 24 | (u32)in[iu - 3] << 16 | (u32)in[iu - 2] << 8 | in[iu - 1] : 1;
	z->held = z->pend ? (iu >= 4 ? 4 : (u32)iu) : 0;
	z->tin = (u32)iu - z->held;
	M32(strm + 0x00) += z->tin;
	M32(strm + 0x04) -= z->tin;
	M32(strm + 0x08) = z->tin;
	M32(strm + 0x18) = 0;
	M32(strm + 0x2c) = 0;
	M32(strm + 0x30) = z->adler;
	if (!z->pend) { /* (all of it in the game's buffer) */
		z->tout = (u32)ou;
		M32(strm + 0x0c) += (u32)ou;
		M32(strm + 0x10) -= (u32)ou;
		M32(strm + 0x14) = z->tout;
		*rv = Z_STREAM_END;
		*kind = 1;
		return 1;
	}
	*rv = ld_serve(z, strm, flush, z->tin > 0);
	*kind = 2;
	return 1;
}

/* ---------------------------------------------------------------- inflate */
/* inflateInit2's check of windowBits (zlib 1.3.1's inflateReset2): -15..-8 raw deflate, 0 or 8..15 zlib, +16 gzip,
 * +32 either */
static int wb_ok(int wb) {
	if (wb < 0) {
		if (wb < -15) return 0;
		wb = -wb;
	} else if (wb < 48)
		wb &= 15;
	return !wb || (wb >= 8 && wb <= 15);
}
void XRC_CC xo_00c70810(XCtx *c) { /* inflateInit2_(strm, windowBits, version, stream_size) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	int wb = (int)xrc_arg(c, 1);
	ZS *z;
	if (use_old()) { if (!orig) orig = xrc_translation_of(0x00c70810u); orig(c); return; }
	if (!strm) { ret(c, Z_STREAM_ERROR); return; }
	if (!(z = zs_new(strm, 0))) { xrc_log("xrc: zlib: more than %d streams at once\n", ZMAX); ret(c, Z_MEM_ERROR); return; }
	if (!wb_ok(wb)) { zs_drop(strm, z); ret(c, Z_STREAM_ERROR); return; } /* (zlib's state itself: at the first call that needs it) */
	z->wb = wb;
	M32(strm + 0x08) = M32(strm + 0x14) = 0; /* total_in / total_out */
	M32(strm + 0x18) = 0;
	ret(c, Z_OK);
}
void XRC_CC xo_00c709a0(XCtx *c) { /* inflate(strm, flush) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	int flush = (int)xrc_arg(c, 1), r, first, gil, kind = 0;
	ZS *z = zs_of(strm);
	unsigned long long t0, ns, in0, out0;
	if (!z || z->deflating) { /* (XRC_ZLIB=old: the translation, timed the same way) */
		u32 ai = strm ? M32(strm + 4) : 0, ao = strm ? M32(strm + 0x10) : 0, ti = strm ? M32(strm + 8) : 1, to = strm ? M32(strm + 0x14) : 1;
		if (!orig) orig = xrc_translation_of(0x00c709a0u);
		t0 = now_ns();
		orig(c);
		if (strm && !z) st_note(now_ns() - t0, ai - M32(strm + 4), ao - M32(strm + 0x10), !ti && !to, c->eax == Z_STREAM_END, 0, 0);
		return;
	}
	if (z->fast) { /* (libdeflate had all of it: what is left of its output) */
		t0 = now_ns();
		out0 = M32(strm + 0x10);
		r = z->pend ? ld_serve(z, strm, flush, 0) : Z_STREAM_END;
		st_note(now_ns() - t0, 0, out0 - M32(strm + 0x10), 0, 0, 0, 0);
		ret(c, r);
		return;
	}
	first = z->s.total_in == 0 && z->s.total_out == 0;
	gil = xrc_gil_held();
	t0 = now_ns();
	if (first && mode() == 0 && ((z->wb >= 8 && z->wb <= 15) || (z->wb <= -8 && z->wb >= -15))) {
		in0 = M32(strm + 0x04); out0 = M32(strm + 0x10);
		if (ld_first(z, strm, flush, &r, &kind, &gil)) {
			ns = now_ns() - t0;
			gil_back(gil);
			st_note(ns, in0 - M32(strm + 0x04), out0 - M32(strm + 0x10), 1, r == Z_STREAM_END || z->pend != 0, kind, gil == 1);
			ret(c, r);
			return;
		}
		st_note(now_ns() - t0, 0, 0, 0, 0, 3, 0);
		t0 = now_ns();
	}
	if (!z->zinit) { /* (zlib's state, put off until now; windowBits was checked at init: only memory can fail) */
		if ((r = inflateInit2(&z->s, z->wb)) != Z_OK) { gil_back(gil); ret(c, r); return; }
		z->zinit = 1;
	}
	zs_in(z, strm);
	in0 = z->s.avail_in; out0 = z->s.avail_out;
	if (in0 >= ZSMALL || out0 >= ZSMALL) gil_drop(&gil);
	r = inflate(&z->s, flush);
	ns = now_ns() - t0;
	gil_back(gil);
	st_note(ns, in0 - z->s.avail_in, out0 - z->s.avail_out, first, r == Z_STREAM_END, 0, gil == 1);
	zs_out(z, strm);
	ret(c, r);
}
void XRC_CC xo_00c707a0(XCtx *c) { /* inflateEnd(strm) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	ZS *z = zs_of(strm);
	if (!z || z->deflating) { if (!orig) orig = xrc_translation_of(0x00c707a0u); orig(c); return; }
	if (z->zinit) inflateEnd(&z->s);
	ld_pend_free(z);
	zs_drop(strm, z);
	ret(c, Z_OK);
}

/* ---------------------------------------------------------------- deflate (unreachable in this exe: nothing calls 00421e00) */
void XRC_CC xo_00c6e360(XCtx *c) { /* deflateInit2_(strm, level, method, windowBits, memLevel, strategy, version, stream_size) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	int r;
	ZS *z;
	if (use_old()) { if (!orig) orig = xrc_translation_of(0x00c6e360u); orig(c); return; }
	if (!strm) { ret(c, Z_STREAM_ERROR); return; }
	if (!(z = zs_new(strm, 1))) { xrc_log("xrc: zlib: more than %d streams at once\n", ZMAX); ret(c, Z_MEM_ERROR); return; }
	r = deflateInit2(&z->s, (int)xrc_arg(c, 1), (int)xrc_arg(c, 2), (int)xrc_arg(c, 3), (int)xrc_arg(c, 4), (int)xrc_arg(c, 5));
	if (r != Z_OK) { zs_drop(strm, z); ret(c, r); return; }
	M32(strm + 0x08) = M32(strm + 0x14) = 0;
	M32(strm + 0x18) = 0;
	ret(c, Z_OK);
}
void XRC_CC xo_00c6ea00(XCtx *c) { /* deflate(strm, flush) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	int r;
	ZS *z = zs_of(strm);
	if (!z || !z->deflating) { if (!orig) orig = xrc_translation_of(0x00c6ea00u); orig(c); return; }
	zs_in(z, strm);
	r = deflate(&z->s, (int)xrc_arg(c, 1));
	zs_out(z, strm);
	ret(c, r);
}
void XRC_CC xo_00c6eeb0(XCtx *c) { /* deflateEnd(strm) */
	static XFn orig;
	u32 strm = xrc_arg(c, 0);
	int r;
	ZS *z = zs_of(strm);
	if (!z || !z->deflating) { if (!orig) orig = xrc_translation_of(0x00c6eeb0u); orig(c); return; }
	r = deflateEnd(&z->s);
	zs_drop(strm, z);
	ret(c, r == Z_DATA_ERROR ? Z_DATA_ERROR : Z_OK);
}
