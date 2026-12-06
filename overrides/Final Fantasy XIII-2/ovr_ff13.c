/* ovr_ff13.c - "fast" overrides ported from FF13 (2026-11-28: Final Fantasy XIII/ovr_simd.c, the same engine): the
 * functions whose XIII-2 code is FF13's instruction for instruction (addresses and constants remapped; the
 * structure offsets that moved -- wave phases 00b8c380 +4, bone moves 00c0e1a0 entries 32 bytes / bone at +0x10 --
 * adapted). Their entries are in ovr_simd.c's xrc_manual_simd.
 *
 * From FF13's ovr_simd.c: "fast" overrides (overrides.tsv kind fast): hand-written versions of hot vector-math functions of the
 * game. The originals are unoptimized compiler output that stores every intermediate __m128 to its stack frame and
 * reads it back (~100 instructions for a matrix * vector); these compute the same values with the same operations in
 * the same order (so bit-identical, NaNs included), and write the same results. The translator calls xo_<addr>
 * directly; the dispatcher maps the address to it too (xrc_manual_simd). The stack below the caller's esp (the
 * original's dead locals) is not written.
 *
 * XRC_FAST_CHECK=1: each call also runs the translation and compares what it wrote with ours (a mismatch is
 * reported, the first few in detail). XRC_NO_FAST=1: the translations only (to compare speed); XRC_FAST_SKIP=addr,..
 * (hex) only those. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "xrc_rt.h"
#include "hle_d3d9.h" /* (the device state: 00eac800) */
#include "xrc_mem.h"

static int fast_mode = -1; /* 0 ours, 1 ours checked against the translation, 2 the translation */
static int mode_init(void) {
	fast_mode = xrc_getenv("XRC_NO_FAST") ? 2 : xrc_tool_env("XRC_FAST_CHECK") ? 1 : 0;
	return fast_mode;
}
/* (inline, as the returns below: these run tens of thousands of times a frame, mostly for a few instructions of work) */
static inline __attribute__((always_inline)) int mode(void) { return __builtin_expect(fast_mode >= 0, 1) ? fast_mode : mode_init(); }
static inline __attribute__((always_inline)) void ovr_stdcall_ret(XCtx *c, int nargs) { c->eip = M32(c->esp); c->esp += 4u + 4u * (u32)nargs; }
static inline __attribute__((always_inline)) void ovr_cdecl_ret(XCtx *c) { c->eip = M32(c->esp); c->esp += 4u; }
#define xrc_stdcall_ret ovr_stdcall_ret
#define xrc_cdecl_ret ovr_cdecl_ret
static unsigned long long n_checked, n_bad;
/* per function: the mismatches and the largest difference of a float lane in ulps (its bits as an ordered integer) */
static struct { u32 addr; const char *what; unsigned long long bad; u32 ulp; } tally[32];
static int ntally;
static s32 ord_(u32 u) { return (u & 0x80000000u) ? (s32)(0x80000000u - (u & 0x7fffffffu)) : (s32)u; }
static void tally_bad(const char *what, u32 addr, const void *ours, u32 at, unsigned n) {
	int i;
	unsigned k;
	for (i = 0; i < ntally && tally[i].addr != addr; i++) {}
	if (i == ntally) { if (ntally == 32) return; tally[i].addr = addr; tally[i].what = what; ntally++; }
	tally[i].bad++;
	for (k = 0; k + 4 <= n; k += 4) {
		long long d = (long long)ord_(*(const u32 *)((const u8 *)ours + k)) - ord_(M32(at + k));
		u32 a = (u32)(d < 0 ? (d < -0x7fffffffll ? 0x7fffffff : -d) : (d > 0x7fffffff ? 0x7fffffff : d));
		if (a > tally[i].ulp) tally[i].ulp = a;
	}
}
static void tally_print(void) {
	int i;
	for (i = 0; i < ntally; i++) fprintf(stderr, "xrc:   %08x %s: %llu mismatches, up to %u ulp\n", tally[i].addr, tally[i].what, tally[i].bad, tally[i].ulp);
}
static void check(const char *what, u32 addr, const void *ours, u32 at, unsigned n) {
	static struct { u32 addr; unsigned long long n; } per[64];
	static int nper;
	int pi;
	n_checked++;
	for (pi = 0; pi < nper && per[pi].addr != addr; pi++) {}
	if (pi == nper && nper < 64) { per[pi].addr = addr; per[pi].n = 0; nper++; }
	if (pi < 64) per[pi].n++;
	if (pi < 64 && (per[pi].n & (per[pi].n - 1)) == 0 && per[pi].n >= 1024) /* (each function's count, at powers of two) */
		fprintf(stderr, "xrc: fast check: %08x %s: %llu calls checked (%llu mismatches in all)\n", addr, what, per[pi].n, n_bad);
	if (memcmp(ours, xrc_mem + at, n)) {
		tally_bad(what, addr, ours, at, n);
		if (++n_bad <= 10) {
			unsigned k;
			fprintf(stderr, "xrc: FAST MISMATCH %08x (%s) at %08x: ours", addr, what, at);
			for (k = 0; k < n; k += 4) fprintf(stderr, " %08x", *(const u32 *)((const u8 *)ours + k));
			fprintf(stderr, ", original");
			for (k = 0; k < n; k += 4) fprintf(stderr, " %08x", M32(at + k));
			fprintf(stderr, "\n");
		}
	}
	if ((n_checked & 0xffffff) == 0) { fprintf(stderr, "xrc: fast check: %llu calls checked, %llu mismatches\n", n_checked, n_bad); tally_print(); }
}
/* XRC_FAST_SKIP=addr,addr (hex): those functions use their translations (A/B, bisecting) */
static int fast_skip(u32 a) {
	const char *e = xrc_tool_env("XRC_FAST_SKIP");
	char *q;
	while (e && *e) {
		if ((u32)strtoul(e, &q, 16) == a) return 1;
		if (q == e) break;
		e = *q ? q + 1 : q;
	}
	return 0;
}
#define ORIG(addr_) static XFn orig; if (!orig) orig = xrc_translation_of(addr_)
#define ORIGS(addr_) ORIG(addr_); { static signed char skip_ = -1; if (skip_ < 0) skip_ = (signed char)fast_skip(addr_); if (skip_) md = 2; }
/* x86's own mulps / addps / minps / maxps, operands as the original has them. With -ffast-math (its finite-math-only)
 * the compiler may swap the operands of _mm_max_ps & co: on x86 a NaN makes maxps / minps return the second operand,
 * and of two NaNs mulps / addps return the first -- swapped, the result differs. Aabb::Extended came out
 * max(p, this.max) for the original's max(this.max, p) (906 mismatches in a battle, Matrix44::Mul 12). */
#if defined(XRC_VEC) && defined(__x86_64__) && defined(__AVX__)
#define EXOP(name_, ins_) static inline X128 name_(X128 a, X128 b) { X128 r; __asm__(ins_ " %2, %1, %0" : "=x"(r.v) : "x"(a.v), "x"(b.v)); return r; }
EXOP(ex_mulps, "vmulps") EXOP(ex_addps, "vaddps") EXOP(ex_subps, "vsubps") EXOP(ex_minps, "vminps") EXOP(ex_maxps, "vmaxps")
#elif defined(XRC_VEC) && defined(__x86_64__)
#define EXOP(name_, ins_) static inline X128 name_(X128 a, X128 b) { __asm__(ins_ " %1, %0" : "+x"(a.v) : "x"(b.v)); return a; }
EXOP(ex_mulps, "mulps") EXOP(ex_addps, "addps") EXOP(ex_subps, "subps") EXOP(ex_minps, "minps") EXOP(ex_maxps, "maxps")
#else
#define ex_mulps xv_mulps
#define ex_addps xv_addps
#define ex_subps xv_subps
#define ex_minps xv_minps
#define ex_maxps xv_maxps
#endif

/* 00455840: thiscall Vec4 *Vec4::operator=(const Vec4 *v) -- 4 floats copied through the x87 (fld / fstp: a
 * signaling NaN comes out quiet); returns this */
static u32 x87_copy(u32 u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu) && !(u & 0x400000u) ? u | 0x400000u : u; }

/* 00a6b650: thiscall Matrix44 *Matrix44::Transposed(Matrix44 *out) -- out = the transpose of this (all 16 read before
 * any is written: lane moves only, exact); returns out */
static void m44_transpose(const X128 *r, X128 *o) {
	int i, j;
	for (i = 0; i < 4; i++)
		for (j = 0; j < 4; j++) o[i].u[j] = r[j].u[i];
}
void XRC_CC xo_00a6b650(XCtx *c) {
	u32 t = c->ecx, out = M32(c->esp + 4);
	X128 r[4], o[4];
	int md = mode(), k;
	ORIGS(0x00a6b650u);
	if (md == 2) { orig(c); return; }
	for (k = 0; k < 4; k++) XLD(r[k], t + 16u * (u32)k);
	m44_transpose(r, o);
	if (md == 1) { orig(c); check("Matrix44::Transposed", 0x00a6b650u, o, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, o[k]);
	c->eax = out;
	xrc_stdcall_ret(c, 1);
}

/* 00b99110: Matrix44::Abs(out) -- each row maxps(0 - r, r); all four rows read first; returns out */
void XRC_CC xo_00b99110(XCtx *c) {
	u32 t = c->ecx, out = M32(c->esp + 4);
	X128 m[4], r[4], z;
	memset(&z, 0, sizeof z);
	int md = mode(), k;
	ORIGS(0x00b99110u);
	if (md == 2) { orig(c); return; }
	for (k = 0; k < 4; k++) XLD(m[k], t + 16u * (u32)k);
	for (k = 0; k < 4; k++) r[k] = ex_maxps(ex_subps(z, m[k]), m[k]);
	if (md == 1) { orig(c); check("Matrix44::Abs", 0x00b99110u, r, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, r[k]);
	c->eax = out;
	xrc_stdcall_ret(c, 1);
}

/* ============================================================================================ the game's D3D9 proxy
 * The game wraps the device (00ec3970: flag 0x26e5160): its proxy's methods (00ec2xxx) unwrap and forward to the real
 * device's vtable -- ~30k calls a frame in battle (SetVertexShaderConstantF alone ~7000). Translated, each is a guest
 * function between the caller's vtable call and the HLE method; these do the same natively and call the device's
 * method as a translated call would (an inline cache per site, XCALL in xrc.h). Same stack writes, same registers. */
#if !defined(XRC_INGAME) && !defined(XRC_NO_IC)
static inline void px_call(XCtx *c, u32 t, XIc *ic, u32 ra) {
	if (t == ic->addr) {
		XRC_PREEMPT()
		if (ic->imp) xrc_imp_enter(ic->imp - 1u);
		XRC_DS_PUSH(t) ic->fn(c); XRC_DS_POP()
		if (c->eip != ra) xrc_bad_return(c, t);
	} else xrc_dispatch_ic(c, t, ic);
}
#else
static inline void px_call(XCtx *c, u32 t, void *ic, u32 ra) { (void)ic; (void)ra; xrc_dispatch(c, t); }
#define XIc int
#endif


/* the CRT's floor / ceil (VC9, SSE2 entries: cdecl double on the stack, the result in st0): exact in any
 * implementation. ~200 calls a frame each (field / battle). And 00cebf70, __libm_sse2_pow or atan2 (xmm0, xmm1 ->
 * xmm0): which one, XRC_FAST_CHECK says (fn_probe). */
static unsigned long long n_fbad;
static void crt_check(XCtx *c, const char *name, double r) {
	static unsigned long long nc;
	double o = c->st0;
	n_checked++;
	if (memcmp(&o, &r, 8) && !(o != o && r != r) && ++n_fbad <= 10)
		fprintf(stderr, "xrc: FAST MISMATCH %s: ours %.17g, original %.17g\n", name, r, o);
	if (++nc, (nc & (nc - 1)) == 0 && nc >= 1024) fprintf(stderr, "xrc: fast check: floor/ceil: %llu calls checked (%llu mismatches)\n", nc, n_fbad);
}
#define CRT_ROUND(addr_, name_, fn_)                                                        \
	void XRC_CC xo_##addr_(XCtx *c) {                                                     \
		double x, r;                                                                      \
		int md = mode();                                                                  \
		ORIGS(0x##addr_##u);                                                               \
		if (md == 2) { orig(c); return; }                                                 \
		x = f64_of(M64(c->esp + 4));                                                      \
		r = fn_(x);                                                                       \
		if (md == 1) { orig(c); crt_check(c, name_, r); return; }                         \
		c->st0 = r;                                                                       \
		xrc_cdecl_ret(c);                                                                 \
	}
CRT_ROUND(00cec490, "floor", floor)
CRT_ROUND(00cec810, "ceil", ceil)
void XRC_CC xo_00cebf70(XCtx *c) {
	/* __libm_sse2_atan2(y = xmm0, x = xmm1) -> xmm0 (probed: host atan2 equal on 99.97% of the field's calls, the rest
	 * an ulp of a double off; every caller seen rounds to float at once). Check mode: mismatches as floats */
	double y = c->x[0].d[0], x = c->x[1].d[0], r = atan2(y, x);
	int md = mode();
	ORIGS(0x00cebf70u);
	if (md == 2) { orig(c); return; }
	if (md == 1) {
		static unsigned long long n, nbad;
		float a, b;
		orig(c);
		a = (float)r; b = (float)c->x[0].d[0];
		n_checked++; n++;
		if (memcmp(&a, &b, 4) && !(a != a && b != b) && ++nbad <= 10)
			fprintf(stderr, "xrc: FAST MISMATCH 00cebf70 atan2(%.9g, %.9g): ours %.9g, original %.9g (as floats)\n", y, x, a, b);
		if ((n & (n - 1)) == 0 && n >= 1024) fprintf(stderr, "xrc: fast check: 00cebf70 atan2: %llu calls checked (%llu float mismatches)\n", n, nbad);
		return;
	}
	c->x[0].d[0] = r;
	c->x[0].d[1] = 0; /* (the original's high half: not read by any caller seen; zeroed) */
	xrc_cdecl_ret(c);
}

/* ============================================================================ small hot functions (battle and field)
 * Short functions high in both profiles (2026-11-21): the render layer's wrappers around the proxy device (*0x283eac0)
 * and a few loops. Each does natively what the original does -- the same stack writes (pushed arguments, return
 * addresses, saved registers), the same registers at each call and at the return -- and calls the device method (or
 * the guest function) as a translated call would: an inline cache per site, its return checked. XRC_FAST_SKIP=addr
 * (or XRC_NO_FAST=1) runs a translation instead. No XRC_FAST_CHECK comparison: their effects are calls. */
#if !defined(XRC_INGAME) && !defined(XRC_NO_IC)
static inline void g_call(XCtx *c, XFn f, u32 t, u32 ra) {
	XRC_PREEMPT()
	XRC_DS_PUSH(t) f(c); XRC_DS_POP()
	if (c->eip != ra) xrc_bad_return(c, t);
}
#else
static inline void g_call(XCtx *c, XFn f, u32 t, u32 ra) { (void)f; (void)ra; xrc_dispatch(c, t); }
#endif
/* a call: the return address at `at`, esp = at */
static inline void w_call(XCtx *c, u32 at, u32 t, XIc *ic, u32 ra) { M32(at) = ra; c->esp = at; px_call(c, t, ic, ra); }
#define W_HEAD(addr_) int md = mode(); ORIGS(0x##addr_##u); if (md == 2) { orig(c); return; }
#define W_DEV u32 d = M32(0x0516ba88u), vt = M32(d)

/* 00c1aa60 / 00c1aa80 / 00c1aa40: cdecl (reg, data[, n]): dev->SetVertexShaderConstantF(reg, data, n) (n = 4 / 1 for
 * the two-argument ones); eax = the method, ecx = the vtable, edx = reg at the call */
#define W_VSC(addr_, n_, ra_)                                                                                    \
	void XRC_CC xo_##addr_(XCtx *c) {                                                                     \
		static XIc ic = {0xffffffffu, 0, 0};                                                              \
		u32 sp = c->esp, a1 = M32(sp + 4), a2 = M32(sp + 8);                                              \
		W_HEAD(addr_)                                                                                     \
		W_DEV;                                                                                            \
		M32(sp - 4) = (n_) ? (u32)(n_) : M32(sp + 12); M32(sp - 8) = a2; M32(sp - 12) = a1; M32(sp - 16) = d; \
		c->eax = M32(vt + 0x178); c->ecx = vt; c->edx = a1;                                               \
		w_call(c, sp - 20, c->eax, &ic, ra_);                                                             \
		xrc_cdecl_ret(c);                                                                                 \
	}
W_VSC(00c1aa60, 0, 0x00c1aa7fu)
W_VSC(00c1aa80, 4, 0x00c1aa9cu)
W_VSC(00c1aa40, 1, 0x00c1aa5cu)

/* 00c1b380 / 00c1b440: cdecl (sampler, a, b, c[, lod]): dev->SetSamplerState(sampler, s0_ + k, tab_[arg k]) for
 * k = 0..2 (the address modes / the filters); 00c1b440 also SetSamplerState(sampler, 8 -- MIPMAPLODBIAS --,
 * (float)(char)lod * *0x10c7fb0), the float stored over its argument (and left in xmm0's low lane). push esi (esi =
 * the sampler; eax = the method, ecx = the vtable, edx = the value at each call; ecx = the bias, edx = the method at
 * the last) */
static inline void w_samp3(XCtx *c, u32 sp, u32 tab, u32 s0, const u32 *ra, XIc *ic) {
	u32 s = M32(sp + 4), k;
	M32(sp - 4) = c->esi;
	for (k = 0; k < 3; k++) {
		u32 v = M32(M32(sp + 8u + 4u * k) * 4u + tab);
		W_DEV;
		M32(sp - 8) = v; M32(sp - 12) = s0 + k; M32(sp - 16) = s; M32(sp - 20) = d;
		c->eax = M32(vt + 0x114); c->ecx = vt; c->edx = v; c->esi = s;
		w_call(c, sp - 24, c->eax, &ic[k], ra[k]);
	}
}
void XRC_CC xo_00c1b380(XCtx *c) {
	static XIc ic[3] = {{0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}};
	static const u32 ra[3] = {0x00c1b3a4u, 0x00c1b3c3u, 0x00c1b3e2u};
	u32 sp = c->esp;
	W_HEAD(00c1b380)
	w_samp3(c, sp, 0x022d9764u, 1, ra, ic);
	c->esi = M32(c->esp); c->esp += 4;
	xrc_cdecl_ret(c);
}
void XRC_CC xo_00c1b440(XCtx *c) {
	static XIc ic[4] = {{0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}};
	static const u32 ra[3] = {0x00c1b464u, 0x00c1b483u, 0x00c1b4a2u};
	u32 sp = c->esp, bits;
	float f;
	W_HEAD(00c1b440)
	w_samp3(c, sp, 0x022d9778u, 5, ra, ic);
	f = (float)(int)(signed char)M8(sp + 0x14) * MF32(0x00d79b18u);
	memcpy(&bits, &f, 4);
	M32(sp + 0x14) = bits;
	c->x[0].u[0] = bits;
	{
		u32 s = c->esi;
		W_DEV;
		M32(sp - 8) = bits; M32(sp - 12) = 8; M32(sp - 16) = s; M32(sp - 20) = d;
		c->eax = d; c->ecx = bits; c->edx = M32(vt + 0x114);
		w_call(c, sp - 24, c->edx, &ic[3], 0x00c1b4d1u);
	}
	c->esi = M32(c->esp); c->esp += 4;
	xrc_cdecl_ret(c);
}

/* 00c1b8b0: cdecl (mode, a, b, c): dev->SetRenderState(0x26248e4[mode * 4 + 2k]... the state table's three entries
 * for mode, 0x2624838[arg k]) for k = 0..2 (eax = the method, ecx = the vtable, edx = the state) */
void XRC_CC xo_00c1b8b0(XCtx *c) {
	static XIc ic[3] = {{0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}};
	static const u32 ra[3] = {0x00c1b8d8u, 0x00c1b900u, 0x00c1b928u};
	u32 sp = c->esp, k;
	W_HEAD(00c1b8b0)
	for (k = 0; k < 3; k++) {
		u32 v = M32(M32(sp + 8u + 4u * k) * 4u + 0x022d9744u), st = M32(M32(sp + 4) * 4u + 0x022d97a8u + 8u * k);
		W_DEV;
		M32(sp - 4) = v; M32(sp - 8) = st; M32(sp - 12) = d;
		c->eax = M32(vt + 0xe4); c->ecx = vt; c->edx = st;
		w_call(c, sp - 16, c->eax, &ic[k], ra[k]);
	}
	xrc_cdecl_ret(c);
}

/* 00c1b850: cdecl (mode, a, b, c): dev->SetRenderState(0x26248dc[mode], 0x26247c8[a]), (0x39, b), (0x3a, c) (eax =
 * the method, ecx = the vtable, edx = the state, then the values) */
void XRC_CC xo_00c1b850(XCtx *c) {
	static XIc ic[3] = {{0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}, {0xffffffffu, 0, 0}};
	static const u32 ra[3] = {0x00c1b878u, 0x00c1b88fu, 0x00c1b8a6u};
	u32 sp = c->esp, k;
	W_HEAD(00c1b850)
	for (k = 0; k < 3; k++) {
		u32 v = k ? M32(sp + 8u + 4u * k) : M32(M32(sp + 8) * 4u + 0x022d96d4u);
		u32 st = k ? 0x38u + k : M32(M32(sp + 4) * 4u + 0x022d97a0u);
		W_DEV;
		M32(sp - 4) = v; M32(sp - 8) = st; M32(sp - 12) = d;
		c->eax = M32(vt + 0xe4); c->ecx = vt; c->edx = k ? v : st;
		w_call(c, sp - 16, c->eax, &ic[k], ra[k]);
	}
	xrc_cdecl_ret(c);
}

/* the bone update (00c142d0 & co): a bone whose world matrix is new copies its rows 1..3 (+0x90 / 0xb0 / 0xd0) over
 * the previous ones (+0x80 / 0xa0 / 0xc0), sets bit 0 of +0xf3, clears +0xf2; v = the last row copied (xmm0) */
static inline void w_bone(u32 e, X128 *v, int fl) {
	X128 a;
	XLD(a, e + 0x90);
	if (fl) { M8(e + 0xf3) |= 1; M8(e + 0xf2) = 0; }
	XST(e + 0x80, a);
	XLD(a, e + 0xb0); XST(e + 0xa0, a);
	XLD(a, e + 0xd0); XST(e + 0xc0, a);
	*v = a;
}

/* 00c0e1a0: thiscall (unused): for each of the u16 count at +0x50 entries of +0x5c (32 bytes each; FF13 28), 00c142d0 -- the
 * bone of its +0x10 (FF13 +0xc) updated; push esi; push edi (and ebx with entries); eax = the last bone, ecx = the count; ret 4 */
void XRC_CC xo_00c0e1a0(XCtx *c) {
	u32 sp = c->esp, th = c->ecx, n = M16(th + 0x50), i = 0, off = 0, e = 0;
	X128 v;
	W_HEAD(00c0e1a0)
	M32(sp - 4) = c->esi; M32(sp - 8) = c->edi;
	if (!n) { c->eax = 0; c->eip = M32(sp); c->esp = sp + 8; return; }
	M32(sp - 12) = c->ebx; M32(sp - 16) = 0x00c0e1bbu;
	do {
		e = M32(M32(th + 0x5c) + off + 0x10); /* (XIII-2 00c142d0: the bone at +0x10; FF13 +0xc) */
		w_bone(e, &v, 1);
		n = M16(th + 0x50); i++; off += 0x20; /* (XIII-2: 32-byte entries; FF13 28) */
	} while ((int)i < (int)n);
	c->x[0] = v;
	c->eax = e; c->ecx = n;
	c->eip = M32(sp); c->esp = sp + 8;
}

/* 00c0f6e0: thiscall (unused): the skeleton's bones (u16 count +0x50; +0x40, 256 bytes each; their transforms +0x44,
 * 160 bytes each): a bone with bit 1 of +0xf3 moves its matrix (w_bone above), then 00c0e670 -- or 00c0ebd0, bit 1
 * of +0x52 clear -- (bone, transform, its parent's: +0x44 + (s16)bone->+0xf0 * 160); an aligned ebp frame, the index
 * at [esp + 0xc]; eax = edx = the count; ret 4 */
void XRC_CC xo_00c0f6e0(XCtx *c) {
	static XFn f1, f2;
	u32 sp = c->esp, th = c->ecx, a, n = M16(th + 0x50), esi, ebx, edi, t, ra, i, e;
	XFn f;
	W_HEAD(00c0f6e0)
	if (!f1) {
		/* (Bone::UpdateWorld: its fast version (which does checked mode itself) unless skipped -- exact since 11-24: 0 mismatches with the
		 * pages built without FMA contraction; before, its translation here) */
		/* (XIII-2: its own Bone::UpdateWorld, ovr_b1.c -- the translation with 00c0e670 in XRC_FAST_SKIP) */
		extern void XRC_CC xo_00c0e670(XCtx *c);
		f1 = fast_skip(0x00c0e670u) ? xrc_translation_of(0x00c0e670u) : xo_00c0e670;
		f2 = xrc_translation_of(0x00c0ebd0u); /* (a fast 00c0ebd0 was exact but neutral, 11-24: removed) */
	}
	M32(sp - 4) = c->ebp;
	a = (sp - 4) & ~15u;
	M32(a - 4) = th; M32(a - 8) = c->ebx; M32(a - 12) = c->esi; M32(a - 16) = c->edi;
	if (!n) { c->eax = 0; c->ecx = 0; c->eip = M32(sp); c->esp = sp + 8; return; }
	if (M8(th + 0x52) & 2) { f = f1; t = 0x00c0e670u; ra = 0x00c0f77fu; } else { f = f2; t = 0x00c0ebd0u; ra = 0x00c0f80fu; }
	esi = M32(th + 0x40); ebx = M32(th + 0x44); edi = th;
	M32(a - 4) = 0;
	c->ebp = sp - 4;
	for (;;) {
		u32 cl = M8(esi + 0xf3), p = (u32)(int)(short)M16(esi + 0xf0) * 160u + M32(edi + 0x44);
		if (cl & 2) w_bone(esi, &c->x[0], 1);
		M32(a - 20) = p; M32(a - 24) = ebx; M32(a - 28) = esi; M32(a - 32) = ra;
		c->eax = p; c->ecx = edi; c->ebx = ebx; c->esi = esi; c->edi = edi; c->esp = a - 32;
		g_call(c, f, t, ra);
		e = c->esp; edi = c->edi;
		i = M32(e + 0xc) + 1; n = M16(edi + 0x50); c->edx = n;
		esi = c->esi + 0x100; ebx = c->ebx + 0xa0;
		M32(e + 0xc) = i;
		if ((int)i >= (int)n) break;
	}
	c->eax = i; c->edx = n;
	c->edi = M32(e); c->esi = M32(e + 4); c->ebx = M32(e + 8);
	c->esp = c->ebp; c->ebp = M32(c->esp); c->esp += 4;
	xrc_stdcall_ret(c, 1);
}

/* 00cf9b42: cdecl void *__VEC_memzero(void *dst, int val, size_t size) -- the CRT's SSE2 zero fill: memset (0100df80)
 * jumps here for val == 0 and size >= 256 (and it calls itself once). A head up to the next 16 bytes by rep stosb (its
 * length from the SIGNED dst % 16: 1..31 bytes), 128-byte movdqa blocks (00cf9aeb), the tail by rep stosb; returns dst.
 * For size >= 32 that is exactly [dst, dst + size) zeroed, done here with one memset; the registers left as the original
 * leaves them (eax dst, ecx 0, edx the length of the last tail; edi kept). Smaller sizes (never from memset): the
 * translation. */
void XRC_CC xo_00cf9b42(XCtx *c) {
	u32 d = M32(c->esp + 4), n = M32(c->esp + 12), r = (u32)((s32)d % 16), m = n;
	int md = mode();
	ORIGS(0x00cf9b42u);
	if (md == 2 || n < 32u) { orig(c); return; }
	if (r) m = n - (16u - r); /* (the second pass's size: the head done) */
	if (md == 1) {
		static const u8 zero[4096] = {0}; /* (initialised: newer Clang rejects a const left default-initialised) */
		u32 k;
		orig(c);
		if (c->eax != d || c->ecx != 0 || c->edx != (m & 0x7fu)) {
			n_bad++;
			fprintf(stderr, "xrc: FAST MISMATCH 00cf9b42 (__VEC_memzero) dst %08x size %u: eax %08x ecx %08x edx %08x (ours edx %08x)\n",
			        d, n, c->eax, c->ecx, c->edx, m & 0x7fu);
		}
		for (k = 0; k < n; k += 4096u) check("__VEC_memzero", 0x00cf9b42u, zero, d + k, n - k < 4096u ? n - k : 4096u);
		return;
	}
	memset(XM + d, 0, n);
	c->eax = d;
	c->ecx = 0;
	c->edx = m & 0x7fu;
	xrc_cdecl_ret(c);
}

#if defined(__x86_64__) && defined(XRC_VEC) /* (battle batches: x86 inline asm; elsewhere the translations, below) */

/* ======================================================================= battle batch 2 framework (2026-11-25, ovr_simd.c; from batch 1)
 * Hot in a Chapter 1 battle (headless XRC_BENCH, XRC_PROFILE_WALL + XRC_PROFILE_GIL: the main thread, and the thread
 * it waits on): mostly the renderer's material / shader selection and state code, compiled without optimization (/Od:
 * every local lives in the stack frame and is read back after each statement). These keep the locals in registers.
 * Same effects: the same writes outside the stack, the same calls (arguments, return addresses, the registers a
 * callee reads), eax (where it is a result), esp, eip and ebp at the return. The original's dead locals are not
 * written; where calls are made the frame's saved ebp is (the ebp chain).
 *
 * XRC_FAST_CHECK=1 checks every call: ours runs first, its writes outside the stack journaled (BW8 / BW16 / BW32),
 * which are then undone; the translation runs from the same registers; each byte ours wrote must then hold the same
 * value, and esp, eip, ebp, ebx, esi, edi (and eax where it is a result) must match. Their calls run twice then: the
 * callees here are getters, setters of the same values, or rebuild what they write from scratch. A batch function
 * called inside another's check just runs (it is checked at its own outer calls). */
static XCtx *bj_jctx, *bj_owner; /* (the thread whose call is being checked: its context; bj_jctx while ours runs) */
static unsigned bj_n, bj_over;
#define BJ_MAX (1u << 18)
static struct BJ { u32 a; u8 old, val; } *bj;
static XRC_COLDFN void bj_note(u32 a, unsigned n) {
	unsigned k;
	if (!bj) bj = (struct BJ *)calloc(BJ_MAX, sizeof *bj);
	if (!bj || bj_n + n > BJ_MAX) { bj_over = 1; return; }
	for (k = 0; k < n; k++) { bj[bj_n].a = a + k; bj[bj_n].old = M8(a + k); bj_n++; }
}
#define BW8(a_, v_) do { u32 a8_ = (a_); u8 v8_ = (u8)(v_); if (XRC_UNL(bj_jctx == c)) bj_note(a8_, 1); M8(a8_) = v8_; } while (0)
#define BW16(a_, v_) do { u32 a16_ = (a_); u16 v16_ = (u16)(v_); if (XRC_UNL(bj_jctx == c)) bj_note(a16_, 2); M16(a16_) = v16_; } while (0)
#define BW32(a_, v_) do { u32 a32_ = (a_); u32 v32_ = (u32)(v_); if (XRC_UNL(bj_jctx == c)) bj_note(a32_, 4); M32(a32_) = v32_; } while (0)
#define BR_EAX 1u
#define BR_ECX 2u
#define BR_EDX 4u
#define BR_XMM0 64u /* xmm0 (all 4 lanes) is a result */
#define BR_ST0 128u /* x87 st(0) (c->st0) is a result */
#define BR_XMM0L 256u /* xmm0 lane 0 is a result */
typedef void (*BFn)(XCtx *, XFn);
static struct { u32 addr; const char *what; unsigned long long n, bad, nocmp; } btal[64];
/* set by ours during a checked call whose result depends on a callee that differs between the two runs (rand): that call
 * is not compared (counted as not compared) */
static int b_nocmp;
/* a value ours changed through a callee whose effect the translation's run must start from too (the CRT rand seed): put back
 * before the translation runs */
static u32 b_rs_at, b_rs_val;
static int b_rs;
static int nbtal;
static XRC_COLDFN void b_check(XCtx *c, u32 addr, const char *what, BFn ours, XFn orig, unsigned regs) {
	XCtx in = *c, mine;
	unsigned k, n, i, bad = 0, bk = 0;
	bj_owner = c; bj_jctx = c; bj_n = 0; bj_over = 0; b_nocmp = 0; b_rs = 0;
	ours(c, orig);
	bj_jctx = 0;
	mine = *c;
	n = bj_n;
	for (k = 0; k < n; k++) bj[k].val = M8(bj[k].a);
	for (k = n; k-- > 0;) M8(bj[k].a) = bj[k].old;
	*c = in;
	if (b_rs) { M32(b_rs_at) = b_rs_val; b_rs = 0; }
	orig(c);
	bj_owner = 0;
	if (b_nocmp) { for (i = 0; i < (unsigned)nbtal && btal[i].addr != addr; i++) {} if (i < (unsigned)nbtal) btal[i].nocmp++; return; }
	/* (bytes below the returned esp -- the dead frames of the call and its callees, 256 KB -- are not compared: nothing
	 * reads them after the return; both runs must end with the same esp) */
	for (k = 0; k < n; k++) if ((u32)(mine.esp - 1u - bj[k].a) >= 0x40000u && M8(bj[k].a) != bj[k].val) { bad |= 1; bk = k; break; }
	if (c->esp != mine.esp || c->eip != mine.eip || c->ebp != mine.ebp || c->ebx != mine.ebx || c->esi != mine.esi || c->edi != mine.edi) bad |= 2;
	if ((regs & BR_EAX) && c->eax != mine.eax) bad |= 4;
	if ((regs & BR_ECX) && c->ecx != mine.ecx) bad |= 8;
	if ((regs & BR_EDX) && c->edx != mine.edx) bad |= 16;
	if ((regs & BR_XMM0) && memcmp(&c->x[0], &mine.x[0], 16)) bad |= 64;
	if ((regs & BR_XMM0L) && c->x[0].u[0] != mine.x[0].u[0]) bad |= 64;
	if ((regs & BR_ST0) && memcmp(&c->st0, &mine.st0, sizeof c->st0)) bad |= 128;
	if (bj_over) bad |= 32;
	for (i = 0; i < (unsigned)nbtal && btal[i].addr != addr; i++) {}
	if (i == (unsigned)nbtal && nbtal < 64) { btal[i].addr = addr; btal[i].what = what; nbtal++; }
	n_checked++;
	if (bad) n_bad++;
	if (i < 64) {
		btal[i].n++;
		if (bad) btal[i].bad++;
		if ((btal[i].n & (btal[i].n - 1)) == 0 && btal[i].n >= 64)
			fprintf(stderr, "xrc: fast check: %08x %s: %llu calls checked, %llu mismatches (%llu not compared)\n", addr, what, btal[i].n, btal[i].bad, btal[i].nocmp);
	}
	if (bad && (i >= 64 || btal[i].bad <= 4)) {
		fprintf(stderr, "xrc: FAST MISMATCH %08x (%s):%s%s%s%s%s%s", addr, what, bad & 1 ? " memory" : "", bad & 2 ? " esp/eip/ebp/ebx/esi/edi" : "",
		        bad & 4 ? " eax" : "", bad & 8 ? " ecx" : "", bad & 16 ? " edx" : "", bad & 32 ? " (journal full)" : "");
		if (bad & 64) fprintf(stderr, " xmm0 ours %08x %08x %08x %08x, original %08x %08x %08x %08x", mine.x[0].u[0], mine.x[0].u[1], mine.x[0].u[2], mine.x[0].u[3], c->x[0].u[0], c->x[0].u[1], c->x[0].u[2], c->x[0].u[3]);
		if (bad & 128) fprintf(stderr, " st0 ours %.9g, original %.9g", mine.st0, c->st0);
		if (bad & 1) fprintf(stderr, " -- at %08x ours %02x, original %02x (%u bytes written)", bj[bk].a, bj[bk].val, M8(bj[bk].a), n);
		fprintf(stderr, "; ours eax %08x esp %08x eip %08x ebp %08x, original eax %08x esp %08x eip %08x ebp %08x\n", mine.eax, mine.esp, mine.eip, mine.ebp, c->eax,
		        c->esp, c->eip, c->ebp);
	}
}
/* a batch function: xo_ (mode, XRC_FAST_SKIP, the check) around bo_ (ours) */
#define B_FN(addr_, what_, regs_)                                                                                         \
	static void bo_##addr_(XCtx *c, XFn orig);                                                                           \
	void XRC_CC xo_##addr_(XCtx *c) {                                                                                      \
		int md = mode();                                                                                                   \
		ORIGS(0x##addr_##u);                                                                                               \
		if (md == 2) { orig(c); return; }                                                                                  \
		if (md == 1 && !bj_owner) { b_check(c, 0x##addr_##u, what_, bo_##addr_, orig, (regs_)); return; }                  \
		bo_##addr_(c, orig);                                                                                               \
	}                                                                                                                      \
	static void bo_##addr_(XCtx *c, XFn orig __attribute__((unused)))
/* a call as the original makes it: the return address at at_, esp = at_, through the dispatcher's mapping (an inline
 * cache per site: a direct callee hits it every time) */
#define BCALL(at_, t_, ra_) do { static XIc ic_ = {0xffffffffu, 0, 0}; w_call(c, (at_), (t_), &ic_, (ra_)); } while (0)
/* the frame: push ebp / mov ebp, esp (bp = sp - 4) ... mov esp, ebp / pop ebp / ret 4 * nargs */
#define B_ENTER(bp_) do { M32(bp_) = c->ebp; c->ebp = (bp_); } while (0)
#define B_RET(sp_, nargs_) do { c->ebp = M32((sp_) - 4); c->esp = (sp_); xrc_stdcall_ret(c, (nargs_)); } while (0)

/* exact float ops for batch 2: inline asm, so the compiler's fast math cannot reorder, fold, swap operands (NaN
 * propagation) or estimate. Packed (X128 in, X128 out) and scalar (lane 0 computed, lanes 1..3 of a kept, as the SSE
 * scalar instructions do). ex_mulps / ex_addps / ex_subps / ex_minps / ex_maxps are defined above (ovr_simd.c). */
#if defined(__x86_64__)
#define EXOP2(name_, ins_) static inline X128 name_(X128 a, X128 b) { __asm__(ins_ " %1, %0" : "+x"(a.v) : "x"(b.v)); return a; }
EXOP2(ex_divps, "divps") EXOP2(ex_mulss, "mulss") EXOP2(ex_addss, "addss") EXOP2(ex_subss, "subss") EXOP2(ex_divss, "divss")
EXOP2(ex_minss, "minss") EXOP2(ex_maxss, "maxss") EXOP2(ex_andps, "andps") EXOP2(ex_orps, "orps") EXOP2(ex_xorps, "xorps")
EXOP2(ex_andnps, "andnps") EXOP2(ex_unpcklps, "unpcklps") EXOP2(ex_unpckhps, "unpckhps") EXOP2(ex_movlhps, "movlhps")
EXOP2(ex_movhlps, "movhlps") EXOP2(ex_sqrtss2, "sqrtss") EXOP2(ex_rsqrtss2, "rsqrtss") EXOP2(ex_rcpss2, "rcpss")
#define EXOP1(name_, ins_) static inline X128 name_(X128 a) { X128 r; __asm__(ins_ " %1, %0" : "=x"(r.v) : "x"(a.v)); return r; }
EXOP1(ex_sqrtps, "sqrtps")
/* sqrtss / rsqrtss / rcpss: lane 0 from b's lane 0, lanes 1..3 of a (sqrtss xmm_a, xmm_b) */
#define ex_sqrtss(a_, b_) ex_sqrtss2((a_), (b_))
#define ex_rsqrtss(a_, b_) ex_rsqrtss2((a_), (b_))
#define ex_rcpss(a_, b_) ex_rcpss2((a_), (b_))
/* cmpps / cmpss with predicate imm (0 eq, 1 lt, 2 le, 3 unord, 4 neq, 5 nlt, 6 nle, 7 ord) */
#define ex_cmpps(a_, b_, imm_) ({ X128 ca_ = (a_), cb_ = (b_); __asm__("cmpps %2, %1, %0" : "+x"(ca_.v) : "x"(cb_.v), "i"(imm_)); ca_; })
#define ex_cmpss(a_, b_, imm_) ({ X128 ca_ = (a_), cb_ = (b_); __asm__("cmpss %2, %1, %0" : "+x"(ca_.v) : "x"(cb_.v), "i"(imm_)); ca_; })
/* shufps a, b, imm (lanes 0,1 from a, 2,3 from b) */
#define ex_shufps(a_, b_, imm_) ({ X128 sa_ = (a_), sb_ = (b_); __asm__("shufps %2, %1, %0" : "+x"(sa_.v) : "x"(sb_.v), "i"(imm_)); sa_; })
/* comiss / ucomiss a, b as the flags' outcomes: ZF, PF, CF (unordered: all three set) */
static inline unsigned ex_comiss(X128 a, X128 b) { unsigned char z, p, cf; __asm__("comiss %3, %4\n\tsetz %0\n\tsetp %1\n\tsetc %2" : "=r"(z), "=r"(p), "=r"(cf) : "x"(b.v), "x"(a.v) : "cc"); return (unsigned)z | (unsigned)p << 1 | (unsigned)cf << 2; }
/* cvtsi2ss (lane 0 of a replaced), cvttss2si, cvtss2si (the MXCSR rounding: the guest's, as the translation uses) */
static inline X128 ex_cvtsi2ss(X128 a, s32 i) { __asm__("cvtsi2ss %1, %0" : "+x"(a.v) : "r"(i)); return a; }
static inline s32 ex_cvttss2si(X128 a) { s32 r; __asm__("cvttss2si %1, %0" : "=r"(r) : "x"(a.v)); return r; }
#endif
/* a float lane as X128 (lanes 1..3 zero, as movss from memory) and back */
static inline X128 ex_ss(u32 bits) { X128 r; r.u[0] = bits; r.u[1] = r.u[2] = r.u[3] = 0; return r; }
static inline X128 ex_ld(u32 a) { X128 r; XLD(r, a); return r; }
static inline X128 ex_ldss(u32 a) { return ex_ss(M32(a)); }
/* journaled stores (outside the stack): 16 bytes / one lane */
#define BW128(a_, x_) do { X128 bw_ = (x_); u32 ba_ = (a_); BW32(ba_, bw_.u[0]); BW32(ba_ + 4, bw_.u[1]); BW32(ba_ + 8, bw_.u[2]); BW32(ba_ + 12, bw_.u[3]); } while (0)
#define BWSS(a_, x_) BW32((a_), (x_).u[0])
/* ---- battle batch 2 */
/* ---- battle batch 2, part A: 00ca1380, 00ca0fa0, 00fa0700, 00adeb60, 00a39b20 (optimized code, not /Od: they keep
 * their values in registers already; these save the translation's flag / stack-slot traffic and the CRT calls)
 *
 * PA_CRT_CALLS 1: the CRT integer / x87 helpers are called as the original does (BCALL: _allshr 00ceca00, _allmul
 * 00ce9fc0, _ftol2 00cea0b6 with st0 in c->fa[0]). 0 (default): computed here -- _allshr / _allmul are pure register /
 * argument arithmetic (the translation inlines them itself), _ftol2 is the runtime's manual m_ftol2 (ovr_crt_math.c:
 * xrc_i64(xrc_rint(st0, 3))), so nothing a caller or the checker sees differs. */
#ifndef PA_CRT_CALLS
#define PA_CRT_CALLS 0
#endif

/* the x87 as the translation computes it (xrc.h: double arithmetic, XR87 = rounded to float when the guest FCW's
 * precision control is 24-bit, fild = xrc_i64d, fstp float = cvtsd2ss): SSE2 double instructions, exact like ex_* */
#define PA_DOP2(name_, ins_) static inline double name_(double a, double b) { __asm__(ins_ " %1, %0" : "+x"(a) : "x"(b)); return a; }
PA_DOP2(pa_mulsd, "mulsd") PA_DOP2(pa_subsd, "subsd") PA_DOP2(pa_divsd, "divsd")
static inline double pa_sqrtsd(double a) { double r = 0; __asm__("sqrtsd %1, %0" : "+x"(r) : "x"(a)); return r; }
static inline u32 pa_d2f(double v) { X128 r = ex_ss(0); __asm__("cvtsd2ss %1, %0" : "+x"(r.v) : "x"(v)); return r.u[0]; }
static inline double pa_f2d(u32 bits) { X128 a = ex_ss(bits); double r; __asm__("cvtss2sd %1, %0" : "=x"(r) : "x"(a.v)); return r; }
static inline double pa_r87(double v, int pc24) { return pc24 ? pa_f2d(pa_d2f(v)) : v; }
#define PA_SG 0x80000000u

/* 00ca1380: cdecl (out, src, flag) ret: a quaternion unpacked from 64 bits (src: lo = [src], hi = [src + 4] & 0x7ff):
 * w = (lo & 0x1ffff) / 131071 (x87, float; flag: w = 1 - w * w, SSE); m = (hi:lo >> 17) & 0x3fffff (_allshr),
 * q = (s64)sqrt(m) (x87 fsqrt, _ftol2), phi = (1 - q / 2047) * pi/2, th = q ? (m - q * q) / (2 q) * pi/2 : 0 (x87,
 * _allmul); s = sqrt(1 - w * w); Y = sin-series of (-th, pi/2 - th, phi, phi - pi/2) (x + V1 x^3 + V2 x^5 + V3 x^7 +
 * V4 x^9, V1..V4 the function-static vectors at 0519a2a8 / d0 / c0 / b0, set on the first call: guard bits 0..3 of
 * 0519a2b8); out = (-Y1 Y3 s, Y2 s, Y3 Y0 s, w) with signs from hi bits 0x200 / 0x100 / 0x80 / 0x400 (see below);
 * eax = hi & 0x80, ecx = hi & 0x100, edx = out. The x87 part rounds as the guest FCW says (c->fcw, as XR87). */
B_FN(00ca1380, "quaternion: unpack from 64 bits", BR_EAX) {
	u32 sp = c->esp, out = M32(sp + 4), src = M32(sp + 8), bp = sp - 4, fa = (bp & ~15u) - 0x44u; /* (fa: esp after the sub) */
	u32 lo = M32(src), hi = M32(src + 4) & 0x7ffu, m, g, r0, r1, r2, tw;
	int pc24 = ((c->fcw >> 8) & 3u) == 0;
	double d0, d1, pi2d = pa_f2d(0x3fc90fdbu); /* (00d71614, pi/2) */
	u64 q;
	X128 t, s, th, ph, pi2 = ex_ss(0x3fc90fdbu), sg, a0, a1, a2, xx, s2, x3, x5, x7, x9, y, nw, aa, bb, cc, rr;
	(void)fa;
#if PA_CRT_CALLS
	B_ENTER(bp);
#endif
	/* w: fild (lo & 0x1ffff) * [022fcc8c] (1/131071), fstp float */
	d0 = pa_r87(pa_mulsd((double)(lo & 0x1ffffu), pa_f2d(0x37000040u)), pc24);
	t = ex_ss(pa_d2f(d0));
	if (M8(sp + 12)) t = ex_ss(ex_subss(ex_ss(0x3f800000u), ex_mulss(t, t)).u[0]);
	/* m, q */
#if PA_CRT_CALLS
	c->eax = lo; c->edx = hi; c->ecx = (lo & 0x1ff00u) | 0x11u;
	BCALL(fa - 16, 0x00ceca00u, 0x00ca13f1u);
	m = c->eax & 0x3fffffu;
	d0 = pa_r87(pa_sqrtsd((double)m), pc24);
	c->fa[0] = d0;
	BCALL(fa - 16, 0x00cea0b6u, 0x00ca1410u);
	q = (u64)c->edx << 32 | c->eax;
	c->ecx = c->eax | c->edx;
#else
	m = ((lo >> 17) | (hi << 15)) & 0x3fffffu;
	d0 = pa_r87(pa_sqrtsd((double)m), pc24);
	c->fa[0] = d0;
	q = xrc_i64(xrc_rint(d0, 3));
#endif
	/* phi: fild q * [022fcc88] (1/2047), 1 - that, * pi/2, fstp float */
	d1 = pa_r87(pa_mulsd(xrc_i64d(q), pa_f2d(0x3a001002u)), pc24);
	d1 = pa_r87(pa_subsd(1.0, d1), pc24);
	d1 = pa_r87(pa_mulsd(d1, pi2d), pc24);
	ph = ex_ss(pa_d2f(d1));
	if (!q) th = ex_ss(0);
	else {
		u64 qq, e;
#if PA_CRT_CALLS
		u32 at = fa - 32;
		M32(at + 4) = (u32)q; M32(at + 8) = (u32)(q >> 32); M32(at + 12) = (u32)q; M32(at + 16) = (u32)(q >> 32);
		BCALL(at, 0x00ce9fc0u, 0x00ca144au);
		qq = (u64)c->edx << 32 | c->eax;
		M32(at + 4) = (u32)q; M32(at + 8) = (u32)(q >> 32); M32(at + 12) = 2; M32(at + 16) = 0;
		c->eax = (u32)q; c->edx = (u32)(q >> 32);
		BCALL(at, 0x00ce9fc0u, 0x00ca146du);
		e = (u64)c->edx << 32 | c->eax;
#else
		qq = q * q;
		e = q * 2u;
#endif
		/* fild (m - q * q) / fild (2 q), * pi/2 (the fld'd constant still on the stack), fstp float */
		d1 = pa_r87(pa_divsd(xrc_i64d((u64)m - qq), xrc_i64d(e)), pc24);
		d1 = pa_r87(pa_mulsd(pi2d, d1), pc24);
		th = ex_ss(pa_d2f(d1));
	}
	/* s = sqrt(1 - w * w) */
	s = ex_subss(ex_ss(0x3f800000u), ex_mulss(t, t));
	s = ex_sqrtss(s, s);
	/* the static vectors (-1/6, 1/120, -1/5040, 1/362880 from 022fcc84 / e8 / e4 / e0) */
	g = M32(0x0519a2b8u);
	if (!(g & 1)) { g |= 1; BW32(0x0519a2b8u, g); BW32(0x0519a2a8u, 0xbe2aaaa4u); BW32(0x0519a2acu, 0xbe2aaaa4u); BW32(0x0519a2b0u, 0xbe2aaaa4u); BW32(0x0519a2b4u, 0xbe2aaaa4u); }
	if (!(g & 2)) { g |= 2; BW32(0x0519a2b8u, g); BW32(0x0519a298u, 0x3c08873eu); BW32(0x0519a29cu, 0x3c08873eu); BW32(0x0519a2a0u, 0x3c08873eu); BW32(0x0519a2a4u, 0x3c08873eu); }
	if (!(g & 4)) { g |= 4; BW32(0x0519a2b8u, g); BW32(0x0519a288u, 0xb94fb21fu); BW32(0x0519a28cu, 0xb94fb21fu); BW32(0x0519a290u, 0xb94fb21fu); BW32(0x0519a294u, 0xb94fb21fu); }
	if (!(g & 8)) { g |= 8; BW32(0x0519a2b8u, g); BW32(0x0519a278u, 0x362e9c14u); BW32(0x0519a27cu, 0x362e9c14u); BW32(0x0519a280u, 0x362e9c14u); BW32(0x0519a284u, 0x362e9c14u); }
	/* x = (-th, pi/2 - th, phi, phi - pi/2) (th's lanes 1..3 zero: -0 after the xorps) */
	sg.u[0] = sg.u[1] = sg.u[2] = sg.u[3] = PA_SG;
	a0 = ex_xorps(th, sg);
	a1 = ex_subss(pi2, th);
	a2 = ex_subss(ph, pi2);
	a1 = ex_unpcklps(a1, a2);
	a0 = ex_unpcklps(a0, ph);
	xx = ex_unpcklps(a0, a1);
	s2 = ex_mulps(xx, xx);
	x3 = ex_mulps(s2, xx);
	x5 = ex_mulps(x3, s2);
	x7 = ex_mulps(x5, s2);
	x9 = ex_mulps(x7, s2);
	y = ex_addps(ex_mulps(ex_ld(0x0519a2a8u), x3), xx);
	y = ex_addps(ex_mulps(ex_ld(0x0519a298u), x5), y);
	y = ex_addps(ex_mulps(ex_ld(0x0519a288u), x7), y);
	y = ex_addps(ex_mulps(ex_ld(0x0519a278u), x9), y);
	/* (Y1 * -Y3, Y2, -(-Y3 * Y0), 0) * s (-Y3: Y3 * [00d5c5cc] -1.0) */
	nw = ex_mulss(ex_ss(y.u[3]), ex_ss(0xbf800000u));
	aa = ex_mulss(ex_ss(y.u[1]), nw);
	bb = ex_xorps(ex_mulss(nw, ex_ss(y.u[0])), ex_ss(PA_SG));
	cc = ex_unpcklps(ex_ss(y.u[2]), ex_ss(0));
	aa = ex_unpcklps(aa, bb);
	aa = ex_unpcklps(aa, cc);
	rr = ex_mulps(aa, ex_shufps(s, s, 0x00));
	/* the signs (xorps 0x80000000): hi & 0x400 set: lane i negated when its bit (0x200 / 0x100 / 0x80) is clear, w
	 * negated; clear: lane i negated when its bit is set, w as it is */
	r0 = rr.u[0]; r1 = rr.u[1]; r2 = rr.u[2]; tw = t.u[0];
	if (hi & 0x400u) {
		if (!(hi & 0x200u)) r0 ^= PA_SG;
		if (!(hi & 0x100u)) r1 ^= PA_SG;
		if (!(hi & 0x80u)) r2 ^= PA_SG;
		tw ^= PA_SG;
	} else {
		if (hi & 0x200u) r0 ^= PA_SG;
		if (hi & 0x100u) r1 ^= PA_SG;
		if (hi & 0x80u) r2 ^= PA_SG;
	}
	BW32(out, r0); BW32(out + 4, r1); BW32(out + 8, r2); BW32(out + 12, tw);
	c->eax = hi & 0x80u; c->ecx = hi & 0x100u; c->edx = out;
#if PA_CRT_CALLS
	B_RET(sp, 0);
#else
	c->esp = sp; xrc_stdcall_ret(c, 0);
#endif
}

/* 00ca0fa0: cdecl (x, n, cnt, base, o_prev, o_cur, o_t0, o_t1) ret: the key pair around time x in groups of 6-byte keys
 * (cnt: u8 counts per group of 32 time units, keys from base; a key's time in its group = bits 43..47 of its 8 bytes
 * (_allshr 0x2b, & 0x1f)). r = x - 32 n; tot = cnt[0] + .. + cnt[n - 1] (pairwise, as the original); from group g = n:
 * slot args x = base + 6 tot, n = tot; each key k of group g: *o_t1 = (float)k, stop at k >= r (comiss, jae; else
 * *o_t0 = k); a group without a stop: tot += cnt[g], g++, r = 0. At key j: *o_cur = key j, *o_t1 = 32 g + *o_t1; j > 0:
 * *o_prev = key j - 1, *o_t0 = 32 g + *o_t0 (eax = o_t0, edx = o_prev); j = 0: *o_prev = the last key of group g - 1,
 * *o_t0 = its time + 32 (g - 1) (eax = that time, edx = its sign word). ecx = r (popped). The x and n argument slots
 * hold the last group's start / tot (written as the original does). */
B_FN(00ca0fa0, "keyframe groups: the keys around a time", 0) {
	u32 sp = c->esp, n = M32(sp + 8), b = M32(sp + 0xc), base = M32(sp + 0x10), op = M32(sp + 0x14), oc = M32(sp + 0x18);
	u32 o0 = M32(sp + 0x1c), o1 = M32(sp + 0x20), i = 0, s0 = 0, s1 = 0, tl = 0, tot, gi = n, j = 0, rb, p0;
	X128 x0;
	x0 = ex_subss(ex_ldss(sp + 4), ex_cvtsi2ss(c->x[1], (s32)(n << 5)));
	rb = x0.u[0];
	if ((s32)n >= 2) do { s0 += M8(b + i); s1 += M8(b + i + 1); i += 2; } while ((s32)i < (s32)(n - 1));
	if ((s32)i < (s32)n) tl = M8(b + i);
	tot = tl + (s0 + s1);
	for (;;) {
		p0 = base + tot * 6u;
		if (M8(b + gi)) {
			u32 p = p0, ecx = tot;
			for (;;) {
				u32 k;
				X128 kx;
#if PA_CRT_CALLS
				c->eax = M32(p); c->edx = M32(p + 4); c->ecx = (ecx & ~0xffu) | 0x2bu;
				BCALL(sp - 24, 0x00ceca00u, 0x00ca1023u);
				k = c->eax & 0x1fu;
#else
				k = (M32(p + 4) >> 11) & 0x1fu;
				(void)ecx;
#endif
				ecx = o1;
				kx = ex_cvtsi2ss(x0, (s32)k);
				BW32(o1, kx.u[0]);
				if (!(ex_comiss(kx, ex_ss(rb)) & 4)) break; /* jae */
				BW32(o0, kx.u[0]);
				j++; p += 6;
				if ((s32)j >= (s32)M8(b + gi)) break;
			}
		}
		if (j != M8(b + gi)) break;
		x0 = ex_ss(0); tot += M8(b + gi); gi++; rb = 0; j = 0;
	}
	BW32(sp + 4, p0); BW32(sp + 8, tot); /* (the last group's: the original writes them each group) */
	{
		u32 pf = p0 + j * 6u;
		X128 gx = ex_cvtsi2ss(x0, (s32)(gi << 5)), t1;
		t1 = ex_addss(gx, ex_ldss(o1));
		BW32(oc, pf);
		BW32(o1, t1.u[0]);
		if (j) {
			X128 t0;
			BW32(op, pf - 6);
			t0 = ex_addss(gx, ex_ldss(o0));
			BW32(o0, t0.u[0]);
			c->eax = o0; c->edx = op;
		} else {
			u32 e = gi - 1, ii = 0, u0 = 0, u1 = 0, u2 = 0, st, last, k;
			X128 ef, kf;
			if ((s32)e >= 2) do { u0 += M8(b + ii); u1 += M8(b + ii + 1); ii += 2; } while ((s32)ii < (s32)(e - 1));
			if ((s32)ii < (s32)e) u2 = M8(b + ii);
			st = base + (u0 + u1 + u2) * 6u;
			BW32(op, st + M8(b + e) * 6u - 6);
			last = st + (M8(b + e) - 1) * 6u;
#if PA_CRT_CALLS
			c->eax = M32(last); c->edx = M32(last + 4); c->ecx = (st & ~0xffu) | 0x2bu;
			BCALL(sp - 24, 0x00ceca00u, 0x00ca1104u);
			k = c->eax & 0x1fu;
#else
			k = (M32(last + 4) >> 11) & 0x1fu;
			c->edx = (u32)((s32)M32(last + 4) >> 31);
#endif
			ef = ex_cvtsi2ss(t1, (s32)(e << 5));
			kf = ex_addss(ex_cvtsi2ss(gx, (s32)k), ef);
			BW32(o0, kf.u[0]);
			c->eax = k;
		}
	}
	c->ecx = rb;
	c->esp = sp; xrc_stdcall_ret(c, 0);
}

/* 00adeb60: cdecl (out, p, x) ret: polynomial curves at x -- p: u8 degree d, u8 count m, then m rows of d + 1 floats;
 * d and m not 0: out[j] = (c1 * x + c0) + out[m + 1 + j], then for k = 2 .. d: out[j] = c_k * x^k (x * x * .. left to
 * right) * 0.5 ([00e4bbb0]) + out[j] (stored each step, as the original); the p argument slot = 4 m + 4 (its spill);
 * eax = 4 m + 4, ecx = p[0], edx = p[1]. d = 0 / m = 0: nothing (al = d, ecx = m, edx = out + 4 m + 4). */
B_FN(00adeb60, "curve: polynomial rows at x", 0) {
	u32 sp = c->esp, out = M32(sp + 4), p = M32(sp + 8), d = M8(p), m = M8(p + 1), off = m * 4u + 4, j, dc, mc;
	X128 x, hk = ex_ss(0x3f000000u);
	if (!d || !m) {
		c->eax = (c->eax & ~0xffu) | d; c->ecx = m; c->edx = out + off;
		c->esp = sp; xrc_stdcall_ret(c, 0);
		return;
	}
	x = ex_ldss(sp + 0xc);
	BW32(sp + 8, off);
	dc = d;
	for (j = 0;; ) {
		u32 row = p + (dc + 1) * j * 4u, oj = out + j * 4u;
		X128 v = ex_mulss(ex_ldss(row + 8), x);
		v = ex_addss(v, ex_ldss(row + 4));
		v = ex_addss(v, ex_ldss(oj + off));
		BW32(oj, v.u[0]);
		dc = M8(p);
		if ((s32)dc >= 2) {
			u32 e = 1, cf = row + 0xc, k;
			do {
				X128 pw = x, w;
				for (k = 0; k < e; k++) pw = ex_mulss(pw, x);
				w = ex_mulss(ex_ldss(cf), pw);
				w = ex_mulss(w, hk);
				w = ex_addss(w, ex_ldss(oj));
				BW32(oj, w.u[0]);
				dc = M8(p);
				e++; cf += 4;
			} while ((s32)(e + 1) <= (s32)dc);
		}
		mc = M8(p + 1);
		if ((s32)++j >= (s32)mc) break;
	}
	c->eax = off; c->ecx = dc; c->edx = mc;
	c->esp = sp; xrc_stdcall_ret(c, 0);
}

/* ---------------------------------------------------------------- battle batch 2, part B (00ca19c0, 00b631d0, 00db7310, 00462d70) */
/* part-local helpers: the SSE2 integer <-> float conversions (inline asm: the compiler cannot fold cvtdq2ps(cvttps2dq x)
 * into a truncation), a lane broadcast, the bit select of the andps / andnps / orps idiom (bitwise: plain C) */
static inline X128 pb_cvtdq2ps(X128 a) { X128 r; __asm__("cvtdq2ps %1, %0" : "=x"(r.v) : "x"(a.v)); return r; }
static inline X128 pb_cvttps2dq(X128 a) { X128 r; __asm__("cvttps2dq %1, %0" : "=x"(r.v) : "x"(a.v)); return r; }
/* (bit operations as SSE2 integer instructions -- exact; lane-by-lane C goes through the stack at -O1: store-forwarding
 * stalls, 11-25: 00db7310 5 x slower than its translation) */
static inline X128 pb_set1(u32 b) { X128 r; r.vi = _mm_set1_epi32((int)b); return r; }
static inline X128 pb_lane(X128 a, int k) { return pb_set1(a.u[k]); }
static inline X128 pb_sel(X128 m, X128 a, X128 b) { /* (m & a) | (~m & b) */
	X128 r;
	r.vi = _mm_or_si128(_mm_and_si128(m.vi, a.vi), _mm_andnot_si128(m.vi, b.vi));
	return r;
}

/* 00ca19c0 (the odd-power polynomial): x2 = v * v, x3 = x2 * v; ((((x3 * k630 + v) + x5 * k9c0) + x7 * k9b0) + x9 * k620)
 * with x5 = x3 * x2, x7 = x5 * x2, x9 = x7 * x2 (each block's order) */
static inline X128 pb_poly(X128 v, X128 k630, X128 k9c0, X128 k9b0, X128 k620) {
	X128 x2 = ex_mulps(v, v), x3 = ex_mulps(x2, v), acc, x5, x7, x9;
	acc = ex_mulps(x3, k630);
	acc = ex_addps(acc, v);
	x5 = ex_mulps(x3, x2);
	acc = ex_addps(acc, ex_mulps(x5, k9c0));
	x7 = ex_mulps(x5, x2);
	acc = ex_addps(acc, ex_mulps(x7, k9b0));
	x9 = ex_mulps(x7, x2);
	return ex_addps(acc, ex_mulps(x9, k620));
}
/* 00ca19c0: the sign mask factor of a key's flags word e: ((cvtdq2ps((e & k9a0) == 0 ? -1 : 0) * k9d0) + k6) * k600 */
static inline X128 pb_sgn(u32 e, X128 k9a0, X128 k9d0, X128 k6, X128 k600) {
	X128 m;
	m.vi = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32((int)e), k9a0.vi), _mm_setzero_si128());
	return ex_mulps(ex_addps(ex_mulps(pb_cvtdq2ps(m), k9d0), k6), k600);
}

/* 00ca19c0: cdecl (out0, out1, key0, key1, (a 5th, unused)), ret: two packed 6-byte rotation keys (dword +0, e = the
 * low word of +4) decoded to quaternions (Vec4). As qwords {key1, key0}: a = (q >> 17) & 0x3fffff, b = q & 0x1ffff to
 * float, x5 = {a1, a0, b1, b0} * {1, 1, 2^-17', 2^-17'} (022fd1e0), its lanes 2, 3 then 1 - b^2 (023371b0: 1);
 * sqrtps, T = its integer part (cvttps2dq, cvtdq2ps); X2 = 1 - T * [022fcce0], X1 = ((x5 - T T) / max(2 T, FLT_MIN))
 * * (T bits 0 ? 0 : 1). Per key (key0: lanes 1, key1: lanes 0): {X1, X2, X1, X2} * [0519a2d0] + [0519a2c0] (+-pi/2)
 * through the sine polynomial (pb_poly), lane 3 * -1 (00d5c5cc); {s3 s0, s1, s3 s2, s3} * {1, 1, -1, 1} * sqrt lane
 * 3 / 2 * the signs of e's bits 0x200 / 0x100 / 0x80 (pb_sgn); out = {its x, y, z, x5 lane 3 / 2} (16 bytes, out0 then
 * out1); then e bit 0x400: out *= -1 (re-read: out0 then out1, so out0 == out1 works). The statics 0519a2e0 / 910 /
 * 900 made on first use (flag 0519a2f0 bits 0..2). Constants read from guest memory as the original (the translation
 * folds the .rdata ones). eax = ecx = key1's e & 0x400, edx = key0's (the one caller, 00f9a595, uses none) */
B_FN(00ca19c0, "packed rotation keys: decode two", 0) {
	u32 sp = c->esp, o0 = M32(sp + 4), o1 = M32(sp + 8), s0 = M32(sp + 12), s1 = M32(sp + 16);
	u32 lo0 = M32(s0), e0 = M32(s0 + 4) & 0xffffu, lo1 = M32(s1), e1 = M32(s1 + 4) & 0xffffu, fl = M32(0x0519a2f0u);
	u32 k9c = M32(0x00d71614u), k640 = M32(0x00d85750u), k7c0 = M32(0x00d5c5ccu);
	u64 q0 = (u64)e1 << 32 | lo1, q1 = (u64)e0 << 32 | lo0;
	X128 k6 = ex_ld(0x023371b0u), ka00 = ex_ld(0x022fd1f0u), k660 = ex_ld(0x022fccf0u), k650 = ex_ld(0x022fd1e0u);
	X128 k9f0 = ex_ld(0x022fd1d0u), k9e0 = ex_ld(0x022fcce0u), k9d0 = ex_ld(0x022fd1c0u), k9a0 = ex_ld(0x022fcc90u);
	X128 k630 = ex_ld(0x022fccd0u), k9c0 = ex_ld(0x022fccc0u), k9b0 = ex_ld(0x022fccb0u), k620 = ex_ld(0x022fd1b0u);
	X128 k610 = ex_ld(0x022fcca0u), k600 = ex_ld(0x022fd1a0u), kk = pb_set1(k7c0);
	X128 a, b, x0, x1, x2, x3, x4, x5, T, m, X1, X2, v, P, R;
	if (!(fl & 1)) {
		fl |= 1; BW32(0x0519a2f0u, fl);
		BW32(0x0519a2e0u, k9c); BW32(0x0519a2e4u, k9c); BW32(0x0519a2e8u, k9c); BW32(0x0519a2ecu, k9c);
	}
	a.vi = _mm_and_si128(_mm_set_epi32((int)(u32)(q1 >> 49), (int)(u32)(q1 >> 17), (int)(u32)(q0 >> 49), (int)(u32)(q0 >> 17)), ka00.vi);
	b.vi = _mm_and_si128(_mm_set_epi32((int)e0, (int)lo0, (int)e1, (int)lo1), k660.vi);
	x5 = ex_shufps(pb_cvtdq2ps(a), pb_cvtdq2ps(b), 0x88);
	x5 = ex_mulps(x5, k650);
	x0 = ex_shufps(x5, x5, 0xee);
	x0 = ex_mulps(x0, x0);
	x1 = ex_subps(k6, x0);
	x5 = ex_shufps(x5, x1, 0x44);
	x1 = ex_mulps(x5, x5);
	x2 = ex_subps(k6, x1);
	x0 = ex_shufps(x5, x2, 0xe4);
	x4 = ex_sqrtps(x0);
	T = pb_cvtdq2ps(pb_cvttps2dq(x4));
	X2 = ex_subps(k6, ex_mulps(T, k9e0));
	x1 = ex_subps(x5, ex_mulps(T, T));
	x3 = ex_maxps(ex_mulps(T, k9d0), k9f0);
	m.vi = _mm_cmpeq_epi32(T.vi, _mm_setzero_si128()); /* (pcmpeqd: the bits) */
	m = ex_addps(pb_cvtdq2ps(m), k6);
	X1 = ex_mulps(ex_divps(x1, x3), m);
	if (!(fl & 2)) {
		fl |= 2; BW32(0x0519a2f0u, fl);
		BW32(0x0519a2d0u, k640); BW32(0x0519a2d4u, k9c); BW32(0x0519a2d8u, k640); BW32(0x0519a2dcu, k9c);
	}
	if (!(fl & 4)) {
		fl |= 4; BW32(0x0519a2c0u, k9c); BW32(0x0519a2f0u, fl);
		BW32(0x0519a2c4u, 0); BW32(0x0519a2c8u, 0); BW32(0x0519a2ccu, k640);
	}
	/* key0 -> out0: lanes 1 */
	v.u[0] = X1.u[1]; v.u[1] = X2.u[1]; v.u[2] = X1.u[1]; v.u[3] = X2.u[1];
	v = ex_addps(ex_mulps(v, ex_ld(0x0519a2d0u)), ex_ld(0x0519a2c0u));
	P = pb_poly(v, k630, k9c0, k9b0, k620);
	P.u[3] = ex_mulss(ex_ss(P.u[3]), ex_ss(k7c0)).u[0];
	x2.u[0] = P.u[3]; x2.u[1] = k6.u[2]; x2.u[2] = P.u[3]; x2.u[3] = k6.u[3];
	x2 = ex_mulps(ex_mulps(x2, P), k610);
	x0 = pb_sgn(e0, k9a0, k9d0, k6, k600);
	x2 = ex_mulps(x2, pb_lane(x4, 3));
	x0 = ex_mulps(x0, x2);
	R = x0; R.u[3] = x5.u[3];
	BW128(o0, R);
	/* key1 -> out1: lanes 0 */
	v.u[0] = X1.u[0]; v.u[1] = X2.u[0]; v.u[2] = X1.u[0]; v.u[3] = X2.u[0];
	v = ex_addps(ex_mulps(v, ex_ld(0x0519a2d0u)), ex_ld(0x0519a2c0u));
	P = pb_poly(v, k630, k9c0, k9b0, k620);
	P.u[3] = ex_mulss(ex_ss(P.u[3]), ex_ss(k7c0)).u[0];
	x0 = pb_sgn(e1, k9a0, k9d0, k6, k600);
	x3.u[0] = P.u[3]; x3.u[1] = k6.u[2]; x3.u[2] = P.u[3]; x3.u[3] = k6.u[3];
	x3 = ex_mulps(ex_mulps(x3, P), k610);
	x3 = ex_mulps(x3, pb_lane(x4, 2));
	x0 = ex_mulps(x0, x3);
	R = x0; R.u[3] = x5.u[2];
	BW128(o1, R);
	if (e0 & 0x400u) BW128(o0, ex_mulps(ex_ld(o0), kk));
	if (e1 & 0x400u) BW128(o1, ex_mulps(ex_ld(o1), kk));
	c->eax = c->ecx = e1 & 0x400u; c->edx = e0 & 0x400u;
	c->esp = sp;
	xrc_stdcall_ret(c, 0);
}

/* 00b631d0: thiscall (out, pos, stride, tris, v), ret 0x14 (this -> a u16 triangle index): the triangle tris + 8 *
 * this->+0 (three u16 vertex indices i0..i2) as 3 Vec4 rows R_j = {pos[i_j * stride + 0..2], k} (k the float at
 * 022dd0c4; pos floats, stride the low word of the 3rd arg); its winding flipped by the signs of v.x, v.y, v.z (v
 * aligned 16 bytes): s = (0 <= v.x) ? k : 0 - k, then s = (0 <= v.y) ? s : 0 - s, (0 <= v.z) likewise (cmpleps and
 * andps / andnps / orps selects, all 4 lanes); with 0 <= s: out = {R0, R1, R2}, else {R2, R1, R0} (48 bytes, +0, +0x10,
 * +0x20); eax = out, ecx = pos, edx = i0 * stride */
B_FN(00b631d0, "triangle rows, winding by sign", BR_EAX) {
	u32 sp = c->esp, th = c->ecx, out = M32(sp + 4), pos = M32(sp + 8), st = M16(sp + 12), tris = M32(sp + 16), vp = M32(sp + 20);
	u32 kb = M32(0x022dd0c4u), e, i0, i1, i2;
	X128 z = pb_set1(0), K4 = pb_set1(kb), V = ex_ld(vp), N4, S, NS, M, R0, R1, R2;
	N4 = ex_subps(z, K4);
	M = ex_cmpps(z, pb_lane(V, 0), 2);
	S = pb_sel(M, K4, N4);
	NS = ex_subps(z, S);
	M = ex_cmpps(z, pb_lane(V, 1), 2);
	S = pb_sel(M, S, NS);
	NS = ex_subps(z, S);
	M = ex_cmpps(z, pb_lane(V, 2), 2);
	S = pb_sel(M, S, NS);
	e = tris + (u32)M16(th) * 8u;
	i0 = (u32)M16(e) * st; i1 = (u32)M16(e + 2) * st; i2 = (u32)M16(e + 4) * st;
	R0.u[0] = M32(pos + i0 * 4u); R0.u[1] = M32(pos + i0 * 4u + 4); R0.u[2] = M32(pos + i0 * 4u + 8); R0.u[3] = kb;
	R1.u[0] = M32(pos + i1 * 4u); R1.u[1] = M32(pos + i1 * 4u + 4); R1.u[2] = M32(pos + i1 * 4u + 8); R1.u[3] = kb;
	R2.u[0] = M32(pos + i2 * 4u); R2.u[1] = M32(pos + i2 * 4u + 4); R2.u[2] = M32(pos + i2 * 4u + 8); R2.u[3] = kb;
	M = ex_cmpps(z, S, 2);
	BW128(out, pb_sel(M, R0, R2));
	BW128(out + 0x10, R1);
	BW128(out + 0x20, pb_sel(M, R2, R0));
	c->eax = out; c->ecx = pos; c->edx = i0;
	c->esp = sp;
	xrc_stdcall_ret(c, 5);
}

/* ---- battle batch 2, part C ---- */
/* SSE2 integer ops of 0045e580 (cvtps2dq: the MXCSR rounding, as the translation's), and lane helpers */
#if defined(__x86_64__)
#endif
/* movss x, y + shufps x, x, 0: y's lane 0 in all four */
static inline X128 pc_bc(u32 bits) { X128 r; r.u[0] = r.u[1] = r.u[2] = r.u[3] = bits; return r; }
static inline X128 pc_zero(void) { return ex_ss(0); }

/* 00ba8330: thiscall (), ret (optimized code): o = this->+8, with o->+0x44 bit 1: the n = (u16)o->+6 distance
 * constraints of o (32 bytes each at o + o->+0x34, ring order from index base = (u16)o->+8: k = base + i, wrapped
 * by n), each not disabled (+0x18 bit 1): points a, b = o + o->+0x30 + 0x90 * (+0, +4); d = b - a, len =
 * sqrtss(dot3(d)), m = (+0xc * o->+0x24) if not below 1e-5 else 1e-5; a movable when k >= base and not a->+0x88 bit
 * 1, b when not b->+0x88 bit 1. len > m: n = (1 / len) * d; without o->+0x44 bit 4 the velocities (+0x20) get
 * (len - m) * n (both movable: half each, a += / b -=); dv = m * n, else dv = d; then the positions: both: mid =
 * (a + b) * 0.5, b = 0.5 * dv + mid, a = mid - 0.5 * dv; only a: a = b - dv; only b: b = a + dv. Writes the
 * points' +0 / +0x20 (16 bytes); eax / ecx / edx and xmm0..7 as the original leaves them */
B_FN(00ba8330, "distance constraints (ring)", 0) {
	u32 sp = c->esp, th = c->ecx, o = M32(th + 8), fl = M32(o + 0x44), n, base, i, edx = 0;
	X128 x0, x1, x2, x3, x4, x5, x6, x7;
	if (!((fl >> 1) & 1)) { c->eax = o; c->edx = fl >> 1; c->esp = sp; xrc_stdcall_ret(c, 0); return; }
	n = M16(o + 6); base = M32(o + 8) & 0xffffu;
	if ((s32)n <= 0) { c->eax = 0; c->edx = fl >> 1; c->esp = sp; xrc_stdcall_ret(c, 0); return; }
	x0 = c->x[0]; x1 = c->x[1]; x2 = c->x[2]; x3 = c->x[3]; x7 = c->x[7];
	x5 = ex_ldss(0x00d5d218u); x6 = pc_zero(); x4 = ex_ldss(0x00e4bbb0u);
	for (i = 0; (s32)i < (s32)n; i++) {
		u32 k = (s32)i < (s32)(n - base) ? base + i : base - n + i, ob, e, pa, pb, fa, dl;
		X128 dist;
		ob = M32(th + 8);
		e = M32(ob + 0x34) + (k << 5) + ob;
		if ((M32(e + 0x18) >> 1) & 1) { edx = th; continue; }
		{
			u32 ia = M32(e), ib = M32(e + 4), o2 = M32(th + 8);
			pa = ia * 0x90u + M32(o2 + 0x30) + o2;
			pb = ib * 0x90u + M32(o2 + 0x30) + o2;
			x0 = ex_ld(pa); x2 = ex_ld(pb);
			fa = (s32)k >= (s32)base;
			x2 = ex_subps(x2, x0);
			if ((M32(pa + 0x88) >> 1) & 1) fa = 0;
			dl = (M32(pb + 0x88) >> 1) & 1 ? 0 : 1;
			edx = (o2 & 0xffffff00u) | dl;
		}
		{
			u32 o3 = M32(th + 8), e2 = M32(o3 + 0x34) + (k << 5) + o3;
			x0 = ex_mulps(x2, x2);
			x1 = ex_shufps(x0, x0, 0xaa);
			x1 = ex_addps(x1, x0);
			x0 = ex_shufps(x0, x0, 0x55);
			x1 = ex_addps(x1, x0);
			x0 = ex_ldss(e2 + 0xc);
			x0 = ex_mulss(x0, ex_ldss(o3 + 0x24));
		}
		x1 = ex_sqrtss(x1, x1);
		dist = x1;
		x1 = ex_subss(x0, x5);
		x3 = (ex_comiss(x1, x6) & 4) ? x5 : x0; /* (jb) */
		x1 = ex_ss(dist.u[0]);
		if (!(ex_comiss(x1, x3) & 5)) { /* (not jbe) */
			u32 o4 = M32(th + 8), f4 = M32(o4 + 0x44);
			x0 = ex_ldss(0x022dd0c4u);
			x0 = ex_divss(x0, x1);
			x0 = ex_shufps(x0, x0, 0x00);
			x0 = ex_mulps(x0, x2);
			if (!((f4 >> 4) & 1)) {
				x1 = ex_subss(x1, x3);
				x1 = ex_shufps(x1, x1, 0x00);
				x1 = ex_mulps(x1, x0);
				if (fa) {
					if (dl) {
						x7 = ex_ld(pa + 0x20);
						x2 = ex_mulps(pc_bc(x4.u[0]), x1);
						x1 = ex_addps(x2, x7);
						BW128(pa + 0x20, x1);
						x1 = ex_subps(ex_ld(pb + 0x20), x2);
						BW128(pb + 0x20, x1);
					} else {
						x2 = ex_ld(pa + 0x20);
						x1 = ex_addps(x1, x2);
						BW128(pa + 0x20, x1);
					}
				} else if (dl) {
					x2 = ex_subps(ex_ld(pb + 0x20), x1);
					BW128(pb + 0x20, x2);
				}
			}
			x2 = ex_mulps(pc_bc(x3.u[0]), x0);
		}
		if (fa) {
			x0 = ex_ld(pb);
			if (dl) {
				x3 = ex_ld(pa);
				x1 = pc_bc(x4.u[0]);
				x0 = ex_addps(x0, x3);
				x0 = ex_mulps(x0, x1);
				x1 = ex_mulps(x1, x2);
				x2 = ex_addps(x1, x0);
				BW128(pb, x2);
				x0 = ex_subps(x0, x1);
				BW128(pa, x0);
			} else {
				x0 = ex_subps(x0, x2);
				BW128(pa, x0);
			}
		} else if (dl) {
			x0 = ex_addps(ex_ld(pa), x2);
			BW128(pb, x0);
		}
	}
	c->x[0] = x0; c->x[1] = x1; c->x[2] = x2; c->x[3] = x3; c->x[4] = x4; c->x[5] = x5; c->x[6] = x6; c->x[7] = x7;
	c->eax = n; c->ecx = (base + n) << 5; c->edx = edx;
	c->esp = sp; xrc_stdcall_ret(c, 0);
}

/* ---- battle batch 2, part D: 008d6650, 00a81a20, 00a81ca0, 00c0ebd0, 00f13f50 */

/* a divss by a constant read from .rdata. The translation (xrc .rdata const folding) has the constant as a literal and
 * clang's fast math (-freciprocal-math, part of -ffast-math) would make that divide a mulss by the constant's reciprocal:
 * 1 ulp off the x86 divss for ~2% of inputs (16.666666 = 0x41855555: 1 / it = 0x3d75c290); the build has
 * -fno-reciprocal-math since 2026-11-25 (tools/xrc_build.sh, the launcher), so the translation divides too. Ours is the x86 divss;
 * -DPD_TRANSLATION_DIVC: the multiply instead (to check against a translation built with reciprocal math). */
#ifdef PD_TRANSLATION_DIVC
#define pd_divc(a_, cbits_) ex_mulss((a_), ex_divss(ex_ss(0x3f800000u), ex_ss(cbits_)))
#else
#define pd_divc(a_, cbits_) ex_divss((a_), ex_ss(cbits_))
#endif

/* ----------------------------------------------------------------------- battle batch 2, part E (00b8c380, 00dca0b0)
 * Both are optimized (/O2) SSE code, not /Od: the xmm registers are followed one for one (x[0..7] = the guest's
 * xmm0..7, from c->x at the entry, back to c->x around every call and at the return, as the translation does), the
 * stack locals are C values except those a callee reads (written at the original's addresses). rsqrtps is the
 * translation's exact 1 / sqrt (xv_rsqrtps), as in ovr_simd.c. */
static inline X128 pe_zero(void) { X128 r; r.u[0] = r.u[1] = r.u[2] = r.u[3] = 0; return r; }
/* movss xmm_a, xmm_b: lane 0 from b, lanes 1..3 of a */
static inline X128 pe_movss(X128 a, X128 b) { a.u[0] = b.u[0]; return a; }
/* cvtps2pd (lanes 0, 1 to two doubles) / cvtsd2ss a, b (lane 0 = (float)b.d[0], lanes 1..3 of a) */
static inline X128 pe_cvtps2pd(X128 a) { X128 r; __asm__("cvtps2pd %1, %0" : "=x"(r.v) : "x"(a.v)); return r; }
static inline X128 pe_cvtsd2ss(X128 a, X128 b) { __asm__("cvtsd2ss %1, %0" : "+x"(a.v) : "x"(b.v)); return a; }
/* the translation's x87 (doubles; XR87: rounded to float when the control word's precision is 24-bit) */
static inline double pe_mulsd(double a, double b) { __asm__("mulsd %1, %0" : "+x"(a) : "x"(b)); return a; }
static inline double pe_addsd(double a, double b) { __asm__("addsd %1, %0" : "+x"(a) : "x"(b)); return a; }
static inline double pe_pc(double v, u32 fcw) { return ((fcw >> 8) & 3u) == 0 ? (double)(float)v : v; }
static inline double pe_fd(u32 bits) { float f; memcpy(&f, &bits, 4); return (double)f; }
static inline u32 pe_fbits(double d) { float f = (float)d; u32 u; memcpy(&u, &f, 4); return u; }
/* fld dword [m] * fmul dword [mb] + fadd dword [ma] -> fstp dword: st0 the callee's result */
static inline u32 pe_x87_madd(double st0, u32 mb, u32 ma, u32 fcw) {
	double f = pe_pc(pe_mulsd(st0, pe_fd(M32(mb))), fcw);
	return pe_fbits(pe_pc(pe_addsd(f, pe_fd(M32(ma))), fcw));
}
/* the guest xmm0..xmm(n-1) to / from c->x; a call with them */
#define PE_GET7() (x[0] = c->x[0], x[1] = c->x[1], x[2] = c->x[2], x[3] = c->x[3], x[4] = c->x[4], x[5] = c->x[5], x[6] = c->x[6])
#define PE_PUT7() (c->x[0] = x[0], c->x[1] = x[1], c->x[2] = x[2], c->x[3] = x[3], c->x[4] = x[4], c->x[5] = x[5], c->x[6] = x[6])
#define PE_GET8() (PE_GET7(), x[7] = c->x[7])
#define PE_PUT8() (PE_PUT7(), c->x[7] = x[7])
#define PE_CALL7(at_, t_, ra_) do { PE_PUT7(); BCALL((at_), (t_), (ra_)); PE_GET7(); } while (0)
#define PE_CALL8(at_, t_, ra_) do { PE_PUT8(); BCALL((at_), (t_), (ra_)); PE_GET8(); } while (0)
/* (the check: before ours's first rand, the CRT seed (_getptd 00cf841d ()->+0x14) is saved for b_check to put back before the
 * translation runs, so both draw the same numbers; _getptd changes nothing else -- eax, ecx, edx kept) */
static inline void pe_seed(XCtx *c, u32 at) {
	u32 ea, ec, ed;
	if (bj_owner != c || b_rs) return;
	ea = c->eax; ec = c->ecx; ed = c->edx;
	BCALL(at, 0x00cf841du, 0x00b8c520u);
	b_rs_at = c->eax + 0x14u; b_rs_val = M32(b_rs_at); b_rs = 1;
	c->eax = ea; c->ecx = ec; c->edx = ed;
}

/* 00b8c380: thiscall (v, p, a3, a4, slot), ret 0x14, no result (callers 007b8dcc / 00da8250 read no register after
 * it). len2 = dot3(v, v) (lanes (z + x) + y); 0 >= len2: nothing. Else n = normalize3((0, 1, C) x v) (C the float
 * 3e072b02 at 022ccd40; rsqrtps and one Newton step; lane 3 v.w), k = (1 - (1 - a4)^2) * a3, a34 = a3 * a4 (stored
 * into the a3 slot by the original: dead after the ret, not made). The slot's two sets of 4 waves (q = this +
 * slot * 0x70 + 0xac: phase q[j], speed q+0x10[j], amplitude q+0x20[j]; phase q+0x30[j], speed q+0x40[j], amplitude
 * q+0x50[j]): phase += speed * a4 (written), >= 2pi: -= 2pi (written) and with this->+0xa2 & 0xf clear new speed /
 * amplitude rand (00bb1670, x87) * p[2] + p[1], rand * p[4] + p[3] (second set p[6] + p[5], p[8] + p[7]). Flag clear:
 * q+0x60..0x68 = v.xyz, q+0x6c = p[0] (fld / fstp). Then for i < count (dwords this->+0x40 .. +0x44): j = i & 3,
 * s = (float)f(q[j]) * q+0x20[j] * k + q+0x6c * a34, t = (float)f(q+0x30[j]) * q+0x50[j] * k (f: 00ceaf76, SSE2
 * libm, double in xmm0); this->+0x40[i]->vtbl[0x80 / 4](&(s * v + t * n), 1) (thiscall, ret 8; the vector a local at
 * the original's address). */
B_FN(00b8c380, "wave phases and per-object offsets", 0) {
	u32 sp = c->esp, th = c->ecx, v = M32(sp + 4), p = M32(sp + 8), slot = M32(sp + 0x14), bp = sp - 4;
	u32 S = (bp & 0xfffffff0u) - 0x54u - 12u; /* esp after the frame and the 3 pushes */
	u32 ebx0 = c->ebx, esi0 = c->esi, edi0 = c->edi, fcw = c->fcw, n, q, j, i, k, a34;
	X128 x[8], nv, sv;
	PE_GET7();
	B_ENTER(bp);
	c->eax = th;
	c->edx = M32(th + 0x40);
	n = 0;
	if (c->edx) c->ecx = n = (u32)((s32)(M32(th + 0x44) - c->edx) >> 2);
	x[4] = ex_ss(0x3f800000u);
	x[5] = ex_ldss(sp + 0x10);
	x[0] = ex_subss(x[4], x[5]);
	x[2] = ex_mulss(x[0], x[0]);
	x[0] = ex_ldss(sp + 0xc);
	x[1] = ex_subss(x[4], x[2]);
	x[1] = ex_mulss(x[1], x[0]);
	x[3] = pe_zero();
	x[0] = ex_mulss(x[0], x[5]);
	k = x[1].u[0];
	x[1] = ex_ld(v);
	a34 = x[0].u[0];
	x[0] = pe_zero();
	x[3] = pe_movss(x[3], x[0]);
	x[2] = ex_mulps(x[1], x[1]);
	x[3] = ex_shufps(x[2], x[2], 0xaa);
	x[3] = ex_addps(x[3], x[2]);
	x[2] = ex_shufps(x[2], x[2], 0x55);
	x[3] = ex_addps(x[3], x[2]);
	x[2] = pe_zero(); /* (movss from the zeroed local) */
	if (!(ex_comiss(x[2], x[3]) & 4)) goto out; /* jae */
	x[3] = ex_ss(0x3e072b02u);
	c->ecx = slot * 0x70u;
	x[6] = x[4];
	x[0] = ex_unpcklps(x[0], x[3]);
	x[3] = ex_shufps(x[1], x[1], 0xd2);
	x[2] = x[4];
	c->ebx = p;
	q = c->ecx + th + 0xacu;
	c->edi = q;
	x[2] = ex_unpcklps(x[2], x[6]);
	x[0] = ex_unpcklps(x[0], x[2]);
	x[2] = ex_shufps(x[0], x[0], 0xc9);
	x[0] = ex_shufps(x[0], x[0], 0xd2);
	x[2] = ex_mulps(x[2], x[3]);
	x[3] = ex_shufps(x[1], x[1], 0xc9);
	x[0] = ex_mulps(x[0], x[3]);
	x[0] = ex_subps(x[0], x[2]);
	x[2] = x[0];
	x[0] = ex_unpckhps(x[0], x[1]);
	x[2] = ex_shufps(x[2], x[0], 0xc4);
	x[0] = ex_mulps(x[2], x[2]);
	x[1] = ex_shufps(x[0], x[0], 0xd2);
	x[1] = ex_addps(x[1], x[0]);
	x[0] = ex_shufps(x[0], x[0], 0xc9);
	x[1] = ex_addps(x[1], x[0]);
	x[3] = xv_rsqrtps(x[3], x[1]);
	x[6] = ex_mulps(x[3], x[1]);
	x[1] = ex_ss(0x3f000000u);
	x[1] = ex_shufps(x[1], x[1], 0);
	x[1] = ex_mulps(x[1], x[3]);
	x[0] = pe_movss(x[0], x[4]);
	x[0] = ex_shufps(x[0], x[0], 0);
	x[6] = ex_mulps(x[6], x[3]);
	x[0] = ex_subps(x[0], x[6]);
	x[0] = ex_mulps(x[0], x[1]);
	x[0] = ex_addps(x[0], x[3]);
	x[0] = ex_mulps(x[0], x[2]);
	x[1] = x[0];
	x[0] = ex_unpckhps(x[0], x[2]);
	x[1] = ex_shufps(x[1], x[0], 0xc4);
	nv = x[1];
	x[1] = ex_ss(0x40c90fdbu); /* 2pi */
	for (j = 0; j < 4; j++) {
		u32 e = q + 0x30u + j * 4u;
		unsigned fl;
		c->esi = e;
		x[0] = ex_ldss(e - 0x20);
		x[0] = ex_mulss(x[0], x[5]);
		x[0] = ex_addss(x[0], ex_ldss(e - 0x30));
		fl = ex_comiss(x[0], x[1]);
		BWSS(e - 0x30, x[0]);
		if (!(fl & 4)) {
			x[0] = ex_subss(x[0], x[1]);
			BWSS(e - 0x30, x[0]);
			if (!(M8(th + 0xa2) & 0xf)) {
				pe_seed(c, S - 4); PE_CALL7(S - 4, 0x00bb1670u, 0x00b8c520u);
				BW32(e - 0x20, pe_x87_madd(c->st0, p + 8, p + 4, fcw));
				pe_seed(c, S - 4); PE_CALL7(S - 4, 0x00bb1670u, 0x00b8c52eu);
				x[5] = ex_ldss(sp + 0x10);
				x[1] = ex_ss(0x40c90fdbu);
				c->eax = th;
				BW32(e - 0x10, pe_x87_madd(c->st0, p + 0x10, p + 0xc, fcw));
			}
		}
		x[0] = ex_ldss(e + 0x10);
		x[0] = ex_mulss(x[0], x[5]);
		x[0] = ex_addss(x[0], ex_ldss(e));
		fl = ex_comiss(x[0], x[1]);
		BWSS(e, x[0]);
		if (!(fl & 4)) {
			x[0] = ex_subss(x[0], x[1]);
			BWSS(e, x[0]);
			if (!(M8(th + 0xa2) & 0xf)) {
				pe_seed(c, S - 4); PE_CALL7(S - 4, 0x00bb1670u, 0x00b8c574u);
				BW32(e + 0x10, pe_x87_madd(c->st0, p + 0x18, p + 0x14, fcw));
				pe_seed(c, S - 4); PE_CALL7(S - 4, 0x00bb1670u, 0x00b8c582u);
				x[5] = ex_ldss(sp + 0x10);
				x[1] = ex_ss(0x40c90fdbu);
				c->eax = th;
				BW32(e + 0x20, pe_x87_madd(c->st0, p + 0x20, p + 0x1c, fcw));
			}
		}
	}
	c->esi = q + 0x40u;
	if (!(M8(th + 0xa2) & 0xf)) {
		c->eax = v;
		BW32(q + 0x60, x87_copy(M32(v)));
		BW32(q + 0x64, x87_copy(M32(v + 4)));
		BW32(q + 0x68, x87_copy(M32(v + 8)));
		BW32(q + 0x6c, x87_copy(M32(p)));
	}
	for (i = 0; i < n; i++) {
		u32 jj = i & 3u, o, vt, m;
		c->ebx = i; c->esi = jj;
		x[0] = ex_ldss(q + jj * 4u);
		x[0] = pe_cvtps2pd(x[0]);
		PE_CALL7(S - 4, 0x00ceaf76u, 0x00b8c5f2u);
		x[1] = ex_ldss(q + 0x6c);
		x[1] = ex_mulss(x[1], ex_ss(a34));
		c->edx = v;
		x[0] = pe_cvtsd2ss(x[0], x[0]);
		x[0] = ex_mulss(x[0], ex_ldss(q + jj * 4u + 0x20));
		x[0] = ex_mulss(x[0], ex_ss(k));
		x[0] = ex_addss(x[0], x[1]);
		x[1] = ex_ld(v);
		x[0] = ex_shufps(x[0], x[0], 0);
		x[0] = ex_mulps(x[0], x[1]);
		sv = x[0];
		x[0] = ex_ldss(q + jj * 4u + 0x30);
		x[0] = pe_cvtps2pd(x[0]);
		PE_CALL7(S - 4, 0x00ceaf76u, 0x00b8c631u);
		c->eax = th;
		c->ecx = M32(th + 0x40);
		x[1] = sv;
		x[0] = pe_cvtsd2ss(x[0], x[0]);
		x[0] = ex_mulss(x[0], ex_ldss(q + jj * 4u + 0x50));
		x[0] = ex_mulss(x[0], ex_ss(k));
		M32(S - 4) = 1;
		c->eax = S + 0x40u;
		M32(S - 8) = S + 0x40u;
		x[0] = ex_shufps(x[0], x[0], 0);
		x[0] = ex_mulps(x[0], nv);
		x[1] = ex_addps(x[1], x[0]);
		XST(S + 0x40u, x[1]);
		o = M32(c->ecx + i * 4u); vt = M32(o); m = M32(vt + 0x80);
		c->ecx = o; c->edx = m;
		PE_CALL7(S - 12, m, 0x00b8c672u);
	}
out:
	c->ecx = M32(0x023a90dcu); /* (the cookie check's ecx: cookie ^ esp ^ esp) */
	c->ebx = ebx0; c->esi = esi0; c->edi = edi0;
	PE_PUT7();
	B_RET(sp, 5);
}

/* the x87 as the translation computes it (xrc.h: double arithmetic, XR87 = rounded to float after each operation when
 * the FCW's precision control (c->fcw at the function's entry, as x_fcw) is 24-bit; fld / fild / fstp of a float /
 * int: the conversions) -- SSE2 double instructions through inline asm, so fast math cannot fold or reorder them */
static inline double qf_f2d(u32 bits) { X128 a = ex_ss(bits); double r; __asm__("cvtss2sd %1, %0" : "=x"(r) : "x"(a.v)); return r; }
static inline double qf_r(double v, int p24) { if (p24) __asm__("cvtsd2ss %0, %0\n\tcvtss2sd %0, %0" : "+x"(v)); return v; }
#define QF_DOP(name_, ins_) static inline double name_(double a, double b, int p24) { __asm__(ins_ " %1, %0" : "+x"(a) : "x"(b)); return qf_r(a, p24); }
QF_DOP(qf_addd, "addsd") QF_DOP(qf_subd, "subsd") QF_DOP(qf_muld, "mulsd") QF_DOP(qf_divd, "divsd")

/* 00cab200's key values: 16-bit (w & 0x7fff) * k, 8-bit (b & 0x7f) * k (cvtsi2ss, mulss), the sign bit from bit 15 / 7
 * (xorps with 00d56100's 0x80000000: lane 0 is what is used); then v * B + A (mulss, addss) */
static inline u32 qf_dec(u32 w, int w16, u32 k, u32 sg) {
	u32 v = ex_mulss(ex_cvtsi2ss(ex_ss(0), (s32)(w & (w16 ? 0x7fffu : 0x7fu))), ex_ss(k)).u[0];
	return (w & (w16 ? 0x8000u : 0x80u)) ? v ^ sg : v;
}
static inline u32 qf_madd(u32 v, u32 b, u32 a) { return ex_addss(ex_mulss(ex_ss(v), ex_ss(b)), ex_ss(a)).u[0]; }

/* 00cab200: cdecl float (p, float t), ret (optimized code; the result on the x87 stack, c->st0): a packed curve. p: u16
 * hdr (n = hdr & 0x7fff blocks of 255 time units, bit 15: 16-bit values (else 8-bit)), float A at +2, B at +6, u8 key
 * counts ct[n] at +0xa, then the keys D = ct + n (per block: the times (u8), then the values). ti = cvttss2si(t), q =
 * ti / 255 (the 0x80808081 multiply) clamped to n - 1, r = ti - 255 q.
 * Done here only for n = 1 and ti >= D[0] (the time of key 0); else orig at the entry (ENTRY fallback, before any
 * change): ti < D[0] is the original's own first test (fa0de1 / fa0ffb: its short path), n != 1 covers the paths that
 * need a block other than 0 (the next block when r is past block q's last key with q < n - 1 (fa0ea3 / fa10bf), the
 * previous block's last key when k = 0 (fa0f2a / fa1145)). The test reads hdr, t and D[0], what the original reads
 * before its first call (its stores before them: the pushes into its frame and D into the p slot, not the curve).
 * With n = 1 and ti >= D[0] >= 0: q = 0 (ti / 255 >= 0, clamped to 0), r = ti; f98a90 / f98b00 (16 / 8-bit; cdecl (&o,
 * &d, 0, ct)) with block 0 leave d = D (the sum of no counts) and set o = D + ct[0]; q = n - 1 always, so r >= the
 * last time (D[ct[0] - 1]; ct[0] = 0 reads D[-1] = ct[0] = 0 <= r): fa0cc0 / f98840 (cdecl (value, B, A): the x87
 * value * B + A) of the last value (st0 as it leaves it). Else ct[0] >= 1 and D[ct[0] - 1] > r >= D[0]: the first key
 * k with time > r has 1 <= k <= ct[0] - 1 (no block change, a key before in the block). v1 / v0 = value k / k - 1 * B
 * + A (SSE), t1 / t0 their times; u = (t - t0) / (t1 - t0) (fild, fsubr, fidiv), result v0 + (v1 - v0) * u (x87; XR87
 * by the entry FCW, as the translation's x_fcw). Its argument slots (the caller's memory: BW32, so the checked mode's
 * undo restores p and t before the translation's run) as the original leaves them: p <- D at the entry (then the
 * callee's d through it), at the end p <- v0 (y0), t <- t1 - t0. The key scales [022a902c] / [00d9127c] and the sign
 * mask [00d56100] as the translation folds them (read-only data). The frame slots a callee reads written at their
 * addresses, its other stores not made. eax / ecx / edx and xmm0..4 not mirrored: left as the entry or the last callee
 * leaves them (the callers 00fa126c, 00fa1430 .. 00fa1475 read none: they fstp the result). ebx / esi / edi / ebp
 * untouched (no frame pointer: the original uses ebp as a register; its pushes of them are not made, no callee reads
 * them) */
B_FN(00cab200, "packed curve: value at t", BR_ST0) {
	u32 sp = c->esp, p = M32(sp + 4), hdr = M16(p), n = hdr & 0x7fffu, ct = p + 0xau, D = ct + n, tb = M32(sp + 8);
	u32 E, A, Bv, K, sg = 0x80000000u, r, dp, o1, cnt, kk, v0, v1, t0, t1;
	s32 ti = ex_cvttss2si(ex_ss(tb));
	int w16, p24;
	double u, d;
	if (n != 1u || ti < (s32)M8(D)) { orig(c); return; }
	E = sp - 0x28u; A = M32(p + 2); Bv = M32(p + 6);
	w16 = (int)(hdr >> 15); p24 = ((c->fcw >> 8) & 3u) == 0;
	K = w16 ? 0x38000100u : 0x3c010204u; /* ([022a902c] / [00d9127c]) */
	r = (u32)ti; /* (q = 0) */
	BW32(E + 0x2cu, D); /* (the p slot: the d the callee reads) */
	M32(E + 0x1cu) = 0;
	M32(E - 4) = ct; M32(E - 8) = 0; M32(E - 12) = E + 0x2cu; M32(E - 16) = E + 0x1cu;
	if (w16) BCALL(E - 20, 0x00ca1260u, 0x00cab2e1u); else BCALL(E - 20, 0x00ca12d0u, 0x00cab4f7u);
	dp = M32(E + 0x2cu);
	cnt = M8(ct);
	if (!((s32)r < (s32)M8(cnt + dp - 1u))) {
		o1 = M32(E + 0x1cu);
		M32(E - 4) = x87_copy(A); M32(E - 8) = x87_copy(Bv);
		if (w16) { M32(E - 12) = M16(o1 + cnt * 2u - 2u); BCALL(E - 16, 0x00ca1150u, 0x00cab31fu); }
		else { M32(E - 12) = M8(cnt + o1 - 1u); BCALL(E - 16, 0x00ca1190u, 0x00cab535u); }
		c->esp = sp; xrc_cdecl_ret(c);
		return;
	}
	for (kk = 0; kk < cnt; kk++) if ((s32)r < (s32)M8(kk + dp)) break; /* (1 <= kk <= cnt - 1: see above) */
	o1 = M32(E + 0x1cu);
	v1 = qf_madd(qf_dec(w16 ? M16(o1 + kk * 2u) : M8(kk + o1), w16, K, sg), Bv, A);
	v0 = qf_madd(qf_dec(w16 ? M16(o1 + kk * 2u - 2u) : M8(kk + o1 - 1u), w16, K, sg), Bv, A);
	t1 = M8(kk + dp); t0 = M8(kk - 1u + dp); /* (u16 + 0 * 255, as s16: the byte) */
	BW32(sp + 8, t1 - t0);
	BW32(E + 0x2cu, v0);
	u = qf_subd(qf_f2d(tb), (double)(s32)t0, p24);
	u = qf_divd(u, (double)((s32)t1 - (s32)t0), p24);
	d = qf_subd(qf_f2d(v1), qf_f2d(v0), p24);
	d = qf_muld(d, u, p24);
	c->st0 = qf_addd(qf_f2d(v0), d, p24);
	c->esp = sp; xrc_cdecl_ret(c);
}

/* ---- FF13 battle batch 3, part B: 00f9a340 (XIII-2 00ca3430) */

/* a virtual getter (o->vtbl[slot / 4]() with ecx = o): when the target's code is "mov eax, [ecx + d]; ret" or "lea
 * eax, [ecx + d]; ret" (d 0, 8 or 32 bits) it is done here (its call wrote nothing but the return address), else
 * called. Registers as at the original's call: eax the method, ecx = o, edx the vtable. Returns eax. */
static struct { u32 t; s32 d; int kind; } bgk[128];
static int b_gk_off = -1;
static int b_getter_kind(u32 t, s32 *d) {
	unsigned h = (t >> 4) & 127u;
	int k = 0;
	if (bgk[h].t == t && t) { *d = bgk[h].d; return bgk[h].kind; }
	if (b_gk_off < 0) b_gk_off = M8(0x00c0f6e0u) != 0x55 || xrc_getenv("XRC_NO_GETTER_INLINE") != 0; /* (the guest image's code is readable) */
	*d = 0;
	if (!b_gk_off && t >= 0x00401000u && t < 0x00d4f000u) /* (XIII-2: .text 00401000..00d4e66e) */ {
		u8 b0 = M8(t), b1 = M8(t + 1);
		if ((b0 == 0x8b || b0 == 0x8d) && b1 == 0x41 && M8(t + 3) == 0xc3) { k = b0 == 0x8b ? 1 : 2; *d = (s32)(s8)M8(t + 2); }
		else if ((b0 == 0x8b || b0 == 0x8d) && b1 == 0x81 && M8(t + 6) == 0xc3) { k = b0 == 0x8b ? 1 : 2; *d = (s32)M32(t + 2); }
		else if (b0 == 0x8b && b1 == 0x01 && M8(t + 2) == 0xc3) k = 1;
		else if (b0 == 0x8b && b1 == 0xc1 && M8(t + 2) == 0xc3) k = 2;
	}
	bgk[h].t = t; bgk[h].d = *d; bgk[h].kind = k;
	return k;
}
static inline u32 b_vget(XCtx *c, u32 o, u32 slot, u32 at, u32 ra, XIc *ic) {
	u32 vt = M32(o), m = M32(vt + slot);
	s32 d;
	int k = b_getter_kind(m, &d);
	c->ecx = o; c->edx = vt; c->eax = m;
	if (k == 1) return c->eax = M32(o + (u32)d);
	if (k == 2) return c->eax = o + (u32)d;
	w_call(c, at, m, ic, ra);
	return c->eax;
}
#define BVGET(o_, slot_, at_, ra_) ({ static XIc icg_ = {0xffffffffu, 0, 0}; b_vget(c, (o_), (slot_), (at_), (ra_), &icg_); })

/* the engine's assertion: the handler pointer at 023ab9c0 (set to deflt on first use, flag 023ab9c4 bit 0), called
 * cdecl with 5 dwords (pushed a4 .. a0) at at_ */
static void b_assert(XCtx *c, u32 at, u32 deflt, u32 a0, u32 a1, u32 a2, u32 a3, u32 a4, u32 ra) {
	if (!(M32(0x023ab9c4u) & 1)) { BW32(0x023ab9c4u, M32(0x023ab9c4u) | 1); BW32(0x023ab9c0u, deflt); }
	M32(at + 4) = a0; M32(at + 8) = a1; M32(at + 12) = a2; M32(at + 16) = a3; M32(at + 20) = a4;
	BCALL(at, M32(0x023ab9c0u), ra);
}

/* the helpers of 00ca3430 (FF13 00f9a340's) */
static inline X128 qb_set1(u32 b) { X128 r; r.vi = _mm_set1_epi32((int)b); return r; }
static inline X128 qb_set4(u32 a, u32 b, u32 c_, u32 d) { X128 r; r.vi = _mm_set_epi32((int)d, (int)c_, (int)b, (int)a); return r; }
static inline u32 qb_d2f(double v) { X128 r = ex_ss(0); __asm__("cvtsd2ss %1, %0" : "+x"(r.v) : "x"(v)); return r.u[0]; }
static inline X128 qb_w1(X128 r, X128 ones) { return ex_shufps(r, ex_unpckhps(r, ones), 0xc4); }
/* 00ca3430 mode B: a bone's accumulated translation T / scale S written back (bl blend by w, ad additive, else plain);
 * the old S read after T is written, as the original */
static inline void qb_9a3_flush(XCtx *c, u32 pT, u32 pS, X128 T, X128 Sv, int bl, int ad, u32 wb, u32 oneb) {
	X128 w4 = qb_set1(wb), r;
	if (bl) {
		X128 om = qb_set1(ex_subss(ex_ss(oneb), ex_ss(wb)).u[0]);
		r = ex_addps(ex_mulps(T, w4), ex_mulps(om, ex_ld(pT)));
		BW128(pT, r);
		r = ex_addps(ex_mulps(Sv, w4), ex_mulps(ex_ld(pS), om));
		BW128(pS, r);
	} else if (ad) {
		X128 o1 = qb_set1(oneb);
		r = qb_w1(ex_addps(ex_mulps(T, w4), ex_ld(pT)), o1);
		BW128(pT, r);
		r = qb_w1(ex_mulps(ex_addps(ex_mulps(Sv, w4), o1), ex_ld(pS)), o1);
		BW128(pS, r);
	} else {
		BW128(pT, T);
		BW128(pS, Sv);
	}
}

/* 00ca3430: cdecl (base, hdr, bones, float t, float w, u8 add, const u16 *idx), ret (optimized code; aligned frame P =
 * (entry esp - 4 & ~15) - 0x100, the esp after its pushes; ebp frame): samples hdr->+6 + 1 animation channels (the
 * first at base + hdr->+0, the next 00ca2f40(ch)), channel i for bone idx[i] (0xffff: none; bone records 96 bytes at
 * bones). bl = w < 1 (comiss) and not add. Rotation mode (hdr->+7 bit 0): bone target q = rec->+0x4c (0: skipped);
 * ch: word +4 = n groups (bit 7: the decode flag), +8 the u8 key counts per group, then the 6-byte keys (4-aligned);
 * g = (int)t / 32 (cvttss2si, toward zero) clamped to n - 1; t <= key 0's time (bits 43..47, _allshr done here):
 * R = 00ca1380(key 0); in the last group with t >= its last key's time + 32 g: R = 00ca1380(last key); else
 * 00ca0fa0(t, g, counts, keys, &k0, &k1, &t0, &t1), 00ca19c0(&Q0, &Q1, k0, k1, flag), R = Q0->Slerp(Q1, (t - t0) /
 * (t1 - t0)) (004b7850). Then bl: *q = q->Slerp(R, w); add: *q = q->Mul(Identity->Slerp(R, w)) (00525f90); else
 * *q = R. Vector mode: per bone accumulators T / S (lanes 0..2 from the channels: types 4..9 00ca1f40(ch + 8, ch->+4,
 * t) (x87, fstp float), 0xb..0x10 the float ch->+8, 0x11..0x13 00ca2410(ch, t); T x, y, z, S x, y, z in that order;
 * else the engine assertion, line 0x48a), started on a bone change (rec->+0x48 = &T, +0x50 = &S): add: 0; bl: the
 * values at rec->+0x30's vtbl[9]() / vtbl[11]() (getters); else *&T / *&S; written back (qb_9a3_flush) when the
 * bone changes and at the end. The arguments t / w copied (fld / fstp) where pushed; the frame's locals that callees
 * read written at the original's addresses; the /GS cookie skipped. No result (the one caller, 00f9d125, reads no
 * register). Callees: pure (decoders, slerp / mul, curve evaluators, the channel stride, getters). */
/* (XIII-2 00ca3430 = FF13 00f9a340 but for its channel record: the word at +6 (FF13 +4), the type byte at +5 (+3);
 * the getters vtbl slots 0x28 / 0x30 (0x24 / 0x2c); the assertion line 0x4aa (0x48a). Its twin 00ca3d20 -- slots as
 * here, the record as FF13's -- is cold: not ported.) */
B_FN(00ca3430, "animation channels: sample at t", 0) {
	u32 sp = c->esp, a1 = M32(sp + 4), a2 = M32(sp + 8), a3 = M32(sp + 0xc), wb = M32(sp + 0x14), bp = sp - 4;
	u32 P = (bp & ~15u) - 0xf4u - 12u, n = M8(a2 + 6) + 1u, rec = M32(a2) + a1, idxp = M32(sp + 0x1c), it, oneb = M32(0x022dd0c4u);
	int add = M8(sp + 0x18) != 0, bl = !(ex_comiss(ex_ss(oneb), ex_ss(wb)) & 5) && !add;
	X128 tt = ex_ldss(sp + 0x10);
	B_ENTER(bp);
	if ((s32)n <= 0) goto done;
	if (M8(a2 + 7) & 1) {
		for (it = n; it; it--) {
			u32 idx = M16(idxp), Tg;
			if (idx != 0xffffu && (Tg = M32(a3 + idx * 96u + 0x4c)) != 0) {
				u32 hw = M16(rec + 6) /* (XIII-2 00ca3430: +6; FF13 +4) */, fl = (hw >> 7) & 1u, ng = hw & 0xff7fu, cn = rec + 8, ks = cn + ((ng + 3u) & 0xfffcu);
				u32 i = 0, s0 = 0, s1 = 0, tail = 0, last, src = 0, ra = 0;
				s32 g = ex_cvttss2si(tt);
				X128 R;
				g = (g + (g < 0 ? 31 : 0)) >> 5;
				if (g >= (s32)ng) g = (s32)ng - 1;
				if ((s32)ng >= 2) do { s0 += M8(cn + i); s1 += M8(cn + i + 1); i += 2; } while ((s32)i < (s32)(ng - 1));
				if ((s32)i < (s32)ng) tail = M8(cn + i);
				last = tail + (s0 + s1) - 1u;
				if (!(ex_comiss(ex_cvtsi2ss(tt, (s32)((M32(ks + 4) >> 11) & 0x1fu)), tt) & 4)) { src = ks; ra = 0x00ca35e6u; } /* (not jb) */
				else if ((u32)g == ng - 1u) {
					u32 lk = ks + last * 6u;
					if (!(ex_comiss(tt, ex_cvtsi2ss(tt, (s32)(((M32(lk + 4) >> 11) & 0x1fu) + ((u32)g << 5)))) & 4)) { src = lk; ra = 0x00ca363au; }
				}
				if (ra) {
					M32(P - 4) = fl; M32(P - 8) = src; M32(P - 12) = P + 0xa0u;
					BCALL(P - 16, 0x00ca1380u, ra);
					R = ex_ld(P + 0xa0u);
				} else {
					X128 t0, u;
					M32(P - 4) = P + 0x4cu; M32(P - 8) = P + 0x44u; M32(P - 12) = P + 0x48u; M32(P - 16) = P + 0x40u;
					M32(P - 20) = ks; M32(P - 24) = cn; M32(P - 28) = (u32)g; M32(P - 32) = tt.u[0];
					BCALL(P - 36, 0x00ca0fa0u, 0x00ca3669u);
					M32(P - 36) = fl; M32(P - 40) = M32(P + 0x48u); M32(P - 44) = M32(P + 0x40u); M32(P - 48) = P + 0x50u; M32(P - 52) = P + 0xe0u;
					BCALL(P - 56, 0x00ca19c0u, 0x00ca368au);
					t0 = ex_ldss(P + 0x44u);
					u = ex_divss(ex_subss(tt, t0), ex_subss(ex_ldss(P + 0x4cu), t0));
					M32(P - 4) = u.u[0]; M32(P - 8) = P + 0x50u; M32(P - 12) = P + 0x70u;
					c->ecx = P + 0xe0u;
					BCALL(P - 16, 0x004b7850u, 0x00ca36c8u);
					R = ex_ld(c->eax);
					if (bl || add) XST(P + 0xa0u, R);
				}
				if (bl) {
					M32(P - 4) = wb; M32(P - 8) = P + 0xa0u; M32(P - 12) = P + 0x90u;
					c->ecx = Tg;
					BCALL(P - 16, 0x004b7850u, 0x00ca370cu);
					BW128(Tg, ex_ld(c->eax));
				} else if (add) {
					XST(P + 0xd0u, qb_set4(0, 0, 0, oneb));
					M32(P - 4) = wb; M32(P - 8) = P + 0xa0u; M32(P - 12) = P + 0x80u;
					c->ecx = P + 0xd0u;
					BCALL(P - 16, 0x004b7850u, 0x00ca377fu);
					M32(P - 4) = c->eax; M32(P - 8) = P + 0x60u;
					c->ecx = Tg;
					BCALL(P - 12, 0x00525f90u, 0x00ca3790u);
					BW128(Tg, ex_ld(c->eax));
				} else BW128(Tg, R);
			}
			idxp += 2;
			M32(P - 4) = rec;
			BCALL(P - 8, 0x00ca2f40u, 0x00ca37d2u);
			rec = c->eax;
		}
	} else {
		u32 cur = 0xffffffffu, pT = 0, pS = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0, q0 = 0, q1 = 0, q2 = 0, q3 = 0;
		for (it = n; it; it--) {
			u32 idx = M16(idxp);
			if (cur != idx) {
				if ((s32)cur >= 0 && cur != 0xffffu) qb_9a3_flush(c, pT, pS, qb_set4(t0, t1, t2, t3), qb_set4(q0, q1, q2, q3), bl, add, wb, oneb);
				cur = idx;
				if (idx != 0xffffu) {
					u32 rb = idx * 96u + a3;
					X128 v;
					pT = M32(rb + 0x48); pS = M32(rb + 0x50);
					if (pT && add) { t0 = t1 = t2 = t3 = 0; q0 = q1 = q2 = q3 = 0; }
					else if (pT && bl) {
						v = ex_ld(BVGET(M32(rb + 0x30), 0x28 /* (XIII-2; FF13 0x24) */, P - 4, 0x00ca398cu));
						t0 = v.u[0]; t1 = v.u[1]; t2 = v.u[2]; t3 = v.u[3];
						v = ex_ld(BVGET(M32(rb + 0x30), 0x30 /* (XIII-2; FF13 0x2c) */, P - 4, 0x00ca39c8u));
						q0 = v.u[0]; q1 = v.u[1]; q2 = v.u[2]; q3 = v.u[3];
					} else {
						v = ex_ld(pT); t0 = v.u[0]; t1 = v.u[1]; t2 = v.u[2]; t3 = v.u[3];
						v = ex_ld(pS); q0 = v.u[0]; q1 = v.u[1]; q2 = v.u[2]; q3 = v.u[3];
					}
				}
			}
			if (pT) {
				u32 ty = M8(rec + 5) /* (XIII-2: +5; FF13 +3) */, f;
				if (ty >= 4 && ty <= 9) {
					M32(P - 4) = tt.u[0]; M32(P - 8) = M16(rec + 6); M32(P - 12) = rec + 8;
					BCALL(P - 16, 0x00ca1f40u, 0x00ca3a0bu);
					f = qb_d2f(c->st0);
					switch (M8(rec + 5)) {
					case 4: t0 = f; break;
					case 5: t1 = f; break;
					case 6: t2 = f; break;
					case 7: q0 = f; break;
					case 8: q1 = f; break;
					case 9: q2 = f; break;
					}
				} else if (ty >= 0xb && ty <= 0x10) {
					f = M32(rec + 8);
					switch (ty) {
					case 0xb: t0 = f; break;
					case 0xc: t1 = f; break;
					case 0xd: t2 = f; break;
					case 0xe: q0 = f; break;
					case 0xf: q1 = f; break;
					default: q2 = f; break;
					}
				} else if (ty >= 0x11 && ty <= 0x13) {
					/* (never run in the battle + field coverage; checked line by line against f9aa42..f9aaa0:
					 * fld t / push / fstp [esp] -> P-4, push edi (rec) -> P-8, call 00ca2410 (ret f9aa59 at P-12;
					 * it reads only its two stack arguments, no register), fstp float, bl (callee-saved) 0x11 /
					 * 0x12 / 0x13 -> T lanes 0 / 1 / 2 ([esp+0xb0 / b4 / b8]). Else: f9aaa2..f9aadb, the
					 * assertion handler at [023ab9c0] (lazily 00c1fc60), args P-20..P-4, ret f9aadb at P-24) */
					M32(P - 4) = tt.u[0]; M32(P - 8) = rec;
					BCALL(P - 12, 0x00ca2410u, 0x00ca3b49u);
					f = qb_d2f(c->st0);
					if (ty == 0x11) t0 = f;
					else if (ty == 0x12) t1 = f;
					else t2 = f;
				} else b_assert(c, P - 24, 0x00c1fc60u, 0x00d97dacu, 0x00d550c4u, 0x022fcd00u, 0x4aau, 0x022fcda8u, 0x00ca3bcbu);
			}
			idxp += 2;
			M32(P - 4) = rec;
			BCALL(P - 8, 0x00ca2f40u, 0x00ca3bd9u);
			rec = c->eax;
		}
		if ((s32)cur >= 0 && cur != 0xffffu) qb_9a3_flush(c, pT, pS, qb_set4(t0, t1, t2, t3), qb_set4(q0, q1, q2, q3), bl, add, wb, oneb);
	}
done:
	B_RET(sp, 0);
}

#else /* (not x86-64: the battle batches run the translations) */
/* (data\xmm_free.txt lists 00ca1380, 00ca0fa0, 00adeb60, 00ca19c0, 00cab200: calls to them from functions with xmm
 * locals move no xmm register -- the x86-64 versions leave c->x alone, so these keep it as it was too) */
static void bs_orig_kx(XCtx *c, XFn orig) { X128 s[8]; int k; for (k = 0; k < 8; k++) s[k] = c->x[k]; orig(c); for (k = 0; k < 8; k++) c->x[k] = s[k]; }
void XRC_CC xo_00ca1380(XCtx *c) { ORIG(0x00ca1380u); bs_orig_kx(c, orig); }
void XRC_CC xo_00ca0fa0(XCtx *c) { ORIG(0x00ca0fa0u); bs_orig_kx(c, orig); }
void XRC_CC xo_00adeb60(XCtx *c) { ORIG(0x00adeb60u); bs_orig_kx(c, orig); }
void XRC_CC xo_00ca19c0(XCtx *c) { ORIG(0x00ca19c0u); bs_orig_kx(c, orig); }
void XRC_CC xo_00b631d0(XCtx *c) { ORIG(0x00b631d0u); orig(c); }
void XRC_CC xo_00ba8330(XCtx *c) { ORIG(0x00ba8330u); orig(c); }
void XRC_CC xo_00b8c380(XCtx *c) { ORIG(0x00b8c380u); orig(c); }
void XRC_CC xo_00cab200(XCtx *c) { ORIG(0x00cab200u); bs_orig_kx(c, orig); }
void XRC_CC xo_00ca3430(XCtx *c) { ORIG(0x00ca3430u); orig(c); }
#endif

