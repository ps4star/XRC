/* ovr_simd.c - "fast" overrides (overrides.tsv kind fast) for LIGHTNING RETURNS: hand-written versions of hot
 * vector-math functions. The originals load every float with movss + unpcklps and store every result through a stack
 * temporary; these compute the same values with the same operations in the same order and operand order (so
 * bit-identical, NaNs included) and write the same results. The translator calls xo_<addr> directly; the dispatcher
 * maps the address to it too (xrc_manual_simd). The stack below the caller's esp (the original's dead locals) is not
 * written. (After FINAL FANTASY XIII's ovr_simd.c, 2026-12-04: the matrix pair was ~3% of the battle main thread.)
 *
 * XRC_FAST_CHECK=1 (tools builds): each call also runs the translation and compares what it wrote with ours (a
 * mismatch is reported, the first few in detail). XRC_NO_FAST=1: the translations only (to compare speed);
 * XRC_FAST_SKIP=addr,.. (hex) only those. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xrc_rt.h"
#include "xrc_mem.h"

static int fast_mode = -1; /* 0 ours, 1 ours checked against the translation, 2 the translation */
static int mode_init(void) {
	fast_mode = xrc_getenv("XRC_NO_FAST") ? 2 : xrc_tool_env("XRC_FAST_CHECK") ? 1 : 0;
	return fast_mode;
}
static inline __attribute__((always_inline)) int mode(void) { return __builtin_expect(fast_mode >= 0, 1) ? fast_mode : mode_init(); }
static inline __attribute__((always_inline)) void ovr_stdcall_ret(XCtx *c, int nargs) { c->eip = M32(c->esp); c->esp += 4u + 4u * (u32)nargs; }
static unsigned long long n_checked, n_bad;
/* a hand-written check's call count, reported as check() reports its own (first call too) */
static void check_count(const char *what, u32 addr, unsigned long long *n) {
	++*n;
	if (*n == 1 || ((*n & (*n - 1)) == 0 && *n >= 1024)) fprintf(stderr, "xrc: fast check: %08x %s: %llu calls checked (%llu mismatches in all)\n", addr, what, *n, n_bad);
}
static void check(const char *what, u32 addr, const void *ours, u32 at, unsigned n) {
	static struct { u32 addr; unsigned long long n; } per[16];
	static int nper;
	int pi;
	n_checked++;
	for (pi = 0; pi < nper && per[pi].addr != addr; pi++) {}
	if (pi == nper && nper < 16) { per[pi].addr = addr; per[pi].n = 0; nper++; }
	if (pi < 16) per[pi].n++;
	if (pi < 16 && (per[pi].n & (per[pi].n - 1)) == 0 && per[pi].n >= 1024) /* (each function's count, at powers of two) */
		fprintf(stderr, "xrc: fast check: %08x %s: %llu calls checked (%llu mismatches in all)\n", addr, what, per[pi].n, n_bad);
	if (memcmp(ours, xrc_mem + at, n)) {
		if (++n_bad <= 10) {
			unsigned k;
			fprintf(stderr, "xrc: FAST MISMATCH %08x (%s) at %08x: ours", addr, what, at);
			for (k = 0; k < n; k += 4) fprintf(stderr, " %08x", *(const u32 *)((const u8 *)ours + k));
			fprintf(stderr, ", original");
			for (k = 0; k < n; k += 4) fprintf(stderr, " %08x", M32(at + k));
			fprintf(stderr, "\n");
		}
	}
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
/* x86's own mulps / addps, operands as the original has them: with -ffast-math the compiler may swap a commutative
 * op's operands, and of two NaNs mulps / addps return the first (see FINAL FANTASY XIII's ovr_simd.c) */
#if defined(XRC_VEC) && defined(__x86_64__) && defined(__AVX__)
#define EXOP(name_, ins_) static inline X128 name_(X128 a, X128 b) { X128 r; __asm__(ins_ " %2, %1, %0" : "=x"(r.v) : "x"(a.v), "x"(b.v)); return r; }
EXOP(ex_mulps, "vmulps") EXOP(ex_addps, "vaddps") EXOP(ex_subps, "vsubps")
EXOP(ex_mulss, "vmulss") EXOP(ex_addss, "vaddss") EXOP(ex_subss, "vsubss")
#elif defined(XRC_VEC) && defined(__x86_64__)
#define EXOP(name_, ins_) static inline X128 name_(X128 a, X128 b) { __asm__(ins_ " %1, %0" : "+x"(a.v) : "x"(b.v)); return a; }
EXOP(ex_mulps, "mulps") EXOP(ex_addps, "addps") EXOP(ex_subps, "subps")
EXOP(ex_mulss, "mulss") EXOP(ex_addss, "addss") EXOP(ex_subss, "subss")
#else
#define ex_mulps xv_mulps
#define ex_addps xv_addps
#define ex_subps xv_subps
static inline X128 ex_mulss(X128 a, X128 b) { a.f[0] = a.f[0] * b.f[0]; return a; }
static inline X128 ex_addss(X128 a, X128 b) { a.f[0] = a.f[0] + b.f[0]; return a; }
static inline X128 ex_subss(X128 a, X128 b) { a.f[0] = a.f[0] - b.f[0]; return a; }
#endif

/* 00408210: thiscall Vec4 *Matrix44::Transform(Vec4 *out, const Vec4 *v) -- this = 4 rows of 4 floats;
 * out = ((row1 * v.y + row0 * v.x) + row2 * v.z) + row3 * v.w (mulps row, broadcast; addps in that order: LR's
 * compiler summed row 1's product first); returns out */
static inline X128 m44_transform(const X128 *r, X128 v) {
	X128 acc = ex_addps(ex_mulps(r[1], XV_SHUFPS(v, v, 0x55)), ex_mulps(r[0], XV_SHUFPS(v, v, 0x00)));
	acc = ex_addps(acc, ex_mulps(r[2], XV_SHUFPS(v, v, 0xaa)));
	return ex_addps(acc, ex_mulps(r[3], XV_SHUFPS(v, v, 0xff)));
}
void XRC_CC xo_00408210(XCtx *c) {
	u32 m = c->ecx, out = M32(c->esp + 4), v = M32(c->esp + 8);
	X128 r[4], vv, acc;
	int md = mode();
	ORIGS(0x00408210u);
	if (md == 2) { orig(c); return; }
	XLD(vv, v);
	XLD(r[0], m); XLD(r[1], m + 16); XLD(r[2], m + 32); XLD(r[3], m + 48);
	acc = m44_transform(r, vv);
	if (md == 1) { orig(c); check("Matrix44::Transform", 0x00408210u, &acc, out, 16); return; }
	XST(out, acc);
	c->eax = out;
	ovr_stdcall_ret(c, 2);
}

/* 0040acb0: thiscall Matrix44 *Matrix44::Mul(Matrix44 *out, const Matrix44 *n) -- out row i = this->Transform(n row i)
 * (00408210), rows 3, 2, 1, 0 computed into temporaries before any is written (out may be this or n); returns out */
void XRC_CC xo_0040acb0(XCtx *c) {
	u32 t = c->ecx, out = M32(c->esp + 4), n = M32(c->esp + 8);
	X128 r[4], v, o[4];
	int md = mode(), k;
	ORIGS(0x0040acb0u);
	if (md == 2) { orig(c); return; }
	XLD(r[0], t); XLD(r[1], t + 16); XLD(r[2], t + 32); XLD(r[3], t + 48);
	for (k = 3; k >= 0; k--) { XLD(v, n + 16u * (u32)k); o[k] = m44_transform(r, v); }
	if (md == 1) { orig(c); check("Matrix44::Mul", 0x0040acb0u, o, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, o[k]);
	c->eax = out;
	ovr_stdcall_ret(c, 2);
}

/* 0040abc0: thiscall u32 ToARGB(const float *rgba) -- each of r, g, b, a (+0 +4 +8 +12) loaded by x87 fld and stored by
 * fistp.q under round-toward-zero (fnstcw / fldcw around each: the control word put back), the low 32 bits of each
 * or'd in: eax = ((r << 8 | g) << 8 | b) << 8 | a (no masking), edx = that before a. x87's out-of-range result (NaN,
 * |v| >= 2^63) is the integer indefinite 0x8000000000000000 (low half 0), written out here so every target (ARM too)
 * matches. Translated, the four control-word switches were the cost (LR battle 0.16%) */
static inline u32 trunc64_lo(u32 bits) {
	float f;
	memcpy(&f, &bits, 4);
	return f >= -9223372036854775808.0f && f < 9223372036854775808.0f ? (u32)(unsigned long long)(long long)f : 0u;
}
void XRC_CC xo_0040abc0(XCtx *c) {
	u32 p = c->ecx, edx, eax;
	int md = mode();
	ORIGS(0x0040abc0u);
	if (md == 2) { orig(c); return; }
	edx = trunc64_lo(M32(p)) << 8;
	edx = (edx | trunc64_lo(M32(p + 4))) << 8;
	edx = (edx | trunc64_lo(M32(p + 8))) << 8;
	eax = trunc64_lo(M32(p + 12)) | edx;
	if (md == 1) {
		static unsigned long long nc;
		orig(c);
		n_checked++;
		check_count("ToARGB", 0x0040abc0u, &nc);
		if ((c->eax != eax || c->edx != edx) && ++n_bad <= 10)
			fprintf(stderr, "xrc: FAST MISMATCH 0040abc0 (ToARGB) at %08x: ours %08x %08x, original %08x %08x\n", p, eax, edx, c->eax, c->edx);
		return;
	}
	c->eax = eax; c->edx = edx;
	ovr_stdcall_ret(c, 0);
}

/* 0097a2d0: a blend of two 16 KB byte maps (LTCG convention: edx = a, ecx = b, edi = out, xmm0 = t; each map a flag
 * byte, a float weight at +4, the bytes from +8). Either flag 0, or t == [02180630] (1.0): other paths, the
 * translation. Else, all in double as the original: s = (float)([00df1970] - t); out flag 1; out weight =
 * (float)(a.w * s + b.w * t); each byte out[i] = low byte of cvttsd2si(a[i] * s + b[i] * t) (int32's indefinite
 * 0x80000000 outside its range, written out for ARM); then out flag 0 if out weight == [00df8fd4]. Every product of
 * a byte and a float is exact in double and each sum rounded once (the build's -ffp-contract=off: no FMA), so the
 * loop may run vectorized and still match bit for bit. Registers as the original leaves them: eax b + 0x4008, ecx
 * 0, edx a - b, xmm0 the out weight, xmm1 s, xmm2 / xmm3 / xmm4 the last element's sum / b * t / t (doubles).
 * (LR field: 2.9% of the main thread, a call scanning 16384 elements one at a time) */
static inline u32 cvtt_sd_i32(double v) { return v > -2147483649.0 && v < 2147483648.0 ? (u32)(int)v : 0x80000000u; }
static inline u32 bits_f32(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline u64 bits_f64(double v) { u64 u; memcpy(&u, &v, 8); return u; }
static void blend_bytes(u8 *o, const u8 *a, const u8 *b, double ds, double dt) {
	u32 i;
	for (i = 0; i < 0x4000u; i++) o[i] = (u8)cvtt_sd_i32((double)a[i] * ds + (double)b[i] * dt);
}
void XRC_CC xo_0097a2d0(XCtx *c) {
	static u8 mine[0x4008];
	u32 a = c->edx, b = c->ecx, o = c->edi, ow, la, lb;
	float t = f32_of(c->x[0].u[0]), s;
	double one, dt, ds, last;
	u64 one_bits;
	int md = mode();
	ORIGS(0x0097a2d0u);
	if (md == 2 || !M8(a) || !M8(b) || t == f32_of(M32(0x02180630u))) { orig(c); return; }
	one_bits = M64(0x00df1970u);
	memcpy(&one, &one_bits, 8);
	dt = (double)t;
	s = (float)(one - dt);
	ds = (double)s;
	ow = bits_f32((float)((double)f32_of(M32(a + 4)) * ds + (double)f32_of(M32(b + 4)) * dt));
	if (md == 1) {
		u32 k;
		static unsigned long long nc;
		mine[0] = f32_of(ow) == f32_of(M32(0x00df8fd4u)) ? 0 : 1;
		memcpy(mine + 4, &ow, 4);
		blend_bytes(mine + 8, xrc_mem + a + 8, xrc_mem + b + 8, ds, dt);
		orig(c);
		n_checked++;
		check_count("byte map blend", 0x0097a2d0u, &nc);
		for (k = 0; k < 0x4008u && (k == 1 || k == 2 || k == 3 || mine[k] == M8(o + k)); k++) {}
		if ((k < 0x4008u || c->x[1].u[0] != bits_f32(s) || c->x[4].q[0] != bits_f64(dt)) && ++n_bad <= 10)
			fprintf(stderr, "xrc: FAST MISMATCH 0097a2d0 (byte map blend) at %08x: byte %u ours %02x original %02x\n", o, k, k < 0x4008u ? mine[k] : 0, k < 0x4008u ? M8(o + k) : 0);
		return;
	}
	la = M8(a + 8 + 0x3fffu); lb = M8(b + 8 + 0x3fffu); /* (read as the last iteration does: before any later write) */
	M8(o) = 1;
	M32(o + 4) = ow;
	blend_bytes(xrc_mem + o + 8, xrc_mem + a + 8, xrc_mem + b + 8, ds, dt);
	if (f32_of(M32(o + 4)) == f32_of(M32(0x00df8fd4u))) M8(o) = 0;
	last = (double)la * ds + (double)lb * dt;
	c->eax = b + 0x4008u; c->ecx = 0; c->edx = a - b;
	c->x[0].q[0] = M32(o + 4); c->x[0].q[1] = 0;
	c->x[1].q[0] = bits_f32(s); c->x[1].q[1] = 0;
	c->x[2].q[0] = bits_f64(last); c->x[2].q[1] = 0;
	c->x[3].q[0] = bits_f64((double)lb * dt); c->x[3].q[1] = 0;
	c->x[4].q[0] = bits_f64(dt); c->x[4].q[1] = 0;
	ovr_stdcall_ret(c, 0);
}

/* ---- generated leaves (leafgen): support ----
 * lf_<addr> runs the original's instructions in order on C locals: registers x0..x7 / eax.., the frame (the
 * original's ebp-relative locals, dead after its return) the array fr, guest memory through GL / GS. In check mode
 * every guest store is logged with the bytes it replaced; lg_check then reads our results, undoes the stores (newest
 * first), runs the translation and compares its stores, eax / ecx / edx and the XMM registers the original changes. */
#define LG_FRSZ 256
typedef struct { u32 eax, ecx, edx; int chk, nu; X128 x[8]; struct { u32 a, n; u8 old[16]; } u[64]; } LgCtx;
#define XRC_NOINLINE_LG
#define LG_FRAME u8 fr[LG_FRSZ] __attribute__((aligned(16)))
static inline X128 lg_zero(void) { X128 r; r.q[0] = 0; r.q[1] = 0; return r; }
static inline X128 lg_movss(X128 d, X128 s) { d.u[0] = s.u[0]; return d; }
static inline X128 lg_movq(X128 s) { s.q[1] = 0; return s; }
static inline X128 lg_paddd(X128 a, X128 b) { int i; for (i = 0; i < 4; i++) a.u[i] += b.u[i]; return a; }
static inline X128 lg_cvtps2dq_(XCtx *c, X128 a) { X128 r; int i; for (i = 0; i < 4; i++) r.u[i] = cvt_round((double)a.f[i]); return r; }
#define lg_cvtps2dq(c_, a_) lg_cvtps2dq_((c_), (a_))
#define LL4(k_) __extension__({ X128 r_ = lg_zero(); memcpy(&r_.u[0], fr + LG_FRSZ - (k_), 4); r_; })
#define LL8(k_) __extension__({ X128 r_ = lg_zero(); memcpy(&r_.q[0], fr + LG_FRSZ - (k_), 8); r_; })
#define LL16(k_) __extension__({ X128 r_; memcpy(&r_, fr + LG_FRSZ - (k_), 16); r_; })
#define LLG(k_) __extension__({ u32 r_; memcpy(&r_, fr + LG_FRSZ - (k_), 4); r_; })
#define LS4(k_, v_) memcpy(fr + LG_FRSZ - (k_), &(v_).u[0], 4)
#define LS8(k_, v_) memcpy(fr + LG_FRSZ - (k_), &(v_).q[0], 8)
#define LS16(k_, v_) memcpy(fr + LG_FRSZ - (k_), &(v_), 16)
#define LSG(k_, v_) do { u32 t_ = (v_); memcpy(fr + LG_FRSZ - (k_), &t_, 4); } while (0)
#define GL4(a_) __extension__({ X128 r_ = lg_zero(); r_.u[0] = M32(a_); r_; })
#define GL8(a_) __extension__({ X128 r_ = lg_zero(); r_.q[0] = M64(a_); r_; })
#define GL16(a_) __extension__({ X128 r_; XLD(r_, (a_)); r_; })
static inline __attribute__((always_inline)) void lg_st(LgCtx *lc, u32 a, const void *v, unsigned n) {
	if (__builtin_expect(lc->chk, 0) && lc->nu < 64) { int k = lc->nu++; lc->u[k].a = a; lc->u[k].n = n; memcpy(lc->u[k].old, xrc_mem + a, n); }
	memcpy(xrc_mem + a, v, n);
}
#define GS4(a_, v_) lg_st(lc, (a_), &(v_).u[0], 4)
#define GS8(a_, v_) lg_st(lc, (a_), &(v_).q[0], 8)
#define GS16(a_, v_) lg_st(lc, (a_), &(v_), 16)
#define GSG(a_, v_) do { u32 t_ = (v_); lg_st(lc, (a_), &t_, 4); } while (0)
static void lg_check(XCtx *c, LgCtx *lc, XFn orig, u32 addr, unsigned xm) {
	static struct { u32 addr; unsigned long long n; } per[64];
	static int nper;
	u8 ours[64][16];
	int i, k, bad = 0, pi;
	for (i = 0; i < lc->nu; i++) memcpy(ours[i], xrc_mem + lc->u[i].a, lc->u[i].n);
	for (i = lc->nu - 1; i >= 0; i--) memcpy(xrc_mem + lc->u[i].a, lc->u[i].old, lc->u[i].n);
	orig(c);
	for (i = 0; i < lc->nu; i++) if (memcmp(ours[i], xrc_mem + lc->u[i].a, lc->u[i].n)) { bad |= 1; break; }
	if (c->eax != lc->eax || c->ecx != lc->ecx || c->edx != lc->edx) bad |= 2;
	for (k = 0; k < 8; k++) if ((xm >> k & 1) && memcmp(&c->x[k], &lc->x[k], 16)) bad |= 0x100 << k;
	n_checked++;
	for (pi = 0; pi < nper && per[pi].addr != addr; pi++) {}
	if (pi == nper && nper < 64) { per[pi].addr = addr; per[pi].n = 0; nper++; }
	if (bad) n_bad++;
	if (pi < 64 && ++per[pi].n >= 1024 && (per[pi].n & (per[pi].n - 1)) == 0)
		fprintf(stderr, "xrc: fast check: %08x leafgen: %llu calls checked (%llu mismatches in all)\n", addr, per[pi].n, n_bad);
	if (bad && n_bad <= 20) {
		fprintf(stderr, "xrc: FAST MISMATCH %08x (leafgen) kind %x", addr, bad);
		if (bad & 1) for (i = 0; i < lc->nu; i++) if (memcmp(ours[i], xrc_mem + lc->u[i].a, lc->u[i].n)) {
			fprintf(stderr, " store %08x ours %08x orig %08x", lc->u[i].a, *(u32 *)ours[i], M32(lc->u[i].a)); break; }
		if (bad & 2) fprintf(stderr, " eax %08x/%08x ecx %08x/%08x edx %08x/%08x", lc->eax, c->eax, lc->ecx, c->ecx, lc->edx, c->edx);
		for (k = 0; k < 8; k++) if (bad & (0x100 << k)) fprintf(stderr, " xmm%d %08x.%08x.%08x.%08x/%08x.%08x.%08x.%08x", k,
			lc->x[k].u[0], lc->x[k].u[1], lc->x[k].u[2], lc->x[k].u[3], c->x[k].u[0], c->x[k].u[1], c->x[k].u[2], c->x[k].u[3]);
		fprintf(stderr, "\n");
	}
}
#define LG_BODY(addr_, lf_, ret_, xm_) \
	int md = mode(); LgCtx lc; \
	ORIGS(addr_); \
	if (md == 2) { orig(c); return; } \
	lc.chk = md == 1; lc.nu = 0; \
	lf_(c, &lc); \
	if (md == 1) { lg_check(c, &lc, orig, (addr_), (xm_)); return; } \
	c->eax = lc.eax; c->ecx = lc.ecx; c->edx = lc.edx; \
	{ int k_; for (k_ = 0; k_ < 8; k_++) if (((xm_) >> k_) & 1) c->x[k_] = lc.x[k_]; } \
	c->eip = M32(c->esp); c->esp += 4u + (u32)(ret_);
/* ---- leafgen begin (generated by ~/scratch_weiss/gpu/leafgen.py from the translator's listings: straight-line
 * leaves, each instruction in order; the frame is a local array; see the top of this file) ---- */
/* 00416140 (ret 8) */
static XRC_NOINLINE_LG void lf_00416140(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00416140 push ebx */
	/* 00416141 mov ebx, esp */
	/* 00416143 sub esp, 8 */
	/* 00416146 and esp, -0x10 */
	/* 00416149 add esp, 4 */
	/* 0041614c push ebp */
	/* 0041614d mov.d ebp, [ebx + 0x4] */
	/* 00416150 mov.d [esp + 0x4], ebp */
	/* 00416154 mov ebp, esp */
	/* 00416156 sub esp, 0x20 */
	/* 00416159 movss.d xmm3, [ecx + 0xc] */
	x3 = GL4((ecx + 0xcu));
	/* 0041615e movss.d xmm2, [ecx + 0x8] */
	x2 = GL4((ecx + 0x8u));
	/* 00416163 movss.d xmm0, [ecx] */
	x0 = GL4((ecx + 0x0u));
	/* 00416167 movss.d xmm1, [ecx + 0x4] */
	x1 = GL4((ecx + 0x4u));
	/* 0041616c mov.d eax, [ebx + 0xc] */
	eax = M32(esp0 + 8u);
	/* 0041616f movss.d xmm4, [eax + 0xc] */
	x4 = GL4((eax + 0xcu));
	/* 00416174 unpcklps xmm0, xmm2 */
	x0 = xv_unpcklps(x0, x2);
	/* 00416177 movss.d xmm2, [eax + 0x4] */
	x2 = GL4((eax + 0x4u));
	/* 0041617c unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 0041617f movss.d xmm3, [eax + 0x8] */
	x3 = GL4((eax + 0x8u));
	/* 00416184 unpcklps xmm0, xmm1 */
	x0 = xv_unpcklps(x0, x1);
	/* 00416187 movss.d xmm1, [eax] */
	x1 = GL4((eax + 0x0u));
	/* 0041618b mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 0041618e unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 00416191 movaps xmm4, xmm0 */
	x4 = x0;
	/* 00416194 shufps xmm4, xmm0, -0x37 */
	x4 = XV_SHUFPS(x4, x0, 0xc9);
	/* 00416198 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 0041619b unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 0041619e movaps xmm3, xmm0 */
	x3 = x0;
	/* 004161a1 shufps xmm3, xmm0, -1 */
	x3 = XV_SHUFPS(x3, x0, 0xff);
	/* 004161a5 mulps xmm3, xmm1 */
	x3 = ex_mulps(x3, x1);
	/* 004161a8 movaps xmm2, xmm1 */
	x2 = x1;
	/* 004161ab shufps xmm2, xmm1, -1 */
	x2 = XV_SHUFPS(x2, x1, 0xff);
	/* 004161af mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004161b2 addps xmm2, xmm3 */
	x2 = ex_addps(x2, x3);
	/* 004161b5 movaps xmm3, xmm1 */
	x3 = x1;
	/* 004161b8 shufps xmm3, xmm1, -0x2e */
	x3 = XV_SHUFPS(x3, x1, 0xd2);
	/* 004161bc mulps xmm3, xmm4 */
	x3 = ex_mulps(x3, x4);
	/* 004161bf movaps xmm4, xmm0 */
	x4 = x0;
	/* 004161c2 shufps xmm4, xmm0, -0x2e */
	x4 = XV_SHUFPS(x4, x0, 0xd2);
	/* 004161c6 addps xmm2, xmm3 */
	x2 = ex_addps(x2, x3);
	/* 004161c9 movaps xmm3, xmm1 */
	x3 = x1;
	/* 004161cc shufps xmm3, xmm1, -0x37 */
	x3 = XV_SHUFPS(x3, x1, 0xc9);
	/* 004161d0 mulps xmm3, xmm4 */
	x3 = ex_mulps(x3, x4);
	/* 004161d3 subps xmm2, xmm3 */
	x2 = ex_subps(x2, x3);
	/* 004161d6 movaps xmm3, xmm1 */
	x3 = x1;
	/* 004161d9 mulps xmm3, xmm0 */
	x3 = ex_mulps(x3, x0);
	/* 004161dc shufps xmm0, xmm0, -0x6d */
	x0 = XV_SHUFPS(x0, x0, 0x93);
	/* 004161e0 shufps xmm1, xmm1, -0x6d */
	x1 = XV_SHUFPS(x1, x1, 0x93);
	/* 004161e4 mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 004161e7 movaps xmm0, xmm1 */
	x0 = x1;
	/* 004161ea addps xmm0, xmm3 */
	x0 = ex_addps(x0, x3);
	/* 004161ed shufps xmm0, xmm0, 0x4e */
	x0 = XV_SHUFPS(x0, x0, 0x4e);
	/* 004161f1 movaps xmm4, xmm2 */
	x4 = x2;
	/* 004161f4 subps xmm3, xmm1 */
	x3 = ex_subps(x3, x1);
	/* 004161f7 subps xmm3, xmm0 */
	x3 = ex_subps(x3, x0);
	/* 004161fa unpckhps xmm2, xmm3 */
	x2 = xv_unpckhps(x2, x3);
	/* 004161fd shufps xmm4, xmm2, -0x3c */
	x4 = XV_SHUFPS(x4, x2, 0xc4);
	/* 00416201 movaps.x [ebp - 0x20], xmm4 */
	LS16(32, x4);
	/* 00416205 movss.d xmm0, [ebp - 0x20] */
	x0 = LL4(32);
	/* 0041620a movss.d [ebp - 0x10], xmm0 */
	LS4(16, x0);
	/* 0041620f movss.d xmm0, [ebp - 0x1c] */
	x0 = LL4(28);
	/* 00416214 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 00416219 movss.d xmm0, [ebp - 0x18] */
	x0 = LL4(24);
	/* 0041621e movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 00416223 movss.d xmm0, [ebp - 0x14] */
	x0 = LL4(20);
	/* 00416228 movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 0041622d movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 00416232 movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 00416236 movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 0041623b movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 00416240 mov esp, ebp */
	/* 00416242 pop ebp */
	/* 00416243 mov esp, ebx */
	/* 00416245 pop ebx */
	/* 00416246 ret 8 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
}
void XRC_CC xo_00416140(XCtx *c) { LG_BODY(0x00416140u, lf_00416140, 8, 0x1fu) }
/* 004164f0 (ret 0) */
static XRC_NOINLINE_LG void lf_004164f0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 004164f0 push ebx */
	/* 004164f1 mov ebx, esp */
	/* 004164f3 sub esp, 8 */
	/* 004164f6 and esp, -0x10 */
	/* 004164f9 add esp, 4 */
	/* 004164fc push ebp */
	/* 004164fd mov.d ebp, [ebx + 0x4] */
	/* 00416500 mov.d [esp + 0x4], ebp */
	/* 00416504 mov ebp, esp */
	/* 00416506 sub esp, 0x60 */
	/* 00416509 mov.d eax, [ebx + 0xc] */
	eax = M32(esp0 + 8u);
	/* 0041650c movq.q xmm0, [eax] */
	x0 = GL8((eax + 0x0u));
	/* 00416510 movq.q [ebp - 0x20], xmm0 */
	LS8(32, x0);
	/* 00416515 movq.q xmm0, [eax + 0x8] */
	x0 = GL8((eax + 0x8u));
	/* 0041651a movq.q [ebp - 0x18], xmm0 */
	LS8(24, x0);
	/* 0041651f movq.q xmm0, [eax] */
	x0 = GL8((eax + 0x0u));
	/* 00416523 movss.d xmm4, [ebp - 0x14] */
	x4 = LL4(20);
	/* 00416528 movq.q [ebp - 0x10], xmm0 */
	LS8(16, x0);
	/* 0041652d movq.q xmm0, [eax + 0x8] */
	x0 = GL8((eax + 0x8u));
	/* 00416532 movss.d xmm1, [ebp - 0xc] */
	x1 = LL4(12);
	/* 00416537 movq.q [ebp - 0x8], xmm0 */
	LS8(8, x0);
	/* 0041653c movss.d xmm3, [ebp - 0x4] */
	x3 = LL4(4);
	/* 00416541 movss.d xmm2, [ebp - 0x8] */
	x2 = LL4(8);
	/* 00416546 movss.d xmm0, [ebp - 0x10] */
	x0 = LL4(16);
	/* 0041654b unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 0041654e movss.d xmm3, [ebp - 0x18] */
	x3 = LL4(24);
	/* 00416553 unpcklps xmm0, xmm2 */
	x0 = xv_unpcklps(x0, x2);
	/* 00416556 movss.d xmm2, [ebp - 0x1c] */
	x2 = LL4(28);
	/* 0041655b unpcklps xmm0, xmm1 */
	x0 = xv_unpcklps(x0, x1);
	/* 0041655e movss.d xmm1, [ebp - 0x20] */
	x1 = LL4(32);
	/* 00416563 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 00416566 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 00416569 unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 0041656c addps xmm0, xmm1 */
	x0 = ex_addps(x0, x1);
	/* 0041656f movq.q xmm1, [eax] */
	x1 = GL8((eax + 0x0u));
	/* 00416573 movq.q [ebp - 0x20], xmm1 */
	LS8(32, x1);
	/* 00416578 movq.q xmm1, [eax + 0x8] */
	x1 = GL8((eax + 0x8u));
	/* 0041657d movss.d xmm2, [ebp - 0x1c] */
	x2 = LL4(28);
	/* 00416582 movq.q [ebp - 0x18], xmm1 */
	LS8(24, x1);
	/* 00416587 movss.d xmm4, [ebp - 0x14] */
	x4 = LL4(20);
	/* 0041658c movss.d xmm3, [ebp - 0x18] */
	x3 = LL4(24);
	/* 00416591 movss.d xmm1, [ebp - 0x20] */
	x1 = LL4(32);
	/* 00416596 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 00416599 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 0041659c unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 0041659f shufps xmm1, xmm1, -1 */
	x1 = XV_SHUFPS(x1, x1, 0xff);
	/* 004165a3 movaps xmm7, xmm1 */
	x7 = x1;
	/* 004165a6 movq.q xmm1, [eax] */
	x1 = GL8((eax + 0x0u));
	/* 004165aa movq.q [ebp - 0x10], xmm1 */
	LS8(16, x1);
	/* 004165af movq.q xmm1, [eax + 0x8] */
	x1 = GL8((eax + 0x8u));
	/* 004165b4 movq.q [ebp - 0x8], xmm1 */
	LS8(8, x1);
	/* 004165b9 movq.q xmm1, [eax] */
	x1 = GL8((eax + 0x0u));
	/* 004165bd movss.d xmm5, [ebp - 0x4] */
	x5 = LL4(4);
	/* 004165c2 movq.q [ebp - 0x20], xmm1 */
	LS8(32, x1);
	/* 004165c7 movq.q xmm1, [eax + 0x8] */
	x1 = GL8((eax + 0x8u));
	/* 004165cc movss.d xmm2, [ebp - 0x1c] */
	x2 = LL4(28);
	/* 004165d1 movq.q [ebp - 0x18], xmm1 */
	LS8(24, x1);
	/* 004165d6 movss.d xmm4, [ebp - 0x14] */
	x4 = LL4(20);
	/* 004165db movss.d xmm3, [ebp - 0x18] */
	x3 = LL4(24);
	/* 004165e0 movss.d xmm1, [ebp - 0x20] */
	x1 = LL4(32);
	/* 004165e5 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 004165e8 movss.d xmm4, [ebp - 0x8] */
	x4 = LL4(8);
	/* 004165ed unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 004165f0 movss.d xmm3, [ebp - 0xc] */
	x3 = LL4(12);
	/* 004165f5 unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 004165f8 movss.d xmm2, [ebp - 0x10] */
	x2 = LL4(16);
	/* 004165fd unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 00416600 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 00416603 unpcklps xmm2, xmm3 */
	x2 = xv_unpcklps(x2, x3);
	/* 00416606 shufps xmm1, xmm2, -0x37 */
	x1 = XV_SHUFPS(x1, x2, 0xc9);
	/* 0041660a movq.q xmm2, [eax] */
	x2 = GL8((eax + 0x0u));
	/* 0041660e movq.q [ebp - 0x10], xmm2 */
	LS8(16, x2);
	/* 00416613 movq.q xmm2, [eax + 0x8] */
	x2 = GL8((eax + 0x8u));
	/* 00416618 movq.q [ebp - 0x8], xmm2 */
	LS8(8, x2);
	/* 0041661d movq.q xmm2, [eax] */
	x2 = GL8((eax + 0x0u));
	/* 00416621 movss.d xmm6, [ebp - 0x4] */
	x6 = LL4(4);
	/* 00416626 movq.q [ebp - 0x20], xmm2 */
	LS8(32, x2);
	/* 0041662b movq.q xmm2, [eax + 0x8] */
	x2 = GL8((eax + 0x8u));
	/* 00416630 movss.d xmm3, [ebp - 0x1c] */
	x3 = LL4(28);
	/* 00416635 movq.q [ebp - 0x18], xmm2 */
	LS8(24, x2);
	/* 0041663a movss.d xmm4, [ebp - 0x18] */
	x4 = LL4(24);
	/* 0041663f movss.d xmm5, [ebp - 0x14] */
	x5 = LL4(20);
	/* 00416644 movss.d xmm2, [ebp - 0x20] */
	x2 = LL4(32);
	/* 00416649 unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 0041664c movss.d xmm5, [ebp - 0x8] */
	x5 = LL4(8);
	/* 00416651 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 00416654 movss.d xmm4, [ebp - 0xc] */
	x4 = LL4(12);
	/* 00416659 unpcklps xmm2, xmm3 */
	x2 = xv_unpcklps(x2, x3);
	/* 0041665c movss.d xmm3, [ebp - 0x10] */
	x3 = LL4(16);
	/* 00416661 unpcklps xmm4, xmm6 */
	x4 = xv_unpcklps(x4, x6);
	/* 00416664 unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 00416667 unpcklps xmm3, xmm4 */
	x3 = xv_unpcklps(x3, x4);
	/* 0041666a shufps xmm2, xmm3, -0x2e */
	x2 = XV_SHUFPS(x2, x3, 0xd2);
	/* 0041666e movaps xmm3, xmm0 */
	x3 = x0;
	/* 00416671 shufps xmm3, xmm0, -0x37 */
	x3 = XV_SHUFPS(x3, x0, 0xc9);
	/* 00416675 movaps xmm5, xmm3 */
	x5 = x3;
	/* 00416678 mulps xmm3, xmm1 */
	x3 = ex_mulps(x3, x1);
	/* 0041667b mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 0041667e movaps xmm4, xmm0 */
	x4 = x0;
	/* 00416681 shufps xmm4, xmm0, -0x2e */
	x4 = XV_SHUFPS(x4, x0, 0xd2);
	/* 00416685 movaps xmm6, xmm2 */
	x6 = x2;
	/* 00416688 mulps xmm6, xmm0 */
	x6 = ex_mulps(x6, x0);
	/* 0041668b mulps xmm5, xmm7 */
	x5 = ex_mulps(x5, x7);
	/* 0041668e addps xmm5, xmm6 */
	x5 = ex_addps(x5, x6);
	/* 00416691 movaps.x xmm6, [0xdf4b60] */
	x6 = GL16(0xdf4b60u);
	/* 00416698 subps xmm6, xmm3 */
	x6 = ex_subps(x6, x3);
	/* 0041669b movaps xmm3, xmm4 */
	x3 = x4;
	/* 0041669e mulps xmm3, xmm2 */
	x3 = ex_mulps(x3, x2);
	/* 004166a1 subps xmm6, xmm3 */
	x6 = ex_subps(x6, x3);
	/* 004166a4 mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 004166a7 mulps xmm4, xmm7 */
	x4 = ex_mulps(x4, x7);
	/* 004166aa subps xmm1, xmm4 */
	x1 = ex_subps(x1, x4);
	/* 004166ad movaps xmm3, xmm1 */
	x3 = x1;
	/* 004166b0 movaps xmm2, xmm6 */
	x2 = x6;
	/* 004166b3 movaps xmm0, xmm5 */
	x0 = x5;
	/* 004166b6 movss xmm0, xmm2 */
	x0 = lg_movss(x0, x2);
	/* 004166ba movaps xmm2, xmm6 */
	x2 = x6;
	/* 004166bd movss xmm2, xmm3 */
	x2 = lg_movss(x2, x3);
	/* 004166c1 movaps xmm3, xmm1 */
	x3 = x1;
	/* 004166c4 movaps xmm4, xmm5 */
	x4 = x5;
	/* 004166c7 movss xmm3, xmm4 */
	x3 = lg_movss(x3, x4);
	/* 004166cb movaps xmm4, xmm3 */
	x4 = x3;
	/* 004166ce unpckhps xmm3, xmm6 */
	x3 = xv_unpckhps(x3, x6);
	/* 004166d1 shufps xmm4, xmm3, -0x6c */
	x4 = XV_SHUFPS(x4, x3, 0x94);
	/* 004166d5 movaps xmm3, xmm2 */
	x3 = x2;
	/* 004166d8 movaps.x [ebp - 0x20], xmm4 */
	LS16(32, x4);
	/* 004166dc unpckhps xmm2, xmm5 */
	x2 = xv_unpckhps(x2, x5);
	/* 004166df shufps xmm3, xmm2, -0x6c */
	x3 = XV_SHUFPS(x3, x2, 0x94);
	/* 004166e3 movaps xmm2, xmm0 */
	x2 = x0;
	/* 004166e6 unpckhps xmm0, xmm1 */
	x0 = xv_unpckhps(x0, x1);
	/* 004166e9 movss.d xmm1, [0xdf4bdc] */
	x1 = GL4(0xdf4bdcu);
	/* 004166f1 movss.d [ebp - 0x34], xmm1 */
	LS4(52, x1);
	/* 004166f6 movss.d xmm1, [ebp - 0x20] */
	x1 = LL4(32);
	/* 004166fb movss.d [ebp - 0x30], xmm1 */
	LS4(48, x1);
	/* 00416700 movss.d xmm1, [ebp - 0x1c] */
	x1 = LL4(28);
	/* 00416705 movss.d [ebp - 0x2c], xmm1 */
	LS4(44, x1);
	/* 0041670a movss.d xmm1, [ebp - 0x18] */
	x1 = LL4(24);
	/* 0041670f movss.d [ebp - 0x28], xmm1 */
	LS4(40, x1);
	/* 00416714 movaps.x [ebp - 0x50], xmm3 */
	LS16(80, x3);
	/* 00416718 movss.d xmm1, [ebp - 0x50] */
	x1 = LL4(80);
	/* 0041671d shufps xmm2, xmm0, -0x6c */
	x2 = XV_SHUFPS(x2, x0, 0x94);
	/* 00416721 xorps xmm0, xmm0 */
	x0 = lg_zero();
	/* 00416724 movss.d [ebp - 0x10], xmm1 */
	LS4(16, x1);
	/* 00416729 movss.d xmm1, [ebp - 0x4c] */
	x1 = LL4(76);
	/* 0041672e movss.d [ebp - 0xc], xmm1 */
	LS4(12, x1);
	/* 00416733 movss.d xmm1, [ebp - 0x48] */
	x1 = LL4(72);
	/* 00416738 movaps.x [ebp - 0x60], xmm2 */
	LS16(96, x2);
	/* 0041673c movss.d [ebp - 0x8], xmm1 */
	LS4(8, x1);
	/* 00416741 movss.d xmm1, [ebp - 0x60] */
	x1 = LL4(96);
	/* 00416746 movss.d [ebp - 0x40], xmm0 */
	LS4(64, x0);
	/* 0041674b movss.d [ebp - 0x3c], xmm0 */
	LS4(60, x0);
	/* 00416750 movss.d [ebp - 0x38], xmm0 */
	LS4(56, x0);
	/* 00416755 movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 0041675a movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 0041675f movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 00416764 movss.d [ebp - 0x20], xmm1 */
	LS4(32, x1);
	/* 00416769 movss.d xmm1, [ebp - 0x5c] */
	x1 = LL4(92);
	/* 0041676e movss.d [ebp - 0x1c], xmm1 */
	LS4(28, x1);
	/* 00416773 movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 00416778 movss.d xmm1, [ebp - 0x58] */
	x1 = LL4(88);
	/* 0041677d movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 00416781 movss.d [ebp - 0x18], xmm1 */
	LS4(24, x1);
	/* 00416786 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 0041678b movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 00416790 movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 00416795 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 0041679a movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 0041679f movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 004167a4 movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 004167a9 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 004167ae movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 004167b3 movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 004167b8 movq.q xmm0, [ebp - 0x40] */
	x0 = LL8(64);
	/* 004167bd movq.q [eax + 0x30], xmm0 */
	GS8((eax + 0x30u), x0);
	/* 004167c2 movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 004167c7 movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 004167cc mov esp, ebp */
	/* 004167ce pop ebp */
	/* 004167cf mov esp, ebx */
	/* 004167d1 pop ebx */
	/* 004167d2 ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
	lc->x[6] = x6;
	lc->x[7] = x7;
}
void XRC_CC xo_004164f0(XCtx *c) { LG_BODY(0x004164f0u, lf_004164f0, 0, 0xffu) }
/* 00416020 (ret 0) */
static XRC_NOINLINE_LG void lf_00416020(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00416020 movaps.x xmm1, [0x21a5fa0] */
	x1 = GL16(0x21a5fa0u);
	/* 00416027 movdqa.x xmm2, [0x21a57d0] */
	x2 = GL16(0x21a57d0u);
	/* 0041602f mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 00416032 movdqa.x xmm7, [0x21a5340] */
	x7 = GL16(0x21a5340u);
	/* 0041603a cvtps2dq xmm1, xmm1 */
	x1 = lg_cvtps2dq(c, x1);
	/* 0041603e movdqa xmm3, xmm1 */
	x3 = x1;
	/* 00416042 pand xmm3, xmm2 */
	x3 = xv_andps(x3, x2);
	/* 00416046 movaps.x xmm2, [0x21a4b70] */
	x2 = GL16(0x21a4b70u);
	/* 0041604d cvtdq2ps xmm1, xmm1 */
	x1 = xv_cvtdq2ps(x1, x1);
	/* 00416050 mulps xmm2, xmm1 */
	x2 = ex_mulps(x2, x1);
	/* 00416053 subps xmm0, xmm2 */
	x0 = ex_subps(x0, x2);
	/* 00416056 movaps.x xmm2, [0x21a5e20] */
	x2 = GL16(0x21a5e20u);
	/* 0041605d mulps xmm2, xmm1 */
	x2 = ex_mulps(x2, x1);
	/* 00416060 movaps.x xmm1, [0x21a60e0] */
	x1 = GL16(0x21a60e0u);
	/* 00416067 subps xmm0, xmm2 */
	x0 = ex_subps(x0, x2);
	/* 0041606a movaps.x xmm2, [0x21a5570] */
	x2 = GL16(0x21a5570u);
	/* 00416071 movaps xmm4, xmm0 */
	x4 = x0;
	/* 00416074 mulps xmm0, xmm4 */
	x0 = ex_mulps(x0, x4);
	/* 00416077 mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 0041607a addps.x xmm1, [0x21a5f90] */
	x1 = ex_addps(x1, GL16(0x21a5f90u));
	/* 00416081 mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 00416084 addps.x xmm1, [0xdf4b90] */
	x1 = ex_addps(x1, GL16(0xdf4b90u));
	/* 0041608b mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 0041608e addps.x xmm2, [0x21a4b60] */
	x2 = ex_addps(x2, GL16(0x21a4b60u));
	/* 00416095 mulps xmm1, xmm0 */
	x1 = ex_mulps(x1, x0);
	/* 00416098 addps.x xmm1, [0x21a57c0] */
	x1 = ex_addps(x1, GL16(0x21a57c0u));
	/* 0041609f mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004160a2 addps.x xmm2, [0x21a4b50] */
	x2 = ex_addps(x2, GL16(0x21a4b50u));
	/* 004160a9 mulps xmm0, xmm4 */
	x0 = ex_mulps(x0, x4);
	/* 004160ac mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004160af addps xmm2, xmm4 */
	x2 = ex_addps(x2, x4);
	/* 004160b2 movdqa xmm0, xmm3 */
	x0 = x3;
	/* 004160b6 pand xmm0, xmm7 */
	x0 = xv_andps(x0, x7);
	/* 004160ba movdqa xmm6, xmm7 */
	x6 = x7;
	/* 004160be paddd xmm6, xmm3 */
	x6 = lg_paddd(x6, x3);
	/* 004160c2 movdqa xmm4, xmm6 */
	x4 = x6;
	/* 004160c6 pand xmm4, xmm7 */
	x4 = xv_andps(x4, x7);
	/* 004160ca cvtdq2ps xmm5, xmm0 */
	x5 = xv_cvtdq2ps(x5, x0);
	/* 004160cd movaps.x xmm0, [0xdf4bc0] */
	x0 = GL16(0xdf4bc0u);
	/* 004160d4 cmpps xmm5, xmm0, 0 */
	x5 = xv_cmpps0(x5, x0);
	/* 004160d8 cvtdq2ps xmm7, xmm4 */
	x7 = xv_cvtdq2ps(x7, x4);
	/* 004160db movaps xmm4, xmm5 */
	x4 = x5;
	/* 004160de andnps xmm5, xmm1 */
	x5 = xv_andnps(x5, x1);
	/* 004160e1 andps xmm4, xmm2 */
	x4 = xv_andps(x4, x2);
	/* 004160e4 orps xmm4, xmm5 */
	x4 = xv_orps(x4, x5);
	/* 004160e7 cmpps xmm7, xmm0, 0 */
	x7 = xv_cmpps0(x7, x0);
	/* 004160eb movaps xmm5, xmm7 */
	x5 = x7;
	/* 004160ee andps xmm5, xmm2 */
	x5 = xv_andps(x5, x2);
	/* 004160f1 movdqa.x xmm2, [0xdf4b80] */
	x2 = GL16(0xdf4b80u);
	/* 004160f9 pand xmm3, xmm2 */
	x3 = xv_andps(x3, x2);
	/* 004160fd andnps xmm7, xmm1 */
	x7 = xv_andnps(x7, x1);
	/* 00416100 pand xmm6, xmm2 */
	x6 = xv_andps(x6, x2);
	/* 00416104 cvtdq2ps xmm1, xmm3 */
	x1 = xv_cvtdq2ps(x1, x3);
	/* 00416107 cmpps xmm1, xmm0, 0 */
	x1 = xv_cmpps0(x1, x0);
	/* 0041610b cvtdq2ps xmm2, xmm6 */
	x2 = xv_cvtdq2ps(x2, x6);
	/* 0041610e movaps xmm3, xmm1 */
	x3 = x1;
	/* 00416111 movaps xmm6, xmm0 */
	x6 = x0;
	/* 00416114 cmpps xmm2, xmm0, 0 */
	x2 = xv_cmpps0(x2, x0);
	/* 00416118 subps xmm6, xmm4 */
	x6 = ex_subps(x6, x4);
	/* 0041611b andps xmm4, xmm1 */
	x4 = xv_andps(x4, x1);
	/* 0041611e orps xmm5, xmm7 */
	x5 = xv_orps(x5, x7);
	/* 00416121 subps xmm0, xmm5 */
	x0 = ex_subps(x0, x5);
	/* 00416124 movaps xmm1, xmm2 */
	x1 = x2;
	/* 00416127 andnps xmm3, xmm6 */
	x3 = xv_andnps(x3, x6);
	/* 0041612a andnps xmm1, xmm0 */
	x1 = xv_andnps(x1, x0);
	/* 0041612d andps xmm5, xmm2 */
	x5 = xv_andps(x5, x2);
	/* 00416130 orps xmm3, xmm4 */
	x3 = xv_orps(x3, x4);
	/* 00416133 orps xmm1, xmm5 */
	x1 = xv_orps(x1, x5);
	/* 00416136 movaps.x [eax], xmm3 */
	GS16((eax + 0x0u), x3);
	/* 00416139 movaps.x [ecx], xmm1 */
	GS16((ecx + 0x0u), x1);
	/* 0041613c ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
	lc->x[6] = x6;
	lc->x[7] = x7;
}
void XRC_CC xo_00416020(XCtx *c) { LG_BODY(0x00416020u, lf_00416020, 0, 0xffu) }
/* 0040b1e0 (ret 4) */
static XRC_NOINLINE_LG void lf_0040b1e0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 0040b1e0 push ebp */
	/* 0040b1e1 mov ebp, esp */
	/* 0040b1e3 sub esp, 0x40 */
	/* 0040b1e6 movss.d xmm0, [ecx + 0x30] */
	x0 = GL4((ecx + 0x30u));
	/* 0040b1eb movss.d [ebp - 0x40], xmm0 */
	LS4(64, x0);
	/* 0040b1f0 movss.d xmm0, [ecx + 0x34] */
	x0 = GL4((ecx + 0x34u));
	/* 0040b1f5 movss.d [ebp - 0x3c], xmm0 */
	LS4(60, x0);
	/* 0040b1fa movss.d xmm0, [ecx + 0x38] */
	x0 = GL4((ecx + 0x38u));
	/* 0040b1ff movss.d [ebp - 0x38], xmm0 */
	LS4(56, x0);
	/* 0040b204 movss.d xmm0, [ecx + 0x3c] */
	x0 = GL4((ecx + 0x3cu));
	/* 0040b209 movss.d [ebp - 0x34], xmm0 */
	LS4(52, x0);
	/* 0040b20e movss.d xmm0, [ecx + 0x20] */
	x0 = GL4((ecx + 0x20u));
	/* 0040b213 movss.d [ebp - 0x30], xmm0 */
	LS4(48, x0);
	/* 0040b218 movss.d xmm0, [ecx + 0x24] */
	x0 = GL4((ecx + 0x24u));
	/* 0040b21d mov.d eax, [ebp + 0x8] */
	eax = M32(esp0 + 4u);
	/* 0040b220 movss.d [ebp - 0x2c], xmm0 */
	LS4(44, x0);
	/* 0040b225 movss.d xmm0, [ecx + 0x28] */
	x0 = GL4((ecx + 0x28u));
	/* 0040b22a movss.d [ebp - 0x28], xmm0 */
	LS4(40, x0);
	/* 0040b22f movss.d xmm0, [ecx + 0x2c] */
	x0 = GL4((ecx + 0x2cu));
	/* 0040b234 movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 0040b239 movss.d xmm0, [ecx + 0x10] */
	x0 = GL4((ecx + 0x10u));
	/* 0040b23e movss.d [ebp - 0x20], xmm0 */
	LS4(32, x0);
	/* 0040b243 movss.d xmm0, [ecx + 0x14] */
	x0 = GL4((ecx + 0x14u));
	/* 0040b248 movss.d [ebp - 0x1c], xmm0 */
	LS4(28, x0);
	/* 0040b24d movss.d xmm0, [ecx + 0x18] */
	x0 = GL4((ecx + 0x18u));
	/* 0040b252 movss.d [ebp - 0x18], xmm0 */
	LS4(24, x0);
	/* 0040b257 movss.d xmm0, [ecx + 0x1c] */
	x0 = GL4((ecx + 0x1cu));
	/* 0040b25c movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 0040b261 movss.d xmm0, [ecx] */
	x0 = GL4((ecx + 0x0u));
	/* 0040b265 movss.d [ebp - 0x10], xmm0 */
	LS4(16, x0);
	/* 0040b26a movss.d xmm0, [ecx + 0x4] */
	x0 = GL4((ecx + 0x4u));
	/* 0040b26f movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 0040b274 movss.d xmm0, [ecx + 0x8] */
	x0 = GL4((ecx + 0x8u));
	/* 0040b279 movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 0040b27e movss.d xmm0, [ecx + 0xc] */
	x0 = GL4((ecx + 0xcu));
	/* 0040b283 movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 0040b288 movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 0040b28d movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 0040b291 movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 0040b296 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 0040b29b movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 0040b2a0 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 0040b2a5 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 0040b2aa movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 0040b2af movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 0040b2b4 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 0040b2b9 movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 0040b2be movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 0040b2c3 movq.q xmm0, [ebp - 0x40] */
	x0 = LL8(64);
	/* 0040b2c8 movq.q [eax + 0x30], xmm0 */
	GS8((eax + 0x30u), x0);
	/* 0040b2cd movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 0040b2d2 movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 0040b2d7 mov esp, ebp */
	/* 0040b2d9 pop ebp */
	/* 0040b2da ret 4 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
}
void XRC_CC xo_0040b1e0(XCtx *c) { LG_BODY(0x0040b1e0u, lf_0040b1e0, 4, 0x01u) }
/* 005a44e0 (ret 4) */
static XRC_NOINLINE_LG void lf_005a44e0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 005a44e0 push ebx */
	/* 005a44e1 mov ebx, esp */
	/* 005a44e3 sub esp, 8 */
	/* 005a44e6 and esp, -0x10 */
	/* 005a44e9 add esp, 4 */
	/* 005a44ec push ebp */
	/* 005a44ed mov.d ebp, [ebx + 0x4] */
	/* 005a44f0 mov.d [esp + 0x4], ebp */
	/* 005a44f4 mov ebp, esp */
	/* 005a44f6 sub esp, 0x50 */
	/* 005a44f9 movss.d xmm3, [ecx + 0xc] */
	x3 = GL4((ecx + 0xcu));
	/* 005a44fe movss.d xmm2, [ecx + 0x8] */
	x2 = GL4((ecx + 0x8u));
	/* 005a4503 movss.d xmm0, [ecx] */
	x0 = GL4((ecx + 0x0u));
	/* 005a4507 movss.d xmm1, [ecx + 0x4] */
	x1 = GL4((ecx + 0x4u));
	/* 005a450c movss.d xmm4, [ecx + 0x1c] */
	x4 = GL4((ecx + 0x1cu));
	/* 005a4511 movss.d xmm5, [ecx + 0x2c] */
	x5 = GL4((ecx + 0x2cu));
	/* 005a4516 movss.d xmm6, [ecx + 0x3c] */
	x6 = GL4((ecx + 0x3cu));
	/* 005a451b mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 005a451e unpcklps xmm0, xmm2 */
	x0 = xv_unpcklps(x0, x2);
	/* 005a4521 movss.d xmm2, [ecx + 0x14] */
	x2 = GL4((ecx + 0x14u));
	/* 005a4526 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 005a4529 movss.d xmm3, [ecx + 0x18] */
	x3 = GL4((ecx + 0x18u));
	/* 005a452e unpcklps xmm0, xmm1 */
	x0 = xv_unpcklps(x0, x1);
	/* 005a4531 movss.d xmm1, [ecx + 0x10] */
	x1 = GL4((ecx + 0x10u));
	/* 005a4536 unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 005a4539 movss.d xmm4, [ecx + 0x28] */
	x4 = GL4((ecx + 0x28u));
	/* 005a453e unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 005a4541 movss.d xmm3, [ecx + 0x24] */
	x3 = GL4((ecx + 0x24u));
	/* 005a4546 unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 005a4549 movaps xmm2, xmm0 */
	x2 = x0;
	/* 005a454c shufps xmm0, xmm1, -0x12 */
	x0 = XV_SHUFPS(x0, x1, 0xee);
	/* 005a4550 shufps xmm2, xmm1, 0x44 */
	x2 = XV_SHUFPS(x2, x1, 0x44);
	/* 005a4554 movss.d xmm1, [ecx + 0x20] */
	x1 = GL4((ecx + 0x20u));
	/* 005a4559 unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 005a455c movss.d xmm5, [ecx + 0x38] */
	x5 = GL4((ecx + 0x38u));
	/* 005a4561 unpcklps xmm1, xmm4 */
	x1 = xv_unpcklps(x1, x4);
	/* 005a4564 movss.d xmm4, [ecx + 0x34] */
	x4 = GL4((ecx + 0x34u));
	/* 005a4569 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 005a456c movss.d xmm3, [ecx + 0x30] */
	x3 = GL4((ecx + 0x30u));
	/* 005a4571 unpcklps xmm4, xmm6 */
	x4 = xv_unpcklps(x4, x6);
	/* 005a4574 unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 005a4577 unpcklps xmm3, xmm4 */
	x3 = xv_unpcklps(x3, x4);
	/* 005a457a movaps xmm4, xmm1 */
	x4 = x1;
	/* 005a457d shufps xmm4, xmm3, 0x44 */
	x4 = XV_SHUFPS(x4, x3, 0x44);
	/* 005a4581 shufps xmm1, xmm3, -0x12 */
	x1 = XV_SHUFPS(x1, x3, 0xee);
	/* 005a4585 movaps xmm3, xmm0 */
	x3 = x0;
	/* 005a4588 shufps xmm0, xmm1, -0x78 */
	x0 = XV_SHUFPS(x0, x1, 0x88);
	/* 005a458c movaps.x [ebp - 0x20], xmm0 */
	LS16(32, x0);
	/* 005a4590 movaps xmm0, xmm2 */
	x0 = x2;
	/* 005a4593 shufps xmm0, xmm4, -0x23 */
	x0 = XV_SHUFPS(x0, x4, 0xdd);
	/* 005a4597 movaps.x [ebp - 0x10], xmm0 */
	LS16(16, x0);
	/* 005a459b shufps xmm3, xmm1, -0x23 */
	x3 = XV_SHUFPS(x3, x1, 0xdd);
	/* 005a459f movaps.x [ebp - 0x30], xmm3 */
	LS16(48, x3);
	/* 005a45a3 movss.d xmm0, [ebp - 0x30] */
	x0 = LL4(48);
	/* 005a45a8 movss.d [ebp - 0x40], xmm0 */
	LS4(64, x0);
	/* 005a45ad movss.d xmm0, [ebp - 0x2c] */
	x0 = LL4(44);
	/* 005a45b2 movss.d [ebp - 0x3c], xmm0 */
	LS4(60, x0);
	/* 005a45b7 movss.d xmm0, [ebp - 0x28] */
	x0 = LL4(40);
	/* 005a45bc movss.d [ebp - 0x38], xmm0 */
	LS4(56, x0);
	/* 005a45c1 movss.d xmm0, [ebp - 0x24] */
	x0 = LL4(36);
	/* 005a45c6 movss.d [ebp - 0x34], xmm0 */
	LS4(52, x0);
	/* 005a45cb movss.d xmm0, [ebp - 0x20] */
	x0 = LL4(32);
	/* 005a45d0 movss.d [ebp - 0x30], xmm0 */
	LS4(48, x0);
	/* 005a45d5 movss.d xmm0, [ebp - 0x1c] */
	x0 = LL4(28);
	/* 005a45da movss.d [ebp - 0x2c], xmm0 */
	LS4(44, x0);
	/* 005a45df movss.d xmm0, [ebp - 0x18] */
	x0 = LL4(24);
	/* 005a45e4 movss.d [ebp - 0x28], xmm0 */
	LS4(40, x0);
	/* 005a45e9 movss.d xmm0, [ebp - 0x14] */
	x0 = LL4(20);
	/* 005a45ee movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 005a45f3 movss.d xmm0, [ebp - 0x10] */
	x0 = LL4(16);
	/* 005a45f8 movss.d [ebp - 0x20], xmm0 */
	LS4(32, x0);
	/* 005a45fd movss.d xmm0, [ebp - 0xc] */
	x0 = LL4(12);
	/* 005a4602 movss.d [ebp - 0x1c], xmm0 */
	LS4(28, x0);
	/* 005a4607 movss.d xmm0, [ebp - 0x8] */
	x0 = LL4(8);
	/* 005a460c movss.d [ebp - 0x18], xmm0 */
	LS4(24, x0);
	/* 005a4611 movss.d xmm0, [ebp - 0x4] */
	x0 = LL4(4);
	/* 005a4616 movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 005a461b shufps xmm2, xmm4, -0x78 */
	x2 = XV_SHUFPS(x2, x4, 0x88);
	/* 005a461f movaps.x [ebp - 0x50], xmm2 */
	LS16(80, x2);
	/* 005a4623 movss.d xmm0, [ebp - 0x50] */
	x0 = LL4(80);
	/* 005a4628 movss.d [ebp - 0x10], xmm0 */
	LS4(16, x0);
	/* 005a462d movss.d xmm0, [ebp - 0x4c] */
	x0 = LL4(76);
	/* 005a4632 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 005a4637 movss.d xmm0, [ebp - 0x48] */
	x0 = LL4(72);
	/* 005a463c movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 005a4641 movss.d xmm0, [ebp - 0x44] */
	x0 = LL4(68);
	/* 005a4646 movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 005a464b movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 005a4650 movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 005a4654 movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 005a4659 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 005a465e movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 005a4663 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 005a4668 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 005a466d movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 005a4672 movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 005a4677 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 005a467c movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 005a4681 movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 005a4686 movq.q xmm0, [ebp - 0x40] */
	x0 = LL8(64);
	/* 005a468b movq.q [eax + 0x30], xmm0 */
	GS8((eax + 0x30u), x0);
	/* 005a4690 movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 005a4695 movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 005a469a mov esp, ebp */
	/* 005a469c pop ebp */
	/* 005a469d mov esp, ebx */
	/* 005a469f pop ebx */
	/* 005a46a0 ret 4 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
	lc->x[6] = x6;
}
void XRC_CC xo_005a44e0(XCtx *c) { LG_BODY(0x005a44e0u, lf_005a44e0, 4, 0x7fu) }
/* 004baf40 (ret 8) */
static XRC_NOINLINE_LG void lf_004baf40(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 004baf40 push ebx */
	/* 004baf41 mov ebx, esp */
	/* 004baf43 sub esp, 8 */
	/* 004baf46 and esp, -0x10 */
	/* 004baf49 add esp, 4 */
	/* 004baf4c push ebp */
	/* 004baf4d mov.d ebp, [ebx + 0x4] */
	/* 004baf50 mov.d [esp + 0x4], ebp */
	/* 004baf54 mov ebp, esp */
	/* 004baf56 sub esp, 0x30 */
	/* 004baf59 mov.d eax, [ebx + 0xc] */
	eax = M32(esp0 + 8u);
	/* 004baf5c movaps.x xmm3, [eax] */
	x3 = GL16((eax + 0x0u));
	/* 004baf5f movaps.x xmm6, [ecx + 0x10] */
	x6 = GL16((ecx + 0x10u));
	/* 004baf63 movaps.x xmm4, [ecx] */
	x4 = GL16((ecx + 0x0u));
	/* 004baf66 movaps.x xmm0, [eax + 0x30] */
	x0 = GL16((eax + 0x30u));
	/* 004baf6a movaps.x xmm2, [eax + 0x10] */
	x2 = GL16((eax + 0x10u));
	/* 004baf6e movaps.x xmm5, [ecx + 0x20] */
	x5 = GL16((ecx + 0x20u));
	/* 004baf72 movaps.x xmm1, [ecx + 0x30] */
	x1 = GL16((ecx + 0x30u));
	/* 004baf76 movaps.x [ebp - 0x10], xmm6 */
	LS16(16, x6);
	/* 004baf7a movaps xmm7, xmm3 */
	x7 = x3;
	/* 004baf7d shufps xmm7, xmm3, 0x55 */
	x7 = XV_SHUFPS(x7, x3, 0x55);
	/* 004baf81 mulps xmm7, xmm6 */
	x7 = ex_mulps(x7, x6);
	/* 004baf84 movaps.x [ebp - 0x20], xmm1 */
	LS16(32, x1);
	/* 004baf88 movaps.x xmm1, [eax + 0x20] */
	x1 = GL16((eax + 0x20u));
	/* 004baf8c mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 004baf8f movaps xmm6, xmm3 */
	x6 = x3;
	/* 004baf92 shufps xmm6, xmm3, 0 */
	x6 = XV_SHUFPS(x6, x3, 0x00);
	/* 004baf96 mulps xmm6, xmm4 */
	x6 = ex_mulps(x6, x4);
	/* 004baf99 addps xmm7, xmm6 */
	x7 = ex_addps(x7, x6);
	/* 004baf9c movaps xmm6, xmm3 */
	x6 = x3;
	/* 004baf9f shufps xmm6, xmm3, -0x56 */
	x6 = XV_SHUFPS(x6, x3, 0xaa);
	/* 004bafa3 mulps xmm6, xmm5 */
	x6 = ex_mulps(x6, x5);
	/* 004bafa6 addps xmm7, xmm6 */
	x7 = ex_addps(x7, x6);
	/* 004bafa9 shufps xmm3, xmm3, -1 */
	x3 = XV_SHUFPS(x3, x3, 0xff);
	/* 004bafad movaps.x [ebp - 0x30], xmm3 */
	LS16(48, x3);
	/* 004bafb1 movaps.x xmm3, [ebp - 0x20] */
	x3 = LL16(32);
	/* 004bafb5 movaps.x xmm6, [ebp - 0x30] */
	x6 = LL16(48);
	/* 004bafb9 mulps xmm6, xmm3 */
	x6 = ex_mulps(x6, x3);
	/* 004bafbc addps xmm7, xmm6 */
	x7 = ex_addps(x7, x6);
	/* 004bafbf movaps.x [eax], xmm7 */
	GS16((eax + 0x0u), x7);
	/* 004bafc2 movaps xmm6, xmm2 */
	x6 = x2;
	/* 004bafc5 shufps xmm6, xmm2, 0x55 */
	x6 = XV_SHUFPS(x6, x2, 0x55);
	/* 004bafc9 mulps.x xmm6, [ebp - 0x10] */
	x6 = ex_mulps(x6, LL16(16));
	/* 004bafcd movaps xmm7, xmm2 */
	x7 = x2;
	/* 004bafd0 shufps xmm7, xmm2, 0 */
	x7 = XV_SHUFPS(x7, x2, 0x00);
	/* 004bafd4 mulps xmm7, xmm4 */
	x7 = ex_mulps(x7, x4);
	/* 004bafd7 addps xmm6, xmm7 */
	x6 = ex_addps(x6, x7);
	/* 004bafda movaps xmm7, xmm2 */
	x7 = x2;
	/* 004bafdd shufps xmm7, xmm2, -0x56 */
	x7 = XV_SHUFPS(x7, x2, 0xaa);
	/* 004bafe1 mulps xmm7, xmm5 */
	x7 = ex_mulps(x7, x5);
	/* 004bafe4 addps xmm6, xmm7 */
	x6 = ex_addps(x6, x7);
	/* 004bafe7 shufps xmm2, xmm2, -1 */
	x2 = XV_SHUFPS(x2, x2, 0xff);
	/* 004bafeb mulps xmm2, xmm3 */
	x2 = ex_mulps(x2, x3);
	/* 004bafee addps xmm6, xmm2 */
	x6 = ex_addps(x6, x2);
	/* 004baff1 movaps.x [eax + 0x10], xmm6 */
	GS16((eax + 0x10u), x6);
	/* 004baff5 movaps xmm6, xmm1 */
	x6 = x1;
	/* 004baff8 shufps xmm6, xmm1, 0x55 */
	x6 = XV_SHUFPS(x6, x1, 0x55);
	/* 004baffc mulps.x xmm6, [ebp - 0x10] */
	x6 = ex_mulps(x6, LL16(16));
	/* 004bb000 movaps xmm7, xmm1 */
	x7 = x1;
	/* 004bb003 shufps xmm7, xmm1, 0 */
	x7 = XV_SHUFPS(x7, x1, 0x00);
	/* 004bb007 mulps xmm7, xmm4 */
	x7 = ex_mulps(x7, x4);
	/* 004bb00a addps xmm6, xmm7 */
	x6 = ex_addps(x6, x7);
	/* 004bb00d movaps xmm7, xmm1 */
	x7 = x1;
	/* 004bb010 shufps xmm7, xmm1, -0x56 */
	x7 = XV_SHUFPS(x7, x1, 0xaa);
	/* 004bb014 shufps xmm1, xmm1, -1 */
	x1 = XV_SHUFPS(x1, x1, 0xff);
	/* 004bb018 mulps xmm1, xmm3 */
	x1 = ex_mulps(x1, x3);
	/* 004bb01b mulps xmm7, xmm5 */
	x7 = ex_mulps(x7, x5);
	/* 004bb01e addps xmm6, xmm7 */
	x6 = ex_addps(x6, x7);
	/* 004bb021 addps xmm6, xmm1 */
	x6 = ex_addps(x6, x1);
	/* 004bb024 movaps xmm1, xmm0 */
	x1 = x0;
	/* 004bb027 shufps xmm1, xmm0, 0x55 */
	x1 = XV_SHUFPS(x1, x0, 0x55);
	/* 004bb02b mulps.x xmm1, [ebp - 0x10] */
	x1 = ex_mulps(x1, LL16(16));
	/* 004bb02f movaps xmm2, xmm0 */
	x2 = x0;
	/* 004bb032 shufps xmm2, xmm0, 0 */
	x2 = XV_SHUFPS(x2, x0, 0x00);
	/* 004bb036 mulps xmm2, xmm4 */
	x2 = ex_mulps(x2, x4);
	/* 004bb039 addps xmm1, xmm2 */
	x1 = ex_addps(x1, x2);
	/* 004bb03c movaps xmm2, xmm0 */
	x2 = x0;
	/* 004bb03f shufps xmm2, xmm0, -0x56 */
	x2 = XV_SHUFPS(x2, x0, 0xaa);
	/* 004bb043 mulps xmm2, xmm5 */
	x2 = ex_mulps(x2, x5);
	/* 004bb046 shufps xmm0, xmm0, -1 */
	x0 = XV_SHUFPS(x0, x0, 0xff);
	/* 004bb04a addps xmm1, xmm2 */
	x1 = ex_addps(x1, x2);
	/* 004bb04d mulps xmm0, xmm3 */
	x0 = ex_mulps(x0, x3);
	/* 004bb050 movaps.x [eax + 0x20], xmm6 */
	GS16((eax + 0x20u), x6);
	/* 004bb054 addps xmm1, xmm0 */
	x1 = ex_addps(x1, x0);
	/* 004bb057 movaps.x [eax + 0x30], xmm1 */
	GS16((eax + 0x30u), x1);
	/* 004bb05b mov esp, ebp */
	/* 004bb05d pop ebp */
	/* 004bb05e mov esp, ebx */
	/* 004bb060 pop ebx */
	/* 004bb061 ret 8 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
	lc->x[6] = x6;
	lc->x[7] = x7;
}
void XRC_CC xo_004baf40(XCtx *c) { LG_BODY(0x004baf40u, lf_004baf40, 8, 0xffu) }
/* 00437270 (ret 0) */
static XRC_NOINLINE_LG void lf_00437270(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00437270 push ebp */
	/* 00437271 mov ebp, esp */
	/* 00437273 sub esp, 0x40 */
	/* 00437276 mov.d eax, [ebp + 0xc] */
	eax = M32(esp0 + 8u);
	/* 00437279 movq.q xmm0, [eax + 0x8] */
	x0 = GL8((eax + 0x8u));
	/* 0043727e movq.q xmm2, [eax] */
	x2 = GL8((eax + 0x0u));
	/* 00437282 mov.d eax, [ebp + 0x8] */
	eax = M32(esp0 + 4u);
	/* 00437285 movss.d xmm1, [0x2180630] */
	x1 = GL4(0x2180630u);
	/* 0043728d movq.q [ebp - 0x38], xmm0 */
	LS8(56, x0);
	/* 00437292 xorps xmm0, xmm0 */
	x0 = lg_zero();
	/* 00437295 movss.d [ebp - 0x30], xmm0 */
	LS4(48, x0);
	/* 0043729a movss.d [ebp - 0x2c], xmm0 */
	LS4(44, x0);
	/* 0043729f movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 004372a4 movss.d [ebp - 0x20], xmm0 */
	LS4(32, x0);
	/* 004372a9 movss.d [ebp - 0x18], xmm0 */
	LS4(24, x0);
	/* 004372ae movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 004372b3 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 004372b8 movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 004372bd movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 004372c2 movss.d [ebp - 0x10], xmm1 */
	LS4(16, x1);
	/* 004372c7 movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 004372cc movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 004372d0 movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 004372d5 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 004372da movss.d [ebp - 0x1c], xmm1 */
	LS4(28, x1);
	/* 004372df movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 004372e4 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 004372e9 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 004372ee movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 004372f3 movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 004372f8 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 004372fd movss.d [ebp - 0x28], xmm1 */
	LS4(40, x1);
	/* 00437302 movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 00437307 movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 0043730c movss.d [ebp - 0x34], xmm1 */
	LS4(52, x1);
	/* 00437311 movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 00437316 movq.q [eax + 0x30], xmm2 */
	GS8((eax + 0x30u), x2);
	/* 0043731b movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 00437320 mov esp, ebp */
	/* 00437322 pop ebp */
	/* 00437323 ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
}
void XRC_CC xo_00437270(XCtx *c) { LG_BODY(0x00437270u, lf_00437270, 0, 0x07u) }
/* 00b654d0 (ret 0) */
static XRC_NOINLINE_LG void lf_00b654d0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00b654d0 push ebx */
	/* 00b654d1 mov ebx, esp */
	/* 00b654d3 sub esp, 8 */
	/* 00b654d6 and esp, -0x10 */
	/* 00b654d9 add esp, 4 */
	/* 00b654dc push ebp */
	/* 00b654dd mov.d ebp, [ebx + 0x4] */
	/* 00b654e0 mov.d [esp + 0x4], ebp */
	/* 00b654e4 mov ebp, esp */
	/* 00b654e6 sub esp, 0x70 */
	/* 00b654e9 mov.d eax, [ebx + 0xc] */
	eax = M32(esp0 + 8u);
	/* 00b654ec movq.q xmm0, [eax] */
	x0 = GL8((eax + 0x0u));
	/* 00b654f0 movq.q [ebp - 0x20], xmm0 */
	LS8(32, x0);
	/* 00b654f5 movq.q xmm0, [eax + 0x8] */
	x0 = GL8((eax + 0x8u));
	/* 00b654fa movq.q [ebp - 0x18], xmm0 */
	LS8(24, x0);
	/* 00b654ff movq.q xmm0, [eax + 0x10] */
	x0 = GL8((eax + 0x10u));
	/* 00b65504 movq.q [ebp - 0x30], xmm0 */
	LS8(48, x0);
	/* 00b65509 movq.q xmm0, [eax + 0x18] */
	x0 = GL8((eax + 0x18u));
	/* 00b6550e movq.q [ebp - 0x28], xmm0 */
	LS8(40, x0);
	/* 00b65513 movq.q xmm0, [eax + 0x20] */
	x0 = GL8((eax + 0x20u));
	/* 00b65518 movq.q [ebp - 0x40], xmm0 */
	LS8(64, x0);
	/* 00b6551d movq.q xmm0, [eax + 0x28] */
	x0 = GL8((eax + 0x28u));
	/* 00b65522 movq.q [ebp - 0x38], xmm0 */
	LS8(56, x0);
	/* 00b65527 movq.q xmm0, [eax + 0x30] */
	x0 = GL8((eax + 0x30u));
	/* 00b6552c movaps.x xmm1, [ebp - 0x20] */
	x1 = LL16(32);
	/* 00b65530 movq.q [ebp - 0x70], xmm0 */
	LS8(112, x0);
	/* 00b65535 movq.q xmm0, [eax + 0x38] */
	x0 = GL8((eax + 0x38u));
	/* 00b6553a mov.d eax, [ebx + 0x10] */
	eax = M32(esp0 + 12u);
	/* 00b6553d movaps.x xmm2, [ebp - 0x30] */
	x2 = LL16(48);
	/* 00b65541 movq.q [ebp - 0x68], xmm0 */
	LS8(104, x0);
	/* 00b65546 movq.q xmm0, [eax] */
	x0 = GL8((eax + 0x0u));
	/* 00b6554a movq.q [ebp - 0x10], xmm0 */
	LS8(16, x0);
	/* 00b6554f movq.q xmm0, [eax + 0x8] */
	x0 = GL8((eax + 0x8u));
	/* 00b65554 movq.q [ebp - 0x8], xmm0 */
	LS8(8, x0);
	/* 00b65559 movq.q xmm0, [eax + 0x10] */
	x0 = GL8((eax + 0x10u));
	/* 00b6555e movq.q [ebp - 0x50], xmm0 */
	LS8(80, x0);
	/* 00b65563 movq.q xmm0, [eax + 0x18] */
	x0 = GL8((eax + 0x18u));
	/* 00b65568 movq.q [ebp - 0x48], xmm0 */
	LS8(72, x0);
	/* 00b6556d movq.q xmm0, [eax + 0x20] */
	x0 = GL8((eax + 0x20u));
	/* 00b65572 movq.q [ebp - 0x60], xmm0 */
	LS8(96, x0);
	/* 00b65577 movq.q xmm0, [eax + 0x28] */
	x0 = GL8((eax + 0x28u));
	/* 00b6557c mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 00b6557f movq.q [ebp - 0x58], xmm0 */
	LS8(88, x0);
	/* 00b65584 movaps.x xmm0, [ebp - 0x10] */
	x0 = LL16(16);
	/* 00b65588 movaps xmm4, xmm0 */
	x4 = x0;
	/* 00b6558b shufps xmm4, xmm0, 0 */
	x4 = XV_SHUFPS(x4, x0, 0x00);
	/* 00b6558f mulps xmm4, xmm1 */
	x4 = ex_mulps(x4, x1);
	/* 00b65592 movaps xmm3, xmm0 */
	x3 = x0;
	/* 00b65595 shufps xmm3, xmm0, 0x55 */
	x3 = XV_SHUFPS(x3, x0, 0x55);
	/* 00b65599 shufps xmm0, xmm0, -0x56 */
	x0 = XV_SHUFPS(x0, x0, 0xaa);
	/* 00b6559d mulps xmm3, xmm2 */
	x3 = ex_mulps(x3, x2);
	/* 00b655a0 addps xmm4, xmm3 */
	x4 = ex_addps(x4, x3);
	/* 00b655a3 movaps.x xmm3, [ebp - 0x40] */
	x3 = LL16(64);
	/* 00b655a7 mulps xmm0, xmm3 */
	x0 = ex_mulps(x0, x3);
	/* 00b655aa addps xmm4, xmm0 */
	x4 = ex_addps(x4, x0);
	/* 00b655ad movaps.x xmm0, [ebp - 0x50] */
	x0 = LL16(80);
	/* 00b655b1 movaps.x [eax], xmm4 */
	GS16((eax + 0x0u), x4);
	/* 00b655b4 movaps xmm4, xmm0 */
	x4 = x0;
	/* 00b655b7 shufps xmm4, xmm0, 0 */
	x4 = XV_SHUFPS(x4, x0, 0x00);
	/* 00b655bb mulps xmm4, xmm1 */
	x4 = ex_mulps(x4, x1);
	/* 00b655be movaps xmm5, xmm0 */
	x5 = x0;
	/* 00b655c1 shufps xmm5, xmm0, 0x55 */
	x5 = XV_SHUFPS(x5, x0, 0x55);
	/* 00b655c5 shufps xmm0, xmm0, -0x56 */
	x0 = XV_SHUFPS(x0, x0, 0xaa);
	/* 00b655c9 mulps xmm0, xmm3 */
	x0 = ex_mulps(x0, x3);
	/* 00b655cc mulps xmm5, xmm2 */
	x5 = ex_mulps(x5, x2);
	/* 00b655cf addps xmm4, xmm5 */
	x4 = ex_addps(x4, x5);
	/* 00b655d2 addps xmm4, xmm0 */
	x4 = ex_addps(x4, x0);
	/* 00b655d5 movaps.x xmm0, [ebp - 0x60] */
	x0 = LL16(96);
	/* 00b655d9 movaps.x [eax + 0x10], xmm4 */
	GS16((eax + 0x10u), x4);
	/* 00b655dd movaps xmm4, xmm0 */
	x4 = x0;
	/* 00b655e0 shufps xmm4, xmm0, 0 */
	x4 = XV_SHUFPS(x4, x0, 0x00);
	/* 00b655e4 mulps xmm4, xmm1 */
	x4 = ex_mulps(x4, x1);
	/* 00b655e7 movaps xmm1, xmm0 */
	x1 = x0;
	/* 00b655ea shufps xmm1, xmm0, 0x55 */
	x1 = XV_SHUFPS(x1, x0, 0x55);
	/* 00b655ee shufps xmm0, xmm0, -0x56 */
	x0 = XV_SHUFPS(x0, x0, 0xaa);
	/* 00b655f2 mulps xmm1, xmm2 */
	x1 = ex_mulps(x1, x2);
	/* 00b655f5 mulps xmm0, xmm3 */
	x0 = ex_mulps(x0, x3);
	/* 00b655f8 addps xmm4, xmm1 */
	x4 = ex_addps(x4, x1);
	/* 00b655fb addps xmm4, xmm0 */
	x4 = ex_addps(x4, x0);
	/* 00b655fe movaps.x xmm0, [ebp - 0x70] */
	x0 = LL16(112);
	/* 00b65602 movaps.x [eax + 0x20], xmm4 */
	GS16((eax + 0x20u), x4);
	/* 00b65606 movaps.x [eax + 0x30], xmm0 */
	GS16((eax + 0x30u), x0);
	/* 00b6560a mov esp, ebp */
	/* 00b6560c pop ebp */
	/* 00b6560d mov esp, ebx */
	/* 00b6560f pop ebx */
	/* 00b65610 ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
}
void XRC_CC xo_00b654d0(XCtx *c) { LG_BODY(0x00b654d0u, lf_00b654d0, 0, 0x3fu) }
/* 0093ba80 (ret 0) */
static XRC_NOINLINE_LG void lf_0093ba80(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 0093ba80 mov.d eax, [ecx + 0x94] */
	eax = M32((ecx + 0x94u));
	/* 0093ba86 ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
}
void XRC_CC xo_0093ba80(XCtx *c) { LG_BODY(0x0093ba80u, lf_0093ba80, 0, 0x00u) }
/* 00402660 (ret 0) */
static XRC_NOINLINE_LG void lf_00402660(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00402660 push ebp */
	/* 00402661 mov ebp, esp */
	/* 00402663 sub esp, 0x40 */
	/* 00402666 xorps xmm0, xmm0 */
	x0 = lg_zero();
	/* 00402669 mov.d eax, [ebp + 0x8] */
	eax = M32(esp0 + 4u);
	/* 0040266c movss.d xmm1, [0x2180630] */
	x1 = GL4(0x2180630u);
	/* 00402674 movss.d [ebp - 0x40], xmm0 */
	LS4(64, x0);
	/* 00402679 movss.d [ebp - 0x3c], xmm0 */
	LS4(60, x0);
	/* 0040267e movss.d [ebp - 0x38], xmm0 */
	LS4(56, x0);
	/* 00402683 movss.d [ebp - 0x30], xmm0 */
	LS4(48, x0);
	/* 00402688 movss.d [ebp - 0x2c], xmm0 */
	LS4(44, x0);
	/* 0040268d movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 00402692 movss.d [ebp - 0x20], xmm0 */
	LS4(32, x0);
	/* 00402697 movss.d [ebp - 0x18], xmm0 */
	LS4(24, x0);
	/* 0040269c movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 004026a1 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 004026a6 movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 004026ab movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 004026b0 movss.d [ebp - 0x10], xmm1 */
	LS4(16, x1);
	/* 004026b5 movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 004026ba movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 004026be movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 004026c3 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 004026c8 movss.d [ebp - 0x1c], xmm1 */
	LS4(28, x1);
	/* 004026cd movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 004026d2 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 004026d7 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 004026dc movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 004026e1 movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 004026e6 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 004026eb movss.d [ebp - 0x28], xmm1 */
	LS4(40, x1);
	/* 004026f0 movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 004026f5 movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 004026fa movq.q xmm0, [ebp - 0x40] */
	x0 = LL8(64);
	/* 004026ff movq.q [eax + 0x30], xmm0 */
	GS8((eax + 0x30u), x0);
	/* 00402704 movss.d [ebp - 0x34], xmm1 */
	LS4(52, x1);
	/* 00402709 movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 0040270e movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 00402713 mov esp, ebp */
	/* 00402715 pop ebp */
	/* 00402716 ret */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
}
void XRC_CC xo_00402660(XCtx *c) { LG_BODY(0x00402660u, lf_00402660, 0, 0x03u) }
/* 0044bcd0 (ret 4) */
static XRC_NOINLINE_LG void lf_0044bcd0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 0044bcd0 ret 4 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
}
void XRC_CC xo_0044bcd0(XCtx *c) { LG_BODY(0x0044bcd0u, lf_0044bcd0, 4, 0x00u) }
/* 004bb0b0 (ret 8) */
static XRC_NOINLINE_LG void lf_004bb0b0(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 004bb0b0 push ebx */
	/* 004bb0b1 mov ebx, esp */
	/* 004bb0b3 sub esp, 8 */
	/* 004bb0b6 and esp, -0x10 */
	/* 004bb0b9 add esp, 4 */
	/* 004bb0bc push ebp */
	/* 004bb0bd mov.d ebp, [ebx + 0x4] */
	/* 004bb0c0 mov.d [esp + 0x4], ebp */
	/* 004bb0c4 mov ebp, esp */
	/* 004bb0c6 sub esp, 0x30 */
	/* 004bb0c9 mov.d eax, [ebx + 0xc] */
	eax = M32(esp0 + 8u);
	/* 004bb0cc movss.d xmm3, [eax + 0xc] */
	x3 = GL4((eax + 0xcu));
	/* 004bb0d1 movss.d xmm2, [eax + 0x8] */
	x2 = GL4((eax + 0x8u));
	/* 004bb0d6 movss.d xmm0, [eax] */
	x0 = GL4((eax + 0x0u));
	/* 004bb0da movss.d xmm1, [eax + 0x4] */
	x1 = GL4((eax + 0x4u));
	/* 004bb0df movss.d xmm4, [ecx + 0x1c] */
	x4 = GL4((ecx + 0x1cu));
	/* 004bb0e4 mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 004bb0e7 unpcklps xmm0, xmm2 */
	x0 = xv_unpcklps(x0, x2);
	/* 004bb0ea movss.d xmm2, [ecx + 0x14] */
	x2 = GL4((ecx + 0x14u));
	/* 004bb0ef unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 004bb0f2 movss.d xmm3, [ecx + 0x18] */
	x3 = GL4((ecx + 0x18u));
	/* 004bb0f7 unpcklps xmm0, xmm1 */
	x0 = xv_unpcklps(x0, x1);
	/* 004bb0fa movss.d xmm1, [ecx + 0x10] */
	x1 = GL4((ecx + 0x10u));
	/* 004bb0ff unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 004bb102 movss.d xmm4, [ecx + 0xc] */
	x4 = GL4((ecx + 0xcu));
	/* 004bb107 unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 004bb10a movss.d xmm3, [ecx + 0x8] */
	x3 = GL4((ecx + 0x8u));
	/* 004bb10f unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 004bb112 movss.d xmm2, [ecx + 0x4] */
	x2 = GL4((ecx + 0x4u));
	/* 004bb117 maxps xmm1, xmm0 */
	x1 = xv_maxps(x1, x0);
	/* 004bb11a movaps.x [ebp - 0x10], xmm1 */
	LS16(16, x1);
	/* 004bb11e movss.d xmm1, [ebp - 0x10] */
	x1 = LL4(16);
	/* 004bb123 movss.d [ebp - 0x20], xmm1 */
	LS4(32, x1);
	/* 004bb128 movss.d xmm1, [ebp - 0xc] */
	x1 = LL4(12);
	/* 004bb12d movss.d [ebp - 0x1c], xmm1 */
	LS4(28, x1);
	/* 004bb132 movss.d xmm1, [ebp - 0x8] */
	x1 = LL4(8);
	/* 004bb137 movss.d [ebp - 0x18], xmm1 */
	LS4(24, x1);
	/* 004bb13c movss.d xmm1, [ebp - 0x4] */
	x1 = LL4(4);
	/* 004bb141 movss.d [ebp - 0x14], xmm1 */
	LS4(20, x1);
	/* 004bb146 movss.d xmm1, [ecx] */
	x1 = GL4((ecx + 0x0u));
	/* 004bb14a unpcklps xmm2, xmm4 */
	x2 = xv_unpcklps(x2, x4);
	/* 004bb14d unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 004bb150 unpcklps xmm1, xmm2 */
	x1 = xv_unpcklps(x1, x2);
	/* 004bb153 minps xmm1, xmm0 */
	x1 = xv_minps(x1, x0);
	/* 004bb156 movaps.x [ebp - 0x30], xmm1 */
	LS16(48, x1);
	/* 004bb15a movss.d xmm0, [ebp - 0x30] */
	x0 = LL4(48);
	/* 004bb15f movss.d [ebp - 0x10], xmm0 */
	LS4(16, x0);
	/* 004bb164 movss.d xmm0, [ebp - 0x2c] */
	x0 = LL4(44);
	/* 004bb169 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 004bb16e movss.d xmm0, [ebp - 0x28] */
	x0 = LL4(40);
	/* 004bb173 movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 004bb178 movss.d xmm0, [ebp - 0x24] */
	x0 = LL4(36);
	/* 004bb17d movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 004bb182 movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 004bb187 movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 004bb18b movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 004bb190 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 004bb195 movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 004bb19a movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 004bb19f movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 004bb1a4 movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 004bb1a9 mov esp, ebp */
	/* 004bb1ab pop ebp */
	/* 004bb1ac mov esp, ebx */
	/* 004bb1ae pop ebx */
	/* 004bb1af ret 8 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
}
void XRC_CC xo_004bb0b0(XCtx *c) { LG_BODY(0x004bb0b0u, lf_004bb0b0, 8, 0x1fu) }
/* 00408320 (ret 4) */
static XRC_NOINLINE_LG void lf_00408320(XCtx *c, LgCtx *lc) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, ebx = c->ebx, esi = c->esi, edi = c->edi, esp0 = c->esp;
	X128 x0 = c->x[0], x1 = c->x[1], x2 = c->x[2], x3 = c->x[3], x4 = c->x[4], x5 = c->x[5], x6 = c->x[6], x7 = c->x[7];
	LG_FRAME;
	/* 00408320 push ebx */
	/* 00408321 mov ebx, esp */
	/* 00408323 sub esp, 8 */
	/* 00408326 and esp, -0x10 */
	/* 00408329 add esp, 4 */
	/* 0040832c push ebp */
	/* 0040832d mov.d ebp, [ebx + 0x4] */
	/* 00408330 mov.d [esp + 0x4], ebp */
	/* 00408334 mov ebp, esp */
	/* 00408336 sub esp, 0x80 */
	/* 0040833c movss.d xmm4, [ecx + 0xc] */
	x4 = GL4((ecx + 0xcu));
	/* 00408341 movss.d xmm3, [ecx + 0x8] */
	x3 = GL4((ecx + 0x8u));
	/* 00408346 movss.d xmm0, [ecx] */
	x0 = GL4((ecx + 0x0u));
	/* 0040834a movss.d xmm1, [ecx + 0x4] */
	x1 = GL4((ecx + 0x4u));
	/* 0040834f movss.d xmm5, [ecx + 0x1c] */
	x5 = GL4((ecx + 0x1cu));
	/* 00408354 movss.d xmm6, [ecx + 0x2c] */
	x6 = GL4((ecx + 0x2cu));
	/* 00408359 movss.d xmm7, [ecx + 0x3c] */
	x7 = GL4((ecx + 0x3cu));
	/* 0040835e xorps xmm2, xmm2 */
	x2 = lg_zero();
	/* 00408361 unpcklps xmm0, xmm3 */
	x0 = xv_unpcklps(x0, x3);
	/* 00408364 movss.d xmm3, [ecx + 0x14] */
	x3 = GL4((ecx + 0x14u));
	/* 00408369 unpcklps xmm1, xmm4 */
	x1 = xv_unpcklps(x1, x4);
	/* 0040836c movss.d xmm4, [ecx + 0x18] */
	x4 = GL4((ecx + 0x18u));
	/* 00408371 unpcklps xmm0, xmm1 */
	x0 = xv_unpcklps(x0, x1);
	/* 00408374 movss.d xmm1, [ecx + 0x10] */
	x1 = GL4((ecx + 0x10u));
	/* 00408379 shufps xmm0, xmm0, -0x28 */
	x0 = XV_SHUFPS(x0, x0, 0xd8);
	/* 0040837d unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 00408380 movss.d xmm5, [ecx + 0x28] */
	x5 = GL4((ecx + 0x28u));
	/* 00408385 unpcklps xmm1, xmm4 */
	x1 = xv_unpcklps(x1, x4);
	/* 00408388 movss.d xmm4, [ecx + 0x24] */
	x4 = GL4((ecx + 0x24u));
	/* 0040838d unpcklps xmm1, xmm3 */
	x1 = xv_unpcklps(x1, x3);
	/* 00408390 movss.d xmm3, [ecx + 0x20] */
	x3 = GL4((ecx + 0x20u));
	/* 00408395 shufps xmm1, xmm1, -0x28 */
	x1 = XV_SHUFPS(x1, x1, 0xd8);
	/* 00408399 unpcklps xmm4, xmm6 */
	x4 = xv_unpcklps(x4, x6);
	/* 0040839c movss.d xmm6, [ecx + 0x38] */
	x6 = GL4((ecx + 0x38u));
	/* 004083a1 unpcklps xmm3, xmm5 */
	x3 = xv_unpcklps(x3, x5);
	/* 004083a4 movss.d xmm5, [ecx + 0x34] */
	x5 = GL4((ecx + 0x34u));
	/* 004083a9 unpcklps xmm3, xmm4 */
	x3 = xv_unpcklps(x3, x4);
	/* 004083ac movss.d xmm4, [ecx + 0x30] */
	x4 = GL4((ecx + 0x30u));
	/* 004083b1 shufps xmm3, xmm3, -0x28 */
	x3 = XV_SHUFPS(x3, x3, 0xd8);
	/* 004083b5 unpcklps xmm5, xmm7 */
	x5 = xv_unpcklps(x5, x7);
	/* 004083b8 unpcklps xmm4, xmm6 */
	x4 = xv_unpcklps(x4, x6);
	/* 004083bb unpcklps xmm4, xmm5 */
	x4 = xv_unpcklps(x4, x5);
	/* 004083be movaps xmm6, xmm0 */
	x6 = x0;
	/* 004083c1 unpcklps xmm6, xmm1 */
	x6 = xv_unpcklps(x6, x1);
	/* 004083c4 unpckhps xmm0, xmm1 */
	x0 = xv_unpckhps(x0, x1);
	/* 004083c7 shufps xmm4, xmm4, -0x28 */
	x4 = XV_SHUFPS(x4, x4, 0xd8);
	/* 004083cb movaps xmm5, xmm3 */
	x5 = x3;
	/* 004083ce unpcklps xmm5, xmm4 */
	x5 = xv_unpcklps(x5, x4);
	/* 004083d1 unpckhps xmm3, xmm4 */
	x3 = xv_unpckhps(x3, x4);
	/* 004083d4 movaps xmm7, xmm0 */
	x7 = x0;
	/* 004083d7 movaps xmm0, xmm6 */
	x0 = x6;
	/* 004083da movlhps xmm0, xmm5 */
	x0.q[1] = x5.q[0];
	/* 004083dd movhlps xmm5, xmm6 */
	x5.q[0] = x6.q[1];
	/* 004083e0 movaps xmm4, xmm5 */
	x4 = x5;
	/* 004083e3 movaps xmm1, xmm3 */
	x1 = x3;
	/* 004083e6 movlhps xmm1, xmm7 */
	x1.q[1] = x7.q[0];
	/* 004083e9 movhlps xmm7, xmm3 */
	x7.q[0] = x3.q[1];
	/* 004083ec movaps xmm3, xmm7 */
	x3 = x7;
	/* 004083ef movaps xmm5, xmm3 */
	x5 = x3;
	/* 004083f2 mulps xmm5, xmm4 */
	x5 = ex_mulps(x5, x4);
	/* 004083f5 shufps xmm5, xmm5, -0x4f */
	x5 = XV_SHUFPS(x5, x5, 0xb1);
	/* 004083f9 movaps xmm6, xmm5 */
	x6 = x5;
	/* 004083fc shufps xmm5, xmm6, 0x4e */
	x5 = XV_SHUFPS(x5, x6, 0x4e);
	/* 00408400 movaps.x [ebp - 0x50], xmm5 */
	LS16(80, x5);
	/* 00408404 movaps xmm7, xmm6 */
	x7 = x6;
	/* 00408407 mulps xmm7, xmm0 */
	x7 = ex_mulps(x7, x0);
	/* 0040840a movaps xmm5, xmm2 */
	x5 = x2;
	/* 0040840d subps xmm5, xmm7 */
	x5 = ex_subps(x5, x7);
	/* 00408410 movaps.x xmm7, [ebp - 0x50] */
	x7 = LL16(80);
	/* 00408414 mulps xmm7, xmm0 */
	x7 = ex_mulps(x7, x0);
	/* 00408417 addps xmm5, xmm7 */
	x5 = ex_addps(x5, x7);
	/* 0040841a movaps.x [ebp - 0x80], xmm5 */
	LS16(128, x5);
	/* 0040841e movaps xmm5, xmm4 */
	x5 = x4;
	/* 00408421 mulps xmm5, xmm1 */
	x5 = ex_mulps(x5, x1);
	/* 00408424 shufps xmm5, xmm5, -0x4f */
	x5 = XV_SHUFPS(x5, x5, 0xb1);
	/* 00408428 movaps xmm7, xmm5 */
	x7 = x5;
	/* 0040842b shufps xmm7, xmm5, 0x4e */
	x7 = XV_SHUFPS(x7, x5, 0x4e);
	/* 0040842f movaps.x [ebp - 0x60], xmm5 */
	LS16(96, x5);
	/* 00408433 mulps xmm5, xmm0 */
	x5 = ex_mulps(x5, x0);
	/* 00408436 movaps.x [ebp - 0x40], xmm7 */
	LS16(64, x7);
	/* 0040843a mulps xmm7, xmm0 */
	x7 = ex_mulps(x7, x0);
	/* 0040843d subps xmm5, xmm7 */
	x5 = ex_subps(x5, x7);
	/* 00408440 movaps.x [ebp - 0x30], xmm5 */
	LS16(48, x5);
	/* 00408444 movaps xmm5, xmm1 */
	x5 = x1;
	/* 00408447 shufps xmm5, xmm1, 0x4e */
	x5 = XV_SHUFPS(x5, x1, 0x4e);
	/* 0040844b mulps xmm5, xmm3 */
	x5 = ex_mulps(x5, x3);
	/* 0040844e shufps xmm5, xmm5, -0x4f */
	x5 = XV_SHUFPS(x5, x5, 0xb1);
	/* 00408452 movaps xmm7, xmm5 */
	x7 = x5;
	/* 00408455 shufps xmm4, xmm4, 0x4e */
	x4 = XV_SHUFPS(x4, x4, 0x4e);
	/* 00408459 shufps xmm7, xmm5, 0x4e */
	x7 = XV_SHUFPS(x7, x5, 0x4e);
	/* 0040845d mulps xmm6, xmm1 */
	x6 = ex_mulps(x6, x1);
	/* 00408460 subps xmm2, xmm6 */
	x2 = ex_subps(x2, x6);
	/* 00408463 movaps.x xmm6, [ebp - 0x50] */
	x6 = LL16(80);
	/* 00408467 mulps xmm6, xmm1 */
	x6 = ex_mulps(x6, x1);
	/* 0040846a addps xmm2, xmm6 */
	x2 = ex_addps(x2, x6);
	/* 0040846d movaps.x xmm6, [ebp - 0x60] */
	x6 = LL16(96);
	/* 00408471 mulps xmm6, xmm3 */
	x6 = ex_mulps(x6, x3);
	/* 00408474 addps xmm2, xmm6 */
	x2 = ex_addps(x2, x6);
	/* 00408477 movaps.x xmm6, [ebp - 0x40] */
	x6 = LL16(64);
	/* 0040847b mulps xmm6, xmm3 */
	x6 = ex_mulps(x6, x3);
	/* 0040847e subps xmm2, xmm6 */
	x2 = ex_subps(x2, x6);
	/* 00408481 movaps xmm6, xmm5 */
	x6 = x5;
	/* 00408484 mulps xmm6, xmm4 */
	x6 = ex_mulps(x6, x4);
	/* 00408487 addps xmm2, xmm6 */
	x2 = ex_addps(x2, x6);
	/* 0040848a mulps xmm5, xmm0 */
	x5 = ex_mulps(x5, x0);
	/* 0040848d movaps xmm6, xmm7 */
	x6 = x7;
	/* 00408490 mulps xmm6, xmm4 */
	x6 = ex_mulps(x6, x4);
	/* 00408493 subps xmm2, xmm6 */
	x2 = ex_subps(x2, x6);
	/* 00408496 movaps.x [ebp - 0x60], xmm2 */
	LS16(96, x2);
	/* 0040849a mulps xmm7, xmm0 */
	x7 = ex_mulps(x7, x0);
	/* 0040849d subps xmm5, xmm7 */
	x5 = ex_subps(x5, x7);
	/* 004084a0 movaps xmm2, xmm1 */
	x2 = x1;
	/* 004084a3 mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004084a6 shufps xmm2, xmm2, -0x4f */
	x2 = XV_SHUFPS(x2, x2, 0xb1);
	/* 004084aa movaps xmm7, xmm2 */
	x7 = x2;
	/* 004084ad movaps xmm2, xmm3 */
	x2 = x3;
	/* 004084b0 mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004084b3 shufps xmm2, xmm2, -0x4f */
	x2 = XV_SHUFPS(x2, x2, 0xb1);
	/* 004084b7 movaps.x [ebp - 0x10], xmm2 */
	LS16(16, x2);
	/* 004084bb shufps xmm2, xmm2, 0x4e */
	x2 = XV_SHUFPS(x2, x2, 0x4e);
	/* 004084bf movaps.x [ebp - 0x70], xmm2 */
	LS16(112, x2);
	/* 004084c3 movaps xmm2, xmm4 */
	x2 = x4;
	/* 004084c6 mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004084c9 shufps xmm2, xmm2, -0x4f */
	x2 = XV_SHUFPS(x2, x2, 0xb1);
	/* 004084cd movaps.x [ebp - 0x50], xmm2 */
	LS16(80, x2);
	/* 004084d1 shufps xmm2, xmm2, 0x4e */
	x2 = XV_SHUFPS(x2, x2, 0x4e);
	/* 004084d5 movaps.x [ebp - 0x40], xmm2 */
	LS16(64, x2);
	/* 004084d9 movaps.x xmm2, [ebp - 0x60] */
	x2 = LL16(96);
	/* 004084dd mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 004084e0 movaps xmm0, xmm2 */
	x0 = x2;
	/* 004084e3 shufps xmm0, xmm2, -1 */
	x0 = XV_SHUFPS(x0, x2, 0xff);
	/* 004084e7 movaps xmm6, xmm2 */
	x6 = x2;
	/* 004084ea shufps xmm6, xmm2, -0x56 */
	x6 = XV_SHUFPS(x6, x2, 0xaa);
	/* 004084ee addps xmm0, xmm6 */
	x0 = ex_addps(x0, x6);
	/* 004084f1 movaps xmm6, xmm2 */
	x6 = x2;
	/* 004084f4 shufps xmm6, xmm2, 0x55 */
	x6 = XV_SHUFPS(x6, x2, 0x55);
	/* 004084f8 shufps xmm2, xmm2, 0 */
	x2 = XV_SHUFPS(x2, x2, 0x00);
	/* 004084fc addps xmm6, xmm2 */
	x6 = ex_addps(x6, x2);
	/* 004084ff addps xmm0, xmm6 */
	x0 = ex_addps(x0, x6);
	/* 00408502 rcpps xmm2, xmm0 */
	x2 = xv_rcpps(x2, x0);
	/* 00408505 movaps xmm6, xmm2 */
	x6 = x2;
	/* 00408508 mulps xmm6, xmm0 */
	x6 = ex_mulps(x6, x0);
	/* 0040850b movaps.x xmm0, [0xdf2f60] */
	x0 = GL16(0xdf2f60u);
	/* 00408512 subps xmm0, xmm6 */
	x0 = ex_subps(x0, x6);
	/* 00408515 mulps xmm0, xmm2 */
	x0 = ex_mulps(x0, x2);
	/* 00408518 addps xmm0, xmm2 */
	x0 = ex_addps(x0, x2);
	/* 0040851b movaps.x xmm2, [ebp - 0x30] */
	x2 = LL16(48);
	/* 0040851f shufps xmm2, xmm2, 0x4e */
	x2 = XV_SHUFPS(x2, x2, 0x4e);
	/* 00408523 movaps.x [ebp - 0x20], xmm5 */
	LS16(32, x5);
	/* 00408527 movaps xmm6, xmm7 */
	x6 = x7;
	/* 0040852a mulps xmm6, xmm4 */
	x6 = ex_mulps(x6, x4);
	/* 0040852d addps xmm2, xmm6 */
	x2 = ex_addps(x2, x6);
	/* 00408530 movaps xmm5, xmm7 */
	x5 = x7;
	/* 00408533 shufps xmm5, xmm7, 0x4e */
	x5 = XV_SHUFPS(x5, x7, 0x4e);
	/* 00408537 movaps xmm6, xmm5 */
	x6 = x5;
	/* 0040853a mulps xmm6, xmm4 */
	x6 = ex_mulps(x6, x4);
	/* 0040853d subps xmm2, xmm6 */
	x2 = ex_subps(x2, x6);
	/* 00408540 movaps.x xmm6, [ebp - 0x50] */
	x6 = LL16(80);
	/* 00408544 mulps xmm6, xmm1 */
	x6 = ex_mulps(x6, x1);
	/* 00408547 subps xmm2, xmm6 */
	x2 = ex_subps(x2, x6);
	/* 0040854a movaps.x xmm6, [ebp - 0x40] */
	x6 = LL16(64);
	/* 0040854e mulps xmm6, xmm1 */
	x6 = ex_mulps(x6, x1);
	/* 00408551 addps xmm2, xmm6 */
	x2 = ex_addps(x2, x6);
	/* 00408554 mulps xmm2, xmm0 */
	x2 = ex_mulps(x2, x0);
	/* 00408557 movaps.x [ebp - 0x30], xmm2 */
	LS16(48, x2);
	/* 0040855b movaps.x xmm2, [ebp - 0x20] */
	x2 = LL16(32);
	/* 0040855f shufps xmm2, xmm2, 0x4e */
	x2 = XV_SHUFPS(x2, x2, 0x4e);
	/* 00408563 mulps xmm7, xmm3 */
	x7 = ex_mulps(x7, x3);
	/* 00408566 subps xmm2, xmm7 */
	x2 = ex_subps(x2, x7);
	/* 00408569 mulps xmm5, xmm3 */
	x5 = ex_mulps(x5, x3);
	/* 0040856c addps xmm2, xmm5 */
	x2 = ex_addps(x2, x5);
	/* 0040856f movaps.x [ebp - 0x20], xmm2 */
	LS16(32, x2);
	/* 00408573 movaps.x xmm2, [ebp - 0x10] */
	x2 = LL16(16);
	/* 00408577 movaps.x xmm6, [ebp - 0x20] */
	x6 = LL16(32);
	/* 0040857b movaps xmm5, xmm2 */
	x5 = x2;
	/* 0040857e mulps xmm5, xmm1 */
	x5 = ex_mulps(x5, x1);
	/* 00408581 addps xmm6, xmm5 */
	x6 = ex_addps(x6, x5);
	/* 00408584 movaps.x xmm5, [ebp - 0x70] */
	x5 = LL16(112);
	/* 00408588 movaps xmm7, xmm5 */
	x7 = x5;
	/* 0040858b mulps xmm7, xmm1 */
	x7 = ex_mulps(x7, x1);
	/* 0040858e movaps.x xmm1, [ebp - 0x80] */
	x1 = LL16(128);
	/* 00408592 shufps xmm1, xmm1, 0x4e */
	x1 = XV_SHUFPS(x1, x1, 0x4e);
	/* 00408596 subps xmm6, xmm7 */
	x6 = ex_subps(x6, x7);
	/* 00408599 mulps xmm6, xmm0 */
	x6 = ex_mulps(x6, x0);
	/* 0040859c movaps.x [ebp - 0x20], xmm6 */
	LS16(32, x6);
	/* 004085a0 mulps xmm2, xmm4 */
	x2 = ex_mulps(x2, x4);
	/* 004085a3 subps xmm1, xmm2 */
	x1 = ex_subps(x1, x2);
	/* 004085a6 mulps xmm5, xmm4 */
	x5 = ex_mulps(x5, x4);
	/* 004085a9 addps xmm1, xmm5 */
	x1 = ex_addps(x1, x5);
	/* 004085ac movaps.x [ebp - 0x80], xmm1 */
	LS16(128, x1);
	/* 004085b0 movaps.x xmm1, [ebp - 0x50] */
	x1 = LL16(80);
	/* 004085b4 movaps.x xmm6, [ebp - 0x80] */
	x6 = LL16(128);
	/* 004085b8 mulps xmm1, xmm3 */
	x1 = ex_mulps(x1, x3);
	/* 004085bb addps xmm6, xmm1 */
	x6 = ex_addps(x6, x1);
	/* 004085be movaps.x xmm1, [ebp - 0x40] */
	x1 = LL16(64);
	/* 004085c2 mov.d eax, [ebx + 0x8] */
	eax = M32(esp0 + 4u);
	/* 004085c5 mulps xmm1, xmm3 */
	x1 = ex_mulps(x1, x3);
	/* 004085c8 subps xmm6, xmm1 */
	x6 = ex_subps(x6, x1);
	/* 004085cb mulps xmm6, xmm0 */
	x6 = ex_mulps(x6, x0);
	/* 004085ce mulps.x xmm0, [ebp - 0x60] */
	x0 = ex_mulps(x0, LL16(96));
	/* 004085d2 movaps.x [ebp - 0x50], xmm0 */
	LS16(80, x0);
	/* 004085d6 movss.d xmm0, [ebp - 0x30] */
	x0 = LL4(48);
	/* 004085db movss.d [ebp - 0x40], xmm0 */
	LS4(64, x0);
	/* 004085e0 movss.d xmm0, [ebp - 0x2c] */
	x0 = LL4(44);
	/* 004085e5 movss.d [ebp - 0x3c], xmm0 */
	LS4(60, x0);
	/* 004085ea movss.d xmm0, [ebp - 0x28] */
	x0 = LL4(40);
	/* 004085ef movss.d [ebp - 0x38], xmm0 */
	LS4(56, x0);
	/* 004085f4 movss.d xmm0, [ebp - 0x24] */
	x0 = LL4(36);
	/* 004085f9 movss.d [ebp - 0x34], xmm0 */
	LS4(52, x0);
	/* 004085fe movss.d xmm0, [ebp - 0x20] */
	x0 = LL4(32);
	/* 00408603 movss.d [ebp - 0x30], xmm0 */
	LS4(48, x0);
	/* 00408608 movss.d xmm0, [ebp - 0x1c] */
	x0 = LL4(28);
	/* 0040860d movss.d [ebp - 0x2c], xmm0 */
	LS4(44, x0);
	/* 00408612 movss.d xmm0, [ebp - 0x18] */
	x0 = LL4(24);
	/* 00408617 movss.d [ebp - 0x28], xmm0 */
	LS4(40, x0);
	/* 0040861c movss.d xmm0, [ebp - 0x14] */
	x0 = LL4(20);
	/* 00408621 movss.d [ebp - 0x24], xmm0 */
	LS4(36, x0);
	/* 00408626 movaps.x [ebp - 0x10], xmm6 */
	LS16(16, x6);
	/* 0040862a movss.d xmm0, [ebp - 0x10] */
	x0 = LL4(16);
	/* 0040862f movss.d [ebp - 0x20], xmm0 */
	LS4(32, x0);
	/* 00408634 movss.d xmm0, [ebp - 0xc] */
	x0 = LL4(12);
	/* 00408639 movss.d [ebp - 0x1c], xmm0 */
	LS4(28, x0);
	/* 0040863e movss.d xmm0, [ebp - 0x8] */
	x0 = LL4(8);
	/* 00408643 movss.d [ebp - 0x18], xmm0 */
	LS4(24, x0);
	/* 00408648 movss.d xmm0, [ebp - 0x4] */
	x0 = LL4(4);
	/* 0040864d movss.d [ebp - 0x14], xmm0 */
	LS4(20, x0);
	/* 00408652 movss.d xmm0, [ebp - 0x50] */
	x0 = LL4(80);
	/* 00408657 movss.d [ebp - 0x10], xmm0 */
	LS4(16, x0);
	/* 0040865c movss.d xmm0, [ebp - 0x4c] */
	x0 = LL4(76);
	/* 00408661 movss.d [ebp - 0xc], xmm0 */
	LS4(12, x0);
	/* 00408666 movss.d xmm0, [ebp - 0x48] */
	x0 = LL4(72);
	/* 0040866b movss.d [ebp - 0x8], xmm0 */
	LS4(8, x0);
	/* 00408670 movss.d xmm0, [ebp - 0x44] */
	x0 = LL4(68);
	/* 00408675 movss.d [ebp - 0x4], xmm0 */
	LS4(4, x0);
	/* 0040867a movq.q xmm0, [ebp - 0x10] */
	x0 = LL8(16);
	/* 0040867f movq.q [eax], xmm0 */
	GS8((eax + 0x0u), x0);
	/* 00408683 movq.q xmm0, [ebp - 0x8] */
	x0 = LL8(8);
	/* 00408688 movq.q [eax + 0x8], xmm0 */
	GS8((eax + 0x8u), x0);
	/* 0040868d movq.q xmm0, [ebp - 0x20] */
	x0 = LL8(32);
	/* 00408692 movq.q [eax + 0x10], xmm0 */
	GS8((eax + 0x10u), x0);
	/* 00408697 movq.q xmm0, [ebp - 0x18] */
	x0 = LL8(24);
	/* 0040869c movq.q [eax + 0x18], xmm0 */
	GS8((eax + 0x18u), x0);
	/* 004086a1 movq.q xmm0, [ebp - 0x30] */
	x0 = LL8(48);
	/* 004086a6 movq.q [eax + 0x20], xmm0 */
	GS8((eax + 0x20u), x0);
	/* 004086ab movq.q xmm0, [ebp - 0x28] */
	x0 = LL8(40);
	/* 004086b0 movq.q [eax + 0x28], xmm0 */
	GS8((eax + 0x28u), x0);
	/* 004086b5 movq.q xmm0, [ebp - 0x40] */
	x0 = LL8(64);
	/* 004086ba movq.q [eax + 0x30], xmm0 */
	GS8((eax + 0x30u), x0);
	/* 004086bf movq.q xmm0, [ebp - 0x38] */
	x0 = LL8(56);
	/* 004086c4 movq.q [eax + 0x38], xmm0 */
	GS8((eax + 0x38u), x0);
	/* 004086c9 mov esp, ebp */
	/* 004086cb pop ebp */
	/* 004086cc mov esp, ebx */
	/* 004086ce pop ebx */
	/* 004086cf ret 4 */
	(void)ebx; (void)esi; (void)edi; (void)esp0; (void)fr;
	lc->eax = eax; lc->ecx = ecx; lc->edx = edx;
	lc->x[0] = x0;
	lc->x[1] = x1;
	lc->x[2] = x2;
	lc->x[3] = x3;
	lc->x[4] = x4;
	lc->x[5] = x5;
	lc->x[6] = x6;
	lc->x[7] = x7;
}
void XRC_CC xo_00408320(XCtx *c) { LG_BODY(0x00408320u, lf_00408320, 4, 0xffu) }
#define LEAFGEN_TABLE \
	{0x00416140u, xo_00416140, "00416140 (leafgen, fast)"}, \
	{0x004164f0u, xo_004164f0, "004164f0 (leafgen, fast)"}, \
	{0x00416020u, xo_00416020, "00416020 (leafgen, fast)"}, \
	{0x0040b1e0u, xo_0040b1e0, "0040b1e0 (leafgen, fast)"}, \
	{0x005a44e0u, xo_005a44e0, "005a44e0 (leafgen, fast)"}, \
	{0x004baf40u, xo_004baf40, "004baf40 (leafgen, fast)"}, \
	{0x00437270u, xo_00437270, "00437270 (leafgen, fast)"}, \
	{0x00b654d0u, xo_00b654d0, "00b654d0 (leafgen, fast)"}, \
	{0x0093ba80u, xo_0093ba80, "0093ba80 (leafgen, fast)"}, \
	{0x00402660u, xo_00402660, "00402660 (leafgen, fast)"}, \
	{0x0044bcd0u, xo_0044bcd0, "0044bcd0 (leafgen, fast)"}, \
	{0x004bb0b0u, xo_004bb0b0, "004bb0b0 (leafgen, fast)"}, \
	{0x00408320u, xo_00408320, "00408320 (leafgen, fast)"},
/* ---- leafgen end ---- */

const XrcManual xrc_manual_simd[] = {
	{0x00408210u, xo_00408210, "Matrix44::Transform (fast)"},
	{0x0040acb0u, xo_0040acb0, "Matrix44::Mul (fast)"},
	{0x0040abc0u, xo_0040abc0, "ToARGB (fast)"},
	{0x0097a2d0u, xo_0097a2d0, "byte map blend (fast)"},
	LEAFGEN_TABLE
};
const unsigned xrc_manual_simd_n = sizeof xrc_manual_simd / sizeof xrc_manual_simd[0];
