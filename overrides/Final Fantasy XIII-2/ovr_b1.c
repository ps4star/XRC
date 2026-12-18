/* ovr_b1.c (XIII-2) - battle batch 1 (2026-11-29): "fast" overrides of XIII-2's own hot battle functions, written from
 * their disassembly (not FF13 ports): the same operations in the same order as the original (mulps / addps operands as
 * it has them: bit-identical, NaNs included), the same memory writes except the original's dead stack temporaries.
 * Registered in ovr_simd.c's xrc_manual_simd; overrides.tsv `fast` lines. XRC_FAST_CHECK=1 compares each call with the
 * translation, XRC_NO_FAST=1 / XRC_FAST_SKIP=addr,.. (hex) turn them off (all, or those).
 *
 * The helpers below are ovr_ff13.c's. */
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
/* XRC_FAST_TIME=1 (tools): each override below alternates call by call between itself and the translation (one of the two
 * runs: side effects as usual) and times both (rdtsc, callees included) -- per-function cycles per call, printed every
 * 2^18 calls of it: "xrc: fast time ADDR NAME: ours N cyc, translation M cyc (x calls)". Nested overrides run plain. */
static int b1_tmode = -1, b1_tdepth;
static int b1_timed(XCtx *c, u32 addr, XFn self, XFn orig_) {
#if defined(__x86_64__) || defined(__i386__)
	static struct { u32 addr; unsigned long long k, cyc[2], n[2]; } ts[64];
	static int nts;
	unsigned long long t0, t1;
	int i, v;
	if (b1_tmode < 0) b1_tmode = xrc_tool_env("XRC_FAST_TIME") != 0;
	if (!b1_tmode || b1_tdepth) return 0;
	for (i = 0; i < nts && ts[i].addr != addr; i++) {}
	if (i == nts) { if (nts == 64) return 0; ts[nts++].addr = addr; }
	v = (int)(ts[i].k++ & 1);
	b1_tdepth = 1; t0 = __builtin_ia32_rdtsc(); if (v) orig_(c); else self(c); t1 = __builtin_ia32_rdtsc(); b1_tdepth = 0;
	ts[i].cyc[v] += t1 - t0; ts[i].n[v]++;
	if ((ts[i].k & 0x3ffff) == 0)
		fprintf(stderr, "xrc: fast time %08x: ours %.1f cyc, translation %.1f cyc (%llu calls)\n", addr,
			(double)ts[i].cyc[0] / (double)ts[i].n[0], (double)ts[i].cyc[1] / (double)ts[i].n[1], ts[i].k);
	return 1;
#else
	(void)c; (void)addr; (void)self; (void)orig_; return 0;
#endif
}
#define B1_TIME(addr_, self_) if (__builtin_expect(b1_tmode != 0, 0) && md != 2 && b1_timed(c, addr_, self_, orig)) return;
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
#define SH_(x_, y_, k_) XV_SHUFPS(x_, y_, k_)
/* a float through the x87 (fld / fstp): a signaling NaN comes out quiet */
static u32 x87_copy(u32 u) { return (u & 0x7f800000u) == 0x7f800000u && (u & 0x7fffffu) && !(u & 0x400000u) ? u | 0x400000u : u; }
/* double sin / cos as the translation calls them (__libm_sse2_sin / cos, ovr_alba.c): out of line, so -ffast-math cannot
 * shrink (float)sin((double)f) to sinf */
static __attribute__((noinline)) double b1_sin(double x) { return sin(x); }
static __attribute__((noinline)) double b1_cos(double x) { return cos(x); }

/* Quat::Mul (00525f90, ovr_simd.c's xo_00525f90): a * b with its operations in its order */
static X128 b1_quat_mul(X128 a, X128 b) {
	X128 x0, x1, x2, x3, x4;
	x4 = SH_(a, a, 0xc9);
	x3 = ex_mulps(SH_(a, a, 0xff), b);
	x2 = ex_mulps(SH_(b, b, 0xff), a);
	x2 = ex_addps(x2, x3);
	x3 = ex_mulps(SH_(b, b, 0xd2), x4);
	x4 = SH_(a, a, 0xd2);
	x2 = ex_addps(x2, x3);
	x3 = ex_mulps(SH_(b, b, 0xc9), x4);
	x2 = ex_subps(x2, x3);
	x3 = ex_mulps(b, a);
	x0 = SH_(a, a, 0x93);
	x1 = ex_mulps(SH_(b, b, 0x93), x0);
	x0 = ex_addps(x1, x3);
	x0 = SH_(x0, x0, 0x4e);
	x4 = x2;
	x3 = ex_subps(x3, x1);
	x3 = ex_subps(x3, x0);
	x2 = xv_unpckhps(x2, x3);
	return SH_(x4, x2, 0xc4);
}
/* Matrix44::Mul's row (00437fe0, ovr_simd.c): ((r0 * x + r1 * y) + r2 * z) + r3 * w */
static X128 b1_m44_transform(const X128 *r, X128 v) {
	X128 acc = ex_mulps(r[0], SH_(v, v, 0x00));
	acc = ex_addps(acc, ex_mulps(r[1], SH_(v, v, 0x55)));
	acc = ex_addps(acc, ex_mulps(r[2], SH_(v, v, 0xaa)));
	return ex_addps(acc, ex_mulps(r[3], SH_(v, v, 0xff)));
}

/* 004b6db0: cdecl Matrix44 *QuatToMatrix(Matrix44 *out, const Quat *q), ret (62 call sites; Bone::UpdateWorld's) --
 * Q2 = q + q, w = q.wwww, per lane (the original's mulps / addps / subps, operands as it has them):
 *   A = Q2.yzxw * w + q.zxyw * Q2        B = (1 - Q2.yzxw * q.yzxw) - Q2.zxyw * q.zxyw        C = q.yzxw * Q2 - Q2.zxyw * w
 * rows (B0, A1, C2, 0), (C0, B1, A2, 0), (A0, C1, B2, 0), (0, 0, 0, 1) -- the 1 the float at 022dd0c4 (as the
 * original, which reads it twice); q read (as 4 floats) before out is written; returns out */
static void b1_q2m(X128 q, X128 *o) {
	X128 Q2 = ex_addps(q, q), w = SH_(q, q, 0xff), qyzx = SH_(q, q, 0xc9), qzxy = SH_(q, q, 0xd2);
	X128 Q2yzx = SH_(Q2, Q2, 0xc9), Q2zxy = SH_(Q2, Q2, 0xd2), one, t3, t1, t6, A, B, C;
	u32 k1 = M32(0x022dd0c4u);
	one.u[0] = one.u[1] = one.u[2] = one.u[3] = k1;
	t3 = ex_mulps(Q2yzx, qyzx);
	t1 = ex_mulps(qyzx, Q2);
	t6 = ex_mulps(qzxy, Q2);
	A = ex_addps(ex_mulps(Q2yzx, w), t6);
	B = ex_subps(ex_subps(one, t3), ex_mulps(Q2zxy, qzxy));
	C = ex_subps(t1, ex_mulps(Q2zxy, w));
	o[0].u[0] = B.u[0]; o[0].u[1] = A.u[1]; o[0].u[2] = C.u[2]; o[0].u[3] = 0;
	o[1].u[0] = C.u[0]; o[1].u[1] = B.u[1]; o[1].u[2] = A.u[2]; o[1].u[3] = 0;
	o[2].u[0] = A.u[0]; o[2].u[1] = C.u[1]; o[2].u[2] = B.u[2]; o[2].u[3] = 0;
	o[3].u[0] = 0; o[3].u[1] = 0; o[3].u[2] = 0; o[3].u[3] = M32(0x022dd0c4u);
}
void XRC_CC xo_004b6db0(XCtx *c) {
	u32 out = M32(c->esp + 4), qp = M32(c->esp + 8);
	X128 q, o[4];
	int md = mode(), k;
	ORIGS(0x004b6db0u);
	B1_TIME(0x004b6db0u, xo_004b6db0)
	if (md == 2) { orig(c); return; }
	XLD(q, qp);
	b1_q2m(q, o);
	if (md == 1) { orig(c); check("QuatToMatrix", 0x004b6db0u, o, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, o[k]);
	c->eax = out;
	xrc_cdecl_ret(c);
}

/* 00bf41c0: thiscall Quat *Bone::LocalRotation(Quat *out), ret 4 -- b = this: b[0xf2] == 1: the 16 bytes at b; else
 * r = b+0xa0 (4 floats, copied as bits): b[0xf3] & 1: Quat::Mul(b+0xe0, r); else 006bb290(tmp, &r) (angles to a
 * quaternion: its translation, called in the guest by the original -- here too, through the whole function). The
 * result copied to out; returns out. b1_local_q: the quaternion (sp: the caller's esp at the call, out pushed at
 * sp - 4, as the original's caller). */
static X128 b1_local_q(XCtx *c, u32 b, u32 sp, u32 outp) {
	X128 r;
	if (M8(b + 0xf2) == 1) { XLD(r, b); return r; }
	if (M8(b + 0xf3) & 1) { X128 a, t; XLD(t, b + 0xa0); XLD(a, b + 0xe0); return b1_quat_mul(a, t); }
	{
		static XFn f;
		u32 save = c->esp, sav_ecx = c->ecx, args[1];
		if (!f) f = xrc_translation_of(0x00bf41c0u);
		args[0] = outp; c->esp = sp; c->ecx = b;
		xrc_call_fn(c, f, 0x00bf41c0u, 1, args);
		c->esp = save; c->ecx = sav_ecx;
		XLD(r, outp);
		return r;
	}
}

/* 00c0e670: stdcall void* Bone::UpdateWorld(Node *node, BoneOut *out, const BoneOut *parent), ret 0xc -- XIII-2's
 * (FF13's 00ea2bc0 computes the local rotation from the local matrix; XIII-2 takes it as a quaternion). The skeleton
 * pass (00c0f6e0, ovr_ff13.c) calls it for every bone of every animated model. Layout (out, parent): +0x00 the world
 * matrix, +0x40 the skinning matrix (transposed), +0x80 the world scale, +0x90 the world rotation. The node: +0x00 /
 * +0xa0 / +0xe0 its local rotation's sources (00bf41c0), +0x30 or (+0xf2 != 1) +0x80 its translation, +0x40 its
 * bind matrix (00cb8b70 copies it), +0xc0 its scale.
 *   qW = Quat::Mul(parent.q, local q); R = QuatToMatrix(qW) (004b6db0); s = parent.s * node.s (mulps in that order)
 *   P = ((T.yyyy * pW1 + T.xxxx * pW0) + T.zzzz * pW2) + T.wwww * pW3  (pW: the parent's world rows)
 *   out.s = s; out.q = qW; out.W = (R0 * s.xxxx, s.yyyy * R1, s.zzzz * R2, P) (written in that order)
 *   out.skin = Transposed(Matrix44::Mul(W, bind)) (bind read after out.W is written)
 * Returns (eax) the address of its transpose temporary (callers ignore it): S + 0xf0, S its esp after the prologue
 * (an aligned ebp frame of 0x1a4 bytes and three pushes). */
void XRC_CC xo_00c0e670(XCtx *c) {
	u32 sp = c->esp, node = M32(sp + 4), out = M32(sp + 8), par = M32(sp + 12);
	u32 S = (((sp - 4u) & ~15u) - 0x1a4u) - 12u, T;
	X128 ql, qp, qW, R[4], ps, ns, s, t, pw[4], P, W[4], B[4], M[4], skin[4], res[10];
	int md = mode(), k;
	ORIGS(0x00c0e670u);
	B1_TIME(0x00c0e670u, xo_00c0e670)
	if (md == 2) { orig(c); return; }
	ql = b1_local_q(c, node, S, S + 0x180u);
	XLD(qp, par + 0x90);
	qW = b1_quat_mul(qp, ql);
	b1_q2m(qW, R);
	XLD(ps, par + 0x80); XLD(ns, node + 0xc0);
	s = ex_mulps(ps, ns);
	T = M8(node + 0xf2) == 1 ? node + 0x30u : node + 0x80u;
	XLD(t, T);
	for (k = 0; k < 4; k++) XLD(pw[k], par + 16u * (u32)k);
	P = ex_mulps(SH_(t, t, 0x55), pw[1]);
	P = ex_addps(P, ex_mulps(SH_(t, t, 0x00), pw[0]));
	P = ex_addps(P, ex_mulps(SH_(t, t, 0xaa), pw[2]));
	P = ex_addps(P, ex_mulps(SH_(t, t, 0xff), pw[3]));
	W[2] = ex_mulps(SH_(s, s, 0xaa), R[2]);
	W[1] = ex_mulps(SH_(s, s, 0x55), R[1]);
	W[0] = ex_mulps(R[0], SH_(s, s, 0x00));
	W[3] = P;
	if (md == 1) {
		for (k = 0; k < 4; k++) XLD(B[k], node + 0x40u + 16u * (u32)k);
		for (k = 3; k >= 0; k--) M[k] = b1_m44_transform(W, B[k]);
		for (k = 0; k < 16; k++) skin[k & 3].u[k >> 2] = M[k >> 2].u[k & 3];
		for (k = 0; k < 4; k++) { res[k] = W[k]; res[4 + k] = skin[k]; }
		res[8] = s; res[9] = qW;
		c->esp = sp;
		orig(c);
		check("Bone::UpdateWorld", 0x00c0e670u, res, out, 0xa0);
		return;
	}
	XST(out + 0x80, s);
	XST(out + 0x90, qW);
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, W[k]);
	for (k = 0; k < 4; k++) XLD(B[k], node + 0x40u + 16u * (u32)k);
	for (k = 3; k >= 0; k--) M[k] = b1_m44_transform(W, B[k]);
	for (k = 0; k < 16; k++) skin[k & 3].u[k >> 2] = M[k >> 2].u[k & 3];
	for (k = 0; k < 4; k++) XST(out + 0x40u + 16u * (u32)k, skin[k]);
	c->eax = S + 0xf0u;
	xrc_stdcall_ret(c, 3);
}

/* IEEE a == b on float bits (ucomiss's "equal": a NaN is unequal to everything, +0 == -0) -- not the compiler's float
 * compare (fast-math may assume no NaNs) */
static inline int b1_feq(u32 a, u32 b) {
	if (((a & 0x7fffffffu) > 0x7f800000u) || ((b & 0x7fffffffu) > 0x7f800000u)) return 0;
	if (!((a | b) & 0x7fffffffu)) return 1;
	return a == b;
}
/* 00a6ce30's steps: M = Matrix44::Mul(T, M) (00437fe0 into a temporary, then copied back by 00a87020) */
static void b1_mul_into(X128 *M, const X128 *T) {
	X128 o[4];
	int k;
	for (k = 3; k >= 0; k--) o[k] = b1_m44_transform(T, M[k]);
	for (k = 0; k < 4; k++) M[k] = o[k];
}
static inline X128 b1_v4(u32 x, u32 y, u32 z, u32 w) { X128 r; r.u[0] = x; r.u[1] = y; r.u[2] = z; r.u[3] = w; return r; }
/* the translation matrix of 0043f390 (rows of the identity, row 3 = (x, y, z, 1)), the 1 the float at 022dd0c4 */
static void b1_translation(X128 *T, u32 x, u32 y, u32 z, u32 one) {
	T[0] = b1_v4(one, 0, 0, 0); T[1] = b1_v4(0, one, 0, 0); T[2] = b1_v4(0, 0, one, 0); T[3] = b1_v4(x, y, z, one);
}

/* 00a6ce30: cdecl bool (Matrix44 *M, const Vec2 *pivot, const Vec2 *offset, const float *angle, const Vec2 *scale), ret
 * (a 2D sprite's transform, the HUD's): M = I (0043af30, its 1 the float at 00d5cac0); p = *pivot: p != 0 (either
 * lane, NaN counts): M row 3 = (-p.x, -p.y, 0, 1) (signs by xorps with 00d56100); scale (s.x, s.y) != 1: M = Mul(scale
 * matrix (s.x, s.y, 1) (004b7ab0), M); *angle != 0: M = Mul(rotation Z (00505720: c = (float)cos(a), s =
 * (float)sin(a), the CRT's double sin / cos -- the same host functions as the translation's (ovr_alba.c); a through
 * the x87, fld / fstp: an SNaN quieted), M); offset (x, y) not both 0 (cmpeqps): M = Mul(translation(x, y, 0), M);
 * p != 0 again (re-read): M = Mul(translation(p.x, p.y, 0), M). Every compare as ucomiss / cmpeqps (NaN: unequal).
 * Returns al = 1, eax's upper bytes as the original leaves them: M after an offset or pivot step, else 0 (movmskps'
 * 0xf). */
void XRC_CC xo_00a6ce30(XCtx *c) {
	u32 sp = c->esp, mo = M32(sp + 4), pp = M32(sp + 8), op = M32(sp + 12), ap = M32(sp + 16), scp = M32(sp + 20);
	u32 one = M32(0x022dd0c4u), sg = M32(0x00d56100u), i1 = M32(0x00d5cac0u), px, py, eax = 0xfu;
	X128 M[4], T[4];
	int md = mode(), k;
	ORIGS(0x00a6ce30u);
	B1_TIME(0x00a6ce30u, xo_00a6ce30)
	if (md == 2) { orig(c); return; }
	M[0] = b1_v4(i1, 0, 0, 0); M[1] = b1_v4(0, i1, 0, 0); M[2] = b1_v4(0, 0, i1, 0); M[3] = b1_v4(0, 0, 0, i1);
	px = M32(pp); py = M32(pp + 4);
	if (!b1_feq(px, 0) || !b1_feq(py, 0)) M[3] = b1_v4(px ^ sg, py ^ sg, 0, one);
	{
		u32 sx = M32(scp), sy = M32(scp + 4);
		if (!b1_feq(sx, one) || !b1_feq(sy, one)) {
			T[0] = b1_v4(sx, 0, 0, 0); T[1] = b1_v4(0, sy, 0, 0); T[2] = b1_v4(0, 0, one, 0); T[3] = b1_v4(0, 0, 0, one);
			b1_mul_into(M, T);
		}
	}
	{
		u32 a = M32(ap);
		if (!b1_feq(a, 0)) {
			union { u32 u; float f; } in, cs, sn;
			double d;
			in.u = x87_copy(a);
			d = (double)in.f;
			cs.f = (float)b1_cos(d);
			sn.f = (float)b1_sin(d);
			T[0] = b1_v4(cs.u, sn.u, 0, 0); T[1] = b1_v4(sn.u ^ sg, cs.u, 0, 0); T[2] = b1_v4(0, 0, one, 0); T[3] = b1_v4(0, 0, 0, one);
			b1_mul_into(M, T);
		}
	}
	{
		u32 ox = M32(op), oy = M32(op + 4);
		if (!(b1_feq(ox, 0) && b1_feq(oy, 0))) { b1_translation(T, ox, oy, 0, one); b1_mul_into(M, T); eax = mo; }
	}
	px = M32(pp); py = M32(pp + 4);
	if (!b1_feq(px, 0) || !b1_feq(py, 0)) { b1_translation(T, px, py, 0, one); b1_mul_into(M, T); eax = mo; }
	if (md == 1) { orig(c); check("2D transform", 0x00a6ce30u, M, mo, 64); return; }
	for (k = 0; k < 4; k++) XST(mo + 16u * (u32)k, M[k]);
	c->eax = (eax & ~0xffu) | 1u;
	xrc_cdecl_ret(c);
}

/* 00aa4320: thiscall Matrix44 *(Matrix44 *out, const Matrix44 *m), ret 8 -- m relative to the parent matrix P at
 * this->+0x60: P == 0: out = m (rep movsd). Else t = m row 3; A = m with row 3 = (0, 0, 0, 1) (the 1 at 022dd0c4);
 * P->+0x68 == 1: A = Mul(translation(P+0x40) (0043f390), Mul(A, P)) (P copied first), else A = Mul(A, P) (Matrix44::Mul:
 * out row k = this.Transform(n row k)); A row 3 = A row 3 + (t.x, t.y, t.z, 0) (addps, that order); out = A (rep movsd,
 * forward dwords). m read before out is written. Returns out. */
void XRC_CC xo_00aa4320(XCtx *c) {
	u32 th = c->ecx, out = M32(c->esp + 4), m = M32(c->esp + 8), p = M32(th + 0x60), one = M32(0x022dd0c4u);
	X128 A[4], t, P[4], T[4], o[4];
	int md = mode(), k;
	ORIGS(0x00aa4320u);
	B1_TIME(0x00aa4320u, xo_00aa4320)
	if (md == 2) { orig(c); return; }
	if (!p) {
		if (md == 1) { X128 r[4]; for (k = 0; k < 4; k++) XLD(r[k], m + 16u * (u32)k); orig(c); check("relative matrix (copy)", 0x00aa4320u, r, out, 64); return; }
		for (k = 0; k < 16; k++) M32(out + 4u * (u32)k) = M32(m + 4u * (u32)k);
		c->eax = out; c->ecx = 0;
		xrc_stdcall_ret(c, 2);
		return;
	}
	XLD(t, m + 0x30);
	for (k = 0; k < 3; k++) XLD(A[k], m + 16u * (u32)k);
	A[3] = b1_v4(0, 0, 0, one);
	if (M8(p + 0x68) == 1) {
		b1_translation(T, M32(p + 0x40), M32(p + 0x44), M32(p + 0x48), one);
		for (k = 0; k < 4; k++) XLD(P[k], p + 16u * (u32)k);
		for (k = 3; k >= 0; k--) o[k] = b1_m44_transform(A, P[k]);
		for (k = 0; k < 4; k++) A[k] = o[k];
		b1_mul_into(A, T);
	} else {
		for (k = 0; k < 4; k++) XLD(P[k], p + 16u * (u32)k);
		for (k = 3; k >= 0; k--) o[k] = b1_m44_transform(A, P[k]);
		for (k = 0; k < 4; k++) A[k] = o[k];
	}
	A[3] = ex_addps(A[3], b1_v4(t.u[0], t.u[1], t.u[2], 0));
	if (md == 1) { orig(c); check("relative matrix", 0x00aa4320u, A, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, A[k]);
	c->eax = out; c->ecx = 0;
	xrc_stdcall_ret(c, 2);
}

/* 00a7e170: cdecl void *(const Obj *o, float scale, Aabb *out), ret (the job worker, every object of a frame) --
 * x = o+0x90 + o+0x80; m = maxps(maxps(x, o+0x40), o+0x50); r = maxps(0 - m, m); r = maxps(r.zzzz, r);
 * r = maxps(r, r.yyyy); f = r.x * scale (mulss); out = (-f, -f, -f, 1), (f, f, f, 1) (-f: xorps 00d56100's sign, the
 * 1 the float at 022dd0c4); returns eax = o (untouched) */
void XRC_CC xo_00a7e170(XCtx *c) {
	u32 o = M32(c->esp + 4), sc = M32(c->esp + 8), out = M32(c->esp + 12), one = M32(0x022dd0c4u), sg = M32(0x00d56100u), nf;
	X128 a90, a80, a40, a50, x, m, r, z, s, f, res[2];
	int md = mode();
	ORIGS(0x00a7e170u);
	B1_TIME(0x00a7e170u, xo_00a7e170)
	if (md == 2) { orig(c); return; }
	XLD(a90, o + 0x90); XLD(a80, o + 0x80); XLD(a40, o + 0x40); XLD(a50, o + 0x50);
	x = ex_addps(a90, a80);
	m = ex_maxps(ex_maxps(x, a40), a50);
	z = b1_v4(0, 0, 0, 0);
	r = ex_maxps(ex_subps(z, m), m);
	r = ex_maxps(SH_(r, r, 0xaa), r);
	r = ex_maxps(r, SH_(r, r, 0x55));
	s = b1_v4(sc, sc, sc, sc);
	f = ex_mulps(r, s);
	nf = f.u[0] ^ sg;
	res[0] = b1_v4(nf, nf, nf, one);
	res[1] = b1_v4(f.u[0], f.u[0], f.u[0], one);
	if (md == 1) { orig(c); check("object bounds box", 0x00a7e170u, res, out, 32); return; }
	XST(out, res[0]); XST(out + 16, res[1]);
	c->eax = o;
	xrc_cdecl_ret(c);
}

/* 00a73140: cdecl void *(Vec4 *P, Vec4 *V, const Vec4 *A, int n), ret (the job worker's motion step) -- dt = ((float)n *
 * k 00d9dfa0) * k 00e4bbb0 (mulss); V = V + A * dt; P = P + (V * k 00d54374) * dt; V = A * dt + V (each operand
 * order as the original; every vector re-read from memory after the store before it, as it does -- the pointers may
 * alias). Returns eax = V. */
void XRC_CC xo_00a73140(XCtx *c) {
	u32 P = M32(c->esp + 4), V = M32(c->esp + 8), A = M32(c->esp + 12);
	s32 n = (s32)M32(c->esp + 16);
	union { u32 u; float f; } k1, k2, k3, d;
	X128 dt, h, a, v, p, t;
	int md = mode();
	ORIGS(0x00a73140u);
	B1_TIME(0x00a73140u, xo_00a73140)
	if (md == 2) { orig(c); return; }
	k1.u = M32(0x00d9dfa0u); k2.u = M32(0x00e4bbb0u); k3.u = M32(0x00d54374u);
	{ X128 a0 = b1_v4(0, 0, 0, 0), b0 = a0; d.f = (float)n; a0.u[0] = d.u; b0.u[0] = k1.u; a0 = ex_mulps(a0, b0); b0.u[0] = k2.u; a0 = ex_mulps(a0, b0); d.u = a0.u[0]; }
	dt = b1_v4(d.u, d.u, d.u, d.u);
	h = b1_v4(k3.u, k3.u, k3.u, k3.u);
	if (md == 1) { /* (ours on the real memory, the inputs then put back, the translation run, the two compared) */
		X128 sP, sV, sA, rP, rV;
		XLD(sP, P); XLD(sV, V); XLD(sA, A);
		XLD(a, A); XLD(v, V);
		t = ex_addps(v, ex_mulps(a, dt)); XST(V, t);
		XLD(v, V); XLD(p, P);
		t = ex_addps(p, ex_mulps(ex_mulps(v, h), dt)); XST(P, t);
		XLD(a, A); XLD(v, V);
		t = ex_addps(ex_mulps(a, dt), v); XST(V, t);
		XLD(rP, P); XLD(rV, V);
		XST(A, sA); XST(V, sV); XST(P, sP);
		orig(c);
		check("motion step P", 0x00a73140u, &rP, P, 16); check("motion step V", 0x00a73140u, &rV, V, 16);
		return;
	}
	XLD(a, A); XLD(v, V);
	t = ex_addps(v, ex_mulps(a, dt)); XST(V, t);
	XLD(v, V); XLD(p, P);
	t = ex_addps(p, ex_mulps(ex_mulps(v, h), dt)); XST(P, t);
	XLD(a, A); XLD(v, V);
	t = ex_addps(ex_mulps(a, dt), v); XST(V, t);
	c->eax = V; c->ecx = A; c->edx = P;
	xrc_cdecl_ret(c);
}

/* 00a7de50: cdecl bool (Sys *a, Emitter *b, Def *d, Particle *p, int life, int dt) (the job worker's particle step,
 * called from 00a4dcf0 / 00a5aa?? which test al only) --
 *   p->+0x10 <= life: p->+0x1f |= 4, al = 0 (eax = the +0x10 dword with al 0).
 *   d->+0x8e & 4: rate = b->+0x194 & 8 ? (b->+0x1a4 == 3 ? b->+0x1a0 : == 4 ? (*b->+0x1a0) + p->+0x17 * 0x34 + 4 : 0)
 *       -> nonzero: *(float *)00a8def0(a, it + 0x28), else 1 (022dd0c4) : b->+0xac;
 *     p->+0xc += cvttss2si((float)dt * rate); 00a6b830(p + 0xc, (float)(s16)p->+0x1c, (u8)p->+0x1e) (guest calls)
 *   !(d->+0x8e & 0x10): V = ((float)(s8)p->+0x14, +0x15, +0x16, 1) * k 00d9127c (00437ef0, the float through x87);
 *     W = (b->+0xb0 + b->+0xd0 * V) * ((float)dt * k 00d9dfa0) (mulps/addps operands as the original);
 *     p->+0..+8 = (p->+0..+8, 1) + W (00c48920: this + arg), three floats stored.
 *   al = 1. Registers left as the original: eax's upper bytes from the last callee (00c48920: this, a stack address),
 *   ecx/edx likewise. */
#if defined(__x86_64__) || defined(__i386__)
static u32 b1_cvtt(u32 f) { union { u32 u; float f; } v; v.u = f; return (u32)_mm_cvttss_si32(_mm_set_ss(v.f)); }
#else /* (ARM64 and the rest: cvttss2si exactly -- toward zero; NaN or outside the int range: 0x80000000, x86's "integer indefinite") */
static u32 b1_cvtt(u32 f) {
	union { u32 u; float f; } v;
	v.u = f;
	if (!(v.f > -2147483904.0f && v.f < 2147483648.0f)) return 0x80000000u;
	return (u32)(s32)v.f;
}
#endif
static u32 b1_cvtsi(s32 i) { union { u32 u; float f; } v; v.f = (float)i; return v.u; }
static u32 b1_mulss(u32 a, u32 b) { X128 x = b1_v4(a, 0, 0, 0), y = b1_v4(b, 0, 0, 0); return ex_mulps(x, y).u[0]; }
static void b1_a7de50(XCtx *c) {
	u32 E = c->esp, a = M32(E + 4), b = M32(E + 8), d = M32(E + 12), p = M32(E + 16), life = M32(E + 20), dt = M32(E + 24);
	u32 esp0 = ((E - 4) & ~15u) - 0x40, one = M32(0x022dd0c4u), eax = M32(p + 0x10), ecx = a, edx = d;
	if ((s32)eax <= (s32)life) {
		M8(p + 0x1f) |= 4;
		c->eax = eax & ~0xffu; c->ecx = ecx; c->edx = edx;
		return;
	}
	if (M8(d + 0x8e) & 4) {
		u32 rate = one, args[3];
		if (M8(b + 0x194) & 8) {
			u32 t = M8(b + 0x1a4), it = 0; int have = 1;
			if (t == 3) it = M32(b + 0x1a0);
			else if (t == 4) it = M8(p + 0x17) * 0x34u + M32(M32(b + 0x1a0)) + 4;
			else have = 0;
			if (have && it) {
				static XFn f;
				if (!f) f = xrc_translation_of(0x00a8def0u);
				args[0] = a; args[1] = it + 0x28;
				c->esp = esp0;
				rate = M32(xrc_call_fn(c, f, 0x00a8def0u, 2, args));
			}
		} else rate = M32(b + 0xac);
		M32(p + 0xc) += b1_cvtt(b1_mulss(b1_cvtsi((s32)dt), rate));
		{
			static XFn f;
			if (!f) f = xrc_translation_of(0x00a6b830u);
			args[0] = p + 0xc; args[1] = b1_cvtsi((s16)M16(p + 0x1c)); args[2] = M8(p + 0x1e);
			c->esp = esp0;
			eax = xrc_call_fn(c, f, 0x00a6b830u, 3, args);
			ecx = c->ecx; edx = c->edx;
		}
		c->esp = E;
	}
	if (!(M8(d + 0x8e) & 0x10)) {
		u32 k = x87_copy(M32(0x00d9127cu)), s;
		X128 V, D, B0, W, T;
		V = b1_v4(b1_cvtsi((s8)M8(p + 0x14)), b1_cvtsi((s8)M8(p + 0x15)), b1_cvtsi((s8)M8(p + 0x16)), one);
		V = ex_mulps(V, b1_v4(k, k, k, k));
		XLD(D, b + 0xd0); XLD(B0, b + 0xb0);
		W = ex_addps(B0, ex_mulps(D, V));
		s = b1_mulss(b1_cvtsi((s32)dt), M32(0x00d9dfa0u));
		W = ex_mulps(W, b1_v4(s, s, s, s));
		T = ex_addps(b1_v4(M32(p), M32(p + 4), M32(p + 8), one), W);
		M32(p) = T.u[0]; M32(p + 4) = T.u[1]; M32(p + 8) = T.u[2];
		eax = esp0 + 0x10; ecx = esp0 + 0x20; edx = (u32)(s32)(s8)M8(p + 0x16);
	}
	c->eax = (eax & ~0xffu) | 1; c->ecx = ecx; c->edx = edx;
}
void XRC_CC xo_00a7de50(XCtx *c) {
	int md = mode();
	ORIGS(0x00a7de50u);
	B1_TIME(0x00a7de50u, xo_00a7de50)
	if (md == 2) { orig(c); return; }
	if (md == 1) {
		u32 p = M32(c->esp + 16), E = c->esp, sv[8], r[8], ra = M32(E), k;
		XCtx c0 = *c;
		for (k = 0; k < 8; k++) sv[k] = M32(p + 4 * k);
		b1_a7de50(c);
		for (k = 0; k < 8; k++) { r[k] = M32(p + 4 * k); M32(p + 4 * k) = sv[k]; }
		{ u32 al = c->eax & 0xff; *c = c0; M32(E) = ra; orig(c);
		  check("particle step", 0x00a7de50u, r, p, 32);
		  if ((c->eax & 0xff) != al) fprintf(stderr, "xrc: FAST MISMATCH 00a7de50 (particle step) al: ours %u, original %u\n", al, c->eax & 0xff); }
		return;
	}
	b1_a7de50(c);
	xrc_cdecl_ret(c);
}

/* (NOT registered: XRC_FAST_TIME 81.8 cyc ours vs 81.6 the translation -- register-only SIMD gains nothing) */
/* 00438630: thiscall Aabb *Aabb::Transformed(Aabb *out, const Matrix44 *m), ret 8 -- the 8 corners of this box
 * through m, min/max'd as the original: d = max - min; X/Y/Z = d.xxxx * m0 / d.yyyy * m1 / d.zzzz * m2;
 * B = ((min.yyyy * m1 + min.xxxx * m0) + min.zzzz * m2) + m3; corners B, B+X, B+Y, (B+X)+Z, (B+X)+Y, B+Z, ((B+X)+Y)+Z,
 * (B+Y)+Z; hi = max(B, B+X) then max(hi, c) over B+Y, B+X+Y, B+Z, B+X+Z, B+Y+Z, B+X+Y+Z (lo likewise with minps); out =
 * (lo, hi). Everything read before out is written; the stack cookie (dead) skipped. Returns out. */
void XRC_CC xo_00438630(XCtx *c) {
	u32 t = c->ecx, out = M32(c->esp + 4), m = M32(c->esp + 8);
	X128 mn, mx, d, M0, M1, M2, M3, X, Y, Z, B, BX, BY, BXZ, BXY, BZ, BXYZ, BYZ, hi, lo, res[2];
	int md = mode();
	ORIGS(0x00438630u);
	B1_TIME(0x00438630u, xo_00438630)
	if (md == 2) { orig(c); return; }
	XLD(mn, t); XLD(mx, t + 16);
	XLD(M0, m); XLD(M1, m + 16); XLD(M2, m + 32); XLD(M3, m + 48);
	d = ex_subps(mx, mn);
	Y = ex_mulps(SH_(d, d, 0x55), M1);
	B = ex_mulps(SH_(mn, mn, 0x55), M1);
	X = ex_mulps(SH_(d, d, 0x00), M0);
	Z = ex_mulps(SH_(d, d, 0xaa), M2);
	B = ex_addps(B, ex_mulps(SH_(mn, mn, 0x00), M0));
	B = ex_addps(B, ex_mulps(SH_(mn, mn, 0xaa), M2));
	B = ex_addps(B, M3);
	BX = ex_addps(B, X); BY = ex_addps(B, Y); BXZ = ex_addps(BX, Z); BXY = ex_addps(BX, Y);
	BZ = ex_addps(B, Z); BXYZ = ex_addps(BXY, Z); BYZ = ex_addps(BY, Z);
	hi = ex_maxps(B, BX); lo = ex_minps(B, BX);
	hi = ex_maxps(hi, BY); lo = ex_minps(lo, BY);
	hi = ex_maxps(hi, BXY); lo = ex_minps(lo, BXY);
	hi = ex_maxps(hi, BZ); lo = ex_minps(lo, BZ);
	hi = ex_maxps(hi, BXZ); lo = ex_minps(lo, BXZ);
	hi = ex_maxps(hi, BYZ); lo = ex_minps(lo, BYZ);
	hi = ex_maxps(hi, BXYZ); lo = ex_minps(lo, BXYZ);
	res[0] = lo; res[1] = hi;
	if (md == 1) { orig(c); check("Aabb::Transformed", 0x00438630u, res, out, 32); return; }
	XST(out, lo); XST(out + 16, hi);
	c->eax = out; c->edx = t;
	xrc_stdcall_ret(c, 2);
}

/* 00a6d110: cdecl bool (const Matrix44 m[2], const Vec4 *v, float r) -- p0 / p1 = TransformPoint (0048cea0's
 * ((row1 * y + row0 * x) + row2 * z) + row3) of v through m[0] / m[1]; q = minps(p0, p1); q = minps(q.zwzw, q);
 * q = minps(q, q.yyyy); al = comiss(-r, q.x) below or unordered (jb). Only stack temporaries written. */
/* comiss a, b; jb: CF -- a < b or unordered (on the bits: -ffast-math may drop NaN tests) */
static u32 b1_comiss_b(u32 a, u32 b) {
	s32 ka, kb;
	if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) return 1;
	ka = (a & 0x80000000u) ? -(s32)(a & 0x7fffffffu) : (s32)a; kb = (b & 0x80000000u) ? -(s32)(b & 0x7fffffffu) : (s32)b;
	return ka < kb;
}
static X128 b1_tpoint(u32 m, X128 v) {
	X128 r0, r1, r2, r3, acc;
	XLD(r0, m); XLD(r1, m + 16); XLD(r2, m + 32); XLD(r3, m + 48);
	acc = ex_mulps(r1, SH_(v, v, 0x55));
	acc = ex_addps(acc, ex_mulps(r0, SH_(v, v, 0x00)));
	acc = ex_addps(acc, ex_mulps(r2, SH_(v, v, 0xaa)));
	return ex_addps(acc, r3);
}
/* the game's culler: every caller (the scene walks 00a5fdc0 / 00a61730 / 00a62770 / 00a64b80, Bone::UpdateWorld) asks
 * "is this sphere inside the view" here. 12-13: trees flickered in and out as the camera moved -> it says yes to all
 * (XRC_GAME_CULL=1: the game's test, as before) */
static int b1_game_cull = -1;
void XRC_CC xo_00a6d110(XCtx *c) {
	u32 E = c->esp, m = M32(E + 4), vp = M32(E + 8), r = M32(E + 12) ^ M32(0x00d56100u), al;
	X128 v, p0, p1, q;
	int md;
	if (__builtin_expect(b1_game_cull < 0, 0)) { const char *e = xrc_getenv("XRC_GAME_CULL"); b1_game_cull = e && atoi(e) > 0; }
	if (!b1_game_cull) {
		c->eax = ((((E - 4) & ~15u) - 0x30 + 0x20) & ~0xffu) | 1u; c->ecx = m + 0x40; c->edx = vp;
		xrc_cdecl_ret(c);
		return;
	}
	md = mode();
	ORIGS(0x00a6d110u);
	B1_TIME(0x00a6d110u, xo_00a6d110)
	if (md == 2) { orig(c); return; }
	XLD(v, vp);
	p0 = b1_tpoint(m, v); p1 = b1_tpoint(m + 0x40, v);
	q = ex_minps(p0, p1);
	q = ex_minps(SH_(q, q, 0xee), q);
	q = ex_minps(q, SH_(q, q, 0x55));
	al = b1_comiss_b(r, q.u[0]);
	if (md == 1) {
		orig(c);
		if ((c->eax & 0xff) != al) fprintf(stderr, "xrc: FAST MISMATCH 00a6d110 (sphere vs boxes) al: ours %u, original %u\n", al, c->eax & 0xff);
		return;
	}
	c->eax = ((((E - 4) & ~15u) - 0x30 + 0x20) & ~0xffu) | al; c->ecx = m + 0x40; c->edx = vp;
	xrc_cdecl_ret(c);
}

/* 00a747a0: cdecl Matrix44 *EulerToMatrix(Matrix44 *out, u32 order, const Vec3 *e) -- e all exactly 0 (ucomiss):
 * out = the identity of 00ae64a0 (a static at 05164a38, made once); else per angle k nonzero sk / ck = (float)sin / cos
 * ((double)e[k]) (__libm_sse2_sin / cos: double sin / cos), else 0 / 1; order > 5: identity (0043af30). Orders 0 and 1
 * here (the rest: the translation): R0 / A / B built of scalar products (mulss as the original), then (0043f80)
 * rows R0, A * sx + B * cx, A * cx + B * -sx (00437e10 this * s, 00437d10 v + this), (0, 0, 0, 1):
 *   0: R0 = (cz cy, sz cy, -sy, 0)       A = (cz sy, sz sy, cy, 0)   B = (-sz, cz, 0, 0)
 *   1: R0 = (cz cy, sz, -(cz sy), 0)     A = (sy, 0, cy, 0)          B = (-(sz cy), cz, sz sy, 0)
 *   4: rows A sz + B cz, A cz + B -sz, (sy cx, -sx, cy cx, 0), (0, 0, 0, 1) with A = (sy sx, cx, cy sx, 0), B = (cy, 0,
 *      -sy, 0) (the battle: 3.1M calls of 4 against 10k of 2 and 4k of 5, none of 0 / 1 / 3)
 * Only stack temporaries written besides out. Returns out. */
static u32 b1_d2f(double d) { union { u32 u; float f; } v; v.f = (float)d; return v.u; }
static double b1_f2d(u32 u) { union { u32 u; float f; } v; v.u = u; return (double)v.f; }
static X128 b1_mul_s(X128 v, u32 s) { return ex_mulps(v, b1_v4(s, s, s, s)); }
/* (a fallback to the translation for some inputs, c->x kept as it was: data\xmm_free.txt lists 00a747a0 -- its calls
 * from functions with xmm locals move no xmm register, as the native paths need none) */
static void b1_orig_kx(XCtx *c, XFn orig) { X128 s[8]; int k; for (k = 0; k < 8; k++) s[k] = c->x[k]; orig(c); for (k = 0; k < 8; k++) c->x[k] = s[k]; }
void XRC_CC xo_00a747a0(XCtx *c) {
	static unsigned long long cnt[8], tot;
	u32 E = c->esp, out = M32(E + 4), order = M32(E + 8), e = M32(E + 12), one = M32(0x022dd0c4u), sg = 0x80000000u;
	u32 esp0 = ((E - 4) & ~15u) - 0x2b0, sx = 0, cx = one, sy = 0, cy = one, sz = 0, cz = one, ex, ey, ez, k;
	X128 R0, A, B, W, r1, r2, res[4];
	int md = mode();
	ORIGS(0x00a747a0u);
	B1_TIME(0x00a747a0u, xo_00a747a0)
	if (md == 2) { orig(c); return; }
	ex = M32(e); ey = M32(e + 4); ez = M32(e + 8);
	if (!((ex | ey | ez) & 0x7fffffffu)) {
		if (!(M32(0x05164a78u) & 1)) { b1_orig_kx(c, orig); return; }
		if (md == 1) { for (k = 0; k < 4; k++) XLD(res[k], 0x05164a38u + 16 * k); orig(c); check("EulerToMatrix (identity)", 0x00a747a0u, res, out, 64); return; }
		for (k = 0; k < 16; k++) M32(out + 4 * k) = M32(0x05164a38u + 4 * k);
		c->eax = out; c->ecx = 0;
		xrc_cdecl_ret(c);
		return;
	}
	if (md == 1) { cnt[order > 5 ? 6 : order]++; if ((++tot & 0xfffff) == 0) fprintf(stderr, "xrc: EulerToMatrix orders: %llu %llu %llu %llu %llu %llu other %llu\n", cnt[0], cnt[1], cnt[2], cnt[3], cnt[4], cnt[5], cnt[6]); }
	if (order > 1 && order != 4) { b1_orig_kx(c, orig); return; }
	if (ex & 0x7fffffffu) { sx = b1_d2f(b1_sin(b1_f2d(ex))); cx = b1_d2f(b1_cos(b1_f2d(ex))); }
	if (ey & 0x7fffffffu) { sy = b1_d2f(b1_sin(b1_f2d(ey))); cy = b1_d2f(b1_cos(b1_f2d(ey))); }
	if (ez & 0x7fffffffu) { sz = b1_d2f(b1_sin(b1_f2d(ez))); cz = b1_d2f(b1_cos(b1_f2d(ez))); }
	W = b1_v4(0, 0, 0, one);
	if (order == 4) {
		X128 F = b1_v4(b1_mulss(sy, cx), sx ^ sg, b1_mulss(cy, cx), 0);
		A = b1_v4(b1_mulss(sy, sx), cx, b1_mulss(cy, sx), 0);
		B = b1_v4(cy, 0, sy ^ sg, 0);
		r1 = ex_addps(b1_mul_s(A, cz), b1_mul_s(B, sz ^ sg));
		r2 = ex_addps(b1_mul_s(A, sz), b1_mul_s(B, cz));
		res[0] = r2; res[1] = r1; res[2] = F; res[3] = W;
		if (md == 1) { orig(c); check("EulerToMatrix (4)", 0x00a747a0u, res, out, 64); return; }
		for (k = 0; k < 4; k++) XST(out + 16 * k, res[k]);
		c->eax = out; c->ecx = esp0 + 0x4c; c->edx = esp0 + 0x1a0;
		xrc_cdecl_ret(c);
		return;
	}
	if (order == 0) {
		R0 = b1_v4(b1_mulss(cz, cy), b1_mulss(sz, cy), sy ^ sg, 0);
		A = b1_v4(b1_mulss(cz, sy), b1_mulss(sz, sy), cy, 0);
		B = b1_v4(sz ^ sg, cz, 0, 0);
	} else {
		R0 = b1_v4(b1_mulss(cz, cy), sz, b1_mulss(cz, sy) ^ sg, 0);
		A = b1_v4(sy, 0, cy, 0);
		B = b1_v4(b1_mulss(sz, cy) ^ sg, cz, b1_mulss(sz, sy), 0);
	}
	r2 = ex_addps(b1_mul_s(A, cx), b1_mul_s(B, sx ^ sg));
	r1 = ex_addps(b1_mul_s(A, sx), b1_mul_s(B, cx));
	res[0] = R0; res[1] = r1; res[2] = r2; res[3] = W;
	if (md == 1) { orig(c); check("EulerToMatrix", 0x00a747a0u, res, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16 * k, res[k]);
	c->eax = out;
	c->ecx = order == 0 ? esp0 + 0x5c : esp0 + 0x4c;
	c->edx = order == 0 ? esp0 + 0xb0 : esp0 + 0x110;
	xrc_cdecl_ret(c);
}

/* ---- batch 2 (2026-11-29): small functions called very often whose time is the translation's own (call sites,
 * loop control), around a guest call that stays a guest call. FAST_CHECK cannot run both (the calls have effects):
 * mode 1 runs ours; XRC_FAST_TIME alternates them. */
/* a guest call from native code as a translated call site makes it: an inline cache (xrc.h XCALL; ovr_simd.c px_call) */
static inline void b1_icall(XCtx *c, u32 t, XIc *ic, u32 ra) {
#if !defined(XRC_INGAME) && !defined(XRC_NO_IC)
	if (t == ic->addr) {
		XRC_PREEMPT()
		if (ic->imp) xrc_imp_enter(ic->imp - 1u);
		XRC_DS_PUSH(t) ic->fn(c); XRC_DS_POP()
		if (c->eip != ra) xrc_bad_return(c, t);
	} else xrc_dispatch_ic(c, t, ic);
#else
	(void)ic; (void)ra; xrc_dispatch(c, t);
#endif
}
/* (NOT registered: XRC_FAST_TIME 193 cyc ours vs 177 the translation -- its time is two cache misses, the
 * register table and v, which ours has too) */
/* 00c61c20: stdcall (?, idx, const float v[4]) -- a material constant: v copied to a local (xmm0 = v[3]), the pixel
 * shader register of entry idx of [[0x5193e8c] + 8] (u16 at idx * 8 - 4; 0xffff: none; idx 0: none), then
 * dev->SetPixelShaderConstantF(reg, &local, 1) (dev = [0x516ba88], the game's proxy device: vtbl + 0x1b4) */
void XRC_CC xo_00c61c20(XCtx *c) {
	static XIc ic = {0xffffffffu, 0, 0};
	u32 sp = c->esp, idx = M32(sp + 8), p = M32(sp + 12), b = sp - 0x10, tb, r, dv, vt, e;
	int md = mode();
	ORIGS(0x00c61c20u);
	B1_TIME(0x00c61c20u, xo_00c61c20)
	if (md == 2) { orig(c); return; }
	M32(b) = M32(p); M32(b + 4) = M32(p + 4); M32(b + 8) = M32(p + 8); M32(b + 12) = M32(p + 12);
	c->x[0].u[0] = M32(p + 12); c->x[0].u[1] = c->x[0].u[2] = c->x[0].u[3] = 0; /* (movss xmm0, [eax + 0xc]) */
	if (idx == 0) { c->eax = 0; goto out; }
	c->ecx = M32(0x05193e8cu); tb = M32(c->ecx + 8); r = M16(tb + idx * 8u - 4u);
	if (r >= 0xffffu) { c->eax = r; c->ecx = 0xffffu; c->edx = tb; goto out; }
	dv = M32(0x0516ba88u); vt = M32(dv);
	M32(b - 4) = c->esi; M32(b - 8) = 1; M32(b - 12) = b; M32(b - 16) = r; M32(b - 20) = dv; M32(b - 24) = 0x00c61c8eu;
	c->esi = b; c->esp = b - 24; c->eax = r; c->ecx = M32(vt + 0x1b4); c->edx = vt;
	b1_icall(c, c->ecx, &ic, 0x00c61c8eu);
	e = c->esp; c->esi = M32(e); /* (pop esi; add esp, 0x10; ret 0xc) */
	c->eip = M32(e + 0x14); c->esp = e + 0x14 + 4 + 0xc;
	return;
out:
	c->eip = M32(sp); c->esp = sp + 4 + 0xc;
}
/* 00c615b0: thiscall (this, a, s) ret 8 -- for each of the u16 ids at [this+0xc] (count: s16 [this+0x10]) not 0 or
 * 0xffff: this->vtbl[2](this: ecx, a, id, s + [s + [s+0xc] + 4i] + 0x10) */
void XRC_CC xo_00c615b0(XCtx *c) {
	static XIc ic = {0xffffffffu, 0, 0};
	u32 sp = c->esp, th = c->ecx, i = 0, n, ebx, ebp, ax, e, ra;
	u32 esi0 = c->esi, edi0 = c->edi;
	int md = mode();
	ORIGS(0x00c615b0u);
	B1_TIME(0x00c615b0u, xo_00c615b0)
	if (md == 2) { orig(c); return; }
	/* push esi; push edi */
	M32(sp - 4) = esi0; M32(sp - 8) = edi0;
	c->esi = th; c->eax = 0;
	if (0 >= (u32)M16(th + 0x10)) { e = sp - 8; goto tail; } /* (cmp ax, [esi+0x10]; jae: 0 >= n, unsigned) */
	ebx = M32(sp + 8); ebp = M32(sp + 4);
	M32(sp - 12) = c->ebx; M32(sp - 16) = c->ebp; /* push ebx; push ebp */
	c->ebx = ebx; c->ebp = ebp;
	e = sp - 16;
	do {
		c->ecx = M32(th + 0xc); ax = M16(c->ecx + i * 2u); c->edx = 0xffffu; c->eax = ax;
		if (ax != 0xffffu && ax != 0) {
			u32 q = M32(ebx + M32(ebx + 0xc) + i * 4u) + ebx + 0x10u, m = M32(M32(th) + 8);
			c->edi = i;
			M32(e - 4) = q; M32(e - 8) = ax; M32(e - 12) = ebp; ra = 0x00c61602u; M32(e - 16) = ra;
			c->esp = e - 16; c->ecx = th; c->edx = m; c->eax = ax;
			b1_icall(c, m, &ic, ra);
			e = c->esp; /* (the method popped its 3 arguments: e again) */
			th = c->esi; ebx = c->ebx; ebp = c->ebp; i = c->edi; /* (callee-saved: as the original reads them) */
		}
		n = (u32)(s32)(s16)M16(th + 0x10); c->eax = n;
		i++;
	} while (i < n);
	c->edi = i;
	/* pop ebp; pop ebx */
	c->ebp = M32(e); c->ebx = M32(e + 4); e += 8;
tail:
	/* pop edi; pop esi; ret 8 */
	c->edi = M32(e); c->esi = M32(e + 4); c->eip = M32(e + 8); c->esp = e + 12 + 8;
}

/* ---- field batch 1 (2026-12-03): leaves called most in the field (New Bodhum, standing and walking; XRC_COUNT_CALLS),
 * written from their disassembly as batch 1: the original's operations in its order, every input read before the
 * first store (as the original), its stack temporaries left out. */

/* 00438320: thiscall Matrix44 *(Matrix44 *out, const Matrix44 *b) ret 8 -- out row k = ((b[k].y * this[1] + b[k].x *
 * this[0]) + b[k].z * this[2]) + b[k].w * this[3], each product the broadcast lane times the row (mulps operands as the
 * original: the lane first); ~5.5k calls a field frame; returns out (eax), edx = b */
void XRC_CC xo_00438320(XCtx *c) {
	u32 t = c->ecx, out = M32(c->esp + 4), b = M32(c->esp + 8);
	X128 a[4], v, o[4];
	int md = mode(), k;
	ORIGS(0x00438320u);
	B1_TIME(0x00438320u, xo_00438320)
	if (md == 2) { orig(c); return; }
	XLD(a[0], t); XLD(a[1], t + 16); XLD(a[2], t + 32); XLD(a[3], t + 48);
	for (k = 0; k < 4; k++) {
		X128 acc;
		XLD(v, b + 16u * (u32)k);
		acc = ex_addps(ex_mulps(XV_SHUFPS(v, v, 0x55), a[1]), ex_mulps(XV_SHUFPS(v, v, 0x00), a[0]));
		acc = ex_addps(acc, ex_mulps(XV_SHUFPS(v, v, 0xaa), a[2]));
		o[k] = ex_addps(acc, ex_mulps(XV_SHUFPS(v, v, 0xff), a[3]));
	}
	if (md == 1) { orig(c); check("Matrix44 mul (rows of b)", 0x00438320u, o, out, 64); return; }
	for (k = 0; k < 4; k++) XST(out + 16u * (u32)k, o[k]);
	c->eax = out; c->edx = b;
	xrc_stdcall_ret(c, 2);
}

/* 00b61bd0: cdecl (Vec4 out[3], const Matrix44 *m, const Vec4 r[3]) -- out[k] = ((r[k].x * m[0] + r[k].y * m[1]) +
 * r[k].z * m[2]) + m[3] (a 3-row transform with translation; the lane first in each product); eax = out, ecx = m,
 * edx = r */
void XRC_CC xo_00b61bd0(XCtx *c) {
	u32 out = M32(c->esp + 4), m = M32(c->esp + 8), r = M32(c->esp + 12);
	X128 a[4], v, o[3];
	int md = mode(), k;
	ORIGS(0x00b61bd0u);
	B1_TIME(0x00b61bd0u, xo_00b61bd0)
	if (md == 2) { orig(c); return; }
	XLD(a[0], m); XLD(a[1], m + 16); XLD(a[2], m + 32); XLD(a[3], m + 48);
	for (k = 0; k < 3; k++) {
		X128 acc;
		XLD(v, r + 16u * (u32)k);
		acc = ex_addps(ex_mulps(XV_SHUFPS(v, v, 0x00), a[0]), ex_mulps(XV_SHUFPS(v, v, 0x55), a[1]));
		acc = ex_addps(acc, ex_mulps(XV_SHUFPS(v, v, 0xaa), a[2]));
		o[k] = ex_addps(acc, a[3]);
	}
	if (md == 1) { orig(c); check("3-row transform + translation", 0x00b61bd0u, o, out, 48); return; }
	for (k = 0; k < 3; k++) XST(out + 16u * (u32)k, o[k]);
	c->eax = out; c->ecx = m; c->edx = r;
	xrc_cdecl_ret(c);
}

/* 00487240: thiscall u32 (const float v[4]) -- each lane truncated to a 64-bit integer by x87 fistp (control word
 * rounding toward zero, then restored), the low dwords packed ((((t0 << 8) | t1) << 8 | t2) << 8) | t3, not masked;
 * a NaN or a value out of the 64-bit range is fistp's integer indefinite (low dword 0). eax = edx = the result,
 * ecx = t3. The x87 state as after the original (the stack balanced, its control word restored). */
static inline u32 b1_fistp_trunc_lo(u32 bits) {
	float f;
	memcpy(&f, &bits, 4);
	if (!(f > -9223372036854775808.0f && f < 9223372036854775808.0f)) return 0; /* (indefinite: 0x8000000000000000) */
	return (u32)(unsigned long long)(long long)f; /* (C's conversion truncates toward zero, as RC = 11b) */
}
void XRC_CC xo_00487240(XCtx *c) {
	u32 v = c->ecx, t0, t1, t2, t3, r;
	int md = mode();
	ORIGS(0x00487240u);
	B1_TIME(0x00487240u, xo_00487240)
	if (md == 2) { orig(c); return; }
	t0 = b1_fistp_trunc_lo(M32(v)); t1 = b1_fistp_trunc_lo(M32(v + 4)); t2 = b1_fistp_trunc_lo(M32(v + 8)); t3 = b1_fistp_trunc_lo(M32(v + 12));
	r = (((((t0 << 8) | t1) << 8) | t2) << 8) | t3;
	if (md == 1) {
		orig(c);
		if (c->eax != r) { static int nb; if (nb++ < 10) fprintf(stderr, "xrc: FAST MISMATCH 00487240 (float4 to bytes): ours %08x, original %08x\n", r, c->eax); }
		n_checked++;
		return;
	}
	c->eax = r; c->edx = r; c->ecx = t3;
	xrc_cdecl_ret(c);
}
