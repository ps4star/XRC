/* xrc PowerPC differential tests: the same C compiled for the host (run natively) and for big-endian PowerPC (64-bit
 * ELFv2 and 32-bit), the PowerPC build translated by xrc --isa ppc and run on the host (runner.c); both print one line
 * per test and input, and the outputs must be the same (run.sh diffs them).
 *
 * Freestanding: no libc (the PowerPC build links with -nostdlib). No undefined behaviour (the two builds must agree).
 * LITE (the 32-bit build, and the host build it is compared with): no 64-bit divisions, __int128 or s64 <-> double
 * conversions -- 32-bit PowerPC does those in libgcc / compiler-rt calls, not linked here. */
typedef unsigned long long u64;
typedef long long s64;
typedef unsigned int u32;
typedef int s32;
typedef unsigned short u16;
typedef short s16;
typedef unsigned char u8;
typedef signed char s8;

void *memset(void *d, int c, unsigned long n) { u8 *p = d; while (n--) *p++ = (u8)c; return d; }
void *memcpy(void *d, const void *s, unsigned long n) { u8 *p = d; const u8 *q = s; while (n--) *p++ = *q++; return d; }

#define NOI __attribute__((noinline))

NOI u64 t_add(u64 a, u64 b) { return a + b; }
NOI u64 t_sub32(u64 a, u64 b) { return (u64)(u32)((u32)a - (u32)b); }
NOI u64 t_mul(u64 a, u64 b) { return a * b + (u64)((s32)a * (s32)b); }
#ifdef LITE
NOI u64 t_mulh(u64 a, u64 b) { u64 lo = (a & 0xffffffff) * (b & 0xffffffff), mid = (a >> 32) * (b & 0xffffffff); return lo ^ mid ^ ((a >> 32) * (b >> 32)); }
#else
NOI u64 t_mulh(u64 a, u64 b) { return (u64)(((unsigned __int128)a * b) >> 64) ^ (u64)(((__int128)(s64)a * (s64)b) >> 64); }
#endif
NOI u64 t_div(u64 a, u64 b) {
	u64 r = 0;
#ifndef LITE
	if (b) r += a / b + a % b;
#endif
	if ((u32)b) r += (u32)a / (u32)b;
	if ((s32)b && !((s32)a == (s32)0x80000000 && (s32)b == -1)) r += (u64)(s64)((s32)a / (s32)b) + (u64)(s64)((s32)a % (s32)b);
#ifndef LITE
	if ((s64)b && !((s64)a == (s64)0x8000000000000000ull && (s64)b == -1)) r += (u64)((s64)a / (s64)b);
#endif
	return r;
}
NOI u64 t_shift(u64 a, u64 b) {
	u32 n = (u32)b & 31, m = (u32)b & 63;
	return ((u64)((u32)a << n)) ^ ((u32)a >> n) ^ (u64)((s32)a >> n) ^ (a << m) ^ (a >> m) ^ (u64)((s64)a >> m);
}
NOI u64 t_rot(u64 a, u64 b) {
	u32 n = (u32)b & 31;
	u32 x = (u32)a;
	u64 r = (u64)((x << n) | (x >> ((32 - n) & 31)));
	u32 m = (u32)b & 63;
	r ^= (a << m) | (a >> ((64 - m) & 63));
	r ^= (u64)((x & 0x00ff0000u) >> 16) | ((a & 0xff) << 40);
	return r;
}
NOI u64 t_bits(u64 a, u64 b) {
	u64 r = (u64)__builtin_popcountll(a) | (u64)(a ? __builtin_clzll(a) : 64) << 8 | (u64)((u32)b ? __builtin_clz((u32)b) : 32) << 16;
	r |= (u64)(a ? __builtin_ctzll(a) : 64) << 24;
	return r ^ (a & ~b) ^ ((a | ~b) << 3) ^ ~(a ^ b);
}
NOI u64 t_ext(u64 a, u64 b) { return (u64)(s64)(s8)a + (u64)(s64)(s16)b + (u64)(s64)(s32)(a >> 7) + (u8)b + (u16)(a >> 3); }
NOI u64 t_cmp(u64 a, u64 b) {
	u64 r = 0;
	r |= (s64)a < (s64)b; r <<= 1; r |= a < b; r <<= 1; r |= (s32)a < (s32)b; r <<= 1; r |= (u32)a < (u32)b;
	r <<= 1; r |= a == b; r <<= 1; r |= (s64)a >= 100; r <<= 1; r |= (u32)a <= 7u;
	return r + ((s64)a > (s64)b ? a : b);
}
NOI u64 t_carry(u64 a, u64 b) {
#ifdef LITE
	u64 s = a + b, c = s < a, d = a - b, br = a < b;
	return s ^ (c << 7) ^ (d * 3) ^ (br << 9);
#else
	unsigned __int128 x = ((unsigned __int128)a << 64) | b, y = ((unsigned __int128)b << 64) | (a ^ 0x5555);
	unsigned __int128 s = x + y, d = x - y;
	return (u64)(s >> 64) ^ (u64)s ^ (u64)(d >> 64) * 3 ^ (u64)d;
#endif
}
NOI u64 t_loop(u64 a, u64 b) {
	u64 h = 1469598103934665603ull; /* (u64 multiply: 32-bit PowerPC's mulhwu / mullw) */
	for (u32 i = 0; i < ((u32)b & 63); i++) h = (h ^ (a >> (i & 7))) * 1099511628211ull;
	return h;
}
NOI u64 t_switch(u64 a, u64 b) {
	switch ((u32)a % 11) {
	case 0: return b + 1;
	case 1: return b * 3;
	case 2: return b ^ 0x1234;
	case 3: return b >> 2;
	case 4: return ~b;
	case 5: return b - 99;
	case 6: return b << 5;
	case 7: return b | 0xf0f0;
	case 8: return b & 0xff00ff;
	case 9: return a + b;
	default: return 42;
	}
}
NOI u64 fib(u32 n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
NOI u64 t_rec(u64 a, u64 b) { return fib((u32)(a & 15)) + (b & 1); }
NOI u64 t_float(u64 a, u64 b) {
	double x = (double)(s32)(a & 0xffffff) / 7.0, y = (double)(s32)b * 0.25 + 1.5;
	double z = x * y - x / (y == 0 ? 1 : y) + (x > y ? x : y);
	float f = (float)x * 1.5f + (float)y;
#ifdef LITE
	double q = x * 0.75; /* (the 750 has no fsqrt) */
#else
	double q = __builtin_sqrt(x < 0 ? -x : x);
#endif
	s32 i = (s32)(z > 1e9 ? 1e9 : z < -1e9 ? -1e9 : z * 0.5);
	s32 j = (s32)(f > 1e9f ? 1e9f : f < -1e9f ? -1e9f : f);
	union { double d; u64 u; } ud = {z + q};
	union { float f; u32 u; } uf = {f};
	return ud.u ^ ((u64)uf.u << 3) ^ (u64)(s64)i ^ ((u64)(u32)j << 32);
}
NOI u64 t_fma(u64 a, u64 b) {
	double x = (double)(u32)(a & 0xfffff) + 0.125, y = (double)(u32)(b & 0xffff) - 3.75, z = (double)(u32)((a >> 20) & 0xfff);
	union { double d; u64 u; } r = {__builtin_fma(x, y, z) - __builtin_fma(-x, y, z) * 0.5};
	union { double d; u64 u; } m = {__builtin_fabs(y) + (x < y ? -1.0 : x == y ? 0.0 : 1.0)};
	return r.u ^ (m.u >> 1);
}
NOI u64 t_u2f(u64 a, u64 b) {
#ifdef LITE
	double d = (double)(u32)a + (double)(s32)b;
	float f = (float)(s32)(b >> 3);
#else
	double d = (double)a + (double)(u32)b;
	float f = (float)(s64)b;
#endif
	union { double d; u64 u; } ud = {d};
	union { float f; u32 u; } uf = {f};
	return ud.u + uf.u;
}

static u32 arr[64];
static u8 bytes[256];
struct S { u8 a; u16 b; u32 c; u64 d; s8 e; };
static struct S ss[8];
NOI void sort(u32 *p, int n) {
	for (int i = 1; i < n; i++) { u32 v = p[i]; int j = i - 1; while (j >= 0 && p[j] > v) { p[j + 1] = p[j]; j--; } p[j + 1] = v; }
}
NOI u64 t_mem(u64 a, u64 b) {
	u64 s = a | 1;
	for (int i = 0; i < 64; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; arr[i] = (u32)s; }
	sort(arr, 64);
	u64 h = 0;
	for (int i = 0; i < 64; i++) h = h * 31 + arr[i];
	for (int i = 0; i < 256; i++) bytes[i] = (u8)(i * (u32)b);
	memcpy(bytes + 3, bytes + 100, 50);
	for (int i = 0; i < 256; i += 3) h += bytes[i] * (u64)i;
	for (int i = 0; i < 8; i++) { ss[i].a = (u8)(a >> i); ss[i].b = (u16)(b * i); ss[i].c = (u32)(a * i); ss[i].d = a ^ b ^ (u64)i; ss[i].e = (s8)(b >> i); }
	for (int i = 0; i < 8; i++) h = h * 7 + ss[i].a + ss[i].b + ss[i].c + ss[i].d + (u64)(s64)ss[i].e;
	return h;
}
NOI u64 t_str(u64 a, u64 b) {
	static const char *words[] = {"alpha", "bravo", "charlie", "delta", "echo"};
	const char *w = words[(a + b) % 5];
	u64 h = 5381;
	while (*w) h = h * 33 + (u8)*w++;
	return h;
}
static u64 (*const fptrs[])(u64, u64) = {t_add, t_sub32, t_mul, t_carry};
NOI u64 t_indirect(u64 a, u64 b) { return fptrs[a & 3](a, b) + fptrs[b & 3](b, a); }
static volatile u32 lockword;
NOI u64 t_atomic(u64 a, u64 b) {
	lockword = (u32)a;
	u32 old = __atomic_fetch_add(&lockword, (u32)b, __ATOMIC_SEQ_CST);
	u32 exp = (u32)(a + b);
	int ok = __atomic_compare_exchange_n(&lockword, &exp, 7u, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	return (u64)old << 32 | lockword | (u64)ok << 31;
}

#ifdef VEC
/* vectors (VMX on PowerPC, SSE on the host): clang's vector extensions */
typedef u32 v4u __attribute__((vector_size(16)));
typedef s32 v4s __attribute__((vector_size(16)));
typedef u16 v8u __attribute__((vector_size(16)));
typedef s16 v8s __attribute__((vector_size(16)));
typedef u8 v16u __attribute__((vector_size(16)));
typedef s8 v16s __attribute__((vector_size(16)));
typedef float v4f __attribute__((vector_size(16)));
static u64 vh(v4u v) { return ((u64)v[0] * 3 + v[1]) * 1000003ull + (u64)v[2] * 7 + ((u64)v[3] << 17); }
NOI u64 t_vint(u64 a, u64 b) {
	v4u x = {(u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32)}, y = {(u32)b * 3, (u32)(a ^ b), ~(u32)a, 12345};
	v4u r = x + y;
	r ^= x * y;
	r += (x >> 3) ^ (y << 5);
	r ^= (v4u)((v4s)x >> 7);
	r += (v4u)(x > y) & 1;
	r ^= __builtin_elementwise_max(x, y) - __builtin_elementwise_min((v4s)x, (v4s)y);
	r += (x & ~y) | (y >> (x & 31));
	return vh(r);
}
/* (no casts between element widths: those differ by byte order) */
static u64 vh16(v16u v) { u64 h = 0; for (int i = 0; i < 16; i++) h = h * 131 + v[i]; return h; }
static u64 vh8(v8u v) { u64 h = 0; for (int i = 0; i < 8; i++) h = h * 65599 + v[i]; return h; }
static v16u mk16(u64 a, u64 b) { v16u x; for (int i = 0; i < 16; i++) x[i] = (u8)(a >> ((i * 4) & 63)) + (u8)(b >> ((i * 7) & 63)) + (u8)(i * 13); return x; }
static v8u mk8(u64 a, u64 b) { v8u x; for (int i = 0; i < 8; i++) x[i] = (u16)(a >> (i * 8)) ^ (u16)(b >> ((i * 5) & 63)) ^ (u16)(i * 4099); return x; }
NOI u64 t_vbyte(u64 a, u64 b) {
	v16u x = mk16(a, b), y = mk16(b, ~a);
	v16u r = __builtin_elementwise_add_sat(x, y) ^ __builtin_elementwise_sub_sat(x, y);
	v16s s = __builtin_elementwise_add_sat((v16s)x, (v16s)y);
	v8u hx = mk8(a, b), hy = mk8(b * 3, a);
	v8u h = hx * hy + __builtin_elementwise_sub_sat(hy, hx);
	v8s hs = __builtin_elementwise_add_sat((v8s)hx, (v8s)h) >> 2;
	r += (v16u)(x == y) + (v16u)((v16s)x < (v16s)y);
	r ^= __builtin_elementwise_max(x, y) - __builtin_elementwise_min((v16s)x, (v16s)y);
	return vh16(r) ^ vh16((v16u)s) * 5 ^ vh8(h) * 9 ^ vh8((v8u)hs);
}
NOI u64 t_vshuf(u64 a, u64 b) {
	v4u x = {(u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32)}, y = x * 2654435761u + 1;
	v4u m = __builtin_shufflevector(x, y, 0, 4, 1, 5), n = __builtin_shufflevector(x, y, 2, 6, 3, 7);
	v4u o = __builtin_shufflevector(x, y, 1, 2, 3, 4), p = __builtin_shufflevector(x, x, 3, 3, 3, 3);
	v16u bx = mk16(a, b), by = mk16(~b, a);
	v16u q = __builtin_shufflevector(bx, by, 3, 19, 0, 31, 7, 7, 12, 16, 5, 1, 9, 30, 2, 8, 11, 20);
	v16u q2 = __builtin_shufflevector(bx, by, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20);
	v8u hx = mk8(a, b), hy = mk8(~a, b);
	v8u pk = __builtin_shufflevector(hx, hy, 0, 2, 4, 6, 8, 10, 12, 14);
	v8u mg = __builtin_shufflevector(hx, hy, 4, 12, 5, 13, 6, 14, 7, 15);
	v8u sp = __builtin_shufflevector(hx, hx, 5, 5, 5, 5, 5, 5, 5, 5);
	return vh(m) ^ vh(n) * 3 ^ vh(o) * 5 ^ vh(p) * 7 ^ vh16(q) * 11 ^ vh16(q2) * 19 ^ vh8(pk) * 13 ^ vh8(mg) * 17 ^ vh8(sp) * 23;
}
NOI u64 t_vfloat(u64 a, u64 b) {
	v4f x = {(float)(s32)(a & 0xffff) * 0.5f, (float)(s32)((a >> 16) & 0xfff) - 100.0f, (float)(s32)(b & 0xff) / 4.0f, -3.25f};
	v4f y = {1.5f, (float)(s32)((b >> 8) & 0x3ff), -(float)(s32)((a >> 40) & 0xff), 2.0f};
	v4f r = x * y + x - y;
	r = r * 0.25f + y;
	v4s c = __builtin_convertvector(r * 4.0f, v4s);
	v4f d = __builtin_convertvector(c >> 1, v4f) + x * 1.75f;
	v4u m = (v4u)(x > y) ^ (v4u)(x <= d);
	return vh((v4u)r) ^ vh((v4u)c) * 3 ^ vh((v4u)d) * 5 ^ vh(m) * 7;
}
static v16u vbuf[8];
static u8 ubuf[160];
NOI u64 t_vmem(u64 a, u64 b) {
	for (int i = 0; i < 160; i++) ubuf[i] = (u8)(a * (u64)i + b);
	v16u acc = mk16(a, 1);
	for (int i = 0; i < 8; i++) {
		v16u t;
		memcpy(&t, ubuf + i * 17 + (b & 7), 16); /* (unaligned: lvsl / vperm) */
		vbuf[i] = t ^ acc;
		acc = acc * 3 + t;
	}
	memcpy(ubuf + 3 + (a & 7), &acc, 16);
	u64 h = 0;
	for (int i = 0; i < 160; i++) h = h * 31 + ubuf[i];
	for (int i = 0; i < 8; i++) h ^= vh16(vbuf[i]) << (i & 3);
	return h;
}
NOI u64 t_vsplat(u64 a, u64 b) {
	u32 k = (u32)a;
	v4u s = {k, k, k, k}, c = {7, 7, 7, 7}, n = {0xfffffff0u, 0xfffffff0u, 0xfffffff0u, 0xfffffff0u};
	v8u h = {(u16)b, (u16)b, (u16)b, (u16)b, (u16)b, (u16)b, (u16)b, (u16)b};
	return vh(s * c + n) ^ vh8(h + (v8u){1, 2, 3, 4, 5, 6, 7, 8});
}

/* VMX128 (the Xbox 360's encodings, which no compiler here makes): on PowerPC each op hand-encoded (.long) on the
 * high registers v100-v102 (moved there and back by vor128), on the host the same op in C on the guest's element
 * order. The words are the encodings of Xenia's tables (its ppc_opcode_lookup_gen.cc / ppc_decode_data.h). */
#ifndef PPC_GUEST
#include <math.h>
#endif
typedef struct { u32 w[4]; } __attribute__((aligned(16))) Q;
static Q qa, qb, qc, qd, qo;
static u8 lbuf[48] __attribute__((aligned(16)));
static u32 q_cr;
static u64 q_hash;
static void q_mix(void) { for (int i = 0; i < 4; i++) q_hash = (q_hash ^ qo.w[i]) * 0x100000001b3ull; q_hash ^= q_cr * 0x9e3779b97f4a7c15ull; }
#define F5(d, a, b) ((((d) & 31) << 21) | (((a) & 31) << 16) | (((b) & 31) << 11) | ((((a) >> 6) & 1) << 10) | ((((a) >> 5) & 1) << 5) | ((((d) >> 5) & 3) << 2) | (((b) >> 5) & 3))
#define OP5(k) ((5 << 26) | F5(102, 100, 101) | (((k) >> 2) << 6) | (((k) & 1) << 4))
#define OP6(k) ((6 << 26) | F5(102, 100, 101) | (((k) >> 2) << 6) | (((k) & 1) << 4))
#define UPK6(k) ((6 << 26) | F5(102, 0, 101) | (((k) >> 2) << 6) | (((k) & 1) << 4))
#define CMP6(k) ((6 << 26) | F5(102, 100, 101) | ((k) << 7) | (1 << 6))
#define PERM5 ((5 << 26) | F5(102, 100, 101) | (5 << 6))
#define VX3(x7, imm) ((6 << 26) | F5(102, 0, 101) | (((imm) & 31) << 16) | ((x7) << 4))
#define PERMWI(imm) ((6 << 26) | F5(102, 0, 101) | (((imm) & 31) << 16) | ((((imm) >> 5) & 7) << 6) | (1 << 9) | (1 << 4))
#define RLIMI(imm, z) ((6 << 26) | F5(102, 0, 101) | (((imm) & 31) << 16) | ((z) << 6) | (7 << 8) | (1 << 4))
#define SLDOI(sh) ((4 << 26) | F5(102, 100, 101) | ((sh) << 6) | (1 << 4))
#define PKD3D(imm, z) ((6 << 26) | F5(102, 0, 101) | ((imm) << 16) | ((z) << 6) | (6 << 8) | (1 << 4))
#define UPKD3D(imm) VX3(0x7f, imm)
#define VOR(d, a) ((5 << 26) | F5(d, a, a) | ((0x2d >> 2) << 6) | (1 << 4))
#define VLD(x7, d, ra, rb) ((4 << 26) | (((d) & 31) << 21) | ((ra) << 16) | ((rb) << 11) | ((x7) << 4) | ((((d) >> 5) & 3) << 2) | 3)
#ifdef PPC_GUEST
#define QS_(x) #x
#define QS(x) QS_(x)
/* v2 = qa, v3 = qb, v4 = qd, v5 = qc (vperm128's control: v0-v7 only); v100-v102 <- v2, v3, v4; the op; v4 <- v102 */
#define Q128(ENC, KEEP) asm volatile("lvx 2,0,%1\n\tlvx 3,0,%2\n\tlvx 4,0,%3\n\tlvx 5,0,%4\n\t.long " QS(VOR(100, 2)) "\n\t.long " QS(VOR(101, 3)) \
	"\n\t.long " QS(VOR(102, 4)) "\n\t.long " QS(ENC) "\n\tmfcr 9\n\t.long " QS(VOR(4, 102)) "\n\tstvx 4,0,%0\n\tstw 9,0(%5)" \
	:: "b"(&qo), "b"(&qa), "b"(&qb), "b"(&qd), "b"(&qc), "b"(&q_cr) : "v2", "v3", "v4", "v5", "r9", "cr6", "memory"); q_cr = KEEP ? (q_cr >> 4) & 15 : 0; q_mix()
#define QLD(X7) asm volatile("mr 9,%1\n\t.long " QS(VLD(X7, 77, 0, 9)) "\n\t.long " QS(VOR(4, 77)) "\n\tstvx 4,0,%0" :: "b"(&qo), "b"(lbuf + 21) : "v4", "r9", "memory"); q_cr = 0; q_mix()
#define QST(X7) asm volatile("lvx 4,0,%1\n\t.long " QS(VOR(77, 4)) "\n\tmr 9,%0\n\t.long " QS(VLD(X7, 77, 0, 9)) :: "b"(lbuf + 16), "b"(&qa) : "v4", "r9", "memory"); \
	for (int i = 0; i < 4; i++) qo.w[i] = ((u32 *)lbuf)[4 + i]; q_cr = 0; q_mix()
#define QOP(ENC, C) Q128(ENC, 0)
#define QCMP(ENC, C) Q128(ENC, 1)
#define QLDX(X7, C) QLD(X7)
#define QSTX(X7, C) QST(X7)
#else
static float qf(const Q *q, int i) { float f; memcpy(&f, &q->w[i], 4); return f; }
static void qfs(int i, float f) { memcpy(&qo.w[i], &f, 4); }
static u8 qbg(const Q *q, int j) { return (u8)(q->w[j >> 2] >> (24 - 8 * (j & 3))); }
static void qbs(int j, u8 v) { qo.w[j >> 2] = (qo.w[j >> 2] & ~(0xffu << (24 - 8 * (j & 3)))) | ((u32)v << (24 - 8 * (j & 3))); }
static void qhs(int j, u16 v) { qbs(2 * j, (u8)(v >> 8)); qbs(2 * j + 1, (u8)v); }
static u32 cr6m(void) { u32 all = qo.w[0] & qo.w[1] & qo.w[2] & qo.w[3], any = qo.w[0] | qo.w[1] | qo.w[2] | qo.w[3]; return (all == ~0u ? 8 : 0) | (any == 0 ? 2 : 0); }
#define QF4(E) for (int i = 0; i < 4; i++) { float a = qf(&qa, i), b = qf(&qb, i), d = qf(&qd, i); (void)a; (void)b; (void)d; qfs(i, (E)); }
#define QW4(E) for (int i = 0; i < 4; i++) { u32 a = qa.w[i], b = qb.w[i], d = qd.w[i]; (void)a; (void)b; (void)d; qo.w[i] = (E); }
#define QOP(ENC, C) do { q_cr = 0; C; q_mix(); } while (0)
#define QCMP QOP
/* the guest's lbuf: bytes as in memory */
#define QLDX(X7, C) do { u32 ea = 21, k = ea & 15; (void)k; memset(&qo, 0, 16); C; q_cr = 0; q_mix(); } while (0)
#define QSTX(X7, C) do { C; for (int i = 0; i < 4; i++) qo.w[i] = (u32)lbuf[16 + 4 * i] << 24 | (u32)lbuf[17 + 4 * i] << 16 | (u32)lbuf[18 + 4 * i] << 8 | lbuf[19 + 4 * i]; q_cr = 0; q_mix(); } while (0)
static u32 h16(float f) { _Float16 h = (_Float16)f; u16 u; memcpy(&u, &h, 2); return u; }
static float f16(u32 b) { u16 u = (u16)b; _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static u32 mag(float f, int lo, int hi) { u32 u; memcpy(&u, &f, 4); s32 n = (s32)u - 0x40400000; if (f != f) n = lo; return (u32)(n < lo ? lo : n > hi ? hi : n); }
static void ref_pk(int type, int pack, int z) {
	u32 n2 = 0, n3 = 0;
	float x = qf(&qb, 0), y = qf(&qb, 1), zz = qf(&qb, 2), w = qf(&qb, 3);
	if (type == 0) n3 = mag(w, 0, 255) << 24 | mag(x, 0, 255) << 16 | mag(y, 0, 255) << 8 | mag(zz, 0, 255);
	if (type == 1) n3 = (mag(x, -32767, 32767) & 0xffff) << 16 | (mag(y, -32767, 32767) & 0xffff);
	if (type == 3) n3 = h16(x) << 16 | h16(y);
	if (type == 4) { n2 = (mag(x, -32767, 32767) & 0xffff) << 16 | (mag(y, -32767, 32767) & 0xffff); n3 = (mag(zz, -32767, 32767) & 0xffff) << 16 | (mag(w, -32767, 32767) & 0xffff); }
	if (type == 5) { n2 = h16(x) << 16 | h16(y); n3 = h16(zz) << 16 | h16(w); }
	qo = qd;
	if (pack == 1) qo.w[3 - z] = n3;
	else if (z == 3) { if (pack == 2) qo.w[0] = n3; else qo.w[3] = n2; }
	else { qo.w[2 - z] = n2; qo.w[3 - z] = n3; }
}
static void ref_upk(int type) {
	u32 w2 = qb.w[2], w3 = qb.w[3];
	if (type == 0) { qo.w[0] = 0x3f800000u | (w3 >> 16 & 0xff); qo.w[1] = 0x3f800000u | (w3 >> 8 & 0xff); qo.w[2] = 0x3f800000u | (w3 & 0xff); qo.w[3] = 0x3f800000u | w3 >> 24; }
	if (type == 1 || type == 4) {
		u32 hs[4] = {w3 >> 16, w3 & 0xffff, 0, 0};
		if (type == 4) { hs[0] = w2 >> 16; hs[1] = w2 & 0xffff; hs[2] = w3 >> 16; hs[3] = w3 & 0xffff; }
		for (int i = 0; i < 4; i++) { s32 v = (s16)hs[i]; qo.w[i] = v == -32768 ? 0x7fc00000u : 0x40400000u + (u32)v; }
		if (type == 1) { qo.w[2] = 0; qo.w[3] = 0x3f800000u; }
	}
	if (type == 2) { for (int i = 0; i < 3; i++) { s32 v = (s32)(w3 >> (10 * i) & 0x3ff); if (v & 0x200) v -= 0x400; qo.w[i] = v == -512 ? 0x7fc00000u : 0x40400000u + (u32)v; } qo.w[3] = 0x3f800000u + (w3 >> 30); }
	if (type == 3) { qfs(0, f16(w3 >> 16)); qfs(1, f16(w3)); qfs(2, 0.0f); qfs(3, 1.0f); }
	if (type == 5) { qfs(0, f16(w2 >> 16)); qfs(1, f16(w2)); qfs(2, f16(w3 >> 16)); qfs(3, f16(w3)); }
}
static s32 sat_s32(float x) { return x != x ? 0 : x >= 2147483648.0f ? 0x7fffffff : x < -2147483648.0f ? (s32)0x80000000 : (s32)x; }
#endif
static void q_fill(u64 a, u64 b) {
	for (int i = 0; i < 4; i++) {
		float fa = (float)((s32)((a >> (8 * i)) & 0xff) - 128) + 0.5f, fb = (float)((s32)((b >> (8 * i + 3)) & 0xff) - 100) + 0.25f;
		float fd = (float)((s32)(((a ^ b) >> (5 * i)) & 0x3f) - 20) + 0.75f;
		memcpy(&qa.w[i], &fa, 4); memcpy(&qb.w[i], &fb, 4); memcpy(&qd.w[i], &fd, 4);
		qc.w[i] = (u32)((a * 0x9e3779b97f4a7c15ull) >> (8 * i)) & 0x1f1f1f1fu;
	}
}
static void q_ifill(u64 a, u64 b) {
	for (int i = 0; i < 4; i++) {
		qa.w[i] = (u32)(a >> (8 * i)) * 2654435761u ^ (u32)b;
		qb.w[i] = (u32)(b >> (16 * (i & 1))) ^ (u32)(a >> 40) * (u32)(i + 3);
		qd.w[i] = ~(u32)a + (u32)(i * 77777);
	}
}
NOI u64 t_v128(u64 a, u64 b) {
	q_hash = 1469598103934665603ull;
	q_fill(a, b);
	QOP(OP5(0x01), QF4(a + b));
	QOP(OP5(0x05), QF4(a - b));
	QOP(OP5(0x09), QF4(a * b));
	QOP(OP5(0x0d), QF4(fmaf(a, b, d)));
	QOP(OP5(0x11), QF4(fmaf(a, d, b)));
	QOP(OP5(0x15), QF4(-fmaf(a, b, -d)));
	QOP(OP5(0x19), { float t = qf(&qa, 0) * qf(&qb, 0) + qf(&qa, 1) * qf(&qb, 1) + qf(&qa, 2) * qf(&qb, 2); QF4(t); });
	QOP(OP5(0x1d), { float t = qf(&qa, 0) * qf(&qb, 0) + qf(&qa, 1) * qf(&qb, 1) + qf(&qa, 2) * qf(&qb, 2) + qf(&qa, 3) * qf(&qb, 3); QF4(t); });
	QOP(OP6(0x28), QF4(a > b ? a : b));
	QOP(OP6(0x2c), QF4(a < b ? a : b));
	QCMP(CMP6(0), { QW4(qf(&qa, i) == qf(&qb, i) ? ~0u : 0); q_cr = cr6m(); });
	QCMP(CMP6(1), { QW4(qf(&qa, i) >= qf(&qb, i) ? ~0u : 0); q_cr = cr6m(); });
	QCMP(CMP6(2), { QW4(qf(&qa, i) > qf(&qb, i) ? ~0u : 0); q_cr = cr6m(); });
	QCMP(CMP6(3), { QW4((qf(&qa, i) > qf(&qb, i) ? 0x80000000u : 0) | (qf(&qa, i) < -qf(&qb, i) ? 0x40000000u : 0)); q_cr = (qo.w[0] | qo.w[1] | qo.w[2] | qo.w[3]) == 0 ? 2 : 0; });
	QOP(VX3(0x3f, 0), QF4(truncf(b)));
	QOP(VX3(0x23, 2), QW4((u32)sat_s32(qf(&qb, i) * 4.0f)));
	QOP(VX3(0x73, 2), QW4(qb.w[2]));
	QOP(VX3(0x77, 0x1d), QW4((u32)-3));
	QOP(PERMWI(0x9c), QW4(qb.w[(0x9c >> (6 - 2 * i)) & 3]));
	QOP(RLIMI(5, 1), QW4((5 & (8 >> i)) ? qb.w[(i + 1) & 3] : qd.w[i]));
	QOP(PERM5, for (int j = 0; j < 16; j++) { int x = qbg(&qc, j) & 31; qbs(j, x < 16 ? qbg(&qa, x) : qbg(&qb, x - 16)); });
	QOP(SLDOI(5), for (int j = 0; j < 16; j++) qbs(j, j + 5 < 16 ? qbg(&qa, j + 5) : qbg(&qb, j + 5 - 16)));
	q_ifill(a, b);
	QOP(OP5(0x21), QW4(a & b));
	QOP(OP5(0x25), QW4(a & ~b));
	QOP(OP5(0x29), QW4(~(a | b)));
	QOP(OP5(0x2d), QW4(a | b));
	QOP(OP5(0x31), QW4(a ^ b));
	QOP(OP5(0x35), QW4((a & ~d) | (b & d)));
	QOP(OP5(0x39), { u32 s = (qbg(&qb, 15) >> 3) & 15; for (int j = 0; j < 16; j++) qbs(j, j + s < 16 ? qbg(&qa, j + s) : 0); });
	QOP(OP5(0x3d), { u32 s = (qbg(&qb, 15) >> 3) & 15; for (int j = 0; j < 16; j++) qbs(j, j >= (int)s ? qbg(&qa, j - s) : 0); });
	QOP(OP6(0x05), QW4(a << (b & 31) | (b & 31 ? a >> (32 - (b & 31)) : 0)));
	QOP(OP6(0x0d), QW4(a << (b & 31)));
	QOP(OP6(0x15), QW4((u32)((s32)a >> (b & 31))));
	QOP(OP6(0x1d), QW4(a >> (b & 31)));
	QOP(OP6(0x30), { Q t = qa; for (int i = 0; i < 2; i++) { qo.w[2 * i] = t.w[i]; qo.w[2 * i + 1] = qb.w[i]; } });
	QOP(OP6(0x34), { Q t = qa; for (int i = 0; i < 2; i++) { qo.w[2 * i] = t.w[2 + i]; qo.w[2 * i + 1] = qb.w[2 + i]; } });
	QOP(UPK6(0x38), for (int j = 0; j < 8; j++) qhs(j, (u16)(s16)(s8)qbg(&qb, j)));
	QOP(UPK6(0x3c), for (int j = 0; j < 8; j++) qhs(j, (u16)(s16)(s8)qbg(&qb, 8 + j)));
	QCMP(CMP6(4), { QW4(qa.w[i] == qb.w[i] ? ~0u : 0); q_cr = cr6m(); });
	qb = qa; qb.w[(a >> 3) & 3] ^= (u32)(b & 1);
	QCMP(CMP6(4), { QW4(qa.w[i] == qb.w[i] ? ~0u : 0); q_cr = cr6m(); });
	QOP(VX3(0x2b, 3), QF4(ldexpf((float)(s32)qb.w[i], -3)));
	QOP(VX3(0x2f, 1), QF4(ldexpf((float)qb.w[i], -1)));
	for (int i = 0; i < 48; i++) lbuf[i] = (u8)(a * (u64)(i + 1) >> 7) ^ (u8)b;
	QLDX(0x40, for (u32 j = 0; j < 16 - k; j++) qbs(j, lbuf[ea + j]));
	QLDX(0x44, for (u32 j = 0; j < k; j++) qbs(16 - k + j, lbuf[(ea & ~15u) + j]));
	QLDX(0x0c, for (u32 j = 0; j < 16; j++) qbs(j, lbuf[(ea & ~15u) + j]));
	QSTX(0x1c, for (int i = 0; i < 16; i++) lbuf[16 + i] = qbg(&qa, i));
	QLDX(0x0c, for (u32 j = 0; j < 16; j++) qbs(j, lbuf[(ea & ~15u) + j]));
	/* the D3D packs: magic floats (3.0 + n * 2^-22; some out of range, to saturate), then halves exact in binary16 */
	q_ifill(a, b);
	for (int i = 0; i < 4; i++) { qb.w[i] = 0x40400000u + (u32)((s32)((a >> (9 * i)) & 0x1ff) - 200); }
	qb.w[(b >> 5) & 3] = 0x40a00000u; /* 5.0: above every range */
	QOP(PKD3D(0 << 2 | 1, 0), ref_pk(0, 1, 0));
	QOP(PKD3D(0 << 2 | 1, 3), ref_pk(0, 1, 3));
	QOP(PKD3D(1 << 2 | 1, 1), ref_pk(1, 1, 1));
	QOP(PKD3D(4 << 2 | 2, 0), ref_pk(4, 2, 0));
	QOP(PKD3D(4 << 2 | 2, 2), ref_pk(4, 2, 2));
	QOP(PKD3D(4 << 2 | 3, 3), ref_pk(4, 3, 3));
	QOP(PKD3D(4 << 2 | 2, 3), ref_pk(4, 2, 3));
	for (int i = 0; i < 4; i++) { float f = (float)((s32)((a >> (7 * i)) & 0x7f) - 64) * 0.125f; memcpy(&qb.w[i], &f, 4); }
	QOP(PKD3D(3 << 2 | 1, 2), ref_pk(3, 1, 2));
	QOP(PKD3D(5 << 2 | 2, 1), ref_pk(5, 2, 1));
	q_ifill(a, b);
	QOP(UPKD3D(0 << 2), ref_upk(0));
	QOP(UPKD3D(1 << 2), ref_upk(1));
	QOP(UPKD3D(2 << 2), ref_upk(2));
	QOP(UPKD3D(4 << 2), ref_upk(4));
	qb.w[2] = 0x3c00c400u ^ (u32)(a & 0x03ff03ff); qb.w[3] = 0x4500b800u ^ (u32)(b & 0x03ff03ff);
	QOP(UPKD3D(3 << 2), ref_upk(3));
	QOP(UPKD3D(5 << 2), ref_upk(5));
	return q_hash;
}
#endif

/* MSVC-style register save / restore helpers (the Xbox 360's prologues and epilogues: bl __savegprlr_N, b
 * __restgprlr_N), and a function using them -- written in assembly for the 64-bit PowerPC build, in C for the host */
#if defined(PPC_GUEST) && defined(__powerpc64__)
__asm__(".text\n"
	".globl __savegprlr_28\n.type __savegprlr_28,@function\n__savegprlr_28: std 28,-40(1)\n"
	".globl __savegprlr_29\n.type __savegprlr_29,@function\n__savegprlr_29: std 29,-32(1)\n"
	".globl __savegprlr_30\n.type __savegprlr_30,@function\n__savegprlr_30: std 30,-24(1)\n"
	".globl __savegprlr_31\n.type __savegprlr_31,@function\n__savegprlr_31: std 31,-16(1)\n stw 12,-8(1)\n blr\n"
	".globl __restgprlr_28\n.type __restgprlr_28,@function\n__restgprlr_28: ld 28,-40(1)\n"
	".globl __restgprlr_29\n.type __restgprlr_29,@function\n__restgprlr_29: ld 29,-32(1)\n"
	".globl __restgprlr_30\n.type __restgprlr_30,@function\n__restgprlr_30: ld 30,-24(1)\n"
	".globl __restgprlr_31\n.type __restgprlr_31,@function\n__restgprlr_31: ld 31,-16(1)\n lwz 12,-8(1)\n mtlr 12\n blr\n"
	".globl t_saverest\n.type t_saverest,@function\nt_saverest:\n"
	" mflr 12\n bl __savegprlr_28\n stdu 1,-64(1)\n"
	" mr 28,3\n mr 29,4\n mulli 30,28,3\n add 31,30,29\n xor 3,31,28\n add 3,3,30\n"
	" addi 1,1,64\n b __restgprlr_28\n"
	".size t_saverest, .-t_saverest\n");
u64 t_saverest(u64 a, u64 b);
#else
NOI u64 t_saverest(u64 a, u64 b) { u64 x = a * 3, y = x + b; return (y ^ a) + x; }
#endif

/* the Xbox 360's vector save / restore helpers (bl __savevmx_N with r12 the save area: li r11, -K; stvx128 vN, r11, r12)
 * on v100 / v101, which are cleared between: the values must come back */
#if defined(PPC_GUEST) && defined(__powerpc64__) && defined(VEC)
__asm__(".text\n"
	".globl __xsavevmx_100\n.type __xsavevmx_100,@function\n__xsavevmx_100: li 11,-32\n .long " QS(VLD(0x1c, 100, 11, 12)) "\n"
	".globl __xsavevmx_101\n.type __xsavevmx_101,@function\n__xsavevmx_101: li 11,-16\n .long " QS(VLD(0x1c, 101, 11, 12)) "\n blr\n"
	".globl __xrestvmx_100\n.type __xrestvmx_100,@function\n__xrestvmx_100: li 11,-32\n .long " QS(VLD(0x0c, 100, 11, 12)) "\n"
	".globl __xrestvmx_101\n.type __xrestvmx_101,@function\n__xrestvmx_101: li 11,-16\n .long " QS(VLD(0x0c, 101, 11, 12)) "\n blr\n"
	".globl t_vsave\n.type t_vsave,@function\nt_vsave:\n"
	" mflr 0\n std 0,16(1)\n stdu 1,-256(1)\n std 3,64(1)\n std 4,72(1)\n addi 9,1,64\n lvx 2,0,9\n"
	" .long " QS(VOR(100, 2)) "\n vadduwm 3,2,2\n .long " QS(VOR(101, 3)) "\n"
	" addi 12,1,240\n bl __xsavevmx_100\n vxor 2,2,2\n .long " QS(VOR(100, 2)) "\n .long " QS(VOR(101, 2)) "\n"
	" addi 12,1,240\n bl __xrestvmx_100\n .long " QS(VOR(4, 100)) "\n .long " QS(VOR(5, 101)) "\n vxor 4,4,5\n"
	" addi 9,1,96\n stvx 4,0,9\n ld 3,96(1)\n ld 4,104(1)\n xor 3,3,4\n ld 5,208(1)\n add 3,3,5\n"
	" addi 1,1,256\n ld 0,16(1)\n mtlr 0\n blr\n"
	".size t_vsave, .-t_vsave\n");
u64 t_vsave(u64 a, u64 b);
#elif defined(VEC)
NOI u64 t_vsave(u64 a, u64 b) {
	u32 w[4] = {(u32)(a >> 32), (u32)a, (u32)(b >> 32), (u32)b}, o[4];
	for (int i = 0; i < 4; i++) o[i] = w[i] ^ (w[i] * 2);
	return (((u64)o[0] << 32 | o[1]) ^ ((u64)o[2] << 32 | o[3])) + a;
}
#endif

typedef u64 (*TestFn)(u64, u64);
static const struct { const char *name; TestFn fn; } tests[] = {
	{"add", t_add}, {"sub32", t_sub32}, {"mul", t_mul}, {"mulh", t_mulh}, {"div", t_div}, {"shift", t_shift},
	{"rot", t_rot}, {"bits", t_bits}, {"ext", t_ext}, {"cmp", t_cmp}, {"carry", t_carry}, {"loop", t_loop},
	{"switch", t_switch}, {"rec", t_rec}, {"float", t_float}, {"fma", t_fma}, {"u2f", t_u2f}, {"mem", t_mem},
	{"str", t_str}, {"indirect", t_indirect}, {"atomic", t_atomic}, {"saverest", t_saverest},
#ifdef VEC
	{"vint", t_vint}, {"vbyte", t_vbyte}, {"vshuf", t_vshuf}, {"vfloat", t_vfloat}, {"vmem", t_vmem}, {"vsplat", t_vsplat}, {"v128", t_v128}, {"vsave", t_vsave},
#endif
};
static const u64 inputs[][2] = {
	{0, 0}, {1, 2}, {0xffffffffffffffffull, 1}, {0x8000000000000000ull, 0xffffffffffffffffull}, {0x7fffffff, 0x80000000},
	{0x123456789abcdef0ull, 0x0fedcba987654321ull}, {100, 7}, {0xfffffffe, 0xffffffff}, {37, 63}, {0x80000000, 0xffffffff},
	{12345, 0}, {0xdeadbeefcafef00dull, 33},
};

/* the results, for the runner to read: a count, then (test, input, value) triples */
u64 results[sizeof tests / sizeof tests[0] * (sizeof inputs / sizeof inputs[0]) * 3 + 1];

NOI void run_all(void) {
	u64 *o = results + 1;
	u64 n = 0;
	for (unsigned t = 0; t < sizeof tests / sizeof tests[0]; t++)
		for (unsigned i = 0; i < sizeof inputs / sizeof inputs[0]; i++) {
			*o++ = t; *o++ = i; *o++ = tests[t].fn(inputs[i][0], inputs[i][1]);
			n++;
		}
	results[0] = n;
}

const char *test_name(unsigned t) { return tests[t].name; }

#ifdef PPC_GUEST
/* the guest's entry: the runner sets r1 (a stack) and r12 (this address: the TOC from it), lr 0; the results' address
 * left at 0x100 */
void _start(void) { run_all(); *(volatile u64 *)0x100 = (u64)(unsigned long)results; }
#endif
