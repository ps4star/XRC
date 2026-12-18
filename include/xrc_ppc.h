/* xrc_ppc.h -- what xrc's PowerPC translations (xrc --isa ppc: the Xbox 360's Xenon, 64-bit PowerPC with 32-bit
 * addresses; also 32/64-bit big-endian PowerPC ELF programs) compile against. The x86 translations use xrc.h instead.
 *
 * The guest's state is PCtx; a translated function is `void pf_XXXXXXXX(PCtx *c)`. Inside it the registers are C locals
 * (r0..r31 u64, f0..f31 double, cr0..cr7 the condition register's fields, lr, ctr, ca/ov/so XER's bits), stored into
 * PCtx before a call or a return and loaded after a call. Guest memory is big-endian at xrc_mem + (u32)ea: every
 * effective address is taken modulo 4 GB (the Xbox 360's 32-bit addresses; a 64-bit ELF program must live below 4 GB).
 *
 * Calls: `bl T` sets lr to the next address and calls T's translation (pf_T, or xrc_ppc_call for one not in the
 * table); `blr` sets c->pc = lr and returns; the caller checks that c->pc is its next address (xrc_ppc_bad_return if
 * not: a longjmp, or code that changed its return address).
 *
 * A runtime provides:
 *   u8 *xrc_mem                               4 GB of guest memory (the image loaded at its addresses)
 *   void xrc_ppc_call(PCtx *c, u32 target)   run the function at target: the table (xrc_ppc_fns), an import, ...
 *   void xrc_ppc_bad_return(PCtx *c, u32 expected)
 *   void xrc_ppc_trap(PCtx *c, u32 addr)     tw / td / twi / tdi whose condition held (Xbox 360: assertions, breakpoints)
 *   void xrc_ppc_sc(PCtx *c, u32 addr)       sc (a system call)
 *   u64  xrc_ppc_timebase(void)              mftb
 *   PFnPtr *xrc_ppc_ftab; u32 xrc_ppc_ftab_base, xrc_ppc_ftab_n
 *                                            indirect calls' fast path (xrc_ppc_icall): one slot per instruction word
 *                                            from base, the translation starting there or NULL (then xrc_ppc_call);
 *                                            the runtime fills it from xrc_ppc_fns once, before running (NULL: none)
 * and, for a program with imports (an Xbox 360 XEX: xboxkrnl.exe / xam.xex ordinals), xrc_ppc_import(c, index):
 * xrc_ppc_imports[index] in the table file names it.
 *
 * Portable C (GCC / Clang builtins): any 64-bit host, either byte order. */
#ifndef XRC_PPC_H
#define XRC_PPC_H
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef uint8_t u8;
typedef int8_t s8;
typedef uint16_t u16;
typedef int16_t s16;
typedef uint32_t u32;
typedef int32_t s32;
typedef uint64_t u64;
typedef int64_t s64;

/* a VMX register: its 16 bytes in the reverse of guest order (guest element i of N is host lane N-1-i), so the
 * element-wise operations are the host's own vector operations at every width (clang / GCC vector extensions: SSE,
 * NEON). Needs a little-endian host. */
typedef u32 PVec __attribute__((vector_size(16), aligned(16)));

typedef struct PCtx {
	u64 r[32];
	double f[32];
	u64 lr, ctr;
	u32 cr[8];          /* each a field of 4 bits: 8 LT, 4 GT, 2 EQ, 1 SO (FU for a float compare) */
	u32 ca, ov, so;     /* XER's carry, overflow and summary overflow */
	u32 fpscr;
	u32 pc;             /* where a return went (blr: lr), for the caller's check / the dispatcher */
	u32 resv_addr, resv_ok; /* lwarx / ldarx reservation */
	u64 resv_val;
	u32 msr, vrsave, vscr;
	PVec v[128];        /* VMX128: 128 vector registers */
	void *user;         /* the runtime's (its thread record ...) */
	u32 prof;           /* the running translation (XRC_PPC_PROF=1 translations set it; the sampler reads it) */
	u32 nmem;           /* (XRC_PPC_COUNT=1 translations: guest loads / stores done) */
} PCtx;

typedef void (*PFnPtr)(PCtx *c);
typedef struct PFn { u32 addr; PFnPtr fn; } PFn;
typedef struct PImport { u32 addr; const char *lib; u32 ordinal; } PImport; /* (an import's thunk / variable) */

extern u8 *xrc_mem;
void xrc_ppc_call(PCtx *c, u32 target);
void xrc_ppc_bad_return(PCtx *c, u32 expected);
void xrc_ppc_trap(PCtx *c, u32 addr);
void xrc_ppc_sc(PCtx *c, u32 addr);
u64 xrc_ppc_timebase(void);
void xrc_ppc_import(PCtx *c, u32 index);
extern PFnPtr *xrc_ppc_ftab;
extern u32 xrc_ppc_ftab_base, xrc_ppc_ftab_n;
/* an indirect call (bctrl / blrl / a bctr out of the function): the flat table first -- a C++ virtual call is a bounds
 * check, a load and the call -- else the runtime's xrc_ppc_call (imports, code not translated) */
static inline void xrc_ppc_icall(PCtx *c, u32 t) {
	u32 k = (t - xrc_ppc_ftab_base) >> 2;
	PFnPtr f = k < xrc_ppc_ftab_n && !(t & 3) ? xrc_ppc_ftab[k] : 0;
	if (f) f(c); else xrc_ppc_call(c, t);
}

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define PBE16(x) (x)
#define PBE32(x) (x)
#define PBE64(x) (x)
#else
#define PBE16(x) __builtin_bswap16(x)
#define PBE32(x) __builtin_bswap32(x)
#define PBE64(x) __builtin_bswap64(x)
#endif

#define PEA(a) ((u32)(a))
#define PH(a) (xrc_mem + PEA(a))
static inline u8 PL8(u64 a) { return *PH(a); }
static inline u16 PL16(u64 a) { u16 v; memcpy(&v, PH(a), 2); return PBE16(v); }
/* backward branches: a compiler fence so loop iterations re-read guest memory (spin waits on another thread's store) */
#define P_LOOP_FENCE() __asm__ __volatile__("" ::: "memory")
/* sync / lwsync / eieio / isync: a real barrier on a weakly ordered host (ARM: dmb ish); x86's TSO only needs the
 * compiler not to move memory accesses across it */
#if defined(__arm__) || defined(__aarch64__)
#define P_SYNC() __atomic_thread_fence(__ATOMIC_SEQ_CST)
#else
#define P_SYNC() __asm__ __volatile__("" ::: "memory")
#endif
static inline u32 PL32(u64 a) { u32 v; memcpy(&v, PH(a), 4); return PBE32(v); }
static inline u64 PL64(u64 a) { u64 v; memcpy(&v, PH(a), 8); return PBE64(v); }
static inline void PS8(u64 a, u8 v) { *PH(a) = v; }
static inline void PS16(u64 a, u16 v) { v = PBE16(v); memcpy(PH(a), &v, 2); }
static inline void PS32(u64 a, u32 v) { v = PBE32(v); memcpy(PH(a), &v, 4); }
static inline void PS64(u64 a, u64 v) { v = PBE64(v); memcpy(PH(a), &v, 8); }
/* byte-reversed: lhbrx / lwbrx / ldbrx and the stores (the host's order is little-endian's: no swap there) */
static inline u16 PL16R(u64 a) { return __builtin_bswap16(PL16(a)); }
static inline u32 PL32R(u64 a) { return __builtin_bswap32(PL32(a)); }
static inline u64 PL64R(u64 a) { return __builtin_bswap64(PL64(a)); }
/* XRC_PPC_STACKBASE translations: r1-based (stack) accesses as PL32_S etc. and XRC_STK_DECL at each function's start --
 * a header with a per-thread stack base (the Vita's) defines them; elsewhere the plain ones */
/* XRC_PPC_STGROUP translations: a run of stores off one base register as PTOUCH2(first byte, last byte) then PS32_N
 * etc. -- a header with lazily backed memory (the Vita's) checks once there; elsewhere the plain stores */
#ifndef PTOUCH2
#define PTOUCH2(a, b) ((void)0)
#define PS8_N PS8
#define PS16_N PS16
#define PS32_N PS32
#define PS64_N PS64
#define PSFS_N PSFS
#define PSFD_N PSFD
#endif
#ifndef XRC_STK_DECL
#define XRC_STK_DECL
#define PL8_S PL8
#define PL16_S PL16
#define PL32_S PL32
#define PL64_S PL64
#define PS8_S PS8
#define PS16_S PS16
#define PS32_S PS32
#define PS64_S PS64
#define PLFS_S PLFS
#define PLFD_S PLFD
#define PSFS_S PSFS
#define PSFD_S PSFD
#endif

static inline u64 p_d2u(double d) { u64 u; memcpy(&u, &d, 8); return u; }
static inline double p_u2d(u64 u) { double d; memcpy(&d, &u, 8); return d; }
static inline u32 p_f2u(float f) { u32 u; memcpy(&u, &f, 4); return u; }
static inline float p_u2f(u32 u) { float f; memcpy(&f, &u, 4); return f; }
static inline double PLFS(u64 a) { return (double)p_u2f(PL32(a)); }
static inline double PLFD(u64 a) { return p_u2d(PL64(a)); }
static inline void PSFS(u64 a, double d) { PS32(a, p_f2u((float)d)); }
static inline void PSFD(u64 a, double d) { PS64(a, p_d2u(d)); }

static inline u32 PROTL32(u32 v, u32 n) { n &= 31; return n ? (v << n) | (v >> (32 - n)) : v; }
static inline u64 PROTL64(u64 v, u32 n) { n &= 63; return n ? (v << n) | (v >> (64 - n)) : v; }
/* XRC_PPC_NARROW translations: a result whose high word nothing reads stores its low word only (a little-endian
 * host: the low word first) */
typedef u32 __attribute__((may_alias)) p_u32a;
#define PW32(x) (*(p_u32a *)&(x))
#define PH32(x) (((p_u32a *)&(x))[1])
#define PR32(x) (*(const p_u32a *)&(x)) /* (a read of the low word only) */
/* XRC_PPC_NARROW=2 (a check): those high words poisoned -- for the instructions in [NWP_LO, NWP_HI) (-D: a bisection) */
#ifndef NWP_LO
#define NWP_LO 0u
#define NWP_HI 0xffffffffu
#endif
#define PH32_AT(a, x) do { if ((u32)(a) >= (NWP_LO) && (u32)(a) < (NWP_HI)) PH32(x) = 0x5a5a5a5au; } while (0)
_Static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "PW32: a little-endian host");
#define PDUP32(v) ((u64)(u32)(v) * 0x100000001ull)
#define PCMP(a, b) ((a) < (b) ? 8u : (a) > (b) ? 4u : 2u)
#define PCMPS64(a, b) PCMP((s64)(a), (s64)(b))
#define PCMPS32(a, b) PCMP((s32)(a), (s32)(b))
#define PCMPU64(a, b) PCMP((u64)(a), (u64)(b))
#define PCMPU32(a, b) PCMP((u32)(a), (u32)(b))
/* a record form's CR0 (64-bit mode: the whole register) */
#define PRC(v) PCMPS64((v), 0)
#define PRC32(v) PCMPS32((v), 0)

/* a + b + cin, the carry out into *ca */
static inline u64 p_addc3(u64 a, u64 b, u32 cin, u32 *ca) {
	u64 t, r;
	u32 c1 = __builtin_add_overflow(a, b, &t), c2 = __builtin_add_overflow(t, (u64)cin, &r);
	*ca = c1 | c2;
	return r;
}
/* 32-bit mode (a 32-bit ELF): the carry out of the low word */
static inline u64 p_addc3w(u64 a, u64 b, u32 cin, u32 *ca) {
	*ca = (u32)(((u64)(u32)a + (u32)b + cin) >> 32);
	return a + b + cin;
}
static inline u32 p_clz32(u32 v) { return v ? (u32)__builtin_clz(v) : 32u; }
static inline u32 p_clz64(u64 v) { return v ? (u32)__builtin_clzll(v) : 64u; }
static inline u64 p_slw(u64 s, u64 b) { return (b & 32) ? 0 : (u64)(u32)((u32)s << (b & 31)); }
static inline u64 p_srw(u64 s, u64 b) { return (b & 32) ? 0 : (u64)((u32)s >> (b & 31)); }
static inline u64 p_sld(u64 s, u64 b) { return (b & 64) ? 0 : s << (b & 63); }
static inline u64 p_srd(u64 s, u64 b) { return (b & 64) ? 0 : s >> (b & 63); }
static inline u64 p_srawi(u64 s, u32 n, u32 *ca) {
	s32 v = (s32)s;
	*ca = n && v < 0 && ((u32)v & ((1u << n) - 1)) != 0;
	return (u64)(s64)(v >> n);
}
static inline u64 p_sraw(u64 s, u64 b, u32 *ca) {
	s32 v = (s32)s;
	if (b & 32) { *ca = v < 0; return v < 0 ? ~0ull : 0; }
	return p_srawi(s, (u32)(b & 31), ca);
}
static inline u64 p_sradi(u64 s, u32 n, u32 *ca) {
	s64 v = (s64)s;
	*ca = n && v < 0 && ((u64)v & ((1ull << n) - 1)) != 0;
	return (u64)(v >> n);
}
static inline u64 p_srad(u64 s, u64 b, u32 *ca) {
	s64 v = (s64)s;
	if (b & 64) { *ca = v < 0; return v < 0 ? ~0ull : 0; }
	return p_sradi(s, (u32)(b & 63), ca);
}
/* the divisions: undefined results (by 0, the most negative by -1) as 0, never a host fault */
static inline u64 p_divw(u64 a, u64 b) { s32 x = (s32)a, y = (s32)b; return (y == 0 || (x == INT32_MIN && y == -1)) ? 0 : (u64)(u32)(x / y); }
static inline u64 p_divwu(u64 a, u64 b) { u32 x = (u32)a, y = (u32)b; return y ? (u64)(x / y) : 0; }
static inline u64 p_divd(u64 a, u64 b) { s64 x = (s64)a, y = (s64)b; return (y == 0 || (x == INT64_MIN && y == -1)) ? 0 : (u64)(x / y); }
static inline u64 p_divdu(u64 a, u64 b) { return b ? a / b : 0; }
static inline u64 p_mulhw(u64 a, u64 b) { return (u64)(u32)(((s64)(s32)a * (s64)(s32)b) >> 32); }
static inline u64 p_mulhwu(u64 a, u64 b) { return (u64)(u32)(((u64)(u32)a * (u64)(u32)b) >> 32); }
static inline u64 p_mulhd(u64 a, u64 b) { return (u64)(((__int128)(s64)a * (__int128)(s64)b) >> 64); }
static inline u64 p_mulhdu(u64 a, u64 b) { return (u64)(((unsigned __int128)a * (unsigned __int128)b) >> 64); }
/* a trap's condition (TO: 16 <, 8 >, 4 =, 2 <u, 1 >u) */
static inline int p_trap(u32 to, s64 a, s64 b) {
	return ((to & 16) && a < b) || ((to & 8) && a > b) || ((to & 4) && a == b) || ((to & 2) && (u64)a < (u64)b) || ((to & 1) && (u64)a > (u64)b);
}
/* the float compare's field: 8 <, 4 >, 2 =, 1 unordered */
static inline u32 p_fcmp(double a, double b) { return a != a || b != b ? 1u : a < b ? 8u : a > b ? 4u : 2u; }
/* fctiwz / fctidz (and fctiw / fctid, the current rounding: to nearest here): saturating, NaN -> the most negative */
static inline u64 p_fctiw(double d, int trunc) {
	double t = trunc ? __builtin_trunc(d) : nearbyint(d);
	s32 v = d != d ? INT32_MIN : t >= 2147483647.0 ? INT32_MAX : t <= -2147483648.0 ? INT32_MIN : (s32)t;
	return (u64)(u32)v;
}
static inline u64 p_fctid(double d, int trunc) {
	double t = trunc ? __builtin_trunc(d) : nearbyint(d);
	s64 v = d != d ? INT64_MIN : t >= 9223372036854775807.0 ? INT64_MAX : t <= -9223372036854775808.0 ? INT64_MIN : (s64)t;
	return (u64)v;
}
static inline double p_fsingle(double d) { return (double)(float)d; }
/* mfcr / mtcrf: the 8 fields as one word (field 0 the top nibble) */
#define PCR_JOIN(c0, c1, c2, c3, c4, c5, c6, c7) ((u64)((c0) << 28 | (c1) << 24 | (c2) << 20 | (c3) << 16 | (c4) << 12 | (c5) << 8 | (c6) << 4 | (c7)))
/* stwcx. / stdcx.: the reservation holds if the word is still what lwarx read (an atomic compare-and-swap) */
static inline u32 p_stwcx(PCtx *c, u64 ea, u32 v) {
	u32 ok = 0;
#ifdef XRC_COUNT_RESV
	c->prof++; /* (a counting build: the reservations each thread completes) */
#endif
	if (c->resv_ok && c->resv_addr == PEA(ea)) {
		u32 want = PBE32((u32)c->resv_val), nv = PBE32(v);
		ok = __atomic_compare_exchange_n((u32 *)PH(ea), &want, nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	}
	c->resv_ok = 0;
	return ok;
}
static inline u32 p_stdcx(PCtx *c, u64 ea, u64 v) {
	u32 ok = 0;
#ifdef XRC_COUNT_RESV
	c->prof++; /* (a counting build: the reservations each thread completes) */
#endif
	if (c->resv_ok && c->resv_addr == PEA(ea)) {
		u64 want = PBE64(c->resv_val), nv = PBE64(v);
		ok = __atomic_compare_exchange_n((u64 *)PH(ea), &want, nv, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
	}
	c->resv_ok = 0;
	return ok;
}
static inline u64 p_lwarx(PCtx *c, u64 ea) { c->resv_addr = PEA(ea); c->resv_ok = 1; c->resv_val = __atomic_load_n((u32 *)PH(ea), __ATOMIC_SEQ_CST); c->resv_val = PBE32((u32)c->resv_val); return c->resv_val; }
static inline u64 p_ldarx(PCtx *c, u64 ea) { c->resv_addr = PEA(ea); c->resv_ok = 1; c->resv_val = PBE64(__atomic_load_n((u64 *)PH(ea), __ATOMIC_SEQ_CST)); return c->resv_val; }
/* dcbz: the 32-byte cache block (Xenon's dcbz128: 128 bytes) zeroed */
static inline void p_dcbz(u64 ea, u32 n) { memset(PH(PEA(ea) & ~(n - 1)), 0, n); }

/* ------------------------------------------------------------------------------------------------- VMX */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#error "xrc_ppc.h: the VMX helpers need a little-endian host"
#endif
typedef u8 PV16 __attribute__((vector_size(16)));
typedef s8 PV16s __attribute__((vector_size(16)));
typedef u16 PV8 __attribute__((vector_size(16)));
typedef s16 PV8s __attribute__((vector_size(16)));
typedef s32 PV4s __attribute__((vector_size(16)));
typedef float PV4f __attribute__((vector_size(16)));
typedef union PVU { PVec v; u8 B[16]; s8 SB[16]; u16 H[8]; s16 SH[8]; u32 W[4]; s32 SW[4]; float F[4]; } PVU;
/* guest element i (byte, halfword, word) of a PVU */
#define GB(u, i) ((u).B[15 - (i)])
#define GSB(u, i) ((u).SB[15 - (i)])
#define GH(u, i) ((u).H[7 - (i)])
#define GSH(u, i) ((u).SH[7 - (i)])
#define GW(u, i) ((u).W[3 - (i)])
#define GSW(u, i) ((u).SW[3 - (i)])
#define GF(u, i) ((u).F[3 - (i)])
static inline PVU pvu(PVec v) { PVU u; u.v = v; return u; }
static inline PV16 pv_rev16(PV16 b) { return __builtin_shufflevector(b, b, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0); }

/* loads and stores: lvx (the 16-byte block of ea); lvebx / lvehx / lvewx load as lvx (their other elements are
 * undefined); stvebx / stvehx / stvewx store one element; lvsl / lvsr the permute controls; lvlx / lvrx / stvlx / stvrx
 * (Xenon) the parts of a vector left / right of an unaligned address */
static inline PVec pv_lvx(u64 ea) { PV16 b; memcpy(&b, PH(PEA(ea) & ~15u), 16); return (PVec)pv_rev16(b); }
static inline void pv_stvx(u64 ea, PVec v) { PV16 b = pv_rev16((PV16)v); memcpy(PH(PEA(ea) & ~15u), &b, 16); }
static inline void pv_stvebx(u64 ea, PVec v) { PVU u = pvu(v); PS8(ea, GB(u, PEA(ea) & 15)); }
static inline void pv_stvehx(u64 ea, PVec v) { PVU u = pvu(v); PS16(ea & ~1ull, GH(u, (PEA(ea) & 15) >> 1)); }
static inline void pv_stvewx(u64 ea, PVec v) { PVU u = pvu(v); PS32(ea & ~3ull, GW(u, (PEA(ea) & 15) >> 2)); }
static inline PVec pv_lvsl(u64 ea) { PVU u; u32 sh = PEA(ea) & 15; for (int i = 0; i < 16; i++) GB(u, i) = (u8)(sh + i); return u.v; }
static inline PVec pv_lvsr(u64 ea) { PVU u; u32 sh = PEA(ea) & 15; for (int i = 0; i < 16; i++) GB(u, i) = (u8)(16 - sh + i); return u.v; }
static inline PVec pv_lvlx(u64 ea) { PVU u; u.v = (PVec){0, 0, 0, 0}; u32 a = PEA(ea), k = a & 15; for (u32 i = 0; i < 16 - k; i++) GB(u, i) = PL8(a + i); return u.v; }
static inline PVec pv_lvrx(u64 ea) { PVU u; u.v = (PVec){0, 0, 0, 0}; u32 a = PEA(ea), k = a & 15, b = a & ~15u; for (u32 i = 0; i < k; i++) GB(u, 16 - k + i) = PL8(b + i); return u.v; }
static inline void pv_stvlx(u64 ea, PVec v) { PVU u = pvu(v); u32 a = PEA(ea), k = a & 15; for (u32 i = 0; i < 16 - k; i++) PS8(a + i, GB(u, i)); }
static inline void pv_stvrx(u64 ea, PVec v) { PVU u = pvu(v); u32 a = PEA(ea), k = a & 15, b = a & ~15u; for (u32 i = 0; i < k; i++) PS8(b + i, GB(u, 16 - k + i)); }

/* element-wise (any order) */
#define PV_BIN(name, T, e) static inline PVec name(PVec a_, PVec b_) { T a = (T)a_, b = (T)b_; return (PVec)(e); }
PV_BIN(pv_vaddubm, PV16, a + b) PV_BIN(pv_vadduhm, PV8, a + b) PV_BIN(pv_vadduwm, PVec, a + b)
PV_BIN(pv_vsububm, PV16, a - b) PV_BIN(pv_vsubuhm, PV8, a - b) PV_BIN(pv_vsubuwm, PVec, a - b)
PV_BIN(pv_vand, PVec, a & b) PV_BIN(pv_vandc, PVec, a & ~b) PV_BIN(pv_vor, PVec, a | b) PV_BIN(pv_vxor, PVec, a ^ b) PV_BIN(pv_vnor, PVec, ~(a | b))
PV_BIN(pv_vaddfp, PV4f, a + b) PV_BIN(pv_vsubfp, PV4f, a - b)
PV_BIN(pv_vmaxub, PV16, __builtin_elementwise_max(a, b)) PV_BIN(pv_vmaxuh, PV8, __builtin_elementwise_max(a, b)) PV_BIN(pv_vmaxuw, PVec, __builtin_elementwise_max(a, b))
PV_BIN(pv_vmaxsb, PV16s, __builtin_elementwise_max(a, b)) PV_BIN(pv_vmaxsh, PV8s, __builtin_elementwise_max(a, b)) PV_BIN(pv_vmaxsw, PV4s, __builtin_elementwise_max(a, b))
PV_BIN(pv_vminub, PV16, __builtin_elementwise_min(a, b)) PV_BIN(pv_vminuh, PV8, __builtin_elementwise_min(a, b)) PV_BIN(pv_vminuw, PVec, __builtin_elementwise_min(a, b))
PV_BIN(pv_vminsb, PV16s, __builtin_elementwise_min(a, b)) PV_BIN(pv_vminsh, PV8s, __builtin_elementwise_min(a, b)) PV_BIN(pv_vminsw, PV4s, __builtin_elementwise_min(a, b))
PV_BIN(pv_vaddcuw, PVec, (a + b < a) & 1) PV_BIN(pv_vsubcuw, PVec, (a >= b) & 1)
PV_BIN(pv_vslb, PV16, a << (b & 7)) PV_BIN(pv_vslh, PV8, a << (b & 15)) PV_BIN(pv_vslw, PVec, a << (b & 31))
PV_BIN(pv_vsrb, PV16, a >> (b & 7)) PV_BIN(pv_vsrh, PV8, a >> (b & 15)) PV_BIN(pv_vsrw, PVec, a >> (b & 31))
PV_BIN(pv_vsrab, PV16s, a >> (b & 7)) PV_BIN(pv_vsrah, PV8s, a >> (b & 15)) PV_BIN(pv_vsraw, PV4s, a >> (b & 31))
PV_BIN(pv_vrlb, PV16, (a << (b & 7)) | (a >> ((8 - (b & 7)) & 7)))
PV_BIN(pv_vrlh, PV8, (a << (b & 15)) | (a >> ((16 - (b & 15)) & 15)))
PV_BIN(pv_vrlw, PVec, (a << (b & 31)) | (a >> ((32 - (b & 31)) & 31)))
/* (the compares: all ones where true; the float ones false for NaN) */
PV_BIN(pv_vcmpequb, PV16, a == b) PV_BIN(pv_vcmpequh, PV8, a == b) PV_BIN(pv_vcmpequw, PVec, a == b)
PV_BIN(pv_vcmpgtub, PV16, a > b) PV_BIN(pv_vcmpgtuh, PV8, a > b) PV_BIN(pv_vcmpgtuw, PVec, a > b)
PV_BIN(pv_vcmpgtsb, PV16s, a > b) PV_BIN(pv_vcmpgtsh, PV8s, a > b) PV_BIN(pv_vcmpgtsw, PV4s, a > b)
PV_BIN(pv_vcmpeqfp, PV4f, a == b) PV_BIN(pv_vcmpgefp, PV4f, a >= b) PV_BIN(pv_vcmpgtfp, PV4f, a > b)
static inline PVec pv_vcmpbfp(PVec a_, PVec b_) {
	PVU a = pvu(a_), b = pvu(b_), r;
	for (int i = 0; i < 4; i++) r.W[i] = (a.F[i] <= b.F[i] ? 0u : 0x80000000u) | (a.F[i] >= -b.F[i] ? 0u : 0x40000000u);
	return r.v;
}
/* a compare's CR6 (the record forms): 8 all true, 2 all false */
static inline u32 pv_cr6(PVec m) { u32 all = m[0] & m[1] & m[2] & m[3], any = m[0] | m[1] | m[2] | m[3]; return (all == ~0u ? 8u : 0u) | (any == 0 ? 2u : 0u); }
static inline u32 pv_cr6b(PVec m) { return (m[0] | m[1] | m[2] | m[3]) == 0 ? 2u : 0u; } /* (vcmpbfp.: all in bounds) */
/* saturating (VSCR's SAT is not kept) */
#define PV_SAT(name, U, N, WT, lo, hi, op) static inline PVec name(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; \
	for (int i = 0; i < N; i++) { WT t = (WT)a.U[i] op (WT)b.U[i]; r.U[i] = t < (lo) ? (lo) : t > (hi) ? (hi) : t; } return r.v; }
PV_SAT(pv_vaddubs, B, 16, s32, 0, 255, +) PV_SAT(pv_vadduhs, H, 8, s32, 0, 65535, +) PV_SAT(pv_vadduws, W, 4, s64, 0, 4294967295ll, +)
PV_SAT(pv_vaddsbs, SB, 16, s32, -128, 127, +) PV_SAT(pv_vaddshs, SH, 8, s32, -32768, 32767, +) PV_SAT(pv_vaddsws, SW, 4, s64, -2147483648ll, 2147483647ll, +)
PV_SAT(pv_vsububs, B, 16, s32, 0, 255, -) PV_SAT(pv_vsubuhs, H, 8, s32, 0, 65535, -) PV_SAT(pv_vsubuws, W, 4, s64, 0, 4294967295ll, -)
PV_SAT(pv_vsubsbs, SB, 16, s32, -128, 127, -) PV_SAT(pv_vsubshs, SH, 8, s32, -32768, 32767, -) PV_SAT(pv_vsubsws, SW, 4, s64, -2147483648ll, 2147483647ll, -)
#define PV_AVG(name, U, N, WT) static inline PVec name(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; \
	for (int i = 0; i < N; i++) r.U[i] = ((WT)a.U[i] + (WT)b.U[i] + 1) >> 1; return r.v; }
PV_AVG(pv_vavgub, B, 16, s32) PV_AVG(pv_vavguh, H, 8, s32) PV_AVG(pv_vavguw, W, 4, u64)
PV_AVG(pv_vavgsb, SB, 16, s32) PV_AVG(pv_vavgsh, SH, 8, s32) PV_AVG(pv_vavgsw, SW, 4, s64)
/* (vmaxfp / vminfp: a NaN operand gives a NaN) */
static inline PVec pv_vmaxfp(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) r.F[i] = a.F[i] != a.F[i] ? a.F[i] : b.F[i] != b.F[i] ? b.F[i] : a.F[i] > b.F[i] ? a.F[i] : b.F[i]; return r.v; }
static inline PVec pv_vminfp(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) r.F[i] = a.F[i] != a.F[i] ? a.F[i] : b.F[i] != b.F[i] ? b.F[i] : a.F[i] < b.F[i] ? a.F[i] : b.F[i]; return r.v; }
/* vmaddfp vD,vA,vC,vB = a*c + b, one rounding; vnmsubfp -(a*c - b) */
static inline PVec pv_vmaddfp(PVec a_, PVec c_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) r.F[i] = fmaf(a.F[i], c.F[i], b.F[i]); return r.v; }
static inline PVec pv_vnmsubfp(PVec a_, PVec c_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) r.F[i] = -fmaf(a.F[i], c.F[i], -b.F[i]); return r.v; }
#define PV_F1(name, e) static inline PVec name(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) { float x = b.F[i]; r.F[i] = (e); } return r.v; }
PV_F1(pv_vrefp, 1.0f / x) PV_F1(pv_vrsqrtefp, 1.0f / sqrtf(x)) PV_F1(pv_vexptefp, exp2f(x)) PV_F1(pv_vlogefp, log2f(x))
PV_F1(pv_vrfin, nearbyintf(x)) PV_F1(pv_vrfiz, truncf(x)) PV_F1(pv_vrfip, ceilf(x)) PV_F1(pv_vrfim, floorf(x))
static inline PVec pv_vcfux(PVec b_, u32 n) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) r.F[i] = ldexpf((float)b.W[i], -(int)n); return r.v; }
static inline PVec pv_vcfsx(PVec b_, u32 n) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) r.F[i] = ldexpf((float)b.SW[i], -(int)n); return r.v; }
static inline PVec pv_vctsxs(PVec b_, u32 n) {
	PVU b = pvu(b_), r;
	for (int i = 0; i < 4; i++) { double x = ldexp((double)b.F[i], (int)n); r.SW[i] = x != x ? 0 : x >= 2147483647.0 ? 2147483647 : x <= -2147483648.0 ? (s32)0x80000000 : (s32)x; }
	return r.v;
}
static inline PVec pv_vctuxs(PVec b_, u32 n) {
	PVU b = pvu(b_), r;
	for (int i = 0; i < 4; i++) { double x = ldexp((double)b.F[i], (int)n); r.W[i] = x != x ? 0 : x >= 4294967295.0 ? 0xffffffffu : x <= 0 ? 0 : (u32)x; }
	return r.v;
}

/* across elements (guest order) */
static inline PVec pv_vsel(PVec a, PVec b, PVec c) { return (b & c) | (a & ~c); }
static inline PVec pv_vperm(PVec a_, PVec b_, PVec c_) {
	PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r;
	for (int i = 0; i < 16; i++) { u32 k = GB(c, i) & 31; GB(r, i) = k < 16 ? GB(a, k) : GB(b, k - 16); }
	return r.v;
}
static inline PVec pv_vsldoi(PVec a_, PVec b_, u32 sh) {
	PVU a = pvu(a_), b = pvu(b_), r;
	for (u32 i = 0; i < 16; i++) { u32 k = i + sh; GB(r, i) = k < 16 ? GB(a, k) : GB(b, k - 16); }
	return r.v;
}
static inline PVec pv_vspltb(PVec b_, u32 k) { PVU b = pvu(b_); u8 x = GB(b, k & 15); return (PVec)(PV16){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x}; }
static inline PVec pv_vsplth(PVec b_, u32 k) { PVU b = pvu(b_); u16 x = GH(b, k & 7); return (PVec)(PV8){x, x, x, x, x, x, x, x}; }
static inline PVec pv_vspltw(PVec b_, u32 k) { PVU b = pvu(b_); u32 x = GW(b, k & 3); return (PVec){x, x, x, x}; }
static inline PVec pv_vspltisb(s32 v) { u8 x = (u8)v; return (PVec)(PV16){x, x, x, x, x, x, x, x, x, x, x, x, x, x, x, x}; }
static inline PVec pv_vspltish(s32 v) { u16 x = (u16)v; return (PVec)(PV8){x, x, x, x, x, x, x, x}; }
static inline PVec pv_vspltisw(s32 v) { u32 x = (u32)v; return (PVec){x, x, x, x}; }
#define PV_MRG(name, G, N, base) static inline PVec name(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; \
	for (int i = 0; i < N / 2; i++) { G(r, 2 * i) = G(a, (base) + i); G(r, 2 * i + 1) = G(b, (base) + i); } return r.v; }
PV_MRG(pv_vmrghb, GB, 16, 0) PV_MRG(pv_vmrghh, GH, 8, 0) PV_MRG(pv_vmrghw, GW, 4, 0)
PV_MRG(pv_vmrglb, GB, 16, 8) PV_MRG(pv_vmrglh, GH, 8, 4) PV_MRG(pv_vmrglw, GW, 4, 2)
/* whole-register shifts: vsl / vsr by bits (b's last byte & 7), vslo / vsro by bytes ((that byte >> 3) & 15) */
static inline PVec pv_vslo(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; u32 s = (GB(b, 15) >> 3) & 15; for (u32 i = 0; i < 16; i++) GB(r, i) = i + s < 16 ? GB(a, i + s) : 0; return r.v; }
static inline PVec pv_vsro(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; u32 s = (GB(b, 15) >> 3) & 15; for (u32 i = 0; i < 16; i++) GB(r, i) = i >= s ? GB(a, i - s) : 0; return r.v; }
static inline PVec pv_vsl(PVec a_, PVec b_) {
	PVU a = pvu(a_), b = pvu(b_), r; u32 s = GB(b, 15) & 7;
	for (int i = 0; i < 16; i++) GB(r, i) = (u8)((GB(a, i) << s) | (s && i < 15 ? GB(a, i + 1) >> (8 - s) : 0));
	return r.v;
}
static inline PVec pv_vsr(PVec a_, PVec b_) {
	PVU a = pvu(a_), b = pvu(b_), r; u32 s = GB(b, 15) & 7;
	for (int i = 0; i < 16; i++) GB(r, i) = (u8)((GB(a, i) >> s) | (s && i > 0 ? GB(a, i - 1) << (8 - s) : 0));
	return r.v;
}
/* packs: a's elements then b's, narrowed (modulo, or saturated) */
#define PV_PACK(name, GI, GO, N, T, lo, hi) static inline PVec name(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; \
	for (int i = 0; i < N; i++) { T x = (T)GI(a, i), y = (T)GI(b, i); GO(r, i) = x < (lo) ? (lo) : x > (hi) ? (hi) : x; GO(r, i + N) = y < (lo) ? (lo) : y > (hi) ? (hi) : y; } return r.v; }
PV_PACK(pv_vpkuhus, GH, GB, 8, s32, 0, 255) PV_PACK(pv_vpkuwus, GW, GH, 4, s64, 0, 65535)
PV_PACK(pv_vpkshus, GSH, GB, 8, s32, 0, 255) PV_PACK(pv_vpkswus, GSW, GH, 4, s64, 0, 65535)
PV_PACK(pv_vpkshss, GSH, GSB, 8, s32, -128, 127) PV_PACK(pv_vpkswss, GSW, GSH, 4, s64, -32768, 32767)
static inline PVec pv_vpkuhum(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 8; i++) { GB(r, i) = (u8)GH(a, i); GB(r, i + 8) = (u8)GH(b, i); } return r.v; }
static inline PVec pv_vpkuwum(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) { GH(r, i) = (u16)GW(a, i); GH(r, i + 4) = (u16)GW(b, i); } return r.v; }
static inline u16 pv_px16(u32 w) { return (u16)(((w >> 24) & 1) << 15 | ((w >> 19) & 0x1f) << 10 | ((w >> 11) & 0x1f) << 5 | ((w >> 3) & 0x1f)); }
static inline PVec pv_vpkpx(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) { GH(r, i) = pv_px16(GW(a, i)); GH(r, i + 4) = pv_px16(GW(b, i)); } return r.v; }
/* unpacks: the high (first) or low half of b, sign-extended */
static inline PVec pv_vupkhsb(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 8; i++) GSH(r, i) = GSB(b, i); return r.v; }
static inline PVec pv_vupklsb(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 8; i++) GSH(r, i) = GSB(b, i + 8); return r.v; }
static inline PVec pv_vupkhsh(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) GSW(r, i) = GSH(b, i); return r.v; }
static inline PVec pv_vupklsh(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) GSW(r, i) = GSH(b, i + 4); return r.v; }
static inline u32 pv_px32(u16 h) { return (h & 0x8000 ? 0xff000000u : 0) | (u32)((h >> 10) & 0x1f) << 16 | (u32)((h >> 5) & 0x1f) << 8 | (h & 0x1f); }
static inline PVec pv_vupkhpx(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) GW(r, i) = pv_px32(GH(b, i)); return r.v; }
static inline PVec pv_vupklpx(PVec b_) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) GW(r, i) = pv_px32(GH(b, i + 4)); return r.v; }
/* multiplies of the even / odd elements (guest numbering) into double width */
#define PV_MUL(name, GI, GO, N, T, odd) static inline PVec name(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; \
	for (int i = 0; i < N; i++) GO(r, i) = (T)GI(a, 2 * i + (odd)) * (T)GI(b, 2 * i + (odd)); return r.v; }
PV_MUL(pv_vmuleub, GB, GH, 8, u32, 0) PV_MUL(pv_vmuloub, GB, GH, 8, u32, 1) PV_MUL(pv_vmulesb, GSB, GSH, 8, s32, 0) PV_MUL(pv_vmulosb, GSB, GSH, 8, s32, 1)
PV_MUL(pv_vmuleuh, GH, GW, 4, u32, 0) PV_MUL(pv_vmulouh, GH, GW, 4, u32, 1) PV_MUL(pv_vmulesh, GSH, GSW, 4, s32, 0) PV_MUL(pv_vmulosh, GSH, GSW, 4, s32, 1)
/* sums */
static inline s32 pv_sat32(s64 x) { return x > 2147483647ll ? 2147483647 : x < -2147483648ll ? (s32)0x80000000 : (s32)x; }
static inline PVec pv_vsum4ubs(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) { u64 t = GW(b, i); for (int j = 0; j < 4; j++) t += GB(a, 4 * i + j); GW(r, i) = t > 0xffffffffull ? 0xffffffffu : (u32)t; } return r.v; }
static inline PVec pv_vsum4sbs(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) { s64 t = GSW(b, i); for (int j = 0; j < 4; j++) t += GSB(a, 4 * i + j); GSW(r, i) = pv_sat32(t); } return r.v; }
static inline PVec pv_vsum4shs(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; for (int i = 0; i < 4; i++) GSW(r, i) = pv_sat32((s64)GSW(b, i) + GSH(a, 2 * i) + GSH(a, 2 * i + 1)); return r.v; }
static inline PVec pv_vsum2sws(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; r.v = (PVec){0, 0, 0, 0}; for (int i = 0; i < 2; i++) GSW(r, 2 * i + 1) = pv_sat32((s64)GSW(a, 2 * i) + GSW(a, 2 * i + 1) + GSW(b, 2 * i + 1)); return r.v; }
static inline PVec pv_vsumsws(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_), r; r.v = (PVec){0, 0, 0, 0}; GSW(r, 3) = pv_sat32((s64)GSW(a, 0) + GSW(a, 1) + GSW(a, 2) + GSW(a, 3) + GSW(b, 3)); return r.v; }
/* the VA-form multiply-sums and multiply-adds (vD = f(vA, vB, vC)) */
static inline PVec pv_vmsumubm(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) { u32 t = GW(c, i); for (int j = 0; j < 4; j++) t += (u32)GB(a, 4 * i + j) * GB(b, 4 * i + j); GW(r, i) = t; } return r.v; }
static inline PVec pv_vmsummbm(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) { u32 t = GW(c, i); for (int j = 0; j < 4; j++) t += (u32)((s32)GSB(a, 4 * i + j) * (s32)GB(b, 4 * i + j)); GW(r, i) = t; } return r.v; }
static inline PVec pv_vmsumuhm(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) GW(r, i) = GW(c, i) + (u32)GH(a, 2 * i) * GH(b, 2 * i) + (u32)GH(a, 2 * i + 1) * GH(b, 2 * i + 1); return r.v; }
static inline PVec pv_vmsumuhs(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) { u64 t = (u64)GW(c, i) + (u64)GH(a, 2 * i) * GH(b, 2 * i) + (u64)GH(a, 2 * i + 1) * GH(b, 2 * i + 1); GW(r, i) = t > 0xffffffffull ? 0xffffffffu : (u32)t; } return r.v; }
static inline PVec pv_vmsumshm(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) GW(r, i) = GW(c, i) + (u32)((s32)GSH(a, 2 * i) * GSH(b, 2 * i)) + (u32)((s32)GSH(a, 2 * i + 1) * GSH(b, 2 * i + 1)); return r.v; }
static inline PVec pv_vmsumshs(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 4; i++) GSW(r, i) = pv_sat32((s64)GSW(c, i) + (s32)GSH(a, 2 * i) * GSH(b, 2 * i) + (s32)GSH(a, 2 * i + 1) * GSH(b, 2 * i + 1)); return r.v; }
static inline s16 pv_sat16(s32 x) { return (s16)(x > 32767 ? 32767 : x < -32768 ? -32768 : x); }
static inline PVec pv_vmhaddshs(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 8; i++) r.SH[i] = pv_sat16((((s32)a.SH[i] * b.SH[i]) >> 15) + c.SH[i]); return r.v; }
static inline PVec pv_vmhraddshs(PVec a_, PVec b_, PVec c_) { PVU a = pvu(a_), b = pvu(b_), c = pvu(c_), r; for (int i = 0; i < 8; i++) r.SH[i] = pv_sat16((((s32)a.SH[i] * b.SH[i] + 0x4000) >> 15) + c.SH[i]); return r.v; }
static inline PVec pv_vmladduhm(PVec a_, PVec b_, PVec c_) { return (PVec)((PV8)a_ * (PV8)b_ + (PV8)c_); }
/* VMX128 (the Xbox 360's): the multiply, the dot products (splatted), vpermwi (each word from a 2-bit index of the
 * immediate, element 0 from its top bits), vrlimi (vB rotated left by z words, then the words whose IMM bit is set --
 * bit 3 element 0 -- inserted into vD) */
PV_BIN(pv_vmulfp, PV4f, a * b)
static inline PVec pv_vmsum3fp(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_); float d = GF(a, 0) * GF(b, 0) + GF(a, 1) * GF(b, 1) + GF(a, 2) * GF(b, 2); PVU r; for (int i = 0; i < 4; i++) r.F[i] = d; return r.v; }
static inline PVec pv_vmsum4fp(PVec a_, PVec b_) { PVU a = pvu(a_), b = pvu(b_); float d = GF(a, 0) * GF(b, 0) + GF(a, 1) * GF(b, 1) + GF(a, 2) * GF(b, 2) + GF(a, 3) * GF(b, 3); PVU r; for (int i = 0; i < 4; i++) r.F[i] = d; return r.v; }
static inline PVec pv_vpermwi(PVec b_, u32 imm) { PVU b = pvu(b_), r; for (int i = 0; i < 4; i++) GW(r, i) = GW(b, (imm >> (6 - 2 * i)) & 3); return r.v; }
static inline PVec pv_vrlimi(PVec d_, PVec b_, u32 imm, u32 z) { PVU d = pvu(d_), b = pvu(b_), r = d; for (int i = 0; i < 4; i++) if (imm & (8 >> i)) GW(r, i) = GW(b, (i + z) & 3); return r.v; }
/* vpkd3d128 / vupkd3d128: the D3D vertex formats (as Xenia has them). The packers read "magic" floats -- 3.0 + n * 2^-22
 * (1.0 + n * 2^-23 for unpacked W / colours) -- and take n from the low mantissa bits, saturated (a NaN packs as the
 * low bound, like x86's maxps). type: 0 D3DCOLOR, 1 NORMSHORT2, 2 NORMPACKED32 (2_10_10_10), 3 FLOAT16_2, 4 NORMSHORT4,
 * 5 FLOAT16_4, 6 NORMPACKED64 (4_20_20_20). The 32-bit results land in word 3 (2_10_10_10 in every word), the 64-bit
 * in words 2-3; then merged into vD by pack (1: 32 bits, 2 / 3: 64) and shift (which word(s) of vD). */
static inline u32 pv_f2h_rz(float f) {
	u32 x = p_f2u(f), sg = (x >> 16) & 0x8000, ex = (x >> 23) & 0xff, m = x & 0x7fffff;
	if (ex == 255) return sg | 0x7c00 | (m ? 0x200 | (m >> 13) : 0);
	int e = (int)ex - 127 + 15;
	if (e >= 31) return sg | 0x7bff;
	if (e <= 0) { if (e < -10) return sg; m |= 0x800000; return sg | (m >> (14 - e)); }
	return sg | ((u32)e << 10) | (m >> 13);
}
static inline float pv_h2f(u32 h) {
	u32 sg = (h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff;
	if (e == 31) return p_u2f(sg | 0x7f800000 | (m << 13));
	if (e == 0) { if (!m) return p_u2f(sg); while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; e++; }
	return p_u2f(sg | ((e + 112) << 23) | (m << 13));
}
static inline u32 pv_pk_sat(float x, u32 lo, u32 hi) { float l = p_u2f(lo), h = p_u2f(hi); x = x == x && x > l ? x : l; return p_f2u(x < h ? x : h); }
static inline PVec pv_vpkd3d(PVec d_, PVec b_, u32 imm, u32 z) {
	PVU b = pvu(b_), d = pvu(d_), n; n.v = (PVec){0, 0, 0, 0};
	float x = GF(b, 0), y = GF(b, 1), zz = GF(b, 2), w = GF(b, 3);
	u32 type = imm >> 2, pack = imm & 3, wide = 0;
	switch (type) {
	case 0: GW(n, 3) = (pv_pk_sat(w, 0x40400000u, 0x404000ffu) & 0xff) << 24 | (pv_pk_sat(x, 0x40400000u, 0x404000ffu) & 0xff) << 16 |
		(pv_pk_sat(y, 0x40400000u, 0x404000ffu) & 0xff) << 8 | (pv_pk_sat(zz, 0x40400000u, 0x404000ffu) & 0xff); break;
	case 1: GW(n, 3) = (pv_pk_sat(x, 0x403f8001u, 0x40407fffu) & 0xffff) << 16 | (pv_pk_sat(y, 0x403f8001u, 0x40407fffu) & 0xffff); break;
	case 2: { u32 v = (pv_pk_sat(x, 0x403ffe01u, 0x404001ffu) & 0x3ff) | (pv_pk_sat(y, 0x403ffe01u, 0x404001ffu) & 0x3ff) << 10 |
		(pv_pk_sat(zz, 0x403ffe01u, 0x404001ffu) & 0x3ff) << 20 | (pv_pk_sat(w, 0x40400000u, 0x40400003u) & 3) << 30;
		for (int i = 0; i < 4; i++) GW(n, i) = v; break; }
	case 3: GW(n, 3) = pv_f2h_rz(x) << 16 | pv_f2h_rz(y); break;
	case 4: GW(n, 2) = (pv_pk_sat(x, 0x403f8001u, 0x40407fffu) & 0xffff) << 16 | (pv_pk_sat(y, 0x403f8001u, 0x40407fffu) & 0xffff);
		GW(n, 3) = (pv_pk_sat(zz, 0x403f8001u, 0x40407fffu) & 0xffff) << 16 | (pv_pk_sat(w, 0x403f8001u, 0x40407fffu) & 0xffff); wide = 1; break;
	case 5: GW(n, 2) = pv_f2h_rz(x) << 16 | pv_f2h_rz(y); GW(n, 3) = pv_f2h_rz(zz) << 16 | pv_f2h_rz(w); wide = 1; break;
	case 6: { u64 X = pv_pk_sat(x, 0x40380001u, 0x4047ffffu) & 0xfffff, Y = pv_pk_sat(y, 0x40380001u, 0x4047ffffu) & 0xfffff,
		Z = pv_pk_sat(zz, 0x40380001u, 0x4047ffffu) & 0xfffff, W = pv_pk_sat(w, 0x40400000u, 0x4040000fu) & 0xf;
		u64 v = W << 60 | Z << 40 | Y << 20 | X; GW(n, 2) = (u32)(v >> 32); GW(n, 3) = (u32)v; wide = 1; break; }
	default: return d_;
	}
	(void)wide;
	PVU r = d;
	switch (pack) {
	case 1: GW(r, 3 - (z & 3)) = GW(n, 3); break;
	case 2: case 3:
		switch (z & 3) {
		case 0: GW(r, 2) = GW(n, 2); GW(r, 3) = GW(n, 3); break;
		case 1: GW(r, 1) = GW(n, 2); GW(r, 2) = GW(n, 3); break;
		case 2: GW(r, 0) = GW(n, 2); GW(r, 1) = GW(n, 3); break;
		case 3: if (pack == 2) GW(r, 0) = GW(n, 3); else GW(r, 3) = GW(n, 2); break;
		}
		break;
	default: break; /* 0: vD unchanged */
	}
	return r.v;
}
static inline u32 pv_upk_nan(u32 v, u32 ovf) { return v == ovf ? 0x7fc00000u : v; }
static inline PVec pv_vupkd3d(PVec b_, u32 imm) {
	PVU b = pvu(b_), r; u32 w2 = GW(b, 2), w3 = GW(b, 3);
	switch (imm >> 2) {
	case 0: GW(r, 0) = 0x3f800000u | ((w3 >> 16) & 0xff); GW(r, 1) = 0x3f800000u | ((w3 >> 8) & 0xff);
		GW(r, 2) = 0x3f800000u | (w3 & 0xff); GW(r, 3) = 0x3f800000u | (w3 >> 24); break;
	case 1: GW(r, 0) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)(w3 >> 16), 0x403f8000u); GW(r, 1) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)w3, 0x403f8000u);
		GW(r, 2) = 0; GW(r, 3) = 0x3f800000u; break;
	case 2: for (int i = 0; i < 3; i++) GW(r, i) = pv_upk_nan(0x40400000u + (u32)((s32)(w3 << (22 - 10 * i)) >> 22), 0x403ffe00u);
		GW(r, 3) = 0x3f800000u + (w3 >> 30); break;
	case 3: GF(r, 0) = pv_h2f(w3 >> 16); GF(r, 1) = pv_h2f(w3 & 0xffff); GF(r, 2) = 0.0f; GF(r, 3) = 1.0f; break;
	case 4: GW(r, 0) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)(w2 >> 16), 0x403f8000u); GW(r, 1) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)w2, 0x403f8000u);
		GW(r, 2) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)(w3 >> 16), 0x403f8000u); GW(r, 3) = pv_upk_nan(0x40400000u + (u32)(s32)(s16)w3, 0x403f8000u); break;
	case 5: GF(r, 0) = pv_h2f(w2 >> 16); GF(r, 1) = pv_h2f(w2 & 0xffff); GF(r, 2) = pv_h2f(w3 >> 16); GF(r, 3) = pv_h2f(w3 & 0xffff); break;
	case 6: { u64 v = (u64)w2 << 32 | w3;
		for (int i = 0; i < 3; i++) GW(r, i) = pv_upk_nan(0x40400000u + (u32)((s32)((u32)(v >> (20 * i)) << 12) >> 12), 0x40380000u);
		GW(r, 3) = 0x3f800000u + (u32)(v >> 60); break; }
	default: return b_;
	}
	return r.v;
}
/* mfvscr / mtvscr: VSCR in the last word */
static inline PVec pv_mfvscr(u32 vscr) { PVU r; r.v = (PVec){0, 0, 0, 0}; GW(r, 3) = vscr; return r.v; }
static inline u32 pv_mtvscr(PVec b_) { PVU b = pvu(b_); return GW(b, 3); }
#endif
