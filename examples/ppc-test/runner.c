/* A minimal host for xrc's PowerPC translations of tests.c: 4 GB of guest memory with the image's sections at their
 * addresses, the dispatcher (xrc_ppc_fns, sorted), and the guest's entry run with a stack; then the results the guest
 * left (their address at 0x100, big-endian) printed as native.c prints them. */
#include "xrc_ppc.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

extern const PFn xrc_ppc_fns[];
extern const u32 xrc_ppc_nfns, xrc_ppc_entry, xrc_ppc_nsecs;
extern const struct { u32 base, vsize, raw, rsize; } xrc_ppc_secs[];

u8 *xrc_mem;
PFnPtr *xrc_ppc_ftab;
u32 xrc_ppc_ftab_base, xrc_ppc_ftab_n;

static void die(const char *what, u32 a) { fprintf(stderr, "runner: %s %08x\n", what, a); exit(3); }

void xrc_ppc_call(PCtx *c, u32 t) {
	u32 lo = 0, hi = xrc_ppc_nfns;
	while (lo < hi) {
		u32 m = (lo + hi) / 2;
		if (xrc_ppc_fns[m].addr < t) lo = m + 1; else hi = m;
	}
	if (lo < xrc_ppc_nfns && xrc_ppc_fns[lo].addr == t) { xrc_ppc_fns[lo].fn(c); return; }
	die("no translation at", t);
}
void xrc_ppc_bad_return(PCtx *c, u32 expected) { fprintf(stderr, "runner: returned to %08x, expected %08x\n", c->pc, expected); exit(3); }
void xrc_ppc_trap(PCtx *c, u32 a) { (void)c; die("trap at", a); }
void xrc_ppc_sc(PCtx *c, u32 a) { (void)c; die("sc at", a); }
u64 xrc_ppc_timebase(void) { return 0; }
void xrc_ppc_import(PCtx *c, u32 i) { (void)c; die("import", i); }
void xrc_ppc_missing(PCtx *c, u32 a) { (void)c; die("not translated:", a); }

int main(int argc, char **argv) {
	if (argc < 2) { fprintf(stderr, "runner IMAGE\n"); return 2; }
	xrc_mem = mmap(0, 1ull << 32, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
	if (xrc_mem == MAP_FAILED) { perror("mmap"); return 2; }
	FILE *f = fopen(argv[1], "rb");
	if (!f) { perror(argv[1]); return 2; }
	fseek(f, 0, SEEK_END);
	long n = ftell(f);
	fseek(f, 0, SEEK_SET);
	u8 *img = malloc(n);
	if (fread(img, 1, n, f) != (size_t)n) { perror("read"); return 2; }
	fclose(f);
	for (u32 i = 0; i < xrc_ppc_nsecs; i++) {
		u32 sz = xrc_ppc_secs[i].rsize < xrc_ppc_secs[i].vsize ? xrc_ppc_secs[i].rsize : xrc_ppc_secs[i].vsize;
		if (xrc_ppc_secs[i].raw + (u64)sz <= (u64)n) memcpy(xrc_mem + xrc_ppc_secs[i].base, img + xrc_ppc_secs[i].raw, sz);
	}
	if (xrc_ppc_nfns) { /* the indirect-call table: first .. last function */
		xrc_ppc_ftab_base = xrc_ppc_fns[0].addr;
		xrc_ppc_ftab_n = (xrc_ppc_fns[xrc_ppc_nfns - 1].addr - xrc_ppc_ftab_base) / 4 + 1;
		xrc_ppc_ftab = calloc(xrc_ppc_ftab_n, sizeof(PFnPtr));
		for (u32 i = 0; i < xrc_ppc_nfns; i++) if (!(xrc_ppc_fns[i].addr & 3)) xrc_ppc_ftab[(xrc_ppc_fns[i].addr - xrc_ppc_ftab_base) / 4] = xrc_ppc_fns[i].fn;
	}
	static PCtx c;
	c.r[1] = 0x0f000000 - 512;
	c.r[12] = xrc_ppc_entry;
	c.lr = 0;
	xrc_ppc_call(&c, xrc_ppc_entry);
	if (c.pc != 0) { fprintf(stderr, "runner: the entry returned to %08x\n", c.pc); return 3; }
	u32 res = (u32)PL64(0x100);
	u64 cnt = PL64(res);
	for (u64 k = 0; k < cnt; k++) printf("%llu %llu %016llx\n", (unsigned long long)PL64(res + 8 + 24 * k), (unsigned long long)PL64(res + 16 + 24 * k), (unsigned long long)PL64(res + 24 + 24 * k));
	return 0;
}
