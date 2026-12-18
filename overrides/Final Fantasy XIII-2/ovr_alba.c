/* ovr_alba.c -- FINAL FANTASY XIII-2's hand-written routines (AlbaRecomp). The runtime links four tables by name
 * (xrc_rt.c: crt_math, crt_sort, game, simd).
 *
 * crt_math: the C runtime's x87 math entry points (VC9 libcmt, a later build than FF13's: same routines, other
 * addresses; found by their SSE2 dispatch and their descriptors' names). Their x87 internals keep values at depths
 * that differ by path, which xrc's static x87 model cannot express, so they are replaced at their entry points
 * (overrides.tsv: manual; the internals behind them: unreachable). Results in double with the host libm.
 *   __CI*      x87 arguments in c->fa[0] (st0) and c->fa[1] (st1), the result in c->st0; cdecl return.
 *              Two-argument forms take (st1, st0) as (x, y): pow(x, y), fmod(st1, st0).
 *   plain      double(s) on the stack (cdecl), the result in st0. Their x87 entries (the je target taken without
 *              SSE2) are the same function from the same stack.
 *   _ftol2     st0 -> edx:eax (truncated); _ftol2_sse -> eax. */
#include <math.h>
#include <stdio.h>
#include "xrc_rt.h"

#define FA0 (c->fa[0])
#define FA1 (c->fa[1])
#define CI1(name_, expr_) static void XRC_CC name_(XCtx *c) { double x = FA0; c->st0 = (expr_); xrc_cdecl_ret(c); }
#define CI2(name_, expr_) static void XRC_CC name_(XCtx *c) { double x = FA1, y = FA0; c->st0 = (expr_); xrc_cdecl_ret(c); }
static double stack_arg(XCtx *c, int k) { return f64_of(M64(c->esp + 4 + 8 * k)); }
#define ST1(name_, expr_) static void XRC_CC name_(XCtx *c) { double x = stack_arg(c, 0); c->st0 = (expr_); xrc_cdecl_ret(c); }
#define ST2(name_, expr_) static void XRC_CC name_(XCtx *c) { double x = stack_arg(c, 0), y = stack_arg(c, 1); c->st0 = (expr_); xrc_cdecl_ret(c); }

CI1(m_CIsin, sin(x))
CI1(m_CIcos, cos(x))
CI1(m_CItan, tan(x))
CI1(m_CIlog, log(x))
CI1(m_CIexp, exp(x))
CI1(m_CIacos, acos(x))
CI1(m_CIasin, asin(x))
CI2(m_CIpow, pow(x, y))
CI2(m_CIfmod, fmod(x, y))
ST1(m_sin, sin(x))
ST1(m_cos, cos(x))
ST1(m_tan, tan(x))
ST1(m_log, log(x))
ST1(m_exp, exp(x))
ST1(m_acos, acos(x))
ST1(m_asin, asin(x))
ST2(m_pow, pow(x, y))
ST2(m_fmod, fmod(x, y))
/* __libm_sse2_sin / cos: xmm0 -> xmm0 (as FF13's ovr_crt_math.c) */
static void XRC_CC m_sse2_sin(XCtx *c) { c->x[0].d[0] = sin(c->x[0].d[0]); xrc_cdecl_ret(c); }
static void XRC_CC m_sse2_cos(XCtx *c) { c->x[0].d[0] = cos(c->x[0].d[0]); xrc_cdecl_ret(c); }

static void XRC_CC m_ftol2(XCtx *c) {
	u64 v = xrc_i64(xrc_rint(FA0, 3));
	c->eax = (u32)v;
	c->edx = (u32)(v >> 32);
	xrc_cdecl_ret(c);
}
static void XRC_CC m_ftol2_sse(XCtx *c) {
	c->eax = cvt_trunc(FA0);
	xrc_cdecl_ret(c);
}
/* __set_statfp_raise: raises the x87 exception flags it is given; the guest's FP exception flags are not modelled */
static void XRC_CC m_raise_fpexc(XCtx *c) { xrc_cdecl_ret(c); }

const XrcManual xrc_manual_crt_math[] = {
	{0x00ceaf76u, m_sse2_sin, "__libm_sse2_sin"},
	{0x00ceb12eu, m_sse2_cos, "__libm_sse2_cos"},
	{0x00ceb6b0u, m_acos, "acos"},
	{0x00ceb6f0u, m_CIacos, "__CIacos"},
	{0x00ceb73fu, m_acos, "acos (x87 entry)"},
	{0x00ceca30u, m_fmod, "fmod"},
	{0x00ceca3au, m_CIfmod, "__CIfmod"},
	{0x00cea080u, m_ftol2_sse, "_ftol2_sse"},
	{0x00cea0b6u, m_ftol2, "_ftol2"},
	{0x00cee420u, m_asin, "asin"},
	{0x00cee460u, m_CIasin, "__CIasin"},
	{0x00cee4afu, m_asin, "asin (x87 entry)"},
	{0x00cef8c0u, m_pow, "pow"},
	{0x00cef900u, m_CIpow, "__CIpow"},
	{0x00cef954u, m_pow, "pow (x87 entry)"},
	{0x00cf29d0u, m_exp, "exp"},
	{0x00cf2a0cu, m_CIexp, "__CIexp"},
	{0x00cf2a47u, m_exp, "exp (x87 entry)"},
	{0x00cf2a60u, m_log, "log"},
	{0x00cf2aa0u, m_CIlog, "__CIlog"},
	{0x00cf2aefu, m_log, "log (x87 entry)"},
	{0x00cf2bb0u, m_cos, "cos"},
	{0x00cf2bf0u, m_CIcos, "__CIcos"},
	{0x00cf2c3fu, m_cos, "cos (x87 entry)"},
	{0x00cf2ce0u, m_sin, "sin"},
	{0x00cf2d20u, m_CIsin, "__CIsin"},
	{0x00cf2d6fu, m_sin, "sin (x87 entry)"},
	{0x00cfc820u, m_tan, "tan"},
	{0x00cfc860u, m_CItan, "__CItan"},
	{0x00cfc8afu, m_tan, "tan (x87 entry)"},
	{0x00d038c0u, m_raise_fpexc, "__set_statfp_raise"},
};
const unsigned xrc_manual_crt_math_n = sizeof xrc_manual_crt_math / sizeof xrc_manual_crt_math[0];
/* qsort (00ced4f0, VC9 libcmt): the translation, wrapped -- XRC_QSORT_STATS=1 tallies the comparators (calls, elements)
 * and logs the top ones every 10 s, to find the sorts worth a native path (FF13: ovr_crt_sort.c) */
#include <time.h>
static struct { u32 cmp, width; unsigned long long calls, elems; } qs_tally[64];
static int qs_n;
/* (from FF13's ovr_crt_sort.c) */
#include <stdlib.h>
#include <string.h>
/* ascending u32s: an LSD radix sort (4 passes of 8 bits; a pass whose byte is the same everywhere is skipped) -- no
 * comparator calls, linear in n */
static void sort_u32(u32 *v, u32 n) {
	static u32 *tmp;
	static u32 cap;
	static u32 cnt[4][256];
	u32 *src = v, *dst, i, b;
	if (n < 2) return;
	/* (the table is often in order already, from the frame before: one pass that stops at the first inversion) */
	for (i = 1; i < n && v[i - 1] <= v[i]; i++) {}
	if (i == n) return;
	if (n > cap) { free(tmp); tmp = (u32 *)malloc((size_t)n * 4); cap = n; }
	dst = tmp;
	/* the four byte histograms in one read of the array */
	memset(cnt, 0, sizeof cnt);
	for (i = 0; i < n; i++) {
		u32 x = v[i];
		cnt[0][x & 0xff]++; cnt[1][x >> 8 & 0xff]++; cnt[2][x >> 16 & 0xff]++; cnt[3][x >> 24]++;
	}
	for (b = 0; b < 4; b++) {
		u32 sum = 0, *t, *c = cnt[b], sh = b * 8;
		if (c[(v[0] >> sh) & 0xff] == n) continue; /* (all the same byte: already in order for this pass) */
		for (i = 0; i < 256; i++) { u32 k = c[i]; c[i] = sum; sum += k; }
		for (i = 0; i < n; i++) { u32 x = src[i]; dst[c[(x >> sh) & 0xff]++] = x; }
		t = src; src = dst; dst = t;
	}
	if (src != v) memcpy(v, src, (size_t)n * 4);
}
static void XRC_CC m_qsort(XCtx *c) {
	static XFn orig;
	static int stats = -1;
	if (!orig) orig = xrc_translation_of(0x00ced4f0u);
	/* 00c32010: an unsigned compare of two u32s -- the ~32k-entry table the game sorts every frame (FF13: 00ec4440, the
	 * same sort): a total order whose equal elements are identical, so the radix sort gives the CRT's very array */
	if (M32(c->esp + 16) == 0x00c32010u && M32(c->esp + 12) == 4 && M32(c->esp + 8) < 0x10000000u) {
		sort_u32((u32 *)(xrc_mem + M32(c->esp + 4)), M32(c->esp + 8));
		xrc_cdecl_ret(c);
		return;
	}
	if (stats < 0) stats = xrc_tool_env("XRC_QSORT_STATS") != 0;
	if (stats) {
		u32 num = M32(c->esp + 8), width = M32(c->esp + 12), cmp = M32(c->esp + 16);
		static time_t last;
		int i;
		for (i = 0; i < qs_n && (qs_tally[i].cmp != cmp || qs_tally[i].width != width); i++) {}
		if (i == qs_n && qs_n < 64) { qs_tally[i].cmp = cmp; qs_tally[i].width = width; qs_n++; }
		if (i < 64) { qs_tally[i].calls++; qs_tally[i].elems += num; }
		if (time(0) - last >= 10) {
			last = time(0);
			for (i = 0; i < qs_n; i++)
				if (qs_tally[i].elems > 1000) fprintf(stderr, "xrc: qsort cmp %08x width %u: %llu sorts, %llu elements\n", qs_tally[i].cmp, qs_tally[i].width, qs_tally[i].calls, qs_tally[i].elems);
		}
	}
	orig(c);
}
const XrcManual xrc_manual_crt_sort[] = {
	{0x00ced4f0u, m_qsort, "qsort"},
};
const unsigned xrc_manual_crt_sort_n = sizeof xrc_manual_crt_sort / sizeof xrc_manual_crt_sort[0];
/* game: d4f000 (the MSSMIXER section: Miles' CPU check, pushfd / cpuid / push ds): the features it reports, bit 0
 * MMX, 1 3DNow!, 2 SSE, 3 SSE2 */
static void XRC_CC m_mss_cpu(XCtx *c) { c->eax = 0xd; xrc_cdecl_ret(c); }
/* game: the frame pacer (as FF13's, ovr_game.c there). A 1 ms timeSetEvent callback (cd7270: ReleaseSemaphore) wakes
 * the pacer thread (cd72f0), which calls the tick c027f0 (thiscall; the object at [05167208]): it counts fixed ticks of
 * 1/[this] s ([this] = 59.94) from [this + 0x48] (QPC) and, when [this + 0x3c] ticks are down and the main thread
 * waits (c027b0: [this + 0x40] == -1, then the event [this + 0x30]), releases it -- inlined here (c028d3): a time
 * stamp (us) into the ring [this + 8 + 8 * i] (i = [this + 0x28], 4 entries, spin lock [this + 0x2c]), [this + 0x34] =
 * 1 ("released"), SetEvent, then [this + 0x3c] = (int)([this] / [this + 4] + 1e-4) ticks for the next ([this + 4]: the
 * target rate). So frames snap to whole 1/59.94 s ticks: one of 20 ms takes 33.
 * XRC_FRAME_LIMIT=60 (or 30; build define -DXRC_FRAME_LIMIT, or the variable): the release once 1/limit s (or the
 * target's period, if longer) has passed since the last one, keeping the cadence while frames are on time, else at
 * once. 0: the game's own tick. */
static int frame_limit = -1;
static void pacer_release(XCtx *c, u32 s) {
	static u32 set_event;
	u32 i, arg;
	float a, b;
	unsigned long long us;
	if (!set_event) set_event = M32(0x00d500dcu); /* (the IAT: SetEvent) */
	while (__atomic_exchange_n((u32 *)(xrc_mem + s + 0x2c), 1u, __ATOMIC_ACQ_REL)) {}
	us = xrc_qpc() / 10; /* (QueryPerformanceFrequency is 10 MHz here: 100 ns units) */
	i = M32(s + 0x28) & 3;
	M32(s + 8 + i * 8) = (u32)us; M32(s + 12 + i * 8) = (u32)(us >> 32);
	M32(s + 0x28) = (i + 1) & 3;
	__atomic_store_n((u32 *)(xrc_mem + s + 0x2c), 0u, __ATOMIC_RELEASE);
	__atomic_store_n((u32 *)(xrc_mem + s + 0x34), 1u, __ATOMIC_RELEASE);
	arg = M32(s + 0x30);
	{ extern u32 xrc_limit_handle; xrc_limit_handle = arg; } /* (hle_kernel32_io.c: the main thread's wait on it is the limiter's) */
	xrc_call_guest(c, set_event, 1, &arg);
	memcpy(&a, xrc_mem + s, 4); memcpy(&b, xrc_mem + s + 4, 4);
	M32(s + 0x3c) = b != 0.0f ? (u32)(int)(a / b + 9.9999997e-5f) : 1u;
	M32(s + 0x40) = 0;
}
/* The launcher's FPS (2026-11-30). XRC_FPS=N (61..360) or XRC_FPS=vsync / max (the display's refresh rate when it is
 * over 61 Hz, else 60) in a 60 build: frames released at N a second, and the logic's step 1/N s (m_frame_step; the
 * engine's clocks are variable-step: its systems read the step, as FF13's). Unset or 60 or less: the build's limit.
 * The game's own target ([pacer + 4], set by each game state through c02610: 59.94 in the field and in battle, but
 * 29.97 at the start and in some screens -- the bestiary, the scan's datalog) no longer slows the frames to it: every
 * screen at the launcher's rate (the logic still steps by real time there). XRC_GAME_RATE=1: as the game asks. */
static int fps_mode = -1; /* XRC_FPS: 0 the build's limit, -2 the display's rate, else N */
static int keep_game_rate = -1;
static int alba_rate(void) {
	extern int xrc_display_hz;
	if (fps_mode == -1) {
		const char *e = xrc_getenv("XRC_FPS");
		int n = e ? atoi(e) : 0;
		fps_mode = 0;
		if (e && (!strcmp(e, "vsync") || !strcmp(e, "max"))) fps_mode = -2;
		else if (n > 61) fps_mode = n > 360 ? 360 : n;
		static int said = -3;
		if (fps_mode && frame_limit == 60 && fps_mode != said) xrc_log("xrc: frame rate: over 60 -- %s (the logic steps 1/rate s a frame)\n", fps_mode == -2 ? "the display's refresh rate" : e);
		said = fps_mode;
	}
	if (!fps_mode || frame_limit != 60) return frame_limit;
	if (fps_mode == -2) return xrc_display_hz > 61 ? (xrc_display_hz > 360 ? 360 : xrc_display_hz) : 60;
	return fps_mode;
}
/* the game's target rate, as it asks it ([pacer + 4]): kept only with XRC_GAME_RATE=1 (logged when it changes) */
static int game_rate_kept(float fps) {
	static float said = -1.0f;
	if (keep_game_rate < 0) { const char *e = xrc_getenv("XRC_GAME_RATE"); keep_game_rate = e && atoi(e) > 0; }
	if (fps != said) {
		said = fps;
		xrc_log("xrc: frame rate: the game asks %.2f fps here -- %s %d\n", fps, keep_game_rate ? "kept (XRC_GAME_RATE=1), not" : "the launcher's rate instead:", alba_rate());
	}
	return keep_game_rate;
}
/* Vsync pacing (2026-12-02, as FF13's ovr_game.c vsync_pace): when the display alone paces the frames -- the swap chain
 * presents with FIFO (each frame waits for its vertical blank) and keeps one frame queued at most (present wait, or 3
 * images at most: vk_d3d9.c xrc_vk_vsync), into a window shown, at a refresh rate within 1 Hz of the frame rate
 * (alba_rate: the launcher's FPS; Uncapped (VSync) = the display's) -- the pacer holds nothing: a frame waiting is
 * released at once and the present's vsync sets the pace. The game's clock goes by the vertical blanks then: each
 * frame's step whole refreshes of 1 / the display's rate (m_frame_step). Frames that present nothing (loading) still
 * get the limiter's period, and frames coming faster than the rate x 1.1 for 5 s (a driver's "vertical sync: off")
 * hand the pacing back to the limiter until a new swap chain or the window shown again. Otherwise (no FIFO, a 30 limit,
 * the display at another rate, XRC_GAME_RATE=1 with the game asking less, XRC_VSYNC_PACE=0) the limiter as before. */
static int vs_on;  /* vsync pacing now (vsync_paces decides it at each release check) */
static int vs_hz;  /* the display's rate it paces at (the clock's refresh period: m_frame_step) */
static int vs_off; /* vsync found not pacing (vsync_check): until a new swap chain or the window shown again */
static int vsync_paces(unsigned long long period, int rate) {
	extern unsigned xrc_swap_gen, xrc_swap_shown;
	extern int xrc_vk_vsync, xrc_display_hz;
	static int env = -1, why_was = -1;
	static unsigned seen_gen = ~0u, seen_shown = ~0u;
	int why = 0;
	if (env < 0) { const char *e = xrc_getenv("XRC_VSYNC_PACE"); env = !(e && e[0] == '0'); }
	if (seen_gen != xrc_swap_gen || seen_shown != xrc_swap_shown) { seen_gen = xrc_swap_gen; seen_shown = xrc_swap_shown; vs_off = 0; }
	if (!env) why = 1;
	else if (rate < 58) why = 2;
	else if (!xrc_vk_vsync) why = 3;
	else if (xrc_display_hz < rate - 1 || xrc_display_hz > rate + 1) why = 4;
	else if (period > 10000000ull / (unsigned long long)(rate - 2)) why = 5;
	else if (vs_off) why = 6;
	if (why != why_was) {
		why_was = why;
		if (!why) { extern int xrc_vk_present_wait; xrc_log("xrc: frame limiter: not holding frames -- the display's vsync paces them, the game's clock by its refreshes (FIFO, %s, %d Hz)\n", xrc_vk_present_wait ? "present wait" : "3 swap chain images", xrc_display_hz); }
		else xrc_log("xrc: frame limiter: on (%s)\n", why == 1 ? "XRC_VSYNC_PACE=0" : why == 2 ? "a 30 fps limit" :
		             why == 3 ? "no FIFO present with one frame queued at most, or the window not shown" : why == 4 ? "the display not at the frame rate" :
		             why == 5 ? "the game's own rate kept, under the frame rate" : "vsync not pacing the frames");
	}
	vs_on = !why;
	vs_hz = xrc_display_hz;
	return vs_on;
}
/* at each release while vsync pacing: frames presented faster than the rate x 1.1 over 5 s -- vsync is not pacing them */
static void vsync_check(unsigned long long now, int rate) {
	static unsigned long long win_at, win_n;
	if (!win_at) { win_at = now; win_n = 0; return; }
	win_n++;
	if (now - win_at >= 50000000ull) {
		double fps = (double)win_n * 1e7 / (double)(now - win_at);
		win_at = 0;
		if (fps > (double)rate * 1.1) {
			xrc_log("xrc: frame limiter: %.0f fps with vsync -- it is not pacing the frames (a driver setting?): the limiter\n", fps);
			vs_off = 1;
		}
	}
}
/* The display's grid (2026-12-05, AlbaRecomp #10; Windows: vblank.c xrc_vblank_grid, DWM's exact refresh): when a frame
 * every k refreshes (k 1..4) is the frame rate within 3%, each frame is released at a vertical blank of it -- the first
 * one at least k - 1/2 refreshes after the last release (the 1 ms tick: within a millisecond of it) -- and the logic
 * steps k refreshes a frame (m_frame_step: grid_per). One frame a refresh on the display's own clock, whatever the
 * driver blocks on: NVIDIA's acquire does not wait, so the release-at-once vsync pacing ran ahead until a fence of two
 * frames back held it, in bursts (33, 8, 8 ms frames at an average 60 fps: #10's v12 log), and its present wait came
 * back a refresh late now and then (v11's regular spikes); the display's 59.94 Hz was SDL's 59, the logic 1.6% fast.
 * Off: XRC_VBLANK_GRID=0 (or XRC_VSYNC_PACE=0), XRC_BENCH runs, the window on another display than DWM's clock (its
 * rate not SDL's), no fit (60 fps at 144 Hz) -- then vsync_paces / the limiter as before. */
int xrc_vblank_grid(unsigned long long now, unsigned long long *vb, double *period); /* (vblank.c) */
int xrc_bench_on(void);
static double grid_per; /* (the logic's step on the grid: k refreshes, 100 ns; 0: not on it) */
static int grid_fit(unsigned long long now, double fps, unsigned long long *vb, double *per) {
	extern int xrc_display_hz;
	static int env = -1, said = -1;
	double hz;
	int k = 0;
	if (env < 0) { const char *e = xrc_getenv("XRC_VSYNC_PACE"); env = !(e && e[0] == '0'); }
	if (env && !xrc_bench_on() && fps >= 20.0 && xrc_vblank_grid(now, vb, per)) {
		hz = 1e7 / *per;
		k = (int)floor(hz / fps + 0.5);
		if (xrc_display_hz > 0 && fabs(hz - (double)xrc_display_hz) > 1.5) k = 0; /* (the window on another display) */
		if (k < 1 || k > 4 || fabs(hz / k - fps) > 0.03 * fps) k = 0;
	}
	if (k != said) {
		said = k;
		if (k) xrc_log("xrc: frame limiter: on the display's vertical blanks (%.3f Hz, DWM): a frame every %d\n", 1e7 / *per, k);
		else xrc_log("xrc: frame limiter: not on the display's vertical blanks\n");
	}
	return k;
}
/* (tools: XRC_PACE_STATS=1 -- every 600 releases, their intervals against the frame period: how many came within a
 * quarter of 1, 2, 3+ periods or under 3/4 of one (bursts), and the mean distance from a whole number of periods) */
static void pace_stat(unsigned long long now, double fp) {
#ifndef XRC_NO_TOOLS
	static int on = -1;
	static unsigned long long last;
	static unsigned n, h[4];
	static double dev;
	if (on < 0) on = xrc_tool_env("XRC_PACE_STATS") != 0;
	if (!on || fp <= 0) return;
	if (last && now > last) {
		double r = (double)(now - last) / fp, w = floor(r + 0.5);
		h[r < 0.75 ? 0 : r < 1.25 ? 1 : r < 2.25 ? 2 : 3]++;
		dev += fabs(r - w) * fp / 1e4;
		if (++n == 600) {
			xrc_log("xrc: pace: 600 releases (period %.3f ms): %u short, %u at 1, %u at 2, %u at 3+; %.3f ms off a whole period on average\n",
			        fp / 1e4, h[0], h[1], h[2], h[3], dev / n);
			n = 0; h[0] = h[1] = h[2] = h[3] = 0; dev = 0;
		}
	}
	last = now;
#else
	(void)now; (void)fp;
#endif
}
/* the release when due (the game's guest code runs under the GIL: the tick thread and the main thread one at a time) */
static void pacer_try(XCtx *c, u32 s) {
	static unsigned long long last_rel;
	static unsigned long long unlock_at = 1; /* (1: not read yet; 0: never) */
	if (unlock_at == 1) {
		const char *e = xrc_tool_env("XRC_UNLOCKED");
		unlock_at = e ? xrc_now_us() + (unsigned long long)(atof(e) * 1e6) + 2 : 0;
	}
	if (M32(s + 0x40) == 0xffffffffu) {
		int rate = alba_rate();
		unsigned long long period = 10000000ull / (unsigned)rate, now = xrc_qpc(), due;
		float fps;
		memcpy(&fps, xrc_mem + s + 4, 4);
		if (fps >= 1.0f && fps <= 1000.0f && (unsigned long long)(1e7 / fps) > period && game_rate_kept(fps)) period = (unsigned long long)(1e7 / fps);
		/* XRC_UNLOCKED=secs (tools builds; XRC_BENCH sets it): from secs on, no frame limit at all -- a benchmark of what a
		 * frame costs (as FF13's ovr_game.c) */
		if (unlock_at && xrc_now_us() >= unlock_at) period = 0;
		/* As WhiteRecomp (v0.0.18, ovr_game.c vsync_pace): when the display's vsync paces the frames (FIFO, present wait
		 * or 3 images, the window shown, the display at the rate) the limiter holds nothing -- a frame waiting is released
		 * at once and the present sets the pace (2026-12-05: the grid below had been taking precedence, and with the
		 * render thread there was no present wait at all: NVIDIA's frames came in bursts, #10). The grid's exact period,
		 * when Windows has it, still sets the game's clock then (m_frame_step: 59.94 Hz is not 59). The grid paces only
		 * when vsync does not */
		{
			unsigned long long vb = 0;
			double per = 0;
			int k = period ? grid_fit(now, 1e7 / (double)period, &vb, &per) : 0;
			grid_per = k ? per * k : 0;
			if (period && vsync_paces(period, rate)) { /* (vsync pacing: released at once -- unless nothing was presented since the last release) */
				static unsigned seen_pf;
				extern unsigned xrc_vk_vsync_frames;
				int presented = xrc_vk_vsync_frames != seen_pf;
				if (!presented && last_rel && now + 10000ull < last_rel + period) return;
				if (presented) { seen_pf = xrc_vk_vsync_frames; vsync_check(now, rate); }
				last_rel = now;
				pace_stat(now, (double)period);
				pacer_release(c, s);
				return;
			}
			if (k) {
				/* behind: a frame of the last 8 came later than its refresh (the game's own work over k periods -- CPU
				 * bound): no snapping to the next vertical blank then, a frame is released as soon as the game waits
				 * (half a period apart at least), as vsync pacing would: snapping a late frame's successor to the next
				 * blank holds the main thread for nothing (2026-12-05 A/B, a CPU-bound field: -2 fps). On time, the
				 * snapping keeps the frames on the display's refreshes */
				static int behind;
				unsigned long long due = now;
				vs_on = 0;
				if (last_rel && now >= last_rel) {
					double from = (double)last_rel + ((double)k - 0.5) * per;
					due = behind ? (unsigned long long)from : (unsigned long long)((double)vb + ceil((from - (double)vb) / per) * per);
				}
				if (now + 5000ull >= due) { /* (half a millisecond early at most: the 1 ms tick) */
					if (last_rel && now >= last_rel && (double)(now - last_rel) > (double)k * per + (per > 150000.0 ? 0.1 * per : 15000.0)) behind = 8; /* (1.5 ms over at least: the 1 ms tick's lateness is not behind) */
					else if (behind) behind--;
					last_rel = now;
					pace_stat(now, grid_per);
					pacer_release(c, s);
				}
				return;
			}
		}
		due = last_rel + period;
		if (!last_rel || now + 10000ull >= due) { /* (within the 1 ms tick) */
			last_rel = !last_rel || now > due + 10000ull ? now : due;
			pace_stat(now, (double)period);
			pacer_release(c, s);
		}
	}
}
static void XRC_CC m_pacer_tick(XCtx *c) {
	static XFn orig;
	u32 s = c->ecx;
	{ /* (the in-game menu, xrc_menu.c, changed XRC_FPS: both read again) */
		static unsigned g;
		if (XRC_ENV_CHANGED(g) && frame_limit >= 0) { frame_limit = -1; fps_mode = -1; }
	}
	if (frame_limit < 0) {
		const char *e = xrc_getenv("XRC_FRAME_LIMIT"), *f = xrc_getenv("XRC_FPS");
#ifdef XRC_FRAME_LIMIT
		frame_limit = XRC_FRAME_LIMIT;
#else
		frame_limit = 0;
#endif
		if (e) frame_limit = atoi(e);
		if (f && *f && frame_limit) frame_limit = atoi(f) == 30 ? 30 : 60; /* (XRC_FPS, when there, over XRC_FRAME_LIMIT: 30, else the 60 limit -- over 60 is alba_rate's) */
		if (frame_limit < 0 || frame_limit > 1000) frame_limit = 0;
		fprintf(stderr, frame_limit ? "xrc: frame limiter: up to %d fps, not snapped to the game's 1/60 s ticks\n" : "xrc: frame limiter: the game's own (%d)\n", frame_limit);
	}
	if (!frame_limit) {
		if (!orig) orig = xrc_translation_of(0x00c027f0u);
		orig(c);
		return;
	}
	pacer_try(c, s);
	xrc_cdecl_ret(c);
}
int alba_boost_frame(void); /* (ovr_alba_boost.c: the game speed, hundredths) */
/* The launcher's / the F1 menu's Music, Sound Effects and Voices volumes (2026-12-01; hle_xaudio2.c xrc_cat_volume). XIII-2
 * has no category submixes as FF13 has (its XAudio2 graph: one 6ch mix and two effect stages); its sound engine keeps
 * each category's volume as the product of 9 layers instead: the manager [051512a8] (made by 00918020; +0x58: 8
 * categories x 9 floats), set by 00918100(layer, category, volume 0..1, fade s) -- the debug shell's "snd busvol" --,
 * which puts the product into the driver (vtable 0226984c slot 1, 0092de60: the bus's volume). Categories as FF13's:
 * 1 MUSIC, 2 SE, 3 VOICE, 4 SYSTEM, 5 ENV, 6 FOOT_STEP, 7 MENU (0 MASTER: all). The game's own calls use layers 0-4, 6-8;
 * layer 5 is ours: set once the manager exists, and again whenever an option changed (XRC_ENV_CHANGED). Main thread,
 * once a frame (m_frame_step); 00917c80 takes the manager's lock itself. */
float xrc_cat_volume(int which); /* (hle_xaudio2.c: 0 music, 1 sound effects, 2 voices; amplitude) */
static void alba_bus_volumes(XCtx *c) {
	static unsigned g;
	static int done;
	int ch = XRC_ENV_CHANGED(g), cat;
	if (!M32(0x051512a8u) || (done && !ch)) return;
	done = 1;
	for (cat = 1; cat <= 7; cat++) {
		float v = xrc_cat_volume(cat == 1 ? 0 : cat == 3 ? 2 : 1), z = 0.0f;
		u32 a[4];
		a[0] = 5; a[1] = (u32)cat; memcpy(&a[2], &v, 4); memcpy(&a[3], &z, 4);
		{ u32 ecx = c->ecx, edx = c->edx, eax = c->eax; xrc_call_guest(c, 0x00918100u, 4, a); c->ecx = ecx; c->edx = edx; c->eax = eax; }
	}
}
/* the logic's step x the Boosters' game speed (hundredths, 1x..8x by 0.25x): the remainder carried to the next frame */
static u32 spd_step(u32 v, u32 speed) {
	static long long carry;
	long long t;
	u32 r;
	if (speed == 100) { carry = 0; return v; }
	t = (long long)v * speed + carry;
	r = (u32)(t / 100);
	carry = t - (long long)r * 100;
	return r;
}
/* c02660 (thiscall, the pacer; arg: u32 *out): the frame's step for the game's logic, in 1/300000 s -- the last two ring
 * stamps' difference (us; <= 0 or >= 1 s: the target's period) rounded to whole ticks of 300000 / [this] (5005: 1/59.94
 * s). With the game's pacer every frame is whole ticks anyway. With XRC_FRAME_LIMIT a frame of 20 ms stepped 1 tick
 * (16.7 ms): the game ran at ~80% speed. Here the rounding's remainder is carried to the next frame -- still whole
 * ticks each (as the engine expects), real time on average. (Once per frame: the same ring entry, the same answer.) */
extern volatile int xrc_recap_skip_req; /* (Skip Recaps, below) */
static void cut_recap_skip(XCtx *c);
static void XRC_CC m_frame_step(XCtx *c) {
	static XFn orig;
	static long long carry;
	static u32 seen_i = ~0u, seen_out, seen_scaled;
	u32 s = c->ecx, out = M32(c->esp + 4), i, i1, i2;
	long long dt, units, tick, total, n;
	float rate, tr;
	u32 speed = (u32)alba_boost_frame(); /* (the Boosters, once a frame: their keys; F1 the logic's speed -- ovr_alba_boost.c) */
	if (xrc_recap_skip_req) { u32 e = c->ecx; cut_recap_skip(c); c->ecx = e; } /* (Skip Recaps: before the translation -- guest calls only then) */
	alba_bus_volumes(c);
	{ /* XRC_QUICK_ENCOUNT=1 (tools, tests): the game's own debug "Quick Auto Encount" (its debug menu's flag, the field
	   * manager [02523a8c] +0x1b784): 0060fce0's encounter timer due at once -- a random encounter's monsters (and the
	   * Mog Clock) spawn as soon as the field allows, again after each one is fought, fled or gone */
		static int qe = -1;
		u32 fm;
		if (qe < 0) { const char *v = xrc_tool_env("XRC_QUICK_ENCOUNT"); qe = v && atoi(v) > 0; if (qe) xrc_log("xrc: XRC_QUICK_ENCOUNT: random encounters at once (the debug flag)\n"); }
		if (qe && (fm = M32(0x02523a8cu)) >= 0x10000u && fm < 0xfff00000u) M32(fm + 0x1b784u) = 1u;
		{ /* XRC_ENC_LOG=1 (tools): the encounter state's changes (0060fce0's [[fm+0x1b770]+0x34c]; 4 = the monsters spawned) */
			static int el = -1; static u32 was = 0xffffffffu;
			u32 st, e;
			if (el < 0) el = xrc_tool_env("XRC_ENC_LOG") != 0;
			if (el && (fm = M32(0x02523a8cu)) >= 0x10000u && fm < 0xfff00000u && (e = M32(fm + 0x1b770u)) >= 0x10000u && e < 0xfff00000u &&
			    (st = M32(e + 0x34cu)) != was) {
				xrc_log("xrc: encounter: state %u -> %u at %llu us\n", was, st, (unsigned long long)xrc_now_us());
				was = st;
			}
		}
	}
	if (frame_limit <= 0) {
		if (!orig) orig = xrc_translation_of(0x00c02660u);
		orig(c);
		M32(out) = spd_step(M32(out), speed);
		return;
	}
	while (__atomic_exchange_n((u32 *)(xrc_mem + s + 0x2c), 1u, __ATOMIC_ACQ_REL)) {}
	i = M32(s + 0x28);
	i1 = (i - 1) & 3; i2 = (i - 2) & 3;
	dt = (long long)(int)(M32(s + 8 + i1 * 8) - M32(s + 8 + i2 * 8));
	__atomic_store_n((u32 *)(xrc_mem + s + 0x2c), 0u, __ATOMIC_RELEASE);
	if (i == seen_i) { M32(out) = seen_scaled; c->eax = out; xrc_stdcall_ret(c, 1); return; }
	memcpy(&tr, xrc_mem + s + 4, 4); memcpy(&rate, xrc_mem + s, 4);
	if (dt <= 0 || dt >= 1000000) dt = tr != 0.0f ? (long long)(1e6f / tr) : 16683;
	tick = rate != 0.0f ? (long long)(300000.0f / rate) : 5005;
	if (tick <= 0) tick = 5005;
	{ int r = alba_rate(); if (r > 61) tick = (300000 + r / 2) / r; } /* (over 60: whole ticks of 1/rate s -- 2500 at 120) */
	if (vs_on && vs_hz >= 30) tick = (300000 + vs_hz / 2) / vs_hz; /* (vsync pacing: the clock in whole refreshes of the display -- 5000 at 60 Hz) */
	if (grid_per > 0) tick = (long long)(grid_per * 0.03 + 0.5); /* (on the display's grid: k of its exact refreshes -- 5005 at 59.94 Hz) */
	units = dt * 300000 / 1000000;
	total = units + carry;
	n = (total + tick / 2) / tick;
	if (n < 1) n = 1;
	carry = total - n * tick;
	if (carry > tick) carry = tick; /* (a hitch is not paid back over the frames after) */
	if (carry < -tick) carry = -tick;
	seen_i = i; seen_out = (u32)(n * tick);
	{ /* (XRC_STEP_LOG=1: the logic's time against real time, every 600 frames) */
		static int lg = -1; static long long su, sd, s0; static int sn;
		if (lg < 0) lg = getenv("XRC_STEP_LOG") != 0;
		if (lg) { su += n * tick; sd += dt; s0 += (units + tick / 2) / tick * tick; if (++sn == 600) { fprintf(stderr, "xrc: frame step: logic %.2f s in %.2f s real (%.1f%%; the game's rounding alone %.1f%%)\n", (double)su / 300000.0, (double)sd / 1e6, 100.0 * (double)su / 300000.0 / ((double)sd / 1e6), 100.0 * (double)s0 / 300000.0 / ((double)sd / 1e6)); su = sd = s0 = 0; sn = 0; } }
	}
	M32(out) = seen_scaled = spd_step(seen_out, speed);
	c->eax = out; /* (returns the pointer: the callers read the step through it) */
	xrc_stdcall_ret(c, 1);
}
/* ---- Lip sync over 60 fps (2026-12-15; FF13's fps_face, 00ba7580 there). The facial animation (the same "white" engine
 * code as XIII's): 9c08e0 (thiscall (step *), ret 4: per character and update, its lip-sync timeline [+0x198] -- which
 * goes by dt, the step in 1/30 s frames, 0.5005 at 60 fps -- picks the mouth shape and its transition speed (byte
 * [+0x10]: 0x33 / 0x19, or 1/key length clamped to 0.2..0.4, x 255); 9c0740 -> 9c1f10 (dt) hands each channel's shape,
 * weight and speed to its joints: 9c1980 (thiscall (shape, weight, speed, dt, tmax), ret 0x14) -> 9c1710 (thiscall (T *,
 * R *, S *, float speed, float dt, float tmax), ret 0x18): t [+0x3c] += speed per UPDATE, dt passed but never read.
 * So at 120 fps a mouth changed shape twice as fast as at 60, at 144 2.4x, at 240 4x -- a transition of 3 frames at 60
 * (50 ms: speed 0.4) in 25 ms at 120: the mouths snapped between shapes. Measured (XRC_FACE_LOG): the dt handed to
 * 9c1710 is NOT the frame's step -- 0.5 (1/60 s) at 120 fps too -- so over 60 fps the speed is scaled by 60 / the
 * rate (alba_rate: the launcher's, which sets the 1/rate logic step): the 60 fps transition times in game time at any
 * rate (at 60 and 30 nothing changes). The gaze smoothing in 9c08e0 ([+0x130] / [+0x138] = x 0.8 + target [+0x134] /
 * [+0x13c] x 0.2 an update, copied to [+0x11c] / [+0x120]) gets 0.8 ^ (60 / rate) over 60 too. XRC_FPS_FACE=0: off
 * (live); XRC_FACE_LOG=1 (tools): the blends' lengths in updates and game ms. */
static int face_on(void) {
	static int on = -1;
	static unsigned g;
	if (on < 0 || XRC_ENV_CHANGED(g)) { const char *v = xrc_getenv("XRC_FPS_FACE"); on = !(v && *v == '0'); }
	return on && alba_rate() > 61;
}
static void XRC_CC m_face_blend(XCtx *c) {
	static XFn orig;
	float speed, dt;
	if (!orig) orig = xrc_translation_of(0x009c1710u);
	if (face_on()) {
		memcpy(&speed, xrc_mem + c->esp + 0x10, 4);
		memcpy(&dt, xrc_mem + c->esp + 0x14, 4);
		(void)dt;
		speed *= 60.0f / (float)alba_rate();
		memcpy(xrc_mem + c->esp + 0x10, &speed, 4);
	}
#ifndef XRC_NO_TOOLS
	{ /* XRC_FACE_LOG=1 (tools, tests): how long a joint's blend takes from its start (t [+0x3c] back at 0) to its end
	   * (t at tmax), in updates and in game ms at the rate -- 60 and over 60 fps should match with the fix */
		static int lg = -1; static u32 jt[256], jn[256]; static double sum_ms, n_done, sum_up; static unsigned calls, last_rep;
		if (lg < 0) lg = xrc_tool_env("XRC_FACE_LOG") ? atoi(xrc_tool_env("XRC_FACE_LOG")) : 0;
		if (lg && c->ecx >= 0x10000u) {
			float t0, t1, tmax, sp, d; u32 jp = c->ecx, h = (jp >> 4) & 255u;
			memcpy(&t0, xrc_mem + jp + 0x3c, 4);
			memcpy(&sp, xrc_mem + c->esp + 0x10, 4); memcpy(&d, xrc_mem + c->esp + 0x14, 4); memcpy(&tmax, xrc_mem + c->esp + 0x18, 4);
			orig(c);
			memcpy(&t1, xrc_mem + jp + 0x3c, 4);
			calls++;
			if (lg > 1 && (calls % 997u) == 1u)
				xrc_log("xrc: face: joint %08x speed %.4f dt %.4f tmax %.4f t %.4f -> %.4f\n", jp, (double)sp, (double)d, (double)tmax, (double)t0, (double)t1);
			if (sp > 0.0f && t0 <= 0.0f && t1 > 0.0f) { jt[h] = jp; jn[h] = 1; if (t1 >= tmax) { sum_up += 1; sum_ms += 1000.0 / alba_rate(); n_done++; jn[h] = 0; } }
			else if (jt[h] == jp && jn[h]) {
				jn[h]++;
				if (t1 >= tmax && t0 < tmax) { sum_up += jn[h]; sum_ms += jn[h] * 1000.0 / alba_rate(); n_done++; jn[h] = 0; }
			}
			if (calls - last_rep >= 20000u && n_done > 0) {
				xrc_log("xrc: face: %.0f blends ended: %.1f updates, %.1f game ms each on average (rate %d, the fix %s)\n", n_done, sum_up / n_done, sum_ms / n_done, alba_rate(), face_on() ? "on" : "off");
				last_rep = calls; sum_ms = sum_up = n_done = 0;
			}
			return;
		}
	}
#endif
	orig(c);
}
static void XRC_CC m_face_update(XCtx *c) {
	static XFn orig;
	u32 o = c->ecx, sp = M32(c->esp + 4);
	float g0 = 0, g1 = 0, t0 = 0, t1 = 0, dt = 0;
	int on = face_on() && o >= 0x10000u && sp >= 0x10000u;
	if (!orig) orig = xrc_translation_of(0x009c08e0u);
	if (on) {
		dt = 60.0f / (float)alba_rate();
		memcpy(&g0, xrc_mem + o + 0x130, 4); memcpy(&t0, xrc_mem + o + 0x134, 4);
		memcpy(&g1, xrc_mem + o + 0x138, 4); memcpy(&t1, xrc_mem + o + 0x13c, 4);
	}
	orig(c);
	if (on && dt > 0.0f && dt < 30.0f) { /* (only when it smoothed this update: the values its own x 0.8 + x 0.2 give) */
		volatile float k8 = 0.8f, k2 = 0.2f;
		float n0, n1, e0 = t0 * k2 + g0 * k8, e1 = t1 * k2 + g1 * k8;
		memcpy(&n0, xrc_mem + o + 0x130, 4); memcpy(&n1, xrc_mem + o + 0x138, 4);
		if (n0 == e0 && n1 == e1) {
			float a = powf(0.8f, dt);
			n0 = g0 * a + t0 * (1.0f - a); n1 = g1 * a + t1 * (1.0f - a);
			memcpy(xrc_mem + o + 0x130, &n0, 4); memcpy(xrc_mem + o + 0x11c, &n0, 4);
			memcpy(xrc_mem + o + 0x138, &n1, 4); memcpy(xrc_mem + o + 0x120, &n1, 4);
		}
	}
}
/* c027b0 (thiscall, the pacer): the main thread's frame wait -- c1f2d0 (this), c1af30 (this = 0516b400), c1cd10, then
 * [this + 0x40] = -1 ("waiting"), the idle callback [this + 0x38] (loading work while not released), the wait on the
 * event [this + 0x30], [this + 0x34] = 0. With XRC_FRAME_LIMIT a frame already due is released here, after the idle
 * callback, instead of at the pacer's next 1 ms tick. */
void alba_uw_frame(void); /* (ovr_alba_wide.c) */
static void XRC_CC m_frame_wait(XCtx *c) {
	static XFn orig;
	static u32 wait_fn;
	u32 s = c->ecx, cb, args[2];
	alba_uw_frame(); /* (the display mode while a movie is open, the cameras' default aspect: ovr_alba_wide.c) */
	if (frame_limit <= 0) {
		if (!orig) orig = xrc_translation_of(0x00c027b0u);
		orig(c);
		return;
	}
	if (!wait_fn) wait_fn = M32(0x00d500e8u); /* (the IAT: WaitForSingleObject) */
	c->ecx = s; xrc_call_guest(c, 0x00c1f2d0u, 0, 0);
	c->ecx = 0x0516b400u; xrc_call_guest(c, 0x00c1af30u, 0, 0);
	xrc_call_guest(c, 0x00c1cd10u, 0, 0);
	M32(s + 0x40) = 0xffffffffu;
	cb = M32(s + 0x38);
	if (cb) { c->ecx = s; xrc_call_guest(c, cb, 0, 0); }
	pacer_try(c, s);
	args[0] = M32(s + 0x30); args[1] = 0xffffffffu;
	xrc_call_guest(c, wait_fn, 2, args);
	__atomic_store_n((u32 *)(xrc_mem + s + 0x34), 0u, __ATOMIC_RELEASE);
	xrc_cdecl_ret(c);
}
/* ---- Skip Recaps (Alba #24, XRC_SKIP_RECAP=1): "The story so far..." after a load is a cut scene -- a Bink movie
 * (blanked by hle_bink.c recap_skip) under the narration, which the scheduler blocks skipping for. 947ac0 (cdecl: cmd,
 * cut scene) runs the cut-scene scheduler's commands (0 PLAY, 1 QUIT, 2 SKIP, 3 END, 8 SKIP BLOCK; posted by 947f40 ..
 * 948010). hle_bink.c asks (xrc_recap_skip_req) when the recap's movie opens: the cut scene last PLAYed is skipped at the
 * next frame step, as 947fe0 (thiscall: its Skip) would -- +0xb8 |= 0x100, the SKIP command -- but run at once, past the
 * narration's block. XRC_CUT_LOG=1 (tools): every command logged */
volatile int xrc_recap_skip_req;
static u32 cut_last_play;
static int cut_log = -1;
static void XRC_CC m_cut_cmd(XCtx *c) {
	static XFn orig;
	u32 cmd = M32(c->esp + 4), obj = M32(c->esp + 8);
	if (cut_log < 0) { const char *e = xrc_getenv("XRC_CUT_LOG"); cut_log = e && *e == '1'; }
	if (cut_log) xrc_log("xrc: cut scene %08x: command %u (+0x388 %08x, +0xb8 %08x, +0x378 %08x)\n", obj, cmd, obj ? M32(obj + 0x388) : 0, obj ? M32(obj + 0xb8) : 0, obj ? M32(obj + 0x378) : 0);
	if (cut_log && cmd == 0 && obj) { /* (its strings: in it, or one pointer away) */
		u32 k, a, n;
		char t[64];
		for (k = 0; k < 0x400; k += 4) {
			for (int lvl = 0; lvl < 2; lvl++) {
				a = lvl ? M32(obj + k) : obj + k;
				if (lvl && (a < 0x10000u || a > 0xfff00000u)) continue;
				for (n = 0; n < 63 && M8(a + n) >= 0x20 && M8(a + n) < 0x7f; n++) t[n] = (char)M8(a + n);
				t[n] = 0;
				if (n >= 5 && !M8(a + n)) xrc_log("xrc:   +%03x%s: %s\n", k, lvl ? " ->" : "", t);
			}
		}
	}
	if (cmd == 0) {
		cut_last_play = obj;
		if (obj && !memcmp(xrc_mem + obj + 0x50u, "ev_comn_35", 10)) { /* (the recap's cut scene: ev_comn_350 -- skipped as it starts, its title card too) */
			extern unsigned long long xrc_save_load_us; /* (hle_kernel32_io.c: a save's body read) */
			const char *e = xrc_getenv("XRC_SKIP_RECAP");
			unsigned long long t = e && *e == '1' ? __atomic_exchange_n(&xrc_save_load_us, 0ull, __ATOMIC_ACQ_REL) : 0; /* (taken: its movie not blanked again by hle_bink.c) */
			if (t && xrc_now_us() - t < 30000000ull) __atomic_store_n(&xrc_recap_skip_req, 1, __ATOMIC_RELEASE);
		}
	}
	else if ((cmd == 1 || cmd == 3) && obj == cut_last_play) cut_last_play = 0;
	if (!orig) orig = xrc_translation_of(0x00947ac0u);
	orig(c);
}
/* (Skip Recaps, its title -- Alba #24, 2026-12-13: the player's "the voice over 'FFXIII-2, The Story So Far' with the
 * subtitle still plays". After a load the event script (the VM at 00a04198; natives called from 00a04348, cdecl, the VM
 * context their one argument, its stack at +0x958: 8-byte slots, a u16 type then the value) runs
 *   9f6e40(4000, "sys_prev_ff13")   the narrator's line            -> a handle
 *   9fb9d0(4000, "$sys_prevff13")   the caption                    -> a handle
 *   9f0f90("ev_comn_350")           the recap's cut scene loaded    -> a handle
 *   9f4790(handle)                  polled each frame until the line is over (~4 s): pushes 1 when done
 * then plays ev_comn_350 (m_cut_cmd skips that). With the option on, right after a load: neither the line nor the
 * caption starts (each pops its two arguments and pushes handle 0), and the script's next wait on handle 0 is done at
 * once -- "Game Loaded", then the Historia Crux */
static int recap_title_skip; /* (1: the line and caption were not started -- the wait for them is done at once) */
static int recap_live(void) {
	/* (the option alone, 2026-12-15 -- #24 again: the narration still played for the reporter. It was skipped only within
	 * 30 s of the save's body read, and that clock runs while "Game Loaded" waits for the player's button and through a
	 * slow load: past it, the line played. Its key, sys_prev_ff13 / $sys_prevff13, is the after-load recap's alone -- the
	 * game's text has no other use of it -- so no time window is needed here. The recap's movie keeps its own: m_cut_cmd) */
	const char *e = xrc_getenv("XRC_SKIP_RECAP");
	return e && *e == '1';
}
static int scr_arg_is(XCtx *c, int slot, const char *s) { /* (the VM stack's slot 0 / 1 a string s) */
	u32 sp = M32(M32(c->esp + 4) + 0x958), a = M32(sp + 8u * (u32)slot + 4u);
	return (M32(sp + 8u * (u32)slot) & 0xffffu) == 5u && a > 0x10000u && a < 0xfff00000u && !strcmp((const char *)xrc_mem + a, s);
}
static void scr_ret(XCtx *c, int pop, u32 v) { /* (pop slots, push an integer: as the native would) */
	u32 ctx = M32(c->esp + 4), sp = M32(ctx + 0x958) + 8u * (u32)pop - 8u;
	M32(ctx + 0x958) = sp;
	M16(sp) = 1;
	M32(sp + 4) = v;
}
static void XRC_CC m_scr_voice(XCtx *c) {
	static XFn orig;
	if (scr_arg_is(c, 1, "sys_prev_ff13") && recap_live()) { xrc_log("xrc: Skip Recaps: its narrated title not played\n"); recap_title_skip = 1; scr_ret(c, 2, 0); xrc_cdecl_ret(c); return; }
	if (!orig) orig = xrc_translation_of(0x009f6e40u);
	orig(c);
}
static void XRC_CC m_scr_caption(XCtx *c) {
	static XFn orig;
	if (scr_arg_is(c, 1, "$sys_prevff13") && recap_live()) { recap_title_skip = 1; scr_ret(c, 2, 0); xrc_cdecl_ret(c); return; }
	if (!orig) orig = xrc_translation_of(0x009fb9d0u);
	orig(c);
}
static void XRC_CC m_scr_wait(XCtx *c) {
	static XFn orig;
	if (recap_title_skip && M32(M32(M32(c->esp + 4) + 0x958) + 4) == 0) { recap_title_skip = 0; scr_ret(c, 1, 1); xrc_cdecl_ret(c); return; }
	if (!orig) orig = xrc_translation_of(0x009f4790u);
	orig(c);
}
static void cut_recap_skip(XCtx *c) {
	u32 obj = cut_last_play, args[2];
	if (!__atomic_exchange_n(&xrc_recap_skip_req, 0, __ATOMIC_ACQ_REL)) return;
	if (!obj || !M32(obj + 0x378)) { xrc_log("xrc: Skip Recaps: no cut scene playing (the recap's movie only blanked)\n"); return; }
	xrc_log("xrc: Skip Recaps: the recap's cut scene %08x (%.12s) skipped\n", obj, (const char *)xrc_mem + obj + 0x50u);
	M32(obj + 0xb8) |= 0x100u;
	args[0] = 2; args[1] = obj;
	xrc_call_guest(c, 0x00947ac0u, 2, args);
}
void XRC_CC alba_m_gil_set(XCtx *c), alba_m_gil_add(XCtx *c), alba_m_cp_add(XCtx *c), alba_m_cp_add_all(XCtx *c), alba_m_cp_spend(XCtx *c), alba_m_damage(XCtx *c); /* (ovr_alba_boost.c) */
void XRC_CC alba_uw_root(XCtx *c), alba_uw_sprite(XCtx *c), alba_uw_glyph(XCtx *c), alba_uw_layout(XCtx *c), alba_uw_cursor(XCtx *c), alba_uw_fmv(XCtx *c), alba_uw_proj(XCtx *c), alba_uw_counter(XCtx *c), alba_uw_mmcam(XCtx *c), alba_uw_mmend(XCtx *c), alba_uw_lquad(XCtx *c), alba_uw_persp(XCtx *c), alba_uw_nine(XCtx *c); /* (ovr_alba_wide.c) */
const XrcManual xrc_manual_game[] = {
	{0x00d4f000u, m_mss_cpu, "MSS CPU features"},
	{0x00c027f0u, m_pacer_tick, "frame pacer tick (XRC_FRAME_LIMIT)"},
	{0x00c02660u, m_frame_step, "frame step (XRC_FRAME_LIMIT: remainder carried)"},
	{0x00c027b0u, m_frame_wait, "frame wait (XRC_FRAME_LIMIT: released at once if due)"},
	{0x009c1710u, m_face_blend, "a facial joint's blend (over 60 fps: by the step -- lip sync)"},
	{0x009c08e0u, m_face_update, "a face's lip sync / gaze update (over 60 fps: gaze smoothing by the step)"},
	{0x00947ac0u, m_cut_cmd, "the cut-scene scheduler's commands (Skip Recaps)"},
	{0x009f6e40u, m_scr_voice, "event script native: a narrated line (Skip Recaps: the recap's title)"},
	{0x009fb9d0u, m_scr_caption, "event script native: a caption (Skip Recaps: the recap's title)"},
	{0x009f4790u, m_scr_wait, "event script native: done yet? (Skip Recaps: the recap's title)"},
	{0x00987b40u, alba_m_gil_set, "gil set (Boosters: max gil, ovr_alba_boost.c)"},
	{0x00987b70u, alba_m_gil_add, "gil + delta (Boosters: max gil)"},
	{0x0098eb60u, alba_m_cp_add, "a character's CP + delta (Boosters: max CP)"},
	{0x0098ebc0u, alba_m_cp_add_all, "the party's CP + delta (Boosters: max CP)"},
	{0x0098ed10u, alba_m_cp_spend, "a character's CP - cost (Boosters: max CP)"},
	{0x004701c0u, alba_m_damage, "a hit's damage (Boosters: one-hit kills, invincible party)"},
	{0x00d4e680u, alba_uw_root, "aspect: a GUI root's parent matrix squeezed (patched 00778493: ovr_alba_wide.c)"},
	{0x00d4e690u, alba_uw_sprite, "aspect: a sprite's matrix (patched 008e6d2e)"},
	{0x00d4e6a0u, alba_uw_glyph, "aspect: text's matrix (patched 008eab80)"},
	{0x00d4e6b0u, alba_uw_layout, "aspect: the layout cache's matrix (patched 008dc10e)"},
	{0x00d4e6c0u, alba_uw_cursor, "aspect: the menu cursor's position (patched 0078da40)"},
	{0x00d4e6d0u, alba_uw_fmv, "aspect: the full-screen composite quad (patched 00c250d9)"},
	{0x00d4e6e0u, alba_uw_mmcam, "aspect: the minimap's viewport (patched 00890d1d)"},
	{0x00d4e6f0u, alba_uw_mmend, "aspect: the minimap's viewport back (patched 008910a9)"},
	{0x00d4e700u, alba_uw_lquad, "aspect: a layout panel's quad (patched 008dcd2d)"},
	{0x00669cd0u, alba_uw_proj, "aspect: a camera's perspective (Hor+ / Vert+)"},
	{0x008dfeb0u, alba_uw_nine, "aspect: a 9-piece panel's quads (cut at the canvas's edge)"},
	{0x00669f60u, alba_uw_persp, "aspect: a scene camera's perspective out (the Historia Crux at > 32:9)"},
	{0x008c19c0u, alba_uw_counter, "aspect: a counter widget's matrix"},
};
const unsigned xrc_manual_game_n = sizeof xrc_manual_game / sizeof xrc_manual_game[0];

/* the frame statistics the runtime reports (FF13's ovr_game.c has them with its frame pacer; XIII-2's pacer is not
 * replaced yet: the renderer's own numbers only) */
unsigned long long xrc_frame_wait_us;
unsigned xrc_swap_gen;
unsigned xrc_swap_shown;
unsigned long long xrc_acquire_wait_us;
double xrc_gpu_busy_ms_total;
double xrc_rt_work_ms;
double xrc_gpu_ms_total = -1;
