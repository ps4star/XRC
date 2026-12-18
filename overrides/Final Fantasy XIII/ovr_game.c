/* ovr_game.c - hand-written replacements for functions of the game itself (compile-time options).
 *
 * XRC_FRAME_LIMIT=30 or 60 (build with XRC_DEFS=-DXRC_FRAME_LIMIT=60): the frame limiter's rate, without its snapping.
 * The game paces its frames like a vsync. A 1 ms timeSetEvent callback runs its pacer (00e8d220, on its own thread),
 * which counts fixed 1/60 s ticks ([this] = 60.0) and lets the waiting main thread go only on a tick boundary, once
 * round([this] / [this + 4]) ticks (the game's target rate) have passed since the last frame: at a 60 target a frame
 * that needs 17 ms takes 33 (fps snaps to 60, 30, 20 ...). The release (00e8d3c0) puts a QueryPerformanceCounter time
 * stamp into the frame-time ring and ups the semaphore the main thread waits on in 00e8d460 (flag [this + 0x40] ==
 * -1 while it waits).
 * With XRC_FRAME_LIMIT the pacer releases the waiting main thread once 1/XRC_FRAME_LIMIT s (or the game's own target
 * period, if longer) has passed since the last release, keeping that cadence while frames are on time:
 *   30  a steady 30 fps (a frame up to 33 ms takes 33; a longer one is not stretched to 50)
 *   60  up to 60 fps (a 20 ms frame takes 20 ms, not 33)
 * Everything else (the waits, the threads, the ring) is the game's. (The engine steps its logic by the last frame
 * time rounded to whole 1/60 s ticks, 00e8d490: a frame time between multiples of 1/60 s steps the nearest one.)
 *
 * The idle work (all builds): the frame wait first runs an idle callback ([this + 0x38]: 0040e880), which builds
 * resources -- effect nodes (00428c20) and the ExResourceManager's queue (00ccb570: in "checker mode", one item after
 * another while 00404770 says go on) -- until the frame is due: 00e8d5a0 ("the pacer has released the frame",
 * [pacer + 0x34]). The game presents without waiting (D3DPRESENT_INTERVAL_IMMEDIATE) and runs fast natively, so on a
 * PC the rest of each frame goes to that. Here a frame is often due already when its wait starts (slower code; a FIFO
 * present that waits for the vblank), and then each frame got one unit of idle work: loading a zone, whose effects
 * have thousands of instances to build, seemed to hang on its loading screen ("Effect NodeBuild wait", 00428da0).
 * xo_00e8d5a0 keeps "not due" for the first XRC_MIN_IDLE_MS (default 4; tools builds read the variable) of each
 * frame's idle work -- frames with nothing to build lose nothing: the callback stops when it has no work. And the
 * frame wait (m_frame_wait) runs the callback before releasing a frame that is due already: released first, it did
 * no work at all (fullscreen on the AMD driver, Present ~12 ms a frame: a loading screen hung until windowed). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "xrc_rt.h"
static unsigned ngp_fld_seq;

/* 00e8d5a0 (cdecl, no arguments): is the frame due (bool) -- the original, unless this frame's idle work has not had
 * its minimum yet. The idle period: from the frame wait's start (xrc_idle_begin, XRC_FRAME_LIMIT builds), or else
 * from a call more than 2 ms after the last one. */
static unsigned long long idle_t0, idle_last;
unsigned long long xrc_frame_wait_us; /* the main thread's time in the frame wait (XRC_FRAME_LIMIT builds; the fps report) */
unsigned long long xrc_frame_block_us; /* of it, blocked on the release (the idle callback's loading work not counted:
                                       * Android's performance hint, xrc_android.c) */
unsigned xrc_swap_gen; /* swap chains made (vk_d3d9.c): the frame limiter empties a new one's queue */
unsigned xrc_swap_shown; /* the window shown again after being minimized (vk_d3d9.c): the queue watched a while */
unsigned long long xrc_acquire_wait_us; /* the main thread's time waiting for a swap chain image (vk_d3d9.c: the queue full) */
double xrc_gpu_busy_ms_total; /* the GPU busy (its command buffers' spans, overlaps once: vk_d3d9.c), ms so far */
double xrc_rt_work_ms;        /* the render thread replaying commands (vk_cs.h), ms so far */
double xrc_gpu_ms_total = -1; /* the GPU's time on the frames so far, in ms (the fps report); -1: not measured (vk_d3d9.c) */
#ifdef XRC_FRAME_LIMIT
/* Vsync pacing (2026-11-24, XRC_FRAME_LIMIT=60): when the display alone paces the frames -- the swap chain presents
 * with FIFO (each frame waits for its vertical blank) and keeps one frame queued at most (present wait, or a swap chain
 * of 3 images at most: the acquire then waits until the frame before is on the screen, the moment present wait waits
 * for; vk_d3d9.c xrc_vk_vsync), into a window shown, on a display whose mode runs at 59-61 Hz (xrc_display_hz), with
 * the game's own target at 60 -- the limiter holds nothing: a frame waiting is released at once and the present's
 * vsync sets the pace. The limiter's own release timing (locked to the counted vertical blanks, on an exact schedule)
 * is not used then: under variable refresh (G-Sync, FreeSync: Windows' independent flip) the blanks follow the frames,
 * and a schedule made from their measured rate could drift under 60 -- a smooth ~57 fps for a second or two in battle
 * (PresentMon, 2026-11-24). Otherwise the limiter as before: no FIFO, a longer queue (more than 3 images without
 * present wait), 120 / 144 Hz modes, a 30 limit, the game's own target under 60. And frames coming faster than 66 a
 * second are not paced by vsync (the driver's "vertical sync: off" overrides FIFO): the limiter then, until a new swap
 * chain or the window shown again. XRC_VSYNC_PACE=0: the limiter always.
 * The release is made as the frame wait starts (its frame-time stamp, which steps the logic, then right after the
 * present that waited for the vertical blank: steady 1/60 s apart). The idle work (loading) had the time until the
 * release; now it gets the frame's slack instead: the period less the main thread's work a frame (from one frame wait
 * to the next, less its time blocked presenting) and 2 ms for the GPU (xo_00e8d5a0). */
static int vs_on;                  /* vsync pacing now (vsync_pace decides it at each release check) */
static unsigned long long vs_work; /* the main thread's work a frame, us (m_frame_wait: up by half the difference, down by
                                    * 1/8; a frame counts as at most a period + 2 ms, so one hitch does not starve the next ones) */
static int vs_in_wait;             /* the idle callback running in the frame wait: the budget applies (elsewhere the original) */
static int vs_frame;               /* this frame released by vsync pacing (presented since the last one): the budget applies */
/* Over 60 fps (2026-11-28; XRC_FPS=N, N > 60, or XRC_FPS=vsync: the display's refresh rate when it is over 60 -- the
 * launcher's Frame Rate option): the game runs N logic updates a second, each a 1/N s step. The engine is made for any
 * rate: its frame time (00e8d490) is the time between the pacer's last two releases in 1/300000 s units, rounded to
 * whole ticks of 1/[pacer] s ([pacer] = 60.0: 5000 units), and the main loop (00e8a090) caps it, applies the pause and
 * the time scale, and steps every update phase with it (00e8b910). At 120 fps the 1/60 tick rounding gave 0 or 5000
 * by turns -- here (fps_step) the frame time is the releases' interval in ticks of 1/N s instead (2500 units at 120:
 * a frame on time steps exactly 1/N s; one late, its whole ticks), so the game keeps the real time at any rate. The
 * limiter releases frames at N a second (fl_rate: its period, the vsync pacing's display check, the idle budget). A
 * game target under 60 (the pacer's [this + 4]: a scene asking 30) is still kept. XRC_FPS=30: the 30 fps limit (xrc_frame_limit, the
 * runtime's: the launcher's FPS 30 since 2026-11-30, no Build); unset or another 60 or less: 60 as
 * always. */
static int fl_mode = -1; /* XRC_FPS: 0 off (60), -2 the display's rate, else N */
static int fl_rate(void) {
	extern int xrc_display_hz;
	static unsigned fl_g;
	if (XRC_ENV_CHANGED(fl_g)) fl_mode = -1; /* (XRC_FPS changed in the in-game menu, xrc_menu.c) */
	if (fl_mode == -1) {
		const char *e = xrc_getenv("XRC_FPS");
		int n = e ? atoi(e) : 0;
		fl_mode = 0;
		if (e && (!strcmp(e, "vsync") || !strcmp(e, "max"))) fl_mode = -2;
		else if (xrc_frame_limit() == 60 && n > 61) fl_mode = n > 360 ? 360 : n;
		{ static int said = -3; if (fl_mode && fl_mode != said) xrc_log("xrc: frame rate: over 60 -- %s (the logic steps 1/rate s a frame)\n", fl_mode == -2 ? "the display's refresh rate" : e); said = fl_mode; } /* (once a change) */
	}
	if (!fl_mode || xrc_frame_limit() != 60) return xrc_frame_limit();
	if (fl_mode == -2) return xrc_display_hz > 61 ? (xrc_display_hz > 360 ? 360 : xrc_display_hz) : 60;
	return fl_mode;
}
static float fl_step_s; /* (over 60 fps: this frame's logic step, s -- cc_move) */
static unsigned cc_frames; /* (frames, counted at the frame time: cc_move's stale entries) */
static unsigned long long fl_rel[2]; /* (the last two releases, xrc_qpc: the frame time over 60 fps) */
static void fl_release(XCtx *c) {
	fl_rel[1] = fl_rel[0]; fl_rel[0] = xrc_qpc();
	xrc_call_guest(c, 0x00e8d3c0u, 0, 0);
}
/* 00e8d490 (thiscall (out)): the last frame's time, in 1/300000 s units -- over 60 fps, the releases' interval in whole
 * 1/rate s ticks (at least one; at most a quarter second: the main loop caps it lower) */
static void bc_live(XCtx *c);
static void XRC_CC fps_step(XCtx *c) {
	static XFn orig;
	u32 out = M32(c->esp + 4);
	int r;
	if (!orig) orig = xrc_translation_of(0x00e8d490u);
	bc_live(c); /* (Better Camera: once a frame, at its start -- the option changed: the camera set up again) */
	cc_frames++;
	orig(c); /* (its own: the ring's lock, the result -- kept at 60) */
	if ((r = fl_rate()) > 61 && fl_rel[1] && fl_rel[0] > fl_rel[1]) {
		double ticks = (double)(fl_rel[0] - fl_rel[1]) * (double)r / 1e7;
		int n = (int)(ticks + 0.5);
		if (n < 1) n = 1;
		if (n > r / 4) n = r / 4;
		M32(out) = (u32)((300000 * n + r / 2) / r);
		fl_step_s = (float)n / (float)r;
	} else fl_step_s = 0;
}
/* 00ba7580 (thiscall (T *, R *, S *, float speed, float dt, float tmax), ret 0x18): a facial joint's blend toward its
 * new pose -- t += speed each update, dt (in 1/30 s frames: 0.5005 at 60 fps) passed but not read: lip sync and the
 * scripted expressions (00ba79b0, from 00ba9b60 / 00ba9e10) changed twice as fast at 120 fps, skipping their
 * transitions (FF13Fix issue #3 -- the lip-sync timeline itself, 00ba4f60's +0x198, already goes by dt). Over 60 fps
 * the speed is scaled by dt / 0.5005: the retail transition times at any rate (at 60 nothing changes). Not done: the
 * gaze smoothing in 00ba4f60 (x 0.8 + target x 0.2 an update: a little quicker over 60) */
/* 0079c5e0 (thiscall (target *), ret 4; through a vtable: CDev CharacterController's move, 00e7ec40 / 00e7ecd0's [ctl + 4]
 * slot 1): a character moved toward [target] -- swept in steps of at most 0.05 (0079beb0 -> 0079a940 against the scene's
 * shapes), then checked against rules tuned for 60 fps frames: a move along a wall shorter than 0.02 a frame is undone
 * (0079dc25: [026a1128]), the last sweep step pushes out of a shape by its depth less that step's length (0079bae2: the
 * last step is the frame's remainder), and x/z steps that flip sign three frames running are averaged (0079d5f2..:
 * [026a112c] / [026a1130]). Over 60 fps a frame's move is a fraction of 60's and those rules stop a character dead at a
 * squeeze: issue #62, the Chapter 12 elevator after the Proudclad (Lightning blocked at its door sill, 1.4 m between the
 * jambs, at 120/144/240 fps; at 60 she passes) -- and its like at other doors. Over 60 fps, while a character touched a
 * wall (its flags [ctl + 0x40] & 0x3800, last move) and for a quarter second after, its moves are made at 60 a second: the
 * frames between are skipped with their displacement (target - position) added up, and the 1/60 s frame moves by the
 * total, so every rule sees a 60 fps move. On a platform ([ctl + 0x90]: carried by it each move) the frames between still
 * move it, by nothing of its own (the carry not lost). In the open every frame moves as before (smooth). Nothing changes
 * at 60 or under. XRC_FPS_CONTROLLER=0: off (live). */
typedef struct { u32 ctl, stamp; float acc, hold, d[3]; } CcState;
static CcState cc_tab[64];
static CcState *cc_state(u32 ctl) {
	unsigned i, h = (ctl >> 4) * 2654435761u >> 26;
	CcState *e;
	for (i = 0; i < 64; i++) {
		e = &cc_tab[(h + i) & 63];
		if (e->ctl == ctl) {
			if (cc_frames - e->stamp > 8) { memset(e, 0, sizeof *e); e->ctl = ctl; } /* (unseen for a while: a new life) */
			e->stamp = cc_frames;
			return e;
		}
	}
	for (i = 0; i < 64; i++) { /* (a free or stale slot -- full of live ones: the home slot) */
		e = &cc_tab[(h + i) & 63];
		if (!e->ctl || cc_frames - e->stamp > 8) break;
	}
	if (i == 64) e = &cc_tab[h & 63];
	memset(e, 0, sizeof *e); e->ctl = ctl; e->stamp = cc_frames;
	return e;
}
static void XRC_CC cc_move(XCtx *c) {
	static XFn orig;
	static unsigned g;
	static int on = -1;
	u32 ctl = c->ecx, tgt = M32(c->esp + 4), body, rec;
	CcState *e;
	float d[3], dt = fl_step_s;
	int coarse, k;
	if (!orig) orig = xrc_translation_of(0x0079c5e0u);
	if (on < 0 || XRC_ENV_CHANGED(g)) { const char *v = xrc_getenv("XRC_FPS_CONTROLLER"); on = !(v && *v == '0'); }
	if (!on || dt <= 0 || fl_rate() <= 61 || ctl < 0x10000u || tgt < 0x10000u || (body = M32(ctl + 0x2c)) < 0x10000u ||
	    M32(body + 0xc) < 0x10000u || (int)M32(body + 8) < 0) { orig(c); return; }
	rec = M32(M32(body + 0xc)) + M32(body + 8) * 0x70u; /* (the body's transform record: its position first) */
	if (rec < 0x10000u) { orig(c); return; }
	e = cc_state(ctl);
	if (M32(ctl + 0x40) & 0x3800u) e->hold = 0.25f; else if (e->hold > 0) e->hold -= dt;
	coarse = e->hold > 0;
	for (k = 0; k < 3; k++) { float a, b; memcpy(&a, xrc_mem + tgt + 4 * k, 4); memcpy(&b, xrc_mem + rec + 4 * k, 4); d[k] = a - b; }
	if (!(d[0] == d[0] && d[1] == d[1] && d[2] == d[2])) { orig(c); return; } /* (NaN: as it was) */
	for (k = 0; k < 3; k++) e->d[k] += d[k];
	if (coarse) {
		e->acc += dt;
		if (e->acc < 1.0f / 60.0f - 1e-4f) { /* (a frame between: held, or on a platform carried only) */
			if (M32(ctl + 0x90)) { /* (its move's history -- [ctl + 0xa4..0xbc), the last x/z steps and the sign-flip counts -- kept for the 1/60 s move) */
				u8 h[0x18]; memcpy(h, xrc_mem + ctl + 0xa4, sizeof h);
				memcpy(xrc_mem + tgt, xrc_mem + rec, 12); orig(c);
				memcpy(xrc_mem + ctl + 0xa4, h, sizeof h);
			}
			else xrc_stdcall_ret(c, 1);
			return;
		}
	}
	e->acc = 0;
	if (e->d[0] * e->d[0] + e->d[1] * e->d[1] + e->d[2] * e->d[2] < 1.0f) /* (a held-up total: more than a metre is a warp, left alone) */
		for (k = 0; k < 3; k++) { float b, v; memcpy(&b, xrc_mem + rec + 4 * k, 4); v = b + e->d[k]; memcpy(xrc_mem + tgt + 4 * k, &v, 4); }
	e->d[0] = e->d[1] = e->d[2] = 0;
	orig(c);
}
static void XRC_CC fps_face(XCtx *c) {
	static XFn orig;
	float speed, dt;
	if (!orig) orig = xrc_translation_of(0x00ba7580u);
	if (fl_rate() > 61) {
		memcpy(&speed, xrc_mem + c->esp + 0x10, 4);
		memcpy(&dt, xrc_mem + c->esp + 0x14, 4);
		if (dt > 0.0f && dt < 30.0f) {
			speed *= dt * (1.0f / 0.5005f);
			memcpy(xrc_mem + c->esp + 0x10, &speed, 4);
		}
	}
	orig(c);
}
#endif
static int idle_new;
void xrc_idle_begin(void) { idle_new = 1; }
void XRC_CC xo_00e8d5a0(XCtx *c) {
	static XFn orig;
	static unsigned long long min_us = ~0ull;
	unsigned long long now = xrc_now_us();
	if (!orig) orig = xrc_translation_of(0x00e8d5a0u);
	if (min_us == ~0ull) {
		const char *e = xrc_tool_env("XRC_MIN_IDLE_MS");
		min_us = e ? (unsigned long long)(atof(e) * 1000.0) : 4000ull;
	}
#ifndef XRC_NO_TOOLS
	static int idiag = -1;
	static unsigned long long id_us, id_calls, id_n, id_due0, id_at;
	if (idiag < 0) idiag = xrc_getenv("XRC_HITCH_MS") != 0;
#endif
	if (idle_new || now - idle_last > 2000ull) {
#ifndef XRC_NO_TOOLS
		if (idiag) { /* (XRC_HITCH_MS: the idle work each frame really had, every 2 s) */
			if (idle_t0) { id_us += idle_last - idle_t0; id_n++; }
			if (!id_at) id_at = now;
			if (now - id_at > 2000000ull && id_n) {
				fprintf(stderr, "xrc: idle work: %.2f ms a frame in %.1f polls (%llu frames with idle work; %.0f%% of them due at the first poll)\n",
				        (double)id_us / 1000.0 / (double)id_n, (double)id_calls / (double)id_n, id_n, 100.0 * (double)id_due0 / (double)id_n);
				id_us = id_calls = id_n = id_due0 = 0; id_at = now;
			}
		}
#endif
		idle_t0 = now; idle_new = 0;
	}
	idle_last = now;
	orig(c);
#ifndef XRC_NO_TOOLS
	if (idiag) { id_calls++; if (now == idle_t0 && (c->eax & 0xffu)) id_due0++; }
#endif
#ifdef XRC_FRAME_LIMIT
	if (vs_on && vs_in_wait && vs_frame) { /* (vsync pacing: due once the frame's slack is used -- the release, made at the wait's start, says nothing.
	              * A frame that misses its refresh anyway -- the main thread's work alone a period or more: a slow machine --
	              * has XRC_MIN_IDLE_MS, so loading never starves; one that fits keeps its refresh: half a ms at least) */
		unsigned long long p = 1000000ull / (unsigned long long)fl_rate(), b = p > vs_work + 2000ull ? p - vs_work - 2000ull : 0;
		if (vs_work >= p) { if (b < min_us) b = min_us; }
		else if (b < 500ull) b = 500ull;
		c->eax = (c->eax & ~0xffu) | (now - idle_t0 >= b ? 1u : 0u);
		return;
	}
#endif
	if ((c->eax & 0xffu) && now - idle_t0 < min_us) c->eax = 0;
}

#ifdef XRC_FRAME_LIMIT
int xrc_vblank_start(void);
unsigned long long xrc_vblank_count(double *hz);
#if XRC_FRAME_LIMIT != 30 && XRC_FRAME_LIMIT != 60
#error "XRC_FRAME_LIMIT: 30 or 60"
#endif
/* vsync pacing (above): decided at each release check; 1: paced by vsync -- a frame waiting released at once */
static int vsync_pace(XCtx *c, u32 self, unsigned long long period, unsigned long long *last_rel) {
	static int env = -1, why_was = -1;
	static unsigned long long win_at, win_n;
	static int off; /* (vsync found not pacing: until a new swap chain or the window shown again) */
	static unsigned seen_gen = ~0u, seen_shown = ~0u, seen_pf;
	extern unsigned xrc_swap_gen, xrc_swap_shown;
	extern int xrc_vk_vsync, xrc_display_hz;
	unsigned long long now = xrc_qpc();
	int why = 0;
	if (env < 0) { const char *e = xrc_getenv("XRC_VSYNC_PACE"); env = !(e && e[0] == '0'); }
	if (seen_gen != xrc_swap_gen || seen_shown != xrc_swap_shown) { seen_gen = xrc_swap_gen; seen_shown = xrc_swap_shown; off = 0; win_at = 0; }
	if (!env) why = 1;
	else if (xrc_frame_limit() != 60) why = 2;
	else if (!xrc_vk_vsync) why = 3;
	else if (xrc_display_hz < fl_rate() - 1 || xrc_display_hz > fl_rate() + 1) why = 4;
	else if (period > 10000000ull / (unsigned long long)(fl_rate() - 2)) why = 5;
	else if (off) why = 6;
	vs_on = !why;
	if (why != why_was) {
		why_was = why;
		if (!why) { extern int xrc_vk_present_wait; xrc_log("xrc: frame limiter: not holding frames -- the display's vsync paces them (FIFO, %s, %d Hz)\n", xrc_vk_present_wait ? "present wait" : "3 swap chain images", xrc_display_hz); }
		else xrc_log("xrc: frame limiter: on (%s)\n", why == 1 ? "XRC_VSYNC_PACE=0" : why == 2 ? "a 30 fps limit" :
		             why == 3 ? "no FIFO present with one frame queued at most, or the window not shown" : why == 4 ? "the display not at the frame rate" :
		             why == 5 ? "the game's own rate under 60" : "vsync not pacing the frames");
	}
	if (!vs_on) return 0;
	if (M32(self + 0x40) == 0xffffffffu) {
		extern unsigned xrc_vk_vsync_frames;
		int presented = xrc_vk_vsync_frames != seen_pf;
		/* (no frame presented since the last release -- loading that draws nothing: no vsync to pace it, the period; its
		 * idle work then has the time until the release, as with the limiter) */
		if (!presented && *last_rel && now + 10000ull < *last_rel + period) { vs_frame = 0; return 1; }
		vs_frame = presented;
		if (presented) {
			seen_pf = xrc_vk_vsync_frames;
			/* (the rate, over half-second windows: over 66 a second, vsync is not pacing them) */
			if (!win_at) { win_at = now; win_n = 0; }
			else win_n++;
		}
		if (win_at && now - win_at >= 5000000ull) {
			double fps = (double)win_n * 1e7 / (double)(now - win_at);
			win_at = 0;
			if (fps > (double)fl_rate() * 1.1) {
				off = 1;
				xrc_log("xrc: frame limiter: %.0f fps with vsync -- it is not pacing the frames (a driver setting?): the limiter\n", fps);
			}
		}
		*last_rel = now;
		fl_release(c);
		M32(self + 0x40) = 0;
	}
	return 1;
}
static int tr_main; /* (try_release called by the main thread, from its frame wait: the diagnostic) */
/* 00e8d220 (thiscall, no arguments): the pacer's tick */
/* the release when due: from the pacer's 1 ms tick, and from the main thread as it starts to wait (00e8d560), so a
 * frame that is already late goes on at once instead of at the next tick (~1 ms a frame otherwise) */
static void try_release(XCtx *c, u32 self) {
	static int said;
	static unsigned long long last_rel;
	static unsigned long long last_due; /* (locked: when the last frame was due on the exact 1/rate schedule) */
	float fps;
	unsigned long long period = 10000000ull / (unsigned long long)fl_rate(), now;
	static unsigned long long unlock_at = 1; /* (1: not read yet; 0: never) */
	if (unlock_at == 1) {
		const char *e = xrc_tool_env("XRC_UNLOCKED");
		unlock_at = e ? xrc_now_us() + (unsigned long long)(atof(e) * 1e6) + 2 : 0;
	}
	memcpy(&fps, xrc_mem + self + 4, 4);
	if (fps >= 1.0f && fps <= 1000.0f && (fps < 59.0f || fl_rate() <= 61) && (unsigned long long)(1e7 / fps) > period) period = (unsigned long long)(1e7 / fps);
	/* XRC_UNLOCKED=secs (tools builds): from secs on, no frame limit at all (and an immediate present, vk_d3d9.c) -- a
	 * benchmark of what a frame costs (the game's logic steps by whole 1/60 s ticks: it may then run fast or slow) */
	if (unlock_at && xrc_now_us() >= unlock_at) period = 0;
	if (!said) { said = 1; fprintf(stderr, "xrc: XRC_FRAME_LIMIT: frames at up to %d fps, not snapped\n", fl_rate()); }
	if (period && vsync_pace(c, self, period, &last_rel)) return;
	/* locked to the display's refresh (vblank.c), when it runs at a whole multiple of the rate (60 Hz at 60, 120 at
	 * 60 ...: every k-th vertical blank): each frame released at a vertical blank -- one clock, not two drifting
	 * apart. Else (144 Hz, not measured yet, XRC_VSYNC_LOCK=0) the limiter's own clock. */
	if (period && xrc_vblank_start()) {
		static unsigned long long last_vb;
		static int was_locked = -1, was_lock_n;
		double hz, r;
		unsigned long long vb = xrc_vblank_count(&hz);
		int k = 0;
		r = hz * (double)period / 1e7; /* (refreshes per frame) */
		if (hz > 0) {
			k = (int)(r + 0.5);
			if (k < 1 || r < k * 0.97 || r > k * 1.03) k = 0;
		}
		if ((k != 0) != was_locked) {
			was_locked = k != 0;
			if (k) was_lock_n++;
			if (k) fprintf(stderr, "xrc: frame limiter: locked to the display's refresh (%.2f Hz, every %d)\n", hz, k);
			else if (hz > 0) fprintf(stderr, "xrc: frame limiter: its own clock (the display's %.2f Hz is not a multiple of the rate)\n", hz);
		}
		if (k) {
			/* The swap chain's queue: when the limiter locks, it may be full -- filled on the limiter's own clock before
			 * (a little faster than the display's), and at one frame a refresh it stays full: every frame on screen a
			 * refresh late (input lag at a steady 60). One refresh more, once, empties it: on the first locked release,
			 * after a new swap chain (a resize, another window: xrc_swap_gen), and on the frame after a stall (over 100
			 * ms from release to release; one every 2 s at most, so loading does not slow down). (A stall of the main
			 * thread empties the queue itself -- nothing presented while the display goes on -- but one of the GPU fills
			 * it: the frames presented meanwhile all become ready at once. Which one it was is not known here; the
			 * frame right after a hitch is where a 33 ms one shows least.) A refresh more: the release at least k + 1
			 * refreshes after the last one -- a frame already that late is not held. Never otherwise: waits for a swap chain image do
			 * not tell a full queue from frames a little longer than a refresh (CPU + GPU: each frame shown a refresh
			 * later, every image busy) -- a refresh more for those was a 33 ms frame every ~10 (the field's hitches). */
			static unsigned long long drained_at, lock_gen = ~0ull;
			static int after_stall, after_shown, aw_n;
			static unsigned seen_shown;
			static unsigned long long shown_at, aw_last, owed_at;
			static int owed, free_n;
			extern unsigned xrc_swap_shown;
			static unsigned seen_swap = ~0u;
			static int diag = -1;
			extern unsigned xrc_swap_gen;
			unsigned long long now_q = xrc_qpc(), need = (unsigned long long)k;
			int waiting = M32(self + 0x40) == 0xffffffffu, why = 0;
			if (diag < 0) diag = xrc_getenv("XRC_HITCH_MS") != 0;
			static unsigned long long lock_seen = ~0ull;
			if (lock_seen != (unsigned long long)was_lock_n) { lock_seen = (unsigned long long)was_lock_n; last_vb = vb; } /* (counted from the lock) */
			if (lock_gen != (unsigned long long)was_lock_n) why = 1;
			else if (seen_swap != xrc_swap_gen) why = 2;
			else if (after_stall) why = 3;
			else if (after_shown) why = 4;
			if (why) need++;
			/* A queue that stays full: each frame waits for an image, the frame wait ~0, loading starves. It fills when
			 * the display shows nothing for a moment -- shown again after being minimized (Windows' restore), or the
			 * window behind others (Windows then takes its frames when it likes) -- and, without present wait, when a
			 * frame's GPU work misses its refresh (that one repeated on the screen, the queue a frame deeper after).
			 * Full: 3 releases in a row whose frame waited over 8 ms for an image (over 2 ms for 3 s after being shown
			 * again). (A frame of CPU + GPU a little over a refresh waits only a few ms: not counted -- the misfire of
			 * an earlier, 2 ms rule.)
			 *   - In the 3 s after being shown again (or a new swap chain): a refresh more at once (repeated while it stays full, every 0.5 s
			 *     at most).
			 *   - Else the refresh more is owed, not spent: a frame repeated on the screen for it would be a hitch of
			 *     its own. The next frame that is late anyway (released over a refresh after the one before) empties
			 *     the queue with nothing repeated -- the frame waiting in it is shown meanwhile -- and the debt is
			 *     gone; so is it when the frames stop waiting for images (3 releases waiting under 2 ms). Owed for
			 *     3 s: spent then (mostly a loading screen, where a repeated frame does not show and a full queue
			 *     starves the loading).
			 *   - "Shown again" is also a new swap chain (the window resized, fullscreen on or off). */
			static unsigned seen_gen = ~0u;
			/* (shown again, or a new swap chain -- the window resized, fullscreen on or off: Windows shows nothing of it
			 * for a moment either way; the 3 s after: a full queue drained at once) */
			if (seen_shown != xrc_swap_shown || seen_gen != xrc_swap_gen) {
				seen_shown = xrc_swap_shown; seen_gen = xrc_swap_gen;
				shown_at = now_q; aw_n = 0; aw_last = xrc_acquire_wait_us;
			}
			/* (and never sooner than a refresh period minus 2 ms after the last release, k refreshes a frame: a vertical
			 * blank counted twice must not release two frames in one refresh -- the queue then fills for good) */
			/* (and never before its time on the exact schedule, 1/rate apart -- variable refresh (FreeSync, G-Sync: the
			 * window focused, Windows' independent flip) refreshes the display when a frame arrives, so the vertical blanks
			 * follow the frames: locked to them alone, the frames ran ahead, the rate measured from those blanks rose with
			 * them until it fell out of the lock's 3% (2026-11-23, PresentMon: 57-66 fps in a 4 s cycle, smooth unfocused).
			 * With a fixed refresh the blanks come at that time anyway; on time, the schedule is kept (a frame let go up to
			 * 1 ms early by the tick does not move it), late by over 2 ms it starts again from then) */
			/* (the schedule follows the measured refresh -- a fixed display a little over the rate keeps its own pace --
			 * but never over 0.2% faster than the rate: under variable refresh that measure follows the frames) */
			double hz_cap = (double)k * 1e7 / (double)period * 1.002;
			unsigned long long sched = (unsigned long long)(1e7 * (double)need / (hz < hz_cap ? hz : hz_cap));
			if (waiting && vb >= last_vb + need && (!last_rel || now_q - last_rel + 20000ull >= (unsigned long long)(1e7 * (double)need / hz)) &&
			    (!last_due || now_q + 10000ull >= last_due + sched)) {
				last_due = !last_due || now_q > last_due + sched + 20000ull ? now_q : last_due + sched;
				after_stall = !why && last_rel && now_q - last_rel > 1000000ull && now_q - drained_at > 20000000ull;
				{
					unsigned long long aw = xrc_acquire_wait_us - aw_last;
					int late = vb > last_vb + need; /* (this frame over a refresh after the last: late anyway) */
					aw_last = xrc_acquire_wait_us;
					int fresh = shown_at && now_q - shown_at < 30000000ull;
					after_shown = 0;
					aw_n = aw > (fresh ? 2000ull : 8000ull) ? aw_n + 1 : 0;
					if (aw_n >= 3 && !why) {
						aw_n = 0;
						if (fresh) { if (now_q - drained_at > 5000000ull || !drained_at) { after_shown = 1; owed = 0; } }
						else if (!owed) { owed = 1; owed_at = now_q; free_n = 0; if (diag) fprintf(stderr, "xrc: frame limiter: at %llu us, the queue full: a refresh owed\n", xrc_now_us()); }
					} else if (owed && !why) {
						free_n = aw < 2000ull ? free_n + 1 : 0;
						if (late || free_n >= 3) {
							owed = 0;
							if (diag) fprintf(stderr, "xrc: frame limiter: at %llu us, the owed refresh not needed (%s)\n", xrc_now_us(), late ? "a late frame emptied the queue" : "no longer waiting for images");
						} else if (now_q - owed_at > 30000000ull) { owed = 0; after_shown = 1; }
					}
				}
				if (why) {
					after_stall = 0;
					if (diag) fprintf(stderr, "xrc: frame limiter: at %llu us, a refresh more (%s)\n", xrc_now_us(), why == 1 ? "locked to the refresh" : why == 2 ? "a new swap chain" : why == 3 ? "after a stall" : "the queue full");
					lock_gen = (unsigned long long)was_lock_n;
					seen_swap = xrc_swap_gen;
					drained_at = now_q;
				}
				last_vb = vb;
				last_rel = xrc_qpc();
				fl_release(c);
				M32(self + 0x40) = 0;
			}
			return;
		}
	}
	if (M32(self + 0x40) == 0xffffffffu) {
		unsigned long long due = last_rel + period;
		now = xrc_qpc();
		if (!last_rel || now + 10000ull >= due) {
#ifndef XRC_NO_TOOLS
			{ /* (XRC_HITCH_MS: the own clock's releases every 2 s -- the period, how late, how often the schedule restarted) */
				static int od = -1;
				static unsigned long long o_at, o_n, o_late, o_re, o_main;
				if (od < 0) od = xrc_getenv("XRC_HITCH_MS") != 0;
				if (od && last_rel) {
					o_n++; o_late += now > due ? now - due : 0; o_re += now > due + 10000ull; o_main += tr_main;
					if (!o_at) o_at = now;
					if (now - o_at > 20000000ull) {
						fprintf(stderr, "xrc: frame limiter: own clock: period %.3f ms, %llu releases, %.3f ms late on average, %llu restarts, %llu by the main thread\n",
						        (double)period / 1e4, o_n, (double)o_late / 1e4 / (double)o_n, o_re, o_main);
						o_at = now; o_n = o_late = o_re = o_main = 0;
					}
				}
			}
#endif
			last_rel = !last_rel || now > due + 10000ull ? now : due;
			fl_release(c);
			M32(self + 0x40) = 0;
		}
	}
}
static void XRC_CC m_pacer_tick(XCtx *c) {
	try_release(c, c->ecx);
	xrc_cdecl_ret(c);
}
/* the main thread's frame wait (this in ecx): released first if due, then the game's wait (on the semaphore) */
static void XRC_CC m_frame_wait(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00e8d560u);
	if (!orig) xrc_fatal(c, "XRC_FRAME_LIMIT: no translation of 00e8d560");
	unsigned long long t0 = xrc_now_us();
	static unsigned long long fw_end, fw_blk0; /* (the last frame wait's end; the time blocked presenting then) */
	extern unsigned long long xrc_present_block_us;
	if (fw_end && t0 > fw_end) { /* (vsync pacing: the main thread's work since the last frame wait, less its time blocked presenting) */
		unsigned long long w = t0 - fw_end, b = xrc_present_block_us - fw_blk0;
		w = w > b ? w - b : 0;
		if (w > 1000000ull / (unsigned long long)fl_rate() + 2000ull) w = 1000000ull / (unsigned long long)fl_rate() + 2000ull;
		vs_work = w >= vs_work ? vs_work + (w - vs_work + 1) / 2 : vs_work - (vs_work - w) / 8;
	}
	u32 self = c->ecx, cb = M32(self + 0x38);
	/* 00e8d560: the idle callback ([this+0x38]) once, then the wait on the release semaphore. The callback does its
	 * work (loading) only while the frame is not released yet -- released first (it was due already), it did nothing.
	 * A frame is due already at its wait whenever the frame took its time elsewhere: in fullscreen on the AMD driver
	 * the swap chain's queue stays full and Present takes ~12 ms, so the callback ran in only a few frames a second
	 * and a loading screen hung until windowed again. So: the callback first (the pacer's tick releases the frame
	 * meanwhile when due; xo_00e8d5a0 keeps it working its minimum), then the release, then the wait (without the
	 * callback a second time). */
	xrc_idle_begin();
	if (vs_on) { try_release(c, self); c->ecx = self; } /* (vsync pacing: released as the wait starts; the idle work has its budget) */
	vs_in_wait = 1;
	if (cb) {
		c->ecx = self;
		xrc_call_guest(c, cb, 0, 0);
		c->ecx = self;
	}
	vs_in_wait = 0;
	tr_main = 1;
	try_release(c, self);
	tr_main = 0;
	if (cb) M32(self + 0x38) = 0;
	c->ecx = self;
	{
		unsigned long long tb = xrc_now_us();
		int tsp = xrc_ts_push(XS_LIMIT);
		orig(c); /* (the wait alone now: the frame report's limiter time) */
		xrc_ts_pop(tsp);
		xrc_frame_block_us += xrc_now_us() - tb;
	}
	if (cb && !M32(self + 0x38)) M32(self + 0x38) = cb;
	xrc_frame_wait_us += xrc_now_us() - t0;
	fw_end = xrc_now_us(); fw_blk0 = xrc_present_block_us;
}
#endif

/* Boosters (the launcher's Features & Mods > Boosters: XRC_BOOST=1 in the .cfg; every build). In the game F1..F4 turn
 * each one on and off -- the window's key events take those keys from the game then (vk_d3d9.c boost_key ->
 * xrc_boost_press, taken here once a frame) --, all off at the start. The start, and each change, shows the states at
 * the top left for a few seconds (xrc_osd_show). Each booster is transient: off, the game is as it was.
 *   F1  game speed 1x .. 8x by 0.25x (2026-11-30: a slider in the F1 menu -- xrc_boost_speed, hundredths; before, a
 *       1, 2, 4, 8 cycle): the game logic's step x N (the hundredths' remainder carried to the next frame). The main loop takes the last frame's time
 *       (00e8d490 at 00e8a3b3: 1/300000 s units, rounded to whole 1/60 s ticks), clamps it (the fps limits, a fixed step)
 *       and runs the update phases with it -- 00e8b910(UPDATE_BEGIN, UPDATE_END, &step) at 00e8a652, then the INTERVAL
 *       ones with the same step (the phase names: the table at 02667d98). x N there: each frame steps N frames' worth --
 *       battles, the field, scenes in the engine. (The sound manager's phase, 00e8a73d with 00e8d490's time from
 *       00e8a6f2, keeps the real time; the movies and the frame rate are their own.) The play time keeps the real time.
 *   F2  max stats: the party's battle max HP, Strength and Magic at their highest (99,999 / 9,999 / 9,999): the effective
 *       values of a battle character's parameters (004b8270, below), on the party's side. The battle's copy only: the
 *       Crystarium's stats and the Status menu are unchanged. Turned on or off in a battle, the party's characters
 *       there (bst_pc: their parameter sets, as 004b8270 recomputes them) are recomputed at once: the game's own values
 *       come back when off (buffs included -- only the result is changed), and the HP keep their share of the max HP.
 *   F3  max gil: 999,999,999 (the game's own cap) in [[0282b230] + 0x2578], held there each frame. The real gil is kept
 *       meanwhile (bst_gil_real): what the game adds through 00b6c620 (gil + delta, clamped) goes to it, what is spent
 *       is free, a value set (00b6c5c0, the scripts') is it; another value appearing there (a loaded save: 00b6e600) is
 *       taken as the real gil. Off: the real gil back.
 *       (A save made while on holds 999,999,999.)
 *   F4  one-hit kills: an enemy losing HP loses all of it: 0046e6b0 (a battle character's HP + delta, clamped to its
 *       floor +0x29c and its max) with delta < 0 on the enemy side (+0x270 bits 12..15: 1, 5 or 7, as 0046dcf0) takes
 *       -0x3fffffff -- the floor still holds (an enemy a scene needs alive).
 *   F8  max CP: every character's CP locked at 999,999 (the game's cap). The characters' records: [0282b230] + 0x8be0 +
 *       n * 0xf30, n < 32 (00b64be0; +0xc6c bit 0: the character is there), CP at +0xc80 (+0xc84 the CP earned in all,
 *       up to 999,999,999). Each one's real CP is kept meanwhile (bst_cp_real): CP earned (00b6ffd0, a character's CP +
 *       delta; 00b693e0 one, 00b69450 all) goes to it as the game would add it, CP spent (00b694e0, the Crystarium's:
 *       CP - cost) is free; any other value appearing there (a set: 00b69260, 00b73480; a loaded save; a new record,
 *       00b71660) is taken as the real CP. Off: each one's real CP back. (Off, the game keeps its CP itself. A save
 *       made while on holds 999,999.)
 *   F9  CP multiplier 1x -> 2x -> 4x -> 8x -> 1x: the CP a battle gives (bst_rewards, below).
 *   F10 item drops: default -> 100% common -> 100% rare -> default: each defeated enemy's drop (bst_drop_entry, below).
 * XRC_BOOST_SPEED=N (1..8, by 0.25: 1.25, 2, ..) / _STATS=1 / _GIL=1 / _ONE_HIT=1 / _CP=1 / _CPX=2|4|8 / _DROPS=common|rare: the start states (tests; the launcher writes only
 * XRC_BOOST). Tools builds: XRC_BOOST_LOG=1 (each HP change, the parameter recomputes, the step each 600th, the CP
 * changes), XRC_BOOST_FROM=N (the game speed only from logic update N on), XRC_BOOST_KEYS=N:M,.. (at logic update N the
 * keys of mask M pressed: 1 F1, 2 F2, 4 F3, 8 F4, 16 F8, 32 F9, 64 F10 -- tests without a keyboard; 128: 100 CP given to all, 256: 500 gil added), XRC_BOOST_PROBE=1 (the party's
 * characters and what points to them) */
static int bst_ready, bst_keys, bst_speed = 100 /* (hundredths) */, bst_stats, bst_gil, bst_one_hit, bst_cp, bst_log, bst_probe, bst_rescale;
static int bst_cpx = 1, bst_drops; /* (F9 the CP multiplier 1, 2, 4, 8; F10 item drops 0 the game's, 1 every common one, 2 every rare one) */
static const char *bst_drops_name(void) { return bst_drops == 1 ? "100% common" : bst_drops == 2 ? "100% rare" : "default"; }
static unsigned bst_from, bst_nkey, bst_key_at[16], bst_key_mask[16];
static u32 bst_gil_real, bst_gil_have;
#define BST_CHR 32
#define BST_CP_MAX 999999u
static u32 bst_cp_real[BST_CHR], bst_cp_base; /* (F8: each character's real CP; the records' base they are of) */
static unsigned char bst_cp_have[BST_CHR];
#define BST_PC 24
static struct { u32 ps, ch, vt; } bst_pc[BST_PC]; /* (the party's battle characters seen: parameter set, character, vtable) */
static int bst_npc;
static void bst_read(void) {
	const char *e;
	if (bst_ready) return;
	bst_keys = xrc_boost_on();
	e = xrc_getenv("XRC_BOOST_SPEED");
	if (e && *e) { /* (1..8: rounded to a quarter) */
		int v = (int)(atof(e) * 4.0 + 0.5) * 25;
		bst_speed = v < 100 ? 100 : v > 800 ? 800 : v;
		__atomic_store_n(&xrc_boost_speed, bst_speed, __ATOMIC_RELEASE);
	}
	bst_stats = (e = xrc_getenv("XRC_BOOST_STATS")) != 0 && e[0] == '1';
	bst_gil = (e = xrc_getenv("XRC_BOOST_GIL")) != 0 && e[0] == '1';
	bst_one_hit = (e = xrc_getenv("XRC_BOOST_ONE_HIT")) != 0 && e[0] == '1';
	bst_cp = (e = xrc_getenv("XRC_BOOST_CP")) != 0 && e[0] == '1';
	if ((e = xrc_getenv("XRC_BOOST_CPX")) != 0 && (atoi(e) == 2 || atoi(e) == 4 || atoi(e) == 8)) bst_cpx = atoi(e);
	if ((e = xrc_getenv("XRC_BOOST_DROPS")) != 0) bst_drops = !strcmp(e, "common") ? 1 : !strcmp(e, "rare") ? 2 : 0;
	bst_log = xrc_tool_env("XRC_BOOST_LOG") != 0;
	bst_probe = xrc_tool_env("XRC_BOOST_PROBE") != 0;
	if ((e = xrc_tool_env("XRC_BOOST_FROM")) != 0) bst_from = (unsigned)atoi(e);
	if ((e = xrc_tool_env("XRC_BOOST_KEYS")) != 0)
		while (*e && bst_nkey < 16) {
			char *end;
			bst_key_at[bst_nkey] = (unsigned)strtoul(e, &end, 10);
			if (*end != ':') break;
			bst_key_mask[bst_nkey++] = (unsigned)strtoul(end + 1, &end, 10);
			e = *end == ',' ? end + 1 : end;
		}
	if (bst_keys || bst_speed > 100 || bst_stats || bst_gil || bst_one_hit || bst_cp || bst_cpx > 1 || bst_drops)
		xrc_log("xrc: boosters%s: game speed %d%%%s%s%s%s, CP x%d, item drops %s\n", bst_keys ? " (the F1 menu)" : "", bst_speed, bst_stats ? ", max stats" : "",
		        bst_gil ? ", max gil" : "", bst_one_hit ? ", one-hit kills" : "", bst_cp ? ", max CP" : "", bst_cpx, bst_drops_name());
	bst_ready = 1;
}
/* a battle character's side (+0x270 bits 12..15, signed) and party slot (bits 4..7, signed; -1: none), as the game takes them */
static int bst_side(u32 ch) { return (s32)(M32(ch + 0x270) << 16) >> 28; }
static int bst_slot(u32 ch) { return (s32)(M32(ch + 0x270) << 24) >> 28; }
static int bst_party(u32 ch) { int s = bst_side(ch); return s == 0 || s == 3; }
/* the states at the top left for ms (and in the log) */
static void bst_osd(int ms) {
	char l[8][32];
	const char *p[8];
	int k;
	snprintf(l[0], sizeof l[0], "BOOSTERS");
	snprintf(l[1], sizeof l[1], "%cSPEED %d.%02dX", bst_speed > 100 ? '+' : '-', bst_speed / 100, bst_speed % 100);
	snprintf(l[2], sizeof l[2], "%cMAX STATS %s", bst_stats ? '+' : '-', bst_stats ? "ON" : "OFF");
	snprintf(l[3], sizeof l[3], "%cMAX GIL %s", bst_gil ? '+' : '-', bst_gil ? "ON" : "OFF");
	snprintf(l[4], sizeof l[4], "%cONE-HIT KILLS %s", bst_one_hit ? '+' : '-', bst_one_hit ? "ON" : "OFF");
	snprintf(l[5], sizeof l[5], "%cMAX CP %s", bst_cp ? '+' : '-', bst_cp ? "ON" : "OFF");
	snprintf(l[6], sizeof l[6], "%cCP MULTIPLIER %dX", bst_cpx > 1 ? '+' : '-', bst_cpx);
	snprintf(l[7], sizeof l[7], "%cITEM DROPS %s", bst_drops ? '+' : '-', bst_drops == 1 ? "100% COMMON" : bst_drops == 2 ? "100% RARE" : "DEFAULT");
	for (k = 0; k < 8; k++) p[k] = l[k];
	xrc_osd_show(p, 8, ms);
	xrc_log("xrc: boosters: speed %d.%02dx, max stats %s, max gil %s, one-hit kills %s, max CP %s, CP x%d, item drops %s\n", bst_speed / 100, bst_speed % 100, bst_stats ? "on" : "off",
	        bst_gil ? "on" : "off", bst_one_hit ? "on" : "off", bst_cp ? "on" : "off", bst_cpx, bst_drops_name());
}
/* F9, the CP multiplier: a battle's rewards summed up (00b40e90(out), cdecl, 1: there are some) -- the records of
 * [0282b060] (count +0x2c, 0x208 bytes each from +0x30; CP at +0x24, the items at +0x3c / +0x40) added into out -- get
 * their CP (out + 0x24) x N. The battle's end (004f94f0: 00b26840, CP to every character) and the results screen read
 * them through here, so the CP shown is the CP given (as the Growth Egg's, already in the records) */
static void XRC_CC bst_rewards(XCtx *c) {
	static XFn orig;
	u32 out = M32(c->esp + 4);
	if (!orig) orig = xrc_translation_of(0x00b40e90u);
	bst_read();
	orig(c);
	if (bst_cpx > 1 && c->eax) {
		s64 v = (s64)(s32)M32(out + 0x24) * bst_cpx;
		if (bst_log) xrc_log("xrc: boost: battle CP %d x %d\n", (s32)M32(out + 0x24), bst_cpx);
		M32(out + 0x24) = (u32)(v > 99999999 ? 99999999 : v < 0 ? 0 : v);
	}
}
/* F10, item drops: the battle's end rolls each defeated enemy's drops in 004f9e80 (thiscall, the results; ret 4): the
 * rare slot (1) first, the common one (0) only when the rare did not drop -- one item an enemy at most. A slot's entry
 * comes from 00b34e90(out, slot) (thiscall on the enemy's spec, ret 8; out: the item id, +0x10 the chance in 1/100 %,
 * +0x12 the count, +0x13 flags): chance 0 never drops, 10000 or more always does (no roll, no star-rating or accessory
 * factor), an empty id is passed over. Only while 004f9e80 runs (bst_in_drops: Libra and the menus read 00b34e90 too)
 * the chances become: 100% common -- rare 0, common 10000; 100% rare -- both 10000 (the rare one drops; an enemy with no
 * rare item gives its common one). The battle's own extra item (DatabaseBattleScene, 00b42870) is left as it is */
static int bst_in_drops;
static void XRC_CC bst_drop_roll(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x004f9e80u);
	bst_read();
	bst_in_drops = bst_drops;
	orig(c);
	bst_in_drops = 0;
}
static void XRC_CC bst_drop_entry(XCtx *c) {
	static XFn orig;
	u32 out = M32(c->esp + 4), slot = M32(c->esp + 8);
	int mode = bst_in_drops;
	if (!orig) orig = xrc_translation_of(0x00b34e90u);
	orig(c);
	if (!mode || slot > 1) return;
	if (bst_log) xrc_log("xrc: boost: drop slot %u (%.16s x%u): chance %u -> %u\n", slot, (const char *)(XM + out), (unsigned)M8(out + 0x12), (unsigned)M16(out + 0x10), mode == 1 && slot == 1 ? 0u : 10000u);
	M16(out + 0x10) = (u16)(mode == 1 && slot == 1 ? 0 : 10000);
}
/* (tools, XRC_BOOST_PROBE: a new party character -- its vtable's first entries, and the globals in .data / .bss pointing
 * to it or to a block holding it near its start) */
static void bst_probe_pc(u32 ps, u32 ch) {
	u32 vt = M32(ch), a, v, o;
	xrc_log("xrc: boost probe: chara %08x (params %08x) vt %08x: %08x %08x %08x %08x %08x %08x, side %d slot %d\n", ch, ps, vt,
	        M32(vt), M32(vt + 4), M32(vt + 8), M32(vt + 12), M32(vt + 16), M32(vt + 20), bst_side(ch), bst_slot(ch));
	for (a = 0x0269e000u; a < 0x02872000u; a += 4) {
		v = M32(a);
		if (v == ch || v == ps) { xrc_log("xrc: boost probe:   [%08x] = %s\n", a, v == ch ? "chara" : "params"); continue; }
		if (v < 0x10000u || v - ch + 0x01000000u >= 0x02000000u) continue; /* (only a block within 16 MB of it) */
		for (o = 0; o < 0x200; o += 4) if (M32(v + o) == ch) { xrc_log("xrc: boost probe:   [%08x] = %08x, +%x = chara\n", a, v, o); break; }
	}
}
/* a party character's parameter set, as 004b8270 recomputes it: kept (once) for F2 in a battle */
static void bst_pc_add(u32 ps, u32 ch) {
	int k;
	for (k = 0; k < bst_npc; k++) if (bst_pc[k].ps == ps) { bst_pc[k].ch = ch; bst_pc[k].vt = M32(ch); return; }
	if (bst_npc == BST_PC) { memmove(&bst_pc[0], &bst_pc[1], sizeof bst_pc[0] * (BST_PC - 1)); bst_npc--; }
	bst_pc[bst_npc].ps = ps; bst_pc[bst_npc].ch = ch; bst_pc[bst_npc].vt = M32(ch);
	bst_npc++;
	if (bst_probe) bst_probe_pc(ps, ch);
}
/* one still a party character: its set still its own, the same class, on the party's side */
static int bst_pc_live(int k) { return M32(bst_pc[k].ps + 0x688) == bst_pc[k].ch && M32(bst_pc[k].ch) == bst_pc[k].vt && bst_party(bst_pc[k].ch); }
/* F2: the party's characters' max HP, Strength and Magic recomputed (by the game: 004b8270, and so bst_param), HP scaled */
static void bst_stats_apply(XCtx *c) {
	static const u32 idx[3] = {1, 5, 6};
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx;
	int k, j, n = 0;
	bst_rescale = 1;
	for (k = 0; k < bst_npc; k++) {
		if (!bst_pc_live(k)) continue;
		for (j = 0; j < 3; j++) { c->ecx = bst_pc[k].ps; xrc_call_guest(c, 0x004b8270u, 1, &idx[j]); }
		n++;
	}
	bst_rescale = 0;
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (bst_log || bst_probe) xrc_log("xrc: boost: max stats %s: %d of %d party characters recomputed\n", bst_stats ? "on" : "off", n, bst_npc);
}
/* F3 on / off: the real gil kept, or put back */
static void bst_gil_set(int on) {
	u32 b = M32(0x0282b230u);
	if (on) {
		bst_gil_have = 0;
		if (b) { bst_gil_real = M32(b + 0x2578); bst_gil_have = 1; M32(b + 0x2578) = 999999999u; }
	} else if (b && bst_gil_have)
		M32(b + 0x2578) = bst_gil_real;
	bst_gil = on;
	if (bst_log) xrc_log("xrc: boost: max gil %s: gil %u (real %u)\n", on ? "on" : "off", b ? M32(b + 0x2578) : 0u, bst_gil_real);
}
/* F8: character record n (0 if none, or not there) and the number of a record (-1: not one) */
static u32 bst_chr(u32 b, int n) { u32 r = b + 0x8be0u + (u32)n * 0xf30u; return b && (M32(r + 0xc6c) & 1u) ? r : 0; }
static int bst_chr_n(u32 b, u32 r) {
	u32 o = r - b - 0x8be0u;
	return b && o % 0xf30u == 0 && o / 0xf30u < BST_CHR ? (int)(o / 0xf30u) : -1;
}
/* max CP on: each character's CP the game set itself taken as its real CP (one not seen yet; or a value other than the
 * lock: a set, a loaded save, a new record), then locked at 999,999. Once a frame and after each change */
static void bst_cp_hold(void) {
	u32 b = M32(0x0282b230u), r, v;
	int n;
	if (!b) return;
	if (b != bst_cp_base) { memset(bst_cp_have, 0, sizeof bst_cp_have); bst_cp_base = b; }
	for (n = 0; n < BST_CHR; n++) {
		if (!(r = bst_chr(b, n))) { bst_cp_have[n] = 0; continue; }
		v = M32(r + 0xc80);
		if (!bst_cp_have[n] || v != BST_CP_MAX) {
			if (bst_log && (!bst_cp_have[n] || v != bst_cp_real[n])) xrc_log("xrc: boost: cp %d: real %u (the game's)\n", n, v);
			bst_cp_real[n] = v; bst_cp_have[n] = 1;
		}
		if (v != BST_CP_MAX) M32(r + 0xc80) = BST_CP_MAX;
	}
}
/* the lock back on every record (after the game changed CP: its real CP kept as it is) */
static void bst_cp_relock(void) {
	u32 b = M32(0x0282b230u), r;
	int n;
	if (b != bst_cp_base) { bst_cp_hold(); return; }
	for (n = 0; n < BST_CHR; n++) if ((r = bst_chr(b, n)) != 0 && bst_cp_have[n]) M32(r + 0xc80) = BST_CP_MAX;
}
/* F8 on / off: the real CP kept, or put back */
static void bst_cp_set(int on) {
	u32 b = M32(0x0282b230u), r;
	int n;
	if (on) {
		memset(bst_cp_have, 0, sizeof bst_cp_have);
		bst_cp_base = b;
		bst_cp = 1;
		bst_cp_hold();
	} else {
		if (b && b == bst_cp_base)
			for (n = 0; n < BST_CHR; n++)
				if ((r = bst_chr(b, n)) != 0 && bst_cp_have[n]) {
					if (bst_log) xrc_log("xrc: boost: cp %d: %u back\n", n, bst_cp_real[n]);
					M32(r + 0xc80) = bst_cp_real[n];
				}
		bst_cp = 0;
	}
}
/* 00b6ffd0 (thiscall (delta), ret 4: a character record): CP + delta (to 999,999), the CP earned + delta (to
 * 999,999,999). With max CP on: the real CP + delta as the game would, the lock kept */
static void XRC_CC bst_cp_add(XCtx *c) {
	static XFn orig;
	u32 r = c->ecx, b = M32(0x0282b230u);
	s32 d = (s32)M32(c->esp + 4);
	int n;
	if (!orig) orig = xrc_translation_of(0x00b6ffd0u);
	bst_read();
	if (!bst_cp || (n = bst_chr_n(b, r)) < 0) { orig(c); return; }
	if (b != bst_cp_base || !bst_cp_have[n]) bst_cp_hold();
	{
		s64 v = (s64)bst_cp_real[n] + d;
		bst_cp_real[n] = v < 0 ? 0u : v > BST_CP_MAX ? BST_CP_MAX : (u32)v;
		bst_cp_have[n] = 1;
	}
	if (bst_log) xrc_log("xrc: boost: cp %d: %+d -> real %u\n", n, d, bst_cp_real[n]);
	orig(c);
	M32(r + 0xc80) = BST_CP_MAX;
}
/* 00b694e0 (cdecl (character id, cost)): CP - cost (the Crystarium). With max CP on: free -- the real CP kept */
static void XRC_CC bst_cp_spend(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00b694e0u);
	bst_read();
	if (!bst_cp) { orig(c); return; }
	if (bst_log) xrc_log("xrc: boost: cp spent %d by character %d: free\n", (s32)M32(c->esp + 8), (s32)M32(c->esp + 4));
	orig(c);
	bst_cp_relock();
}
/* 00b6e600 (thiscall, a virtual: the party data read from a save): after it, the gil and CP there are the real ones --
 * taken at the next frame even when they are the boosters' caps */
static int rp_wait, as_back; /* (Airship, below: a visit's end waiting for its party change, then its jump) */
static int ngp_pick; /* (Airship, below: NEW GAME PLUS picked at the title -- the new game to be made one) */
static int hard_pick; /* (below: HARD picked at the title -- the new game to be marked a Hard Mode one) */
static int kz_pick;   /* (Kaizo, below: KAIZO picked at the title -- the new game to be marked a Kaizo one) */
static int kz_is(void); /* (Kaizo: the loaded game a Kaizo one) */
static void hc_loaded(void); /* (Hardcore Mode, below) */
static void XRC_CC bst_load(XCtx *c) {
	static XFn orig;
	u32 self = c->ecx;
	if (!orig) orig = xrc_translation_of(0x00b6e600u);
	orig(c);
	if (self != M32(0x0282b230u)) return; /* (only the game's own party data: not a copy read elsewhere) */
	rp_wait = as_back = 0; /* (a save loaded: no visit's end to finish) */
	ngp_pick = 0;          /* (nor a New Game Plus to make: a loaded game is what it is) */
	hard_pick = 0;
	kz_pick = 0;
	hc_loaded();
	bst_gil_have = 0;
	memset(bst_cp_have, 0, sizeof bst_cp_have);
	if (bst_log && (bst_gil || bst_cp)) xrc_log("xrc: boost: party data loaded: gil and CP taken as the real ones\n");
}
/* 00e8b910 (cdecl (first, last, &step)): the game's update phases first .. last with the step -- at the main loop's
 * logic update (the call at 00e8a652) the keys taken, the step x the game speed (the INTERVAL phases after it, 00e8a6af,
 * get the same step), the gil held (once a frame). The play time ([[0282b230] + 0x2580], the same units: it adds the
 * step) keeps the real time: a call that added the step x N to it gets the real step added instead. */
int xrc_photo_step(int main_call, int step); /* (hle_dinput.c: Photo Mode, 2026-12-11) */
static void pose_frame(XCtx *c); /* (Photo Mode: per-character poses, below) */
static void XRC_CC bst_update(XCtx *c) {
	static XFn orig;
	static s32 real, scaled;
	static s64 carry;
	u32 ra = M32(c->esp), stp = M32(c->esp + 12), b, pt = 0;
	if (!orig) orig = xrc_translation_of(0x00e8b910u);
	bst_read();
	if (ra == 0x00e8a657u || ra == 0x00e8a6b4u) M32(stp) = (u32)xrc_photo_step(ra == 0x00e8a657u, (s32)M32(stp)); /* (Photo Mode's Cinematography: the world held -- hle_dinput.c) */
	if (ra == 0x00e8a657u) pose_frame(c);
	if (ra == 0x00e8a657u) {
		static unsigned nlog, nupd, nframe;
		int n;
		if (bst_keys) {
			int sp = __atomic_load_n(&xrc_boost_speed, __ATOMIC_ACQUIRE);
			unsigned p = __atomic_exchange_n(&xrc_boost_press, 0u, __ATOMIC_SEQ_CST), k;
			for (k = 0; k < bst_nkey; k++) if (bst_key_at[k] == nframe) p |= bst_key_mask[k];
			if (nframe++ == 0) bst_osd(0); /* (12-08 user: no note on screen -- kept (0 ms) for the F1 menu's rows, which read it) */
			if (p & 1u) { sp = sp >= 800 ? 100 : sp + 25; __atomic_store_n(&xrc_boost_speed, sp, __ATOMIC_RELEASE); } /* (tests, XRC_BOOST_KEYS mask 1: + 0.25x) */
			if (sp != bst_speed) { bst_speed = sp; p |= 1u; }
			if (p & 2u) { bst_stats = !bst_stats; bst_stats_apply(c); }
			if (p & 4u) bst_gil_set(!bst_gil);
			if (p & 8u) bst_one_hit = !bst_one_hit;
			if (p & 16u) bst_cp_set(!bst_cp);
			if (p & 32u) bst_cpx = bst_cpx >= 8 ? 1 : bst_cpx * 2;
			if (p & 64u) bst_drops = (bst_drops + 1) % 3;
			if (p & 127u) bst_osd(0);
			if (p & 128u) { /* (tests, XRC_BOOST_KEYS mask 128: the game gives every character 100 CP -- 00b69450, as a battle's) */
				u32 a = 100, eax = c->eax, ecx = c->ecx, edx = c->edx;
				xrc_call_guest(c, 0x00b69450u, 1, &a);
				c->eax = eax; c->ecx = ecx; c->edx = edx;
				xrc_log("xrc: boost: test: 100 CP given to all\n");
			}
			if (p & 256u) { /* (tests, mask 256: the game adds 500 gil -- 00b6c620) */
				u32 a = 500, eax = c->eax, ecx = c->ecx, edx = c->edx, b0 = M32(0x0282b230u);
				xrc_call_guest(c, 0x00b6c620u, 1, &a);
				c->eax = eax; c->ecx = ecx; c->edx = edx;
				xrc_log("xrc: boost: test: 500 gil added (gil %u, real %u)\n", b0 ? M32(b0 + 0x2578) : 0u, bst_gil_real);
			}
		}
		if (kz_is() && (bst_stats || bst_one_hit || bst_cpx > 1 || bst_drops)) { /* (Kaizo: game speed, max CP and max gil only -- 12-10 user: max gil too, no grinding) */
			if (bst_stats) { bst_stats = 0; bst_stats_apply(c); }
			bst_one_hit = 0; bst_cpx = 1; bst_drops = 0;
			bst_osd(0);
			xrc_log("xrc: kaizo: boosters but game speed, max CP and max gil off\n");
		}
		if (bst_cp) bst_cp_hold();
		if (bst_probe && nframe % 600 == 0)
			for (n = 0; n < bst_npc; n++)
				xrc_log("xrc: boost probe: frame %u: chara %08x %s (vt %08x, set's chara %08x, side %d)\n", nframe, bst_pc[n].ch,
				        bst_pc_live(n) ? "live" : "GONE", M32(bst_pc[n].ch), M32(bst_pc[n].ps + 0x688), bst_side(bst_pc[n].ch));
		n = nupd < bst_from ? (nupd++, 100) : bst_speed;
		real = (s32)M32(stp);
		if (bst_log && (nlog++ % 600) == 0) xrc_log("xrc: boost: step %d x %d (update %u, play time %u)\n", real, n, nlog - 1, M32(0x0282b230u) ? M32(M32(0x0282b230u) + 0x2580) : 0u);
		if (n != 100) { s64 t = (s64)real * n + carry; scaled = (s32)(t / 100); carry = t - (s64)scaled * 100; M32(stp) = (u32)scaled; }
		else { scaled = real; carry = 0; }
		if (bst_gil && (b = M32(0x0282b230u)) != 0) {
			u32 g = M32(b + 0x2578);
			if (!bst_gil_have) { bst_gil_real = g; bst_gil_have = 1; }
			else if (g != 999999999u) bst_gil_real = g; /* (a value of the game's own: a loaded save) */
			if (g != 999999999u) M32(b + 0x2578) = 999999999u;
		}
	}
	if (scaled == real || (ra != 0x00e8a657u && ra != 0x00e8a6b4u) || (s32)M32(stp) != scaled || !(b = M32(0x0282b230u))) {
		orig(c);
		return;
	}
	pt = M32(b + 0x2580);
	orig(c);
	if (M32(0x0282b230u) == b && M32(b + 0x2580) - pt == (u32)scaled) M32(b + 0x2580) = pt + (u32)real;
}
/* 00b6c620 (cdecl (delta)): gil + delta, clamped to 0 .. 999,999,999, returned. With max gil on the change goes to the
 * real gil; the game's stays at the cap */
static void XRC_CC bst_gil_add(XCtx *c) {
	static XFn orig;
	u32 b;
	s64 v;
	if (!orig) orig = xrc_translation_of(0x00b6c620u);
	bst_read();
	if (!bst_gil) { orig(c); return; }
	v = (s64)bst_gil_real + ((s32)M32(c->esp + 4) > 0 ? (s32)M32(c->esp + 4) : 0); /* (gil spent meanwhile is free) */
	bst_gil_real = v < 0 ? 0u : v > 999999999 ? 999999999u : (u32)v;
	bst_gil_have = 1;
	orig(c);
	if ((b = M32(0x0282b230u)) != 0) M32(b + 0x2578) = 999999999u;
	c->eax = 999999999u;
}
/* 00b6c5c0 (cdecl (value)): gil = value, clamped (the scripts' set). With max gil on the value is the real gil's */
static void XRC_CC bst_gil_put(XCtx *c) {
	static XFn orig;
	u32 b;
	s32 v = (s32)M32(c->esp + 4);
	if (!orig) orig = xrc_translation_of(0x00b6c5c0u);
	bst_read();
	if (!bst_gil) { orig(c); return; }
	bst_gil_real = v < 0 ? 0u : v > 999999999 ? 999999999u : (u32)v;
	bst_gil_have = 1;
	orig(c);
	if ((b = M32(0x0282b230u)) != 0) M32(b + 0x2578) = 999999999u;
}
static void hc_hp(XCtx *c, u32 ch, s32 got); /* (Hardcore Mode, below: a party member's KO) */
static int hc_party_lethal(u32 ch);
static void hc_seen(u32 ch);
/* 0046e6b0 (thiscall (delta), ret 4): a battle character's HP + delta (returns the change made) */
static void XRC_CC bst_add_hp(XCtx *c) {
	static XFn orig;
	u32 ch = c->ecx, d = M32(c->esp + 4);
	int side = bst_side(ch);
	if (!orig) orig = xrc_translation_of(0x0046e6b0u);
	bst_read();
	if (bst_one_hit && (s32)d < 0 && ((1u << (side & 31)) & 0xa2u)) M32(c->esp + 4) = 0xc0000001u;
	if ((s32)d < 0 && bst_party(ch) && hc_party_lethal(ch)) M32(c->esp + 4) = 0xc0000001u; /* (tools, XRC_HC_TEST=1: the party's hits lethal; 2: but the leader's) */
#ifndef XRC_NO_TOOLS
	{ /* XRC_TEST_LOW_HP=1 (tools; tests of the low-HP screen effects): a party member hit is left at 15% of its max HP */
		static int lo = -1;
		if (lo < 0) lo = xrc_tool_env("XRC_TEST_LOW_HP") != 0;
		if (lo && (s32)d < 0 && bst_party(ch)) {
			s32 hp = (s32)M32(ch + 0x290), to = (s32)M32(ch + 0x6c8) * 15 / 100;
			if (hp > to) M32(c->esp + 4) = (u32)(to - hp); else M32(c->esp + 4) = hp > 1 ? (u32)-1 : 0u; /* (then 1 HP a hit: the hits at low HP) */
		}
	}
#endif
	if (bst_log)
		xrc_log("xrc: boost: hp %08x side %d slot %d: %d %+d (max %d, floor %d)\n", ch, side, bst_slot(ch), (s32)M32(ch + 0x290),
		        (s32)M32(c->esp + 4), (s32)M32(ch + 0x6c8), (s32)M32(ch + 0x29c));
	orig(c);
	hc_hp(c, ch, (s32)c->eax);
	{ /* controller vibration (hle_dinput.c xrc_vibrate, XRC_VIBRATION; 2026-11-30): HP lost -- by a party member, a pulse on
	   * both motors, stronger and longer the bigger its share of the max HP (a scratch 0.35 for 0.12 s, half the max HP or
	   * more the full strength for 0.4 s); by an enemy (the party's hits landing), a light tick on the high motor */
		s32 got = (s32)c->eax, mx = (s32)M32(ch + 0x6c8);
		if (got < 0) {
			if (bst_party(ch)) {
				float f = mx > 0 ? (float)-got / (float)mx : 0.1f;
				if (f > 0.5f) f = 0.5f;
				xrc_vibrate(0.35f + f * 1.3f, 0.2f + f, 120u + (unsigned)(f * 560.0f));
			} else if ((1u << (side & 31)) & 0xa2u) xrc_vibrate(0.0f, 0.3f, 60u);
		}
	}
}
/* 004b8270 (thiscall (idx), ret 4): a battle character's parameter set (chara + 0x2c4: pages of 64 dwords, page 4 the
 * effective values; its character at +0x688) recomputes parameter idx's effective value (004b84b0, to +0x400 + idx * 4)
 * -- each change of a base value or a modifier (004b52f0) does. After it, on the party's side (the character's +0x270
 * bits 12..15: 0 or 3, as 0046d8d0), with max stats: max HP (1) 99,999, Strength (5) and Magic (6) 9,999 (kept x 100
 * there: 999,900; their limits, 004b84b0's table 010a2950 by the type 010a2850[idx], are 1 .. 2^31 - 1). When the max HP
 * changes by that -- or by F2's recompute, either way --, the HP keep their share of it (rounded up: alive stays alive).
 * Each party character's set is kept for F2 (bst_pc). */
static void XRC_CC bst_param(XCtx *c) {
	static XFn orig;
	u32 ps = c->ecx, idx = M32(c->esp + 4), ch, was, now, maxv, game;
	int ours = 0;
	if (!orig) orig = xrc_translation_of(0x004b8270u);
	bst_read();
	if (idx == 1u && (ch = M32(ps + 0x688)) != 0) hc_seen(ch); /* (Hardcore Mode: the battle's party) */
	if ((!bst_keys && !bst_stats && !bst_log) || (idx != 1 && idx != 5 && idx != 6) || !(ch = M32(ps + 0x688))) { orig(c); return; }
	was = M32(ps + 0x400 + idx * 4);
	orig(c);
	now = M32(ps + 0x400 + idx * 4);
	if (!bst_party(ch)) {
		if (bst_log) xrc_log("xrc: boost: param %u of %08x (side %d slot %d) = %d (was %d)\n", idx, ch, bst_side(ch), bst_slot(ch), (s32)now, (s32)was);
		return;
	}
	if (bst_keys) bst_pc_add(ps, ch);
	game = now;
	maxv = idx == 1 ? 99999u : 999900u; /* (Strength and Magic are kept x 100: 9,999 as the game shows them) */
	if (bst_stats && now < maxv) { M32(ps + 0x400 + idx * 4) = now = maxv; ours = 1; }
	if (idx == 1 && (ours || bst_rescale) && (s32)was > 0 && now != was) {
		u32 hp = M32(ch + 0x290);
		if ((s32)hp > 0) {
			unsigned long long v = ((unsigned long long)hp * now + was - 1) / was;
			M32(ch + 0x290) = (u32)(v < 1 ? 1 : v > now ? now : v);
		}
	}
	if (bst_log)
		xrc_log("xrc: boost: param %u of %08x (side %d slot %d) = %d (was %d, the game's %d; HP %d)\n", idx, ch, bst_side(ch), bst_slot(ch),
		        (s32)now, (s32)was, (s32)game, (s32)M32(ch + 0x290));
}
/* 00f061e0 (thiscall (view-projection matrix, pass mask), ret 8): an AABB tree's (CDev.Engine.Dw.Renderer.AabbTreeScene)
 * visible objects for one pass -> the vector at this + 0x128 (begin +0x12c, end +0x130; room for (+0x118 + 15) & ~15
 * reserved first). The matrix: 16 floats, row-vector (clip = v * M; 00f06720 makes the planes from its columns). The
 * leaves: +0x108, +0x118 of them, 12 bytes {object, key (-1: removed), order}. An object: +0x30 its world matrix
 * (rows of 4 floats, translation in the fourth), +0x70 its local box (min xyzw, max xyzw: 00f01f40 tests that box
 * through that matrix), +0xa0 flags (the pass mask bits, 0x80 skinned). 00ed0020 draws the list (the eax it returns).
 * Characters vanishing (Android players, 2026-11-28): with long frames the game steps its logic by several 1/60 s ticks
 * at once, and the tree's culling then drops characters from the lists (x86 reproduces it with XRC_TIME_SCALE=6
 * XRC_TIME_SCALE_AT=60, with the octree walk's frustum tests switched off too -- not the GPU, not ARM math; desktops at
 * 60 fps never see it). Here every object of the tree with the pass's mask whose box centre is within XRC_NEAR_DIST of
 * the camera (world units, about metres; default FV_NEAR; 0 = the game's lists alone) is listed too, whatever the
 * culling said. The camera: the tree's main view's (its pass with mask 1) eye, the point that matrix maps to clip x = y = w = 0,
 * kept for each tree (each scene has its own camera); the tree's other passes (the shadows': orthographic, no eye) use it. The leaves are read each call (a tree has a few hundred:
 * cheap; nothing kept between calls, so never a removed or freed object). An object is listed once (00ed0020 links
 * same-bucket characters through +0x11c: a duplicate would loop). */
#define FV_NEAR 80.0f   /* world units (x86 at XRC_TIME_SCALE=6: 40 still left some gaps, 80 none) */
#define FV_SET 8192u    /* (the listed-objects set: a power of two) */
static struct { u32 ob, stamp; } fv_set[FV_SET];
static u32 fv_stamp;
#define FV_TREES 16u
static struct { u32 tree, used; float eye[3]; } fv_cam[FV_TREES]; /* (each tree's camera; used 0: free) */
static u32 fv_used;
static float fv_eye[3]; /* (the camera of the tree being listed) */
static float fv_f(u32 a) { float f; u32 v = M32(a); memcpy(&f, &v, 4); return f; }
/* the eye of a perspective matrix at m: solves v . col0 + m30 = 0, v . col1 + m31 = 0, v . col3 + m33 = 0 */
static int fv_eye_of(u32 m, float *e) {
	float a[3][3], b[3], d;
	int r, j, cols[3] = {0, 1, 3};
	for (r = 0; r < 3; r++) {
		for (j = 0; j < 3; j++) a[r][j] = fv_f(m + 4 * (j * 4 + cols[r]));
		b[r] = -fv_f(m + 4 * (12 + cols[r]));
	}
	d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
	if (!(d > 1e-12f || d < -1e-12f)) return 0; /* (orthographic: no eye) */
	e[0] = (b[0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (b[1] * a[2][2] - a[1][2] * b[2]) + a[0][2] * (b[1] * a[2][1] - a[1][1] * b[2])) / d;
	e[1] = (a[0][0] * (b[1] * a[2][2] - a[1][2] * b[2]) - b[0] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * b[2] - b[1] * a[2][0])) / d;
	e[2] = (a[0][0] * (a[1][1] * b[2] - b[1] * a[2][1]) - a[0][1] * (a[1][0] * b[2] - b[1] * a[2][0]) + b[0] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])) / d;
	return e[0] > -1e7f && e[0] < 1e7f && e[1] > -1e7f && e[1] < 1e7f && e[2] > -1e7f && e[2] < 1e7f; /* (false for NaN too) */
}
/* the squared distance of an object's box centre (through its world matrix) from the eye; huge when not finite */
static float fv_dist2(u32 ob) {
	float c[3], w[3], d2;
	int i;
	for (i = 0; i < 3; i++) c[i] = (fv_f(ob + 0x70 + 4 * i) + fv_f(ob + 0x80 + 4 * i)) * 0.5f;
	for (i = 0; i < 3; i++)
		w[i] = c[0] * fv_f(ob + 0x30 + 4 * i) + c[1] * fv_f(ob + 0x40 + 4 * i) + c[2] * fv_f(ob + 0x50 + 4 * i) + fv_f(ob + 0x60 + 4 * i) - fv_eye[i];
	d2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
	return d2 >= 0 && d2 < 1e30f ? d2 : 1e30f;
}
static void XRC_CC m_tree_visible(XCtx *c) {
	static XFn orig;
	static float near2 = -1;
	u32 t = c->ecx, m = M32(c->esp + 4), mask = M32(c->esp + 8), n, base, b, e0, j, k, q;
	unsigned i;
	float e[3];
	if (!orig) orig = xrc_translation_of(0x00f061e0u);
	if (near2 < 0) { const char *s = xrc_getenv("XRC_NEAR_DIST"); float d = s ? (float)atof(s) : FV_NEAR; near2 = d > 0 ? d * d : 0; }
	orig(c);
	if (near2 <= 0) return;
	{ /* (the tree's camera: its main view's, the latest) */
		unsigned s, old = 0;
		for (s = 0; s < FV_TREES && !(fv_cam[s].used && fv_cam[s].tree == t); s++) if (fv_cam[s].used < fv_cam[old].used) old = s;
		if (mask == 1 && m && fv_eye_of(m, e)) {
			if (s == FV_TREES) { s = old; fv_cam[s].tree = t; }
			memcpy(fv_cam[s].eye, e, sizeof e);
			fv_cam[s].used = ++fv_used;
		}
		if (s == FV_TREES) return; /* (no main view seen for this tree yet) */
		memcpy(fv_eye, fv_cam[s].eye, sizeof fv_eye);
	}
	n = M32(t + 0x118); base = M32(t + 0x108); b = M32(t + 0x12c); e0 = M32(t + 0x130);
	if (!n || !base || !b || e0 < b || (e0 - b) / 4 > n) return;
	k = (e0 - b) / 4;
	if (!++fv_stamp) { memset(fv_set, 0, sizeof fv_set); fv_stamp = 1; }
#define FV_H(o) (((o) * 2654435761u) >> 19) /* (13 bits: FV_SET) */
	for (q = 0; q < k; q++) { /* (what the pass lists already) */
		u32 ob = M32(b + 4 * q);
		for (i = FV_H(ob); fv_set[i].stamp == fv_stamp && fv_set[i].ob != ob; i = (i + 1) & (FV_SET - 1)) {}
		fv_set[i].ob = ob; fv_set[i].stamp = fv_stamp;
	}
	for (j = 0; j < n && k < n && k < FV_SET / 2; j++) {
		u32 ob = M32(base + 12 * j);
		if (!ob || M32(base + 12 * j + 4) == 0xffffffffu || (M32(ob + 0xa0) & mask) != mask) continue;
		for (i = FV_H(ob); fv_set[i].stamp == fv_stamp && fv_set[i].ob != ob; i = (i + 1) & (FV_SET - 1)) {}
		if (fv_set[i].stamp == fv_stamp) continue; /* (listed already: the game's list, or this leaf twice) */
		if (fv_dist2(ob) >= near2) continue;
		fv_set[i].ob = ob; fv_set[i].stamp = fv_stamp;
		M32(b + 4 * k) = ob; k++;
	}
#undef FV_H
	M32(t + 0x130) = b + 4 * k;
}
/* Cutscene blur switch (2026-11-30; XRC_CUTSCENE_BLUR=0, live: launcher Cutscene Blur, in-game menu). A real-time cutscene's
 * depth of field and blur come from its timeline clips (registered by 00e8d7d0): DepthOfFieldClip (vtable 026648e0 -- setup
 * 00fde950, per-frame 00fdf120 -> 00fdf270, end 00fdf1c0) and BlurClip (vtable 026650b8 -- 00fe3cf0, 00fe4230 -> 00fe4390,
 * 00fe42d0). Each writes the scene's effect state through clip+0x24 -> vtbl[0x18] (0063cf80: its +0x1c), an object with
 * vtable 025b1c30: vtbl[0x3c] 00b0d9f0 copies the 32-byte depth of field block (dword 0 on, then the focus distances and
 * blur amounts: 1, 6.0, 3.0, 10, 2, 10, 0.85, 0.7 in the opening) to [+4]+0x1c4; vtbl[0x4c] 00b0da50 the blur block (byte 0
 * on) to [+4]+0x1f0, and each passes it on at once (vtbl[0x1c] 00b164a0). Off: while a clip method runs, the setters are
 * handed the block with its "on" cleared (cb_dof_set / cb_blur_set: the setups' calls, through the vtable), and after each
 * clip method the stored flags are cleared too (the per-frame call into 00b0d9f0, devirtualized in 00fdf270 and so not
 * hooked, copies the stored block: it stays off; and a switch to Off mid-cutscene takes effect at the next frame). Setup-only
 * clips (no per-frame call) are why the setters themselves are hooked. The field's and battles' own effects never pass
 * through these clips (cb_in: the setters change nothing outside them). Verified headless 2026-11-30 by XRC_TRACE_RT: the
 * opening cutscene's depth of field pass (1280x720 -> 320x180 x3 -> 1280x720) gone. XRC_CUTSCENE_BLUR_LOG=1 (tools): each clear. */
#include "xrc_env.h"
static int cb_off(void) {
	static int off = -1;
	static unsigned g;
	if (off < 0 || XRC_ENV_CHANGED(g)) { const char *e = xrc_getenv("XRC_CUTSCENE_BLUR"); off = e && *e == '0'; }
	return off;
}
static int cb_in; /* a cutscene clip method running (the setters' calls from it) */
static void cb_clear(u32 clip, int blur) {
	u32 obj, t, d;
	if (!clip || !(obj = M32(clip + 0x24)) || M32(M32(obj) + 0x18) != 0x0063cf80u) return;
	if (!(t = M32(obj + 0x1c)) || M32(t) != 0x025b1c30u || !(d = M32(t + 4))) return;
	if (blur ? M8(d + 0x1f0) != 0 : M32(d + 0x1c4) != 0) {
		if (blur) M8(d + 0x1f0) = 0; else M32(d + 0x1c4) = 0;
#ifndef XRC_NO_TOOLS
		static int lg = -1;
		static unsigned long long n;
		if (lg < 0) lg = xrc_getenv("XRC_CUTSCENE_BLUR_LOG") != 0;
		if (lg && ((++n) <= 8 || (n & (n - 1)) == 0)) xrc_log("xrc: cutscene blur: %s off (clip %08x, state %08x, clear %llu)\n", blur ? "blur" : "depth of field", clip, d, n);
#endif
	}
}
#define CB_CLIP(name, addr, blur)                                                                                        \
	static void XRC_CC name(XCtx *c) {                                                                                   \
		static XFn orig;                                                                                                 \
		u32 self = c->ecx;                                                                                               \
		if (!orig) orig = xrc_translation_of(addr);                                                                      \
		cb_in++;                                                                                                         \
		orig(c);                                                                                                         \
		cb_in--;                                                                                                         \
		if (cb_off()) cb_clear(self, blur);                                                                              \
	}
CB_CLIP(cb_dof_setup, 0x00fde950u, 0)
CB_CLIP(cb_dof_frame, 0x00fdf120u, 0)
CB_CLIP(cb_dof_end, 0x00fdf1c0u, 0)
CB_CLIP(cb_blur_setup, 0x00fe3cf0u, 1)
CB_CLIP(cb_blur_frame, 0x00fe4230u, 1)
CB_CLIP(cb_blur_end, 0x00fe42d0u, 1)
/* the setters (thiscall, (clip, block*), ret 8): the block's "on" cleared before it is copied */
static void XRC_CC cb_dof_set(XCtx *c) {
	static XFn orig;
	u32 p = M32(c->esp + 8);
	if (!orig) orig = xrc_translation_of(0x00b0d9f0u);
	if (cb_in && p && cb_off()) M32(p) = 0;
	orig(c);
}
static void XRC_CC cb_blur_set(XCtx *c) {
	static XFn orig;
	u32 p = M32(c->esp + 8);
	if (!orig) orig = xrc_translation_of(0x00b0da50u);
	if (cb_in && p && cb_off()) M8(p) = 0;
	orig(c);
}
/* ---- Accessorize (issue #58, XRC_ACCESSORIZE=1; clean-room, after the Nexus mod of that name): up to 7 accessories a
 * character. The record's equipment ([0282b230] + 0x8be0 + n x 0xf30, +0xd88: 8 dwords -- the weapon, then 7, the game
 * using 4; -1 empty) is summed whole by the derived stats (00b70f10: passives, stats), so slots 5-7 count as the first
 * four do; only the Equipment screen shows four rows (009aabb0 (thiscall member, ret 4) fills them: for i < 4,
 * 00b6bf60 getEquip(out, char, i + 1)). It gets a second page: R3 / L3 or Page Up / Down there (hle_dinput.c
 * xrc_acz_toggle) switch its accessory rows to slots 5-7 -- while that page is up getEquip (00b6bf60, cdecl (out, char,
 * slot)), setEquip (00b6be30, cdecl (char, slot, item)) and the slot count (00b6bdb0, cdecl (char): the record's +0xc7c,
 * 1 + the Crystarium's accessory nodes, at most 4) see slot s as s + 4, the count as the extra slots: one for each
 * accessory node owned (count - 1, so 7 at the end), Equip / Optimize / Remove working on that page as on the first.
 * Turned off: slots 5-7 emptied (their accessories back), the next time the main menu is up. */
static int acz_page, acz_in, acz_on_cache = -1, acz_refresh;
static unsigned acz_g, acz_seen_toggle;
static u32 acz_screen; /* (009aabb0's this: the Equipment screen) */
extern volatile unsigned xrc_acz_toggle;
extern volatile unsigned long long xrc_acz_watch_us;
static int acz_on(void) {
	if (acz_on_cache < 0 || XRC_ENV_CHANGED(acz_g)) { const char *e = xrc_getenv("XRC_ACCESSORIZE"); acz_on_cache = e && *e == '1'; }
	return acz_on_cache && !kz_is(); /* (Kaizo: off) */
}
static int acz_paged(void) { return acz_page && acz_in && acz_on(); }
/* (the calls remapped -- by their return address: the Equipment screen's rows (009aabb0's loop), the chosen row's item
 * (009aa280, 009ab510), Equip (009a97e0) and Optimize (009a6ed0); not the screens' whole-equipment snapshots (009a9840 /
 * 009ab860: all 8 read, for the stats and passives shown -- 009a9840's candidate preview gets the chosen slot + 4 instead,
 * acz_preview) */
static int acz_site(u32 ret) {
	switch (ret) {
	case 0x009ab0dcu: case 0x009aa2bfu: case 0x009ab60du: /* (getEquip) */
	case 0x009a6f48u: case 0x009a6fecu: case 0x009a7021u: case 0x009a981fu: /* (setEquip) */
	case 0x009ab091u: case 0x00b2698cu: /* (the slot count: 009aabb0's; 00b26980's, inlined into Optimize -- and into
	                                     * other screens', not called while the Equipment screen is up) */
		return 1;
	}
	return 0;
}
static void acz_osd(void) {
	const char *l[2];
	l[0] = acz_page ? "ACCESSORIES 5-7" : "ACCESSORIES 1-4";
	l[1] = "R3 / PAGE DOWN: SWITCH";
	xrc_osd_show(l, 2, 2500);
}
static void XRC_CC acz_get(XCtx *c) {
	static XFn orig;
	u32 slot = M32(c->esp + 12);
	if (!orig) orig = xrc_translation_of(0x00b6bf60u);
	if (acz_paged() && slot >= 1 && slot <= 4 && acz_site(M32(c->esp))) {
		if (slot == 4) { u32 out = M32(c->esp + 4); M32(out) = 0xffffffffu; c->eax = out; xrc_cdecl_ret(c); return; } /* (row 4: no slot 8) */
		M32(c->esp + 12) = slot + 4;
		orig(c);
		M32(c->esp + 12) = slot; /* (the caller's argument back: cdecl, the caller may read it) */
		return;
	}
	orig(c);
}
static void XRC_CC acz_set(XCtx *c) {
	static XFn orig;
	u32 slot = M32(c->esp + 8);
	if (!orig) orig = xrc_translation_of(0x00b6be30u);
	if (acz_paged() && slot >= 1 && slot <= 4 && acz_site(M32(c->esp))) {
		if (slot == 4) { xrc_cdecl_ret(c); return; }
		M32(c->esp + 8) = slot + 4;
		orig(c);
		M32(c->esp + 8) = slot;
		return;
	}
	orig(c);
}
static void XRC_CC acz_count(XCtx *c) {
	static XFn orig;
	u32 ret = M32(c->esp);
	if (!orig) orig = xrc_translation_of(0x00b6bdb0u);
	orig(c);
	if (acz_paged() && acz_site(ret)) { s32 n = (s32)(signed char)c->eax - 1; c->eax = (u32)(n < 0 ? 0 : n > 3 ? 3 : n); }
}
static void XRC_CC acz_preview(XCtx *c) { /* (009a9840, thiscall: a candidate's stats; the chosen slot is the row list's +0xe4) */
	static XFn orig;
	u32 w = 0, s = 0;
	if (!orig) orig = xrc_translation_of(0x009a9840u);
	if (acz_paged() && c->ecx >= 0x10000u && (w = M32(c->ecx + 0xa0u)) >= 0x10000u && (s = M32(w + 0xe4u)) >= 1u && s <= 3u) M32(w + 0xe4u) = s + 4u;
	else w = 0;
	orig(c);
	if (w && M32(w + 0xe4u) == s + 4u) M32(w + 0xe4u) = s;
}
/* (00b4e410, thiscall: a character's passives from 8 equipment ids (+0x104) into its object (0x2a0 bytes): the stats
 * (+4, 64 dwords), the abilities list A (+0x128, 16-byte names, count +0x294 -- 00b70f10 copies it into the record's
 * +0xeb8, which holds 7: what battles use), the shown lists B / C (+0x198, +0x208) with their values (+0x278; count
 * +0x298), flags (+0x29c). Every list holds 7: the weapon's, 4 accessories' and 2 synthesized abilities at most in the
 * game. More -- 7 accessories -- wrote past them (each into the next: garbage values on the Equipment screen, from 10
 * on past the object: the stack). So with more than 5 items the call runs first on a copy on the stack below (room to
 * spare), all items: its stats kept; if a list went past 7, the last accessories are left out (on further copies)
 * until all fit, the call made on the object with those, the full stats put back: every accessory's stat bonuses
 * count, and the abilities (A) of all of them too when they fit A's 7 (the shown lists run past theirs, not into A):
 * only the shown lists lose the last ones. */
static void XRC_CC acz_passives(XCtx *c) {
	static XFn orig;
	static int said;
	u32 th = c->ecx, sp0 = c->esp, ret = M32(c->esp), items[8], stats[64], abil[0x70 / 4 + 1], base, S, k, n = 0, drop = 0, eax;
	int have_abil = 0;
	if (!orig) orig = xrc_translation_of(0x00b4e410u);
	if (th < 0x10000u) { orig(c); return; }
	for (k = 0; k < 8; k++) if ((items[k] = M32(th + 0x104u + 4u * k)) != 0xffffffffu) n++;
	if (n <= 5) { orig(c); return; } /* (as in the game: the weapon and 4 accessories) */
	base = (sp0 - 0x1000u) & ~0xfu; /* (the copy at base + 0x100: 0x2a0 bytes and room for lists run past; the calls below base) */
	S = base + 0x100u;
	for (;;) {
		memcpy(xrc_mem + S, xrc_mem + th, 0x2a0u);
		for (k = 0; k < 8; k++) M32(S + 0x104u + 4u * k) = items[k];
		c->ecx = S; c->esp = base;
		xrc_call_fn(c, orig, 0x00b4e410u, 0, 0);
		c->esp = sp0;
		if (!drop) { /* (all items: the stats; the abilities too if they fit -- the shown lists run past theirs, not into A) */
			memcpy(stats, xrc_mem + S + 4u, sizeof stats);
			if ((have_abil = M32(S + 0x294u) <= 7u)) { memcpy(abil, xrc_mem + S + 0x128u, 0x70u); abil[0x70 / 4] = M32(S + 0x294u); }
		}
		if (M32(S + 0x294u) <= 7u && M32(S + 0x298u) <= 7u) break;
		for (k = 7; k >= 1 && items[k] == 0xffffffffu; k--) {}
		if (k < 1) break; /* (the weapon alone: cannot be) */
		items[k] = 0xffffffffu; drop++;
	}
	if (drop && said++ < 8)
		xrc_log("xrc: Accessorize: over the game's 7 passives -- the last %u accessor%s not listed%s (the stats all count)\n", drop, drop == 1 ? "y" : "ies",
		        have_abil ? "" : ", nor its abilities applied");
	for (k = 0; k < 8; k++) { u32 t = M32(th + 0x104u + 4u * k); M32(th + 0x104u + 4u * k) = items[k]; items[k] = t; }
	c->ecx = th;
	orig(c); /* (the object itself: its lists within 7) */
	eax = c->eax;
	for (k = 0; k < 8; k++) M32(th + 0x104u + 4u * k) = items[k]; /* (the ids back) */
	if (drop) {
		memcpy(xrc_mem + th + 4u, stats, sizeof stats);
		if (have_abil) { memcpy(xrc_mem + th + 0x128u, abil, 0x70u); M32(th + 0x294u) = abil[0x70 / 4]; }
	}
	c->eax = eax;
	(void)ret;
#ifndef XRC_NO_TOOLS
	if (ret == 0x009abd02u) { /* (tools: XRC_ACZ_LOG=2 -- the Equipment panel's object, each change) */
		static u32 last[0xa8];
		const char *e = xrc_getenv("XRC_ACZ_LOG");
		if (e && *e == '2' && memcmp(last, xrc_mem + th, sizeof last)) {
			char b[0xa8 * 9 + 16]; int o = 0;
			memcpy(last, xrc_mem + th, sizeof last);
			for (k = 0; k < 0xa8; k++) o += snprintf(b + o, sizeof b - o, " %x", last[k]);
			xrc_log("xrc: acz: panel %08x:%s\n", th, b);
		}
	}
#endif
}
static void XRC_CC acz_member(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x009aabb0u);
	acz_screen = c->ecx;
	orig(c);
}
/* once a frame while the main menu is up (gm_update, before its update): the page, the keys, the clean-up when off */
static void acz_frame(XCtx *c, int screen) {
	unsigned t = __atomic_load_n(&xrc_acz_toggle, __ATOMIC_ACQUIRE);
	if (!acz_on()) {
		static unsigned long long last;
		unsigned long long now = xrc_now_us();
		acz_page = acz_in = 0;
		if (now - last >= 1000000ull) { /* (off: slots 5-7 emptied, once a second at most -- their accessories back to the inventory) */
			u32 g = M32(0x0282b230u), n, k, args[3], e = c->ecx;
			last = now;
			static const u8 party[6] = {13, 16, 14, 9, 17, 11}; /* (Lightning, Snow, Sazh, Fang, Vanille, Hope) */
			if (g >= 0x10000u) for (k = 0; k < 6; k++) {
				u32 r = g + 0x8be0u + party[k] * 0xf30u, j;
				n = party[k];
				for (j = 5; j < 8; j++) if (M32(r + 0xd88u + 4u * j) != 0xffffffffu) {
					args[0] = n; args[1] = j; args[2] = 0xffffffffu;
					xrc_call_guest(c, 0x00b6be30u, 3, args);
					xrc_log("xrc: Accessorize off: character %u's slot %u emptied\n", n, j);
				}
			}
			c->ecx = e;
		}
		acz_seen_toggle = t;
		return;
	}
	if (screen != 4) { /* (-1: a transition -- the screen 009aabb0 last showed kept; another screen: gone) */
		acz_page = acz_in = 0; acz_seen_toggle = t;
		if (screen >= 0) acz_screen = 0;
		return;
	}
	__atomic_store_n(&xrc_acz_watch_us, xrc_now_us(), __ATOMIC_RELEASE);
	if (!acz_in) { acz_in = 1; acz_page = 0; acz_osd(); }
	if (t != acz_seen_toggle) { acz_seen_toggle = t; acz_page ^= 1; acz_refresh = 1; acz_osd(); xrc_log("xrc: Accessorize: accessory slots %s (screen %08x)\n", acz_page ? "5-7" : "1-4", acz_screen); }
#ifndef XRC_NO_TOOLS
	{ /* (tools: XRC_ACZ_LOG=1 -- the shown character's equipment and passive list (+0xdb4) whenever they change) */
		static int lg = -1; static u32 last[8 + 64];
		if (lg < 0) { const char *e = xrc_getenv("XRC_ACZ_LOG"); lg = e && *e == '1'; }
		if (lg && acz_screen >= 0x10000u && M32(acz_screen + 0x90u) < 8u) {
			u32 ch = M32(acz_screen + 0x70u + 4u * M32(acz_screen + 0x90u)), g = M32(0x0282b230u), r, cur[8 + 64], k;
			if (ch < 64u && g >= 0x10000u) {
				r = g + 0x8be0u + ch * 0xf30u;
				for (k = 0; k < 8; k++) cur[k] = M32(r + 0xd88u + 4u * k);
				for (k = 0; k < 64; k++) cur[8 + k] = M32(r + 0xdb4u + 4u * k);
				if (memcmp(cur, last, sizeof cur)) {
					char b[1400]; int o = 0;
					memcpy(last, cur, sizeof cur);
					for (k = 0; k < 8 + 64 && o < (int)sizeof b - 12; k++) o += snprintf(b + o, sizeof b - o, k == 8 ? " | %x" : " %x", cur[k]);
					xrc_log("xrc: acz: char %u page %d:%s\n", ch, acz_page, b);
				}
			}
		}
	}
#endif
	if (acz_refresh && acz_screen >= 0x10000u) { /* (the rows filled again, as the game does for a member) */
		u32 e = c->ecx, arg = M32(acz_screen + 0x90u);
		acz_refresh = 0;
		if (arg < 8u) { c->ecx = acz_screen; xrc_call_guest(c, 0x009aabb0u, 1, &arg); }
		c->ecx = e;
	}
}
/* GUI Scale (2026-11-30): 009b5720, the main menu's per-frame update (thiscall (dt), ret 4) -- run every frame while
 * the main menu (E) is open, its submenus too, and never in the field, a battle or a cutscene (call counts). While it
 * runs, hle_d3d9.c's GUI Scale leaves every draw as it is (xrc_gui_menu_mark: the main menu is not scaled). */
static void px_menu(XCtx *c, int screen); /* (13-2 Paradigms, below) */
static void XRC_CC gm_update(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x009b5720u);
	xrc_gui_menu_mark();
	/* (the ultrawide menu's layout, 2026-12-07: [this+0x84] the top screen's list -- 0 while a sub-screen is open --,
	 * [this+0xa4] the sub-screen chosen, the top list's index: 0 Paradigms, 1 Status, ... 8 Settings) */
	xrc_gui_menu_screen(M32(c->ecx + 0x84) ? -1 : (int)M32(c->ecx + 0xa4));
	acz_frame(c, M32(c->ecx + 0x84) ? -1 : (int)M32(c->ecx + 0xa4)); /* (Accessorize) */
	px_menu(c, M32(c->ecx + 0x84) ? -1 : (int)M32(c->ecx + 0xa4)); /* (13-2 Paradigms) */
#ifndef XRC_NO_TOOLS
	{ static u32 prev[256]; static int on = -1, init; u32 k; /* XRC_MENU_PROBE=1: the menu object's words as they change */
	  if (on < 0) on = xrc_tool_env("XRC_MENU_PROBE") != 0;
	  if (on && c->ecx >= 0x10000u) { for (k = 0; k < 256; k++) { u32 v = M32(c->ecx + k * 4); if (init && v != prev[k] && k * 4 != 0xb4) xrc_log("xrc: menu probe +%03x %08x -> %08x\n", k * 4, prev[k], v); prev[k] = v; } init = 1; } }
#endif
	orig(c);
}
/* GUI Scale (2026-11-30): 00d3ece0 (thiscall), a per-frame update of the field's gameplay -- every frame while the
 * player is in the field, and never in a battle, a cutscene, a movie, the title or while the main menu is open (call
 * counts). GUI Scale's field part scales only while it runs (xrc_gui_field_mark): not the title's menus, the subtitles. */
static void XRC_CC fld_update(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00d3ece0u);
	xrc_gui_field_mark();
	ngp_fld_seq++;
	orig(c);
}
/* GUI Scale / the ultrawide HUD (2026-11-30): 006b84e0, a 3D point projected to the UI's 2D (its output: the first argument,
 * x then y) -- what the battle's world-attached marks (damage numbers, target marks, enemy ability names) are placed by.
 * Each result is handed to hle_d3d9.c with its caller (xrc_pj_note), which marks it (pj_mark: x and y snapped to a fraction
 * a HUD draw almost never has) -- the draws built from it are known as world-attached by that. */
static void XRC_CC pj_project(XCtx *c) {
	static XFn orig;
	u32 ret = M32(c->esp), out = M32(c->esp + 4);
	if (!orig) orig = xrc_translation_of(0x006b84e0u);
	orig(c);
	xrc_pj_note(ret, out);
}
/* The ultrawide HUD (2026-12-01): 00c19f30 (thiscall, through a vtable), a world-attached label placed -- the target's
 * info box (name, HP, chain %) at its enemy: 006b84e0's projection clamped to the 16:9 screen's safe area (x 96 .. 1184)
 * and handed to 008dd030 (cdecl: widget, position). At an ultrawide the box stopped at the 16:9 edge while its enemy
 * stood further out, and lost the projection's mark there (taken for the HUD and pushed: a jump of the canvas's extra
 * half width as it reached or left the edge) -- xrc_pj_clamp widens the clamp by that half width and marks the result. */
/* GUI Scale / the ultrawide HUD (2026-12-01): 00c09f80 (thiscall, through a vtable), the battle HUD's per-frame update --
 * every frame the battle HUD is drawn and no other (call counts, 10-frame slices, against the frames the party panel
 * was drawn): from the battle's opening on, while it waits for commands and while a tutorial window pauses it, not on
 * the results screen. (00491750, ultrawide.s's UW_BTL count, stops while the battle waits and starts after the HUD
 * is up: the HUD was drawn at its 16:9 place and scale then -- the opening's HUD jumped out to the edges.) */
static void XRC_CC bt_update(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00c09f80u);
	xrc_gui_battle_mark();
	orig(c);
}
static int tb_in;
static void XRC_CC tb_place(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00c19f30u);
	tb_in++;
	orig(c);
	tb_in--;
}
static void XRC_CC tb_position(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x008dd030u);
	if (tb_in) xrc_pj_clamp(M32(c->esp + 8));
	orig(c);
}
/* Better Camera (2026-12-01; XRC_BETTER_CAMERA=1, live: launcher Audio & Controls > Better Camera, in-game menu). The
 * field camera follows the leader from a few degrees to the side: each exploration camera record (fieldcamera.wdb,
 * 39 floats; 00636090 picks one by name for the area -- "fc_pc_common" when none -- and keeps it at [this + 0xbc]; the
 * camera reads it there every frame) has an angle offset in its word 3 (0.145 most, 0.15 boss areas, 0.17 one), which
 * keeps the leader left of centre. With the option on, each record the camera has picked gets an offset of 0 in memory
 * (its own value kept: restored when the option goes off again), so the leader is in the middle of the screen and the
 * camera turns about them. The game's files are not touched; the resident table stays loaded the whole session, and a
 * record is only written while it still holds one of the two values (bc_set).
 * The camera takes the offset from its record only when it sets itself up (00629910: the record's words to 006297c0,
 * which stores the offset at [cam + 0x3a0] and [cam + 0x258] as they are -- no easing). So after a change, and after a
 * record is picked with the option on, the next frame (00e8d490, the main loop's frame time: fps_step / bc_frame) runs that setup again on the field camera ([027ff554], as the
 * game's own command at 00bcca10 does): the camera snaps to the new angle at once. XRC_BETTER_CAMERA_LOG=1 (tools):
 * each record, each refresh. */
#define BC_OFF 0x0cu /* (word 3) */
static struct { u32 rec; float own; } bc_recs[32];
static int bc_n, bc_on = -1, bc_refresh, bc_lg = -1;
static unsigned bc_g;
#define BC_CAM 0x027ff554u /* the field camera */
static void bc_set(int i, int on) {
	float v, want = on ? 0.0f : bc_recs[i].own;
	memcpy(&v, xrc_mem + bc_recs[i].rec + BC_OFF, 4);
	if (v == want) return;
	if (v != 0.0f && v != bc_recs[i].own) { bc_recs[i] = bc_recs[--bc_n]; return; } /* (not the record any more) */
	memcpy(xrc_mem + bc_recs[i].rec + BC_OFF, &want, 4);
}
static int bc_ptr(u32 p) { return p >= 0x10000u && p < 0xfff00000u && !(p & 3); }
static void cd_live(void); /* (Camera Damping, below) */
static void as_frame(XCtx *c); /* (Airship, below) */
static void hard_frame(XCtx *c); /* (Hard Mode, below) */
static void kz_frame(XCtx *c);   /* (Kaizo, below) */
static void hc_frame(XCtx *c);   /* (Hardcore Mode, below) */
/* (the image's read-only data -- .rdata, 01094000..0269e02e -- changed only through xrc_write_image32 (xrc_rt.c): on Linux,
 * macOS and Android those pages are mapped read-only (protect_image), and a plain store crashed at startup -- 12-08,
 * v0.0.34 on Android: the pool size below. A byte: its dword, written only when it changes) */
void xrc_write_image32(u32 a, u32 v);
static void img_set8(u32 a, unsigned char v) {
	u32 w = a & ~3u, sh = (a & 3u) * 8u, cur = M32(w), nv = (cur & ~(0xffu << sh)) | ((u32)v << sh);
	if (nv != cur) xrc_write_image32(w, nv);
}
/* Quick Paradigm Shift (XRC_QUICK_SHIFT=1, Features & Mods + F1, live): a battle's first paradigm shift as the later ones.
 * 004e35xx picks the shift's camera by the battle's flag bit 0x36 (+0x38's set): clear, "form_change01" -- the long
 * cinematic, one character at a time -- and the bit set; set, "form_change02" (all three at once). That string
 * (010a519c, its only use) is made "form_change02" while the option is on: the game's own short shift, its logic as it
 * was (the bit still set the first time). 12-08 user request */
static void qs_live(void) {
	static unsigned g; static int on = -1, opt, kz_was = -1;
	int k = kz_is(), ch = XRC_ENV_CHANGED(g); /* (once: it moves g on) */
	if (on < 0 || ch || k != kz_was) {
		const char *e;
		if (on < 0 || ch) { e = xrc_getenv("XRC_QUICK_SHIFT"); opt = e && *e == '1'; }
		kz_was = k;
		on = opt && !k; /* (Kaizo: the game's own shifts) */
		if (!memcmp(xrc_mem + 0x010a519cu, "form_change0", 12)) img_set8(0x010a519cu + 12u, on ? '2' : '1');
	}
}
static void bc_live(XCtx *c) { /* (each frame, c: the option changed in the in-game menu -- the camera set up again) */
	int i;
	/* (once: the field actor manager's per-kind pools -- 010c1fe8, five sizes {32, 64, 64, 64, 32}, read when a field's
	 * manager is made (0069ed70) -- kind 3 (characters, 64) made 192. A Battle Team change re-runs the zone's set-up, which
	 * makes the whole new set before freeing the old: 48 -> 95 at once in a ch8 chapter visit. Past 64 the pool gives -1
	 * (only asserted), the actor keeps slot -1, and its removal later frees entry -1 -- the array's heap record: a write
	 * into .rdata (010d5898), then a call through it (12-07 player crash "swap Sazh / Vanille, run to the waypoint").
	 * Only the arrays' sizes change (192 * 4 bytes + the pool's entries); a game that never passes 64 is the same) */
	{ static int pool_done; if (!pool_done && M32(0x010c1fe8u + 12u) == 64u) { xrc_write_image32(0x010c1fe8u + 12u, 192u); xrc_log("xrc: field actors: the characters' pool 64 -> 192\n"); } pool_done = 1; }
	qs_live();
	if (c) hc_frame(c);
	if (c) { cd_live(); kz_frame(c); hard_frame(c); as_frame(c); } /* (Kaizo first: its patches off before Hard Mode's go on, and the reverse) */
	if (bc_lg < 0) bc_lg = xrc_getenv("XRC_BETTER_CAMERA_LOG") != 0;
	{ /* (tools, tests: XRC_BETTER_CAMERA_FLIP=S -- the option flipped every S seconds, as the in-game menu does) */
		static double flip = -1; static unsigned long long next;
#ifndef XRC_BETTER_CAMERA_FLIP_DEFAULT /* (a test build: -DXRC_BETTER_CAMERA_FLIP_DEFAULT=5 -- flips with no setting) */
#define XRC_BETTER_CAMERA_FLIP_DEFAULT 0
#endif
		if (flip < 0) { const char *e = xrc_tool_env("XRC_BETTER_CAMERA_FLIP"); flip = e ? atof(e) : XRC_BETTER_CAMERA_FLIP_DEFAULT; }
		if (flip > 0 && c) {
			unsigned long long now = xrc_now_us();
			if (!next) next = now + (unsigned long long)(flip * 1e6);
			else if (now >= next) { next = now + (unsigned long long)(flip * 1e6); xrc_setenv("XRC_BETTER_CAMERA", bc_on == 1 ? "0" : "1", 1); if (bc_lg) xrc_log("xrc: better camera: test flip\n"); }
		}
	}
	if (bc_on < 0 || XRC_ENV_CHANGED(bc_g)) {
		const char *e = xrc_getenv("XRC_BETTER_CAMERA");
		int on = e && *e == '1';
		if (bc_on >= 0 && on != bc_on) bc_refresh = 1;
		bc_on = on;
		for (i = bc_n - 1; i >= 0; i--) bc_set(i, bc_on);
	}
	if (bc_refresh && c) {
		u32 cam = M32(BC_CAM), rec, eax = c->eax, ecx = c->ecx, edx = c->edx;
		bc_refresh = 0;
		if (!bc_ptr(cam) || !bc_ptr(M32(cam + 0x158)) || !bc_ptr(rec = M32(cam + 0xbc))) { /* (no field camera now) */
			if (bc_lg) xrc_log("xrc: better camera: no field camera now (%08x)\n", cam);
			return;
		}
		for (i = 0; i < bc_n && bc_recs[i].rec != rec; i++) {}
		if (i == bc_n) { /* (a record not picked through 00636090: left alone) */
			if (bc_lg) xrc_log("xrc: better camera: camera %08x has record %08x, not one it picked: left alone\n", cam, rec);
			return;
		}
		c->ecx = cam;
		xrc_call_guest(c, 0x00629910u, 0, 0);
		c->eax = eax; c->ecx = ecx; c->edx = edx;
		if (bc_lg) xrc_log("xrc: better camera: camera %08x set up again (%s)\n", cam, bc_on ? "centred" : "the game's angle");
	}
}
/* Camera Damping (XRC_CAMERA_DAMPING=0: off; on by default = the game's camera). The field camera ([027ff554]) does not
 * draw from where its controller puts it: once a frame (00628070) the drawn camera moves only a share of the way
 * to that pose, the share from [cam + 0x3d8 .. 0x3e4] (fieldcamera.wdb words 9..12, ~1 %, by direction and mode) -- the
 * drift after the stick is let go, the lag behind a running leader. And its distance to the leader ([cam + 0x26c])
 * walks to a preset (00623b20 from 006304d0) at the speed [cam + 0x408]: far while the leader moves (that one set
 * at once), near when they stand still -- the slow zoom in after stopping. Off: the four shares held at 1 (the drawn
 * camera is the controller's pose each frame) and the speed at 0 (the distance stays where it is). Only the camera's
 * own copies are changed (set up from its record, 0062b820), each frame; the game's values come back when the option
 * is on again. Turning, collisions and the game's own cuts unchanged. */
static int cd_on = -1;
static unsigned cd_g;
static const u32 cd_off[5] = {0x3d8u, 0x3dcu, 0x3e0u, 0x3e4u, 0x408u};
static const float cd_want[5] = {1.0f, 1.0f, 1.0f, 1.0f, 0.0f};
static struct { u32 cam; float own[5]; int held; } cd_k;
static void cd_live(void) {
	u32 cam = M32(BC_CAM);
	int i;
	if (cd_on < 0 || XRC_ENV_CHANGED(cd_g)) { const char *e = xrc_getenv("XRC_CAMERA_DAMPING"); cd_on = !(e && *e == '0'); }
	if (!bc_ptr(cam) || !bc_ptr(M32(cam + 0x158)) || !bc_ptr(M32(cam + 0xbc))) return; /* (no field camera now) */
	if (cd_k.cam != cam) { cd_k.cam = cam; cd_k.held = 0; }
	for (i = 0; i < 5; i++) {
		float v;
		u32 a = cam + cd_off[i];
		memcpy(&v, xrc_mem + a, 4);
		if (!cd_on) {
			if (v != cd_want[i]) { cd_k.own[i] = v; cd_k.held |= 1 << i; memcpy(xrc_mem + a, &cd_want[i], 4); } /* (the game's value: kept) */
		} else if (cd_k.held & (1 << i)) {
			if (v == cd_want[i]) memcpy(xrc_mem + a, &cd_k.own[i], 4); /* (still ours: the game's back) */
			cd_k.held &= ~(1 << i);
		}
	}
}
static void XRC_CC bc_select(XCtx *c) {
	static XFn orig;
	u32 t = c->ecx, rec;
	float v;
	int i;
	if (!orig) orig = xrc_translation_of(0x00636090u);
	orig(c);
	bc_live(0);
	rec = M32(t + 0xbc);
	if (!bc_ptr(rec)) return;
	for (i = 0; i < bc_n && bc_recs[i].rec != rec; i++) {}
	if (i == bc_n) {
		memcpy(&v, xrc_mem + rec + BC_OFF, 4);
		if (!(v > -1.0f && v < 1.0f)) return; /* (an angle offset: radians, small) */
		if (bc_n == 32) bc_n--; /* (the last one makes room: they stay as set) */
		bc_recs[bc_n].rec = rec; bc_recs[bc_n].own = v; i = bc_n++;
		if (bc_lg) xrc_log("xrc: better camera: camera %08x record %08x offset %g (%s)\n", t, rec, v, bc_on ? "now 0" : "kept");
	}
	bc_set(i, bc_on);
	if (bc_on) bc_refresh = 1; /* (the camera may have set itself up from it already: again, next frame) */
}
/* Airship (2026-12-03; XRC_AIRSHIP=1, off by default; launcher Gameplay > Airship, in-game menu GAMEPLAY). Chapter 13's
 * three portals in Orphan's Cradle (zone 29) become lists once the Crystarium is at its last stage (Party capacity
 * level, [G + 0x258c], 10: the game's end). The in-game menu's RETURN TO ORPHAN'S CRADLE row (shown away from zone 29
 * while it is on and unlocked) takes the party back (entry 21, in front of the Gran Pulse portal).
 * The lists (12-07, user): the Gran Pulse portal ("$m_z029fl_grap", chapter 11's): Gran Pulse's areas -- Vallis Media
 * the portal's own warp, the others their waystones' spots; the Edenhall portal ("$m_z029fl_sl000", chapter 12's):
 * Edenhall (its own warp) and chapter 12 visits from its story points; the Narthex portal ("$m_z029fl_las2", the one
 * the cut Seventh Ark DLC's menu $m_z029fl_dlc0..3 was made for): the Narthex (its own warp), the Seventh Ark (zone
 * 105) and chapter visits -- chapters 1 to 10 from their starts.
 * How the game does it (its scripts: Java class files, zone/z029/scr010.clb etc., in white_scr; decrypted with the
 * key in their first 8 bytes): a portal asks through fld/com.sfCallAskChoiceWindow -> the native
 * Window.showMessageWindow (00be7420) with one string "title|item|item" of text ids; the answer from
 * Window.getSelectedItemIndex (00be7ce0) -- 0 (Yes) runs the portal's warp cinema. Here: the list's string replaces
 * the portal's ("Please select your destination." -- the DLC menu's title --, resident text ids: every language's
 * own; Cancel); the portal's own destination answers Yes, the others No and then Zone.doJump's own call (0080bcb0:
 * zone, 4) from the per-frame hook once the zone is idle in the field (Zone state 3, 0080d100), Party work 2 (the
 * zone the party comes from: the new zone's entry script places the party by it -- scr255
 * sfGetZoneInitPosByZoneJumpFrom; 255 the waystone's spot) set first.
 * Chapter visits (12-07, user: "the game's working knowledge of your progress reset ... stats, CP, Crystarium and the
 * party kept"): the game's progress is the progress block G ([0282b230], 0x27228 bytes) below the characters' records
 * (G + 0x8be0 on, 0xf30 each: stats, CP, Crystarium -- kept) -- the parties (+0x3c, four of 0x1fc), the restart point
 * (+0xc80), Party work (+0xd20, 512: work 0 the scenario flag), the event flags (+0x1520, 8192 bits: zone NNN's
 * flg_zNNN_*, battle modes), the treasures (+0x1920), the missions -- and the menu block ([0282b1f4], 0x45d0 bytes:
 * menus, shops, Datalog). A visit: both copied aside, G's progress replaced by the chapter's start (ovr_game_chapters.h:
 * the progress a chapter-end save holds -- loading it starts the next chapter), the parties (+0x3c, 4 x 0x1fc: the
 * chapter's start sets up its story party itself -- a save's as loaded has stale runtime fields: the chapter 2 battle
 * crashed with them, 12-07) and the inventory (+0x830..0x9d8: containers -- vtables, heap pointers; the items live on
 * the heap), gil and play time (+0x2578..0x2584) and the
 * Crystarium stage (+0x258c) kept -- not the story number (+0x2590) nor the named list at +0x9d8 nor the bits at
 * +0x1d80 (chapter state: with the post-game ones a chapter 2 battle crashed, 12-07); then the jump into the
 * chapter's first zone: its entry script (scr150 sfOnZoneJumpComeSetting) sees the scenario flag below its start and
 * starts the chapter as the story does (efSetInitDebugMenu_fromStart_01: the flag, the story's party; the opening
 * event). The menus stay as they were (the game's menu setup only opens menus). The return (the menu's row, or a
 * portal's warp): the progress, the parties and the menu block put back as a script's party change does (rp_back),
 * then the jump. A save made during a visit holds the real game (rp_write). A mark in Party work 511 tells the
 * visit's G: a save loaded or a new game drops the copy. Chapter 12's story points (Eden, zone 19): its start, or a debug start the developers
 * had (scr150 efSetInitDebugMenu_fromNNN_02 by the label White.startField gets, 00be4170) with the scenario flag of
 * that point.
 * The game's VM: a native gets the VM ([esp + 4]); its stack pointer at [vm + 0x114] -- 8-byte slots (u16 type, u32
 * value; a string's value its char pointer), the last argument first. XRC_AIRSHIP_LOG=1 (tools): what it does. */
#define AS_G 0x0282b230u      /* (the game's party/progress data) */
#define AS_M 0x0282b1f4u      /* (the menu block: menus, shops, Datalog) */
#define AS_ZMGR 0x02811190u   /* (the zone manager) */
#define AS_WORK(i) (M32(AS_G) + 0xd20u + 4u * (u32)(i))
/* a list item: 'y' the portal's own warp (Yes), 'j' Zone.doJump(zone) with work 2 = from, 'v' a chapter visit (as_ch[arg]) */
typedef struct { const char *text; char act; unsigned char zone, from, arg; } AsItem;
#include "ovr_game_chapters.h" /* (as_ch: the chapters' starts -- AS_CH_* -- and their progress) */
static const AsItem as_narthex[] = {{"$m_z029fl_dlc1", 'y', 0, 0, 0}, {"$m_res_mn_m21", 'j', 105, 29, 0},
	{"$flar_ttl_000", 'v', 0, 0, AS_CH_1}, {"$flar_ttl_090", 'v', 0, 0, AS_CH_2}, {"$flar_ttl_160", 'v', 0, 0, AS_CH_3},
	{"$flar_ttl_210", 'v', 0, 0, AS_CH_4}, {"$flar_ttl_310", 'v', 0, 0, AS_CH_5}, {"$flar_ttl_380", 'v', 0, 0, AS_CH_6},
	{"$flar_ttl_420", 'v', 0, 0, AS_CH_7}, {"$flar_ttl_540", 'v', 0, 0, AS_CH_8}, {"$flar_ttl_600", 'v', 0, 0, AS_CH_9},
	{"$flar_ttl_650", 'v', 0, 0, AS_CH_10}};
/* (Gran Pulse: the waystones' spots, 255; the Faultwarrens' entry 23 -- 255 is a stuck Now Loading there) */
static const AsItem as_grap[] = {{"$m_res_mn_m14", 'y', 0, 0, 0}, {"$m_res_mn_m15", 'j', 23, 255, 0}, {"$m_res_mn_m13", 'j', 20, 255, 0},
	{"$m_res_mn_m16", 'j', 22, 255, 0}, {"$m_res_mn_m17", 'j', 24, 255, 0}, {"$m_res_mn_m18", 'j', 26, 255, 0},
	{"$m_res_mn_m19", 'j', 27, 255, 0}, {"$m_res_mn_m20", 'j', 30, 23, 0}};
static const AsItem as_eden[] = {{"$m_res_mn_s2209", 'y', 0, 0, 0}, {"$flar_ttl_760", 'v', 0, 0, AS_CH_12},
	{"$flar_ttl_770", 'v', 0, 0, AS_CH_12B}, {"$flar_ttl_780", 'v', 0, 0, AS_CH_12C}};
typedef struct { const char *ask, *title; const AsItem *it; int n; } AsPortal;
#define AS_N(a) (int)(sizeof a / sizeof a[0])
static const AsPortal as_portals[] = {
	{"$m_z029fl_las2|$m_z029fl_sl001|$m_z029fl_sl002", "$m_z029fl_las2", as_narthex, AS_N(as_narthex)},
	{"$m_z029fl_grap|$m_z029fl_sl001|$m_z029fl_sl002", "$m_z029fl_grap", as_grap, AS_N(as_grap)},
	{"$m_z029fl_sl000|$m_z029fl_sl001|$m_z029fl_sl002", "$m_z029fl_sl000", as_eden, AS_N(as_eden)}};
#define AS_NP AS_N(as_portals)
/* (no Cocoon zones as plain warps: their entry scripts start story or debug states -- Hanging Edge sets the scenario
 * flag to 239 and the party to Lightning + Sazh -- which would break a finished save; chapter visits do it on purpose) */
static int as_on = -1, as_lg = -1, as_menu = -1; /* (as_menu: the portal whose list is up) */
static const AsItem *as_go;                     /* (the list's pick -- the jump or visit once the field is idle) */
static unsigned as_g;
static volatile int as_return; /* (the in-game menu's row: xrc_airship_return) */
static const char *as_test_name; /* (tools: XRC_AIRSHIP_TEST_AS's window, picked as the portal's) */
static u32 as_str[AS_NP];
static int as_ok_ptr(u32 p) { return p >= 0x10000u && p < 0xfff00000u; }
static int as_is(u32 p, const char *s) { /* (a guest string equal to s) */
	size_t n = strlen(s) + 1;
	return as_ok_ptr(p) && memcmp(xrc_mem + p, s, n) == 0;
}
static u32 as_guest_str(const char *s) { /* (never freed; 16 zero bytes before it, as a string's header would be) */
	u32 n = (u32)strlen(s) + 1, p = xrc_alloc(n + 16, 16) + 16;
	memset(xrc_mem + p - 16, 0, 16);
	memcpy(xrc_mem + p, s, n);
	return p;
}
/* the VM's argument slot (from its stack pointer, the last argument first) holding the string s: its offset, or -1.
 * A slot: u16 type (5 a string, 2 an int), u16 a string's length, u32 its value (a string: the char pointer). */
#define AS_SLOTS 12
static int as_slot(u32 sp, const char *s) {
	int i;
	for (i = 0; i < AS_SLOTS; i++) {
		u32 o = sp + 8u * (u32)i;
		if ((M32(o) & 0xffffu) == 5u && as_is(M32(o + 4), s)) return (int)(8 * i);
	}
	return -1;
}
static void as_slot_set(u32 sp, int off, u32 str) { /* (a string slot's value: str, its length too) */
	u32 o = sp + (u32)off;
	M32(o) = (M32(o) & 0xffffu) | (u32)strlen((const char *)xrc_mem + str) << 16;
	M32(o + 4) = str;
}
static int as_active(void) {
	u32 g = M32(AS_G);
	if (as_on < 0 || XRC_ENV_CHANGED(as_g)) { const char *e = xrc_getenv("XRC_AIRSHIP"); as_on = e && *e == '1'; }
	if (as_lg < 0) as_lg = xrc_tool_env("XRC_AIRSHIP_LOG") != 0;
	return as_on && as_ok_ptr(g) && (int)M32(g + 0x258cu) >= 10 && !kz_is(); /* (Kaizo: no Airship) */
}
/* --- chapter visits: the real progress copied aside (rp_g: G below the characters, rp_m: the menu block) --- */
#define RP_G 0x8be0u
#define RP_M 0x45d0u
#define RP_MARK_W 511
#define RP_MARK 0x56495349u /* ("VISI") */
static const struct { u32 a, b; } rp_keep[] = {{0x0u, 0x9d8u}, {0x2578u, 0x2584u}, {0x258cu, 0x2590u}}; /* (the parties, the inventory's containers; gil, play time; Crystarium stage) */
static unsigned char *rp_g, *rp_m;
#define RP_NCHR 31 /* (the characters' records: G + 0x8be0 + 0xf30 n) */
/* the parts of a character's record a chapter's story party setup changes, put back on the return (with the parties):
 * + 0xc68 flags (+ 0xc6c: in the roster -- left as a chapter 2 visit had them, the return's load hung, 12-07), + 0xc78
 * its slots in the 4 parties (-1 none), + 0xd80.. its roles and their levels (chapter 2 cuts Vanille's to one), + 0xf20..
 * Not the Crystarium (+ 0x40..) nor CP (+ 0xc80): what the player gains on a visit stays. */
static const struct { u16 a, b; } rp_crec[] = {{0xc68u, 0xc70u}, {0xc78u, 0xc7cu}, {0xd80u, 0xdd0u}, {0xf20u, 0xf30u}};
#define RP_CREC (8 + 4 + 0x50 + 0x10)
static unsigned char rp_c78[RP_NCHR][RP_CREC];
static void rp_crec_copy(u32 g, int k, int put) { /* (character k's story parts: aside, or put back) */
	unsigned i, n = 0;
	for (i = 0; i < sizeof rp_crec / sizeof rp_crec[0]; i++) {
		unsigned char *r = xrc_mem + g + 0x8be0u + 0xf30u * (u32)k + rp_crec[i].a;
		unsigned len = rp_crec[i].b - rp_crec[i].a;
		if (put) memcpy(r, rp_c78[k] + n, len); else memcpy(rp_c78[k] + n, r, len);
		n += len;
	}
}
/* G + 0x271e8: a character whose models the field has (16-byte name, "sazz", + 0x10 its index, + 0x14 1): cleared for
 * a visit as a save's load leaves it -- empty, index -1 --, the game sets it up for the zone's party: else the chapter
 * start's battle set up that character's model, never loaded there (Sazh at the Narthex in a chapter 2 battle: a bad
 * material count, host crash, 12-07); put back on the return (cleared there too, the Cradle's load hung) */
#define RP_LEAD 0x271e8u
#define RP_PARTY 0x830u /* (G + 0 .. 0x830: the parties, 4 x 0x1fc from + 0x3c: kept during a visit, put back on the return) */
static unsigned char rp_lead[0x18];
static void rp_lead_clear(u32 g) { memset(xrc_mem + g + RP_LEAD, 0, 0x18); M32(g + RP_LEAD + 0x10u) = 0xffffffffu; }
static int rp_ch = -1;          /* (the chapter visited, as_ch's index; -1 none) */
static const char *rp_label;    /* (a story point's start label for White.startField, until the zone starts) */
static int rp_kept(u32 o) {
	unsigned k;
	for (k = 0; k < sizeof rp_keep / sizeof rp_keep[0]; k++)
		if (o >= rp_keep[k].a && o < rp_keep[k].b) return 1;
	return 0;
}
static void rp_drop(const char *why) {
	free(rp_g); free(rp_m); rp_g = rp_m = 0;
	if (rp_ch >= 0) xrc_log("xrc: airship: chapter visit %d ended (%s)\n", rp_ch, why);
	rp_ch = -1; rp_label = 0;
}
/* the visit's start: the real progress aside, the chapter's put in (G below the characters but the kept parts) */
static int rp_start(int ch) {
	u32 g = M32(AS_G), m = M32(AS_M), o, k;
	if (!as_ok_ptr(g) || !as_ok_ptr(m) || ch < 0 || ch >= AS_NCH) return 0;
	if (rp_ch < 0) { /* (a visit from a visit keeps the first copy: the real one) */
		rp_g = (unsigned char *)malloc(RP_G); rp_m = (unsigned char *)malloc(RP_M);
		if (!rp_g || !rp_m) { rp_drop("no memory"); return 0; }
		memcpy(rp_g, xrc_mem + g, RP_G); memcpy(rp_m, xrc_mem + m, RP_M);
		for (k = 0; k < RP_NCHR; k++) rp_crec_copy(g, (int)k, 0);
		memcpy(rp_lead, xrc_mem + g + RP_LEAD, sizeof rp_lead);
	}
	rp_lead_clear(g);
	for (o = 0; o < RP_G; o += 4) if (!rp_kept(o)) M32(g + o) = 0;
	for (k = as_ch[ch].r0; k < as_ch[ch].r0 + as_ch[ch].nr; k++) /* (the start's nonzero bytes: runs) */
		memcpy(xrc_mem + g + as_cr[k].off, as_cd + as_cr[k].dat, as_cr[k].len);
	if (as_ch[ch].scen) M32(g + 0xd20u) = as_ch[ch].scen; /* (a story point's own scenario flag) */
	M32(AS_WORK(RP_MARK_W)) = RP_MARK;
	rp_ch = ch; rp_label = as_ch[ch].label;
	xrc_log("xrc: airship: chapter visit %d: zone %u, scenario flag %u%s%s\n", ch, as_ch[ch].zone, M32(g + 0xd20u), rp_label ? ", start " : "", rp_label ? rp_label : "");
	return 1;
}
static void rp_put_g(u32 g) { /* (G: the real progress in; the characters, items, gil as they are now) */
	u32 o;
	for (o = 0; o < RP_G; o += 4) if (!rp_kept(o)) M32(g + o) = *(u32 *)(rp_g + o);
	memcpy(xrc_mem + g, rp_g, RP_PARTY); /* (the parties as they were -- the chapter's story changed them; their pointers
	                                         are the same fixed objects in every save: members, leaders, paradigm decks) */
	for (o = 0; o < RP_NCHR; o++) rp_crec_copy(g, (int)o, 1);
	memcpy(xrc_mem + g + RP_LEAD, rp_lead, sizeof rp_lead);
}
static void rp_restore(void) { /* (the return: the real progress back) */
	u32 g = M32(AS_G), m = M32(AS_M);
	if (rp_ch < 0) return;
	if (as_ok_ptr(g) && as_ok_ptr(m)) {
		rp_put_g(g);
		memcpy(xrc_mem + m, rp_m, RP_M);
	}
	rp_drop("the return");
}
static volatile int rp_swapped; /* (a save's serialization going on: the real progress in G for it, rp_write) */
static int rp_live(void) { /* (a visit going on: its mark still in G -- not a save loaded or a new game since) */
	u32 g = M32(AS_G);
	if (rp_ch < 0) return 0;
	if (rp_swapped) return 1; /* (the save thread's swap: the mark not there meanwhile) */
	if (!as_ok_ptr(g) || M32(AS_WORK(RP_MARK_W)) != RP_MARK) { rp_drop("another game loaded"); return 0; }
	return 1;
}
/* A save made during a visit (a save station's: 00810db0's 00806d50 call, the save thread; a chapter end's, White.doSave:
 * 0080ea40's) holds the real game -- as the return would leave it: the characters, items, gil as they are now --, not
 * the visit's: G and the menu block hold the real progress while 00806d50 (the save's whole serialization: its sizes
 * first, then each block's writer -- G's 00b6dbe0 --; the real progress swapped in around G's writer alone, the sizes
 * were the visit's and the save loaded empty, 12-07) runs, the visit's put back after. Not the retry point
 * (White.doRestartSave's 00806d50 call): the visit's own. */
#define RP_GALL 0x27228u /* (G up to its end: the characters' records, the leader block) */
static void XRC_CC rp_write(XCtx *c) { /* 00806d50 (thiscall: the save manager) */
	static XFn orig;
	u32 ra = M32(c->esp), g = M32(AS_G), m = M32(AS_M);
	unsigned char *bg = 0, *bm = 0;
	if (!orig) orig = xrc_translation_of(0x00806d50u);
	if ((ra != 0x0080eb93u && ra != 0x00810ea9u) || !rp_live() || !as_ok_ptr(g) || !as_ok_ptr(m) || !(bg = malloc(RP_GALL)) || !(bm = malloc(RP_M))) {
		free(bg);
		orig(c);
		return;
	}
	memcpy(bg, xrc_mem + g, RP_GALL); memcpy(bm, xrc_mem + m, RP_M);
	rp_swapped = 1; /* (the save thread lets the GIL go meanwhile: the main thread's as_frame waits, rp_live keeps the visit) */
	rp_put_g(g); memcpy(xrc_mem + m, rp_m, RP_M);
	orig(c);
	memcpy(xrc_mem + g, bg, RP_GALL); memcpy(xrc_mem + m, bm, RP_M);
	rp_swapped = 0;
	free(bg); free(bm);
	xrc_log("xrc: airship: a save during chapter visit %d: the real game written\n", rp_ch);
}
/* (the in-game menu, xrc_menu.c: its row shown -- away from the portals' zone, on and unlocked -- and pressed) */
int xrc_airship_can_return(void) {
	u32 g = M32(AS_G);
	return as_active() && (M32(g + 0x1d68u) != 29u || (rp_ch >= 0 && M32(AS_WORK(RP_MARK_W)) == RP_MARK)); /* (rp_live's test: no freeing on the menu's thread) */
}
void xrc_airship_return(void) { as_return = 1; }
static void as_log_slots(const char *what, u32 sp) { /* (tools, XRC_AIRSHIP_LOG=1: a native's string arguments) */
	char b[600];
	int i, k = snprintf(b, sizeof b, "xrc: airship: %s:", what);
	for (i = 0; i < AS_SLOTS && k < (int)sizeof b - 80; i++) {
		u32 o = sp + 8u * (u32)i;
		if ((M32(o) & 0xffffu) == 5u && as_ok_ptr(M32(o + 4))) k += snprintf(b + k, sizeof b - (size_t)k, " [%.60s]", (const char *)xrc_mem + M32(o + 4));
		else k += snprintf(b + k, sizeof b - (size_t)k, " %x:%x", M32(o) & 0xffffu, M32(o + 4));
	}
	xrc_log("%s zone %u\n", b, M32(M32(AS_G) + 0x1d68u));
}
static void XRC_CC as_window(XCtx *c) { /* (00be7420 Window.showMessageWindow: the portal's question) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00be7420u);
	if (as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_active()) {
		int p = -1, it = -1, k;
		if (as_lg) as_log_slots("window", sp);
		static const char *tst = (const char *)-1; /* (tools: XRC_AIRSHIP_TEST_AS=ID -- the choice window ID as a portal's,
		                                              anywhere; XRC_AIRSHIP_TEST_PORTAL=0..2 which: Narthex, Gran Pulse, Edenhall) */
		if (tst == (const char *)-1) tst = xrc_tool_env("XRC_AIRSHIP_TEST_AS");
		if (tst) {
			for (k = 0; k < AS_SLOTS; k++) {
				u32 o = sp + 8u * (u32)k, q = M32(o + 4);
				if ((M32(o) & 0xffffu) == 5u && as_ok_ptr(q) && !strncmp((const char *)xrc_mem + q, tst, strlen(tst)) && xrc_mem[q + strlen(tst)] == '|') {
					const char *e = xrc_tool_env("XRC_AIRSHIP_TEST_PORTAL");
					it = 8 * k; p = e ? atoi(e) : 0; if (p < 0 || p >= AS_NP) p = 0;
					as_test_name = tst;
				}
			}
		}
		if (p < 0 && M32(M32(AS_G) + 0x1d68u) == 29u && !rp_live())
			for (k = 0; k < AS_NP && p < 0; k++)
				if ((it = as_slot(sp, as_portals[k].ask)) >= 0) p = k;
		if (p >= 0) {
			if (!as_str[p]) { /* ("Please select your destination." -- the cut DLC's menu title --, the items, Cancel) */
				char b[1024];
				int i, n = snprintf(b, sizeof b, "$m_z029fl_dlc0");
				for (i = 0; i < as_portals[p].n; i++) n += snprintf(b + n, sizeof b - (size_t)n, "|%s", as_portals[p].it[i].text);
				snprintf(b + n, sizeof b - (size_t)n, "|$m_res_fl_tla02");
				as_str[p] = as_guest_str(b);
			}
			as_slot_set(sp, it, as_str[p]);
			as_menu = p;
			as_go = 0;
			if (as_lg) xrc_log("xrc: airship: portal %d's list\n", p);
		}
	}
	orig(c);
}
static void XRC_CC as_selected(XCtx *c) { /* (00be7ce0 Window.getSelectedItemIndex: the answer) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	int mine = 0;
	if (!orig) orig = xrc_translation_of(0x00be7ce0u);
	if (as_menu >= 0 && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)))
		mine = (M32(sp) & 0xffffu) == 5u && as_is(M32(sp + 4), as_test_name ? as_test_name : as_portals[as_menu].title);
	orig(c);
	if (mine && as_ok_ptr(sp = M32(vm + 0x114u))) {
		const AsPortal *p = &as_portals[as_menu];
		int k = (int)M32(sp + 4);
		const AsItem *t = k >= 0 && k < p->n ? &p->it[k] : 0;
		as_go = 0;
		if (t && t->act == 'y') M32(sp + 4) = 0; /* (the portal's own warp: Yes) */
		else { M32(sp + 4) = 1; as_go = t; } /* (another: No, then the jump from as_frame; Cancel: No) */
		if (as_lg) xrc_log("xrc: airship: picked %d (%s)\n", k, t ? t->text : "cancel");
		as_menu = -1;
	}
}
/* 00be5a10 White.getConfigValue (id; -42800 = the game's "no chapter-end save question" switch, [0282d20c]): 1 for it
 * during a chapter visit -- sfEventSave then skips its "Would you like to save your progress?" (a visit's chapter
 * start would ask it first: the end of the chapter before). */
static void XRC_CC as_config(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), id = 0;
	if (!orig) orig = xrc_translation_of(0x00be5a10u);
	if (as_ok_ptr(vm) && as_ok_ptr(M32(vm + 0x114u))) id = M32(M32(vm + 0x114u) + 4u);
	orig(c);
	if (id == 0xffff58d0u && rp_live() && as_ok_ptr(M32(vm + 0x114u))) M32(M32(vm + 0x114u) + 4u) = 1u;
}
/* 00be4170 White.startField (the field's start; its last argument the start label the zone's entry script picked):
 * a chapter 12 story point's own label instead of the plain one (zmNoCinema_02: no story start) */
static void XRC_CC as_field(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00be4170u);
	if (rp_label && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) { /* (the visit's first field start only) */
		int it = as_slot(sp, "zmNoCinema_02");
		if (it >= 0) {
			static u32 s[8];
			static const char *n[8];
			int k;
			for (k = 0; k < 8 && n[k] && n[k] != rp_label; k++) {}
			if (k < 8) {
				if (!n[k]) { n[k] = rp_label; s[k] = as_guest_str(rp_label); }
				as_slot_set(sp, it, s[k]);
				xrc_log("xrc: airship: story point start %s\n", rp_label);
			}
		}
		rp_label = 0;
	}
	orig(c);
}
/* The return's parties: put back as a script's party change does (sfSetUpParty: Party.noticePartyChange(0) -- 00b50c10,
 * the change's start --, the party data, noticePartyChange(1) -- 00b50b10, its end: the field ([0282b190]) swaps the
 * characters' models --, waitPartyChange: until 00b50090() && 00b50ae0() is 0), then the jump. Put back behind the
 * field's back, its models stayed the chapter's story party's and the Cradle's load hung (12-07). */
static u32 as_back_zone, as_back_from; /* (the jump after it: the Cradle, or a portal's warp picked during a visit) */
static unsigned long long rp_wait_t;
static u32 rp_call(XCtx *c, u32 fn) { /* (a cdecl function without arguments; the registers kept) */
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, r = xrc_call_guest(c, fn, 0, 0);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return r;
}
static void rp_back(XCtx *c, u32 zone, u32 from) { /* (a visit's end: the party change begun, the jump once it is done) */
	rp_call(c, 0x00b50c10u);
	rp_restore();
	rp_call(c, 0x00b50b10u);
	rp_wait = 1; rp_wait_t = xrc_now_us();
	as_back_zone = zone; as_back_from = from;
}
/* The GUI's text tables: .ztr resources as loaded, a list at the GuiManager [02826a4c] +0x3c (008f6dc0 -> 00901170 on
 * +0x2c, its +0x10; each 00900270: ids at +0x2c (+0x24 of them, sorted, byte order), +0x20 a line's [u8 chunk, u8 skip,
 * u16 BE pos], +0x1c chunks' BE offsets from +0x30; a chunk: u32 BE dictionary size, the dictionary (3-byte entries), the
 * lines each ending 00 00). Lookups take the first table holding an id: one of ours at the list's head overrides. */
#define GUI_TABS (M32(0x02826a4cu) + 0x3cu)
static u32 gui_table(u32 n, const char *const *ids, const char *const *txt, const u32 *len) { /* (ids sorted; no dictionary) */
	u32 i, sz = 4, d, q, pos;
	for (i = 0; i < n; i++) sz += len[i] + 2u;
	d = xrc_alloc(sz + 8u * n + 0x80u, 16); memset(xrc_mem + d, 0, sz + 8u * n + 0x80u);
	q = d + ((sz + 15u) & ~15u);
	M32(q) = 0; M32(q + 4u) = __builtin_bswap32(sz); /* (chunk offsets: 0, its end) */
	for (i = 0, pos = 0; i < n; i++) {
		memcpy(xrc_mem + d + 4u + pos, txt[i], len[i]);
		xrc_mem[q + 8u + 4u * i + 2u] = (unsigned char)(pos >> 8); xrc_mem[q + 8u + 4u * i + 3u] = (unsigned char)pos;
		M32(q + 8u + 4u * n + 4u * i) = as_guest_str(ids[i]);
		pos += len[i] + 2u;
	}
	i = q + 8u + 8u * n; i = (i + 15u) & ~15u; /* (the table node) */
	M32(i + 0x1cu) = q; M32(i + 0x20u) = q + 8u; M32(i + 0x24u) = n; M32(i + 0x2cu) = q + 8u + 4u * n; M32(i + 0x30u) = d;
	return i;
}
static void gui_link(u32 tab, int on) { /* (ours at the list's head, or out of it) */
	u32 q, k;
	if (!tab || !as_ok_ptr(M32(0x02826a4cu))) return;
	for (q = GUI_TABS, k = 0; k < 4096; k++) {
		u32 nx = M32(q);
		if (!as_ok_ptr(nx)) break;
		if (nx == tab) { if (on) return; M32(q) = M32(nx); return; }
		q = nx;
	}
	if (on) { M32(tab) = M32(GUI_TABS); M32(GUI_TABS) = tab; }
}
/* The Seventh Ark has no areas either (see ark_navi): its location read "The Seventh Ark — " (the map's Location 009eb318, a
 * save's details 008e031f: $m_res_fl_wmw08 "{zone} — {area}"). While in zone 105 a table of ours gives that id the zone's
 * placeholder alone (its two bytes as the game's text has them: F4 40 -- by the language's lead byte); out on leaving. */
static void ark_loc(XCtx *c) {
	static u32 tab, tab_lang = 99;
	u32 g = M32(AS_G), id = 0x010fa0f0u, txt, i, lang = M32(0x026a19b8u), lead, off, eax, ecx, edx;
	if (!(as_ok_ptr(g) && M32(g + 0x1d68u) == 105u)) { if (tab) gui_link(tab, 0); return; }
	if (tab && tab_lang == lang) { gui_link(tab, 1); return; }
	if (tab) { gui_link(tab, 0); tab = 0; }
	if (tab_lang == lang + 100u) return; /* (failed for this language) */
	if (!as_ok_ptr(M32(0x02826a4cu))) return;
	eax = c->eax; ecx = c->ecx; edx = c->edx;
	c->ecx = M32(0x02826a4cu); txt = xrc_call_guest(c, 0x008f6dc0u, 1, &id); /* (the game's line, decoded: a few bytes left once) */
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (!as_ok_ptr(txt)) return; /* (not loaded yet: again next frame) */
	lead = lang == 8 ? 0xaau : lang == 9 ? 0xacu : lang == 10 ? 0xfcu : 0xf4u;
	off = lang == 8 || lang == 9 ? 0xa1u : 0;
	for (i = 0; i < 512 && xrc_mem[txt + i]; ) {
		u32 b0 = xrc_mem[txt + i], b1 = xrc_mem[txt + i + 1];
		if (b0 < 0x80u) { i++; continue; }
		if (b0 == lead && ((b1 - off) & 0x1fu) == 0) break;
		i += 2;
	}
	if (i >= 512 || !xrc_mem[txt + i]) { tab_lang = lang + 100u; xrc_log("xrc: ark: location text without the zone's placeholder (lang %u)\n", lang); return; }
	{ char ph[3] = {(char)xrc_mem[txt + i], (char)xrc_mem[txt + i + 1], 0}; const char *ids = "$m_res_fl_wmw08", *tx = ph; u32 l = 2;
	  tab = gui_table(1, &ids, &tx, &l); }
	tab_lang = lang; gui_link(tab, 1);
	xrc_log("xrc: ark: location reads the zone alone (%02x %02x)\n", xrc_mem[txt + i], xrc_mem[txt + i + 1]);
}
/* tools: XRC_DUMP_GM=PREFIX -- the progress block G and the menu block M written to PREFIX_{a,b}_{g,m}.bin at the first
 * idle field and 15 s later (New Game Plus's data came from such dumps) */
static void gm_dump(XCtx *c) {
	static const char *pre = (const char *)-1; static int n; static unsigned long long t;
	u32 zm, g, m, eax, ecx, edx, idle;
	if (pre == (const char *)-1) pre = xrc_tool_env("XRC_DUMP_GM");
	if (!pre || n >= 2 || !as_ok_ptr(zm = M32(AS_ZMGR)) || !as_ok_ptr(g = M32(AS_G)) || !as_ok_ptr(m = M32(0x0282b1f4u))) return;
	if (n == 1) { if (xrc_now_us() - t < 15000000ull) return; }
	else {
		eax = c->eax; ecx = c->ecx; edx = c->edx; c->ecx = zm;
		idle = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u;
		c->eax = eax; c->ecx = ecx; c->edx = edx;
		if (!idle) return;
		t = xrc_now_us();
	}
	{
		char path[600]; FILE *f;
		snprintf(path, sizeof path, "%s_%c_g.bin", pre, 'a' + n);
		if ((f = fopen(path, "wb"))) { fwrite(xrc_mem + g, 1, 0x27228u, f); fclose(f); }
		snprintf(path, sizeof path, "%s_%c_m.bin", pre, 'a' + n);
		if ((f = fopen(path, "wb"))) { fwrite(xrc_mem + m, 1, 0x45d0u, f); fclose(f); }
		if (as_ok_ptr(M32(0x0282b158u))) { /* (the Crystarium's free nodes by stage, 6 characters x 0x2b8: 00b71000) */
			snprintf(path, sizeof path, "%s_%c_c.bin", pre, 'a' + n);
			if ((f = fopen(path, "wb"))) { fwrite(xrc_mem + M32(0x0282b158u), 1, 6u * 0x2b8u, f); fclose(f); }
		}
		{ static const u32 rec[6] = {13, 16, 14, 9, 17, 11}; int k; /* (the six: Lightning Snow Sazh Fang Vanille Hope) */
		  for (k = 0; k < 6; k++) {
			u32 r = g + 0x8be0u + rec[k] * 0xf30u, sp = M32(r + 0xdb0u), nm = as_ok_ptr(sp) ? M32(sp + 0x40u) : 0;
			xrc_log("xrc: dump: record %u: spec %s, c6c %x c70 %x hp %u atb %u, %u abilities\n", rec[k],
			        as_ok_ptr(nm) ? (const char *)xrc_mem + nm : "?", M32(r + 0xc6cu), xrc_mem[r + 0xc70u], M32(r + 0xc8cu), M32(r + 0xc94u), xrc_mem[r + 0xc74u]);
		  } }
		xrc_log("xrc: dump %d: G %08x, M %08x\n", n, g, m);
	}
	n++;
}
/* --- New Game Plus (Airship on): the title's NEW GAME's third difficulty -- normal difficulty, the new game set up as below
 * (ngp_apply). The title menu (vtable 01199a90): 00a20d40 makes its difficulty list (+0xf0 its container, +0xf4 the count 2,
 * +0xf8 / +0xfc NORMAL / EASY, +0x118 the cursor: list k at +0x90 + 0x30 k), 00a24c80 takes the pick ([02829970] = 0
 * normal / 1 easy: cursor != 0 is easy), 00a234d0 (its per-frame update, a virtual) shows the confirmation ($dif_conf_n / _e
 * by the cursor) and starts the game. --- */
#define NGP_W 510             /* (G's Party work slot marking a New Game Plus game: kept in its saves) */
#define NGP_MARK 0x2b50474eu  /* ("NGP+") */
static const struct { const char *item, *conf; } ngp_txt[11] = { /* (by the game's language, 026a19b8: jp us uk it gr fr sp ru kr ck ch) */
	{"NEW GAME PLUS",
	 "\xf0" "A\x83o\x83g\x83\x8b\x82\xcc\x93\xef\x88\xd5\x93x\x82\xaa\x92\xca\x8f\xed\x82\xcc \xf9" "CNEW GAME PLUS\xf9@ \x82\xc5\x8aJ\x8en\x82\xb5\x82\xdc\x82\xb7\x82\xa9\x81H@r\x92\x87\x8a\xd4" "6\x90l\x81" "A\x91S\x82\xc4\x82\xcc\x8f\xa2\x8a\xab\x8f" "b\x81" "A\x91S\x82\xc4\x82\xcc\x83V\x83\x87\x83" "b\x83v\x82\xaa\x8d\xc5\x8f\x89\x82\xa9\x82\xe7\x8eg\x82\xa6\x82\xdc\x82\xb7\x81" "B@r\x83N\x83\x8a\x83X\x83^\x83\x8a\x83" "E\x83\x80\x82\xcd\x82\xb7\x82\xd7\x82\xc4\x8aJ\x95\xfa\x82\xb3\x82\xea\x82\xc4\x82\xa2\x82\xdc\x82\xb7\x81" "B"}, /* jp */
	{"NEW GAME PLUS",
	 "\xf0" "A You have selected \xf9" "CNEW GAME PLUS\xf9@ (normal difficulty).@rAll six characters, every Eidolon and every shop are yours from the start,@rwith the whole Crystarium open to grow into.@rBegin playing in \xf9" "CNEW GAME PLUS\xf9@?"}, /* us */
	{"NEW GAME PLUS",
	 "\xf0" "A You have selected \xf9" "CNEW GAME PLUS\xf9@ (normal difficulty).@rAll six characters, every Eidolon and every shop are yours from the start,@rwith the whole Crystarium open to grow into.@rBegin playing in \xf9" "CNEW GAME PLUS\xf9@?"}, /* uk */
	{"NUOVA PARTITA +",
	 "\xf0" "A Hai selezionato \xf9" "CNUOVA PARTITA +\xf9@ (difficolt\x85\xbf normale).@rTutti e sei i personaggi, tutti gli Eidolon e tutti i negozi sono@rdisponibili da subito, con l'intero Cristarium aperto.@rVuoi iniziare con \xf9" "CNUOVA PARTITA +\xf9@?"}, /* it */
	{"Neues Spiel +",
	 "\xf0" "AF\x85\xdbr die K\x85\xc3mpfe wurde \xf9" "CNeues Spiel +\xf9@ gew\x85\xc3hlt (normaler Modus).@rAlle sechs Charaktere, alle Esper und alle L\x85\xc3" "den sind von Anfang an@rverf\x85\xdbgbar, und das ganze Kristarium steht offen.@rMit \xf9" "CNeues Spiel +\xf9@ beginnen?"}, /* gr */
	{"NOUVELLE PARTIE +",
	 "\xf0" "A Vous avez choisi \xf9" "CNOUVELLE PARTIE +\xf9@ (difficult\x85\xc8 normale).@rLes six personnages, toutes les Chim\x85\xc7res et toutes les boutiques sont@rdisponibles d\x85\xc7s le d\x85\xc8" "but, avec tout le Cristarium ouvert.@rVoulez-vous commencer en \xf9" "CNOUVELLE PARTIE +\xf9@ ?"}, /* fr */
	{"Nueva partida +",
	 "\xf0" "A Has seleccionado \xf9" "CNueva partida +\xf9@ (nivel normal).@rLos seis personajes, todos los Eidolones y todas las tiendas est\x85\xc0n@rdisponibles desde el principio, con todo el Cristarium abierto.@r\x85\x80Quieres empezar en \xf9" "CNueva partida +\xf9@?"}, /* sp */
	{"NEW GAME PLUS",
	 "\xf0" "A You have selected \xf9" "CNEW GAME PLUS\xf9@ (normal difficulty).@rAll six characters, every Eidolon and every shop are yours from the start,@rwith the whole Crystarium open to grow into.@rBegin playing in \xf9" "CNEW GAME PLUS\xf9@?"}, /* ru */
	{"NEW GAME PLUS",
	 "Begin playing in NEW GAME PLUS (normal difficulty)?"}, /* kr */
	{"NEW GAME PLUS",
	 "Begin playing in NEW GAME PLUS (normal difficulty)?"}, /* ck */
	{"NEW GAME PLUS",
	 "Begin playing in NEW GAME PLUS (normal difficulty)?"}, /* ch */
};

/* --- Hard Mode (12-09 user: "add it into the title screen as a new difficulty option sandwiched between NORMAL and NEW GAME
 * PLUS"; the launcher's Hard Mode import removed): NEW GAME's difficulties NORMAL, EASY, HARD (always) and NEW GAME PLUS
 * (Airship on), the list moved up to fit. HARD = normal difficulty with the game marked (G's Party work HARD_W = HARD_MARK,
 * kept in its saves) and, while a marked game is loaded, the battle tables made harder in memory (hard_frame) */
static const struct { const char *item, *conf; } hard_txt[11] = { /* (as ngp_txt) */
	{"HARD", "\xf0" "A\x83o\x83g\x83\x8b\x82\xcc\x93\xef\x88\xd5\x93x\x82\xf0 \xf9" "CHARD\xf9@ \x82\xc5\x8aJ\x8en\x82\xb5\x82\xdc\x82\xb7\x82\xa9\x81H@r\x93G\x82\xccHP\x82\xc6\x94\x5c\x97\xcd\x82\xaa\x8f\xe3\x82\xaa\x82\xe8\x81" "A\x8ds\x93\xae\x82\xaa\x91\xac\x82\xad\x82\xc8\x82\xe8\x81" "A\x83u\x83\x8c\x83" "C\x83N\x82\xaa\x92Z\x82\xad\x82\xc8\x82\xe8\x82\xdc\x82\xb7\x81" "B"}, /* jp */
	{"HARD MODE", "\xf0" "A You have selected \xf9" "CHARD MODE\xf9@.@rEnemies have more HP, hit harder and act faster, and staggers are shorter.@rBegin playing in \xf9" "CHARD MODE\xf9@?"}, /* us */
	{"HARD MODE", "\xf0" "A You have selected \xf9" "CHARD MODE\xf9@.@rEnemies have more HP, hit harder and act faster, and staggers are shorter.@rBegin playing in \xf9" "CHARD MODE\xf9@?"}, /* uk */
	{"DIFFICILE", "\xf0" "A Hai selezionato \xf9" "CDIFFICILE\xf9@.@rI nemici hanno pi\x85\xd8 PV, colpiscono pi\x85\xd8 forte e agiscono prima, e i crolli durano meno.@rVuoi iniziare in \xf9" "CDIFFICILE\xf9@?"}, /* it */
	{"Schwer", "\xf0" "AF\x85\xdbr die K\x85\xc3mpfe wurde \xf9" "CSchwer\xf9@ gew\x85\xc3hlt.@rGegner haben mehr KP, treffen h\x85\xc3rter und handeln schneller; Schocks sind k\x85\xdbrzer.@rMit \xf9" "CSchwer\xf9@ beginnen?"}, /* gr */
	{"DIFFICILE", "\xf0" "A Vous avez choisi \xf9" "CDIFFICILE\xf9@.@rLes ennemis ont plus de PV, frappent plus fort et agissent plus vite ; les chocs sont plus courts.@rVoulez-vous commencer en \xf9" "CDIFFICILE\xf9@ ?"}, /* fr */
	{"Dif\x85\xcc" "cil", "\xf0" "A Has seleccionado \xf9" "CDif\x85\xcc" "cil\xf9@.@rLos enemigos tienen m\x85\xc0s PV, golpean m\x85\xc0s fuerte y act\x85\xd9" "an antes; los aturdimientos duran menos.@r\x85\x80Quieres empezar en \xf9" "CDif\x85\xcc" "cil\xf9@?"}, /* sp */
	{"HARD MODE", "\xf0" "A You have selected \xf9" "CHARD MODE\xf9@.@rEnemies have more HP, hit harder and act faster, and staggers are shorter.@rBegin playing in \xf9" "CHARD MODE\xf9@?"}, /* ru */
	{"HARD", "Begin playing in HARD?"}, /* kr */
	{"HARD", "Begin playing in HARD?"}, /* ck */
	{"HARD", "Begin playing in HARD?"}, /* ch */
};
static const struct { const char *item, *conf; } kz_txt[11] = { /* (as ngp_txt; English everywhere: the user's own difficulty name) */
	{"KAIZO MODE", "\xf0" "A\x83o\x83g\x83\x8b\x82\xcc\x93\xef\x88\xd5\x93x\x82\xf0 \xf9" "CKAIZO MODE\xf9@ \x82\xc5\x8aJ\x8en\x82\xb5\x82\xdc\x82\xb7\x82\xa9\x81H"}, /* jp (the HARD text's first sentence) */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* us */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* uk */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* it */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* gr */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* fr */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* sp */
	{"KAIZO MODE", "\xf0" "A You have selected \xf9" "CKAIZO MODE\xf9@.@rEnemies are made to be barely beatable. Boosters: speed, max CP, max gil only;@rno Airship, Accessorize or Quick Paradigm Shift.@rBegin playing in \xf9" "CKAIZO MODE\xf9@?"}, /* ru */
	{"KAIZO MODE", "Begin playing in KAIZO MODE?"}, /* kr */
	{"KAIZO MODE", "Begin playing in KAIZO MODE?"}, /* ck */
	{"KAIZO MODE", "Begin playing in KAIZO MODE?"}, /* ch */
};
static u32 ngp_lang(void) { u32 l = M32(0x026a19b8u); return l < 11u ? l : 1u; }
static u32 ngp_vcall(XCtx *c, u32 obj, u32 slot, int n, const u32 *a) { c->ecx = obj; return xrc_call_guest(c, M32(M32(obj) + slot), n, a); }
static u32 ngp_table(XCtx *c, u32 lang) { /* (our texts as the game's own (gui_table): "$dif_conf_h" / "_k" / "_p" the
	* confirmations, with $dif_conf_n's choices, "$dif_hard" / "$dif_kaizo" / "$dif_ngplus" the items) */
	char b[512], h[512], k[512], ch[64] = ""; u32 eax = c->eax, ecx = c->ecx, edx = c->edx, id = 0x01199c24u, n, i, bar[2] = {0, 0}, len[6];
	const char *ids[6] = {"$dif_conf_h", "$dif_conf_k", "$dif_conf_p", "$dif_hard", "$dif_kaizo", "$dif_ngplus"}, *tx[6]; /* (sorted) */
	snprintf(b, sizeof b, "%s", ngp_txt[lang].conf);
	snprintf(h, sizeof h, "%s", hard_txt[lang].conf);
	snprintf(k, sizeof k, "%s", kz_txt[lang].conf);
	img_set8(0x01199c24u + 10u, 'n'); /* (its own id: ngp_title may have it read as easy's) */
	c->ecx = M32(0x02826a4cu); n = xrc_call_guest(c, 0x008f6dc0u, 1, &id); /* (decoded for us: a few bytes left, as the game frees its own) */
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (as_ok_ptr(n)) {
		for (i = 0; i < 1000 && xrc_mem[n + i]; i += xrc_mem[n + i] < 0x80u ? 1 : 2) if (xrc_mem[n + i] == '|') { bar[0] = bar[1]; bar[1] = i + 1; }
		if (bar[0] && strlen((const char *)xrc_mem + n + bar[0]) < 64) snprintf(ch, sizeof ch, "|%s", (const char *)xrc_mem + n + bar[0]);
	}
	if (!bar[0]) snprintf(ch, sizeof ch, "|Yes|No");
	strncat(b, ch, sizeof b - strlen(b) - 1); strncat(h, ch, sizeof h - strlen(h) - 1); strncat(k, ch, sizeof k - strlen(k) - 1);
	if (strlen(b) > 250u) b[0] = 0; /* (00a234d0 formats it into 256 bytes: cut, its choices would be lost) */
	if (strlen(h) > 250u) h[0] = 0;
	if (strlen(k) > 250u) k[0] = 0;
	tx[0] = h; tx[1] = k; tx[2] = b; tx[3] = hard_txt[lang].item; tx[4] = kz_txt[lang].item; tx[5] = ngp_txt[lang].item;
	for (i = 0; i < 6; i++) len[i] = (u32)strlen(tx[i]);
	if (!len[0] || !len[1] || !len[2]) return 0;
	return gui_table(6, ids, tx, len);
}
static void ngp_link(XCtx *c) { /* (each title frame: our table in the GuiManager's list, for the game's language) */
	static u32 tab[11];
	u32 lang = ngp_lang(), k;
	if (!as_ok_ptr(M32(0x02826a4cu))) return;
	for (k = 0; k < 11; k++) if (tab[k] && k != lang) gui_link(tab[k], 0);
	if (!tab[lang] && !(tab[lang] = ngp_table(c, lang))) return;
	gui_link(tab[lang], 1);
}
/* The difficulty rows: 0 NORMAL, 1 EASY (00a20d40's), 2 HARD, 3 KAIZO (always), 4 NEW GAME PLUS (Airship on). The menu's
 * list holds four (items +0xf8.., pointer offsets +0x108.., the cursor +0x118 -- list 2 of 0x30-byte lists at +0x90, the
 * active one at +0x80; its cursor moves wrap around, 00a24920 / 00a24a20): with five it shows rows tl_w .. tl_w + 3
 * (tl_sync), the window moved when the cursor wraps out of it (ngp_title) */
#define TL_ROWS 5
static u32 tl_t, tl_item[TL_ROWS], tl_off[TL_ROWS], tl_n, tl_w, tl_c; /* (tl_c: the cursor as last seen) */
static int tl_act; /* (the list up when last seen) */
static void tl_sync(u32 t) {
	u32 k;
	for (k = 0; k < 4u && tl_w + k < tl_n; k++) { M32(t + 0xf8u + 4u * k) = tl_item[tl_w + k]; M32(t + 0x108u + 4u * k) = tl_off[tl_w + k]; }
	M32(t + 0xf4u) = tl_n < 4u ? tl_n : 4u;
}
static void title_item(XCtx *c, u32 t, u32 row) { /* (row 2 HARD / 3 KAIZO / 4 NEW GAME PLUS, as 00a20d40 makes NORMAL / EASY: a
	* GUI node, the 0x12 template's text; into tl_item / tl_off, tl_n = row + 1) */
	static u32 holders[3], ids[3];
	static const char *const idn[3] = {"$dif_hard", "$dif_kaizo", "$dif_ngplus"};
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, it, tx, a[3], o, k, holder, id;
	/* (the label by its id in our table (ngp_link), as the game's items; a holder each, never destructed) */
	if (row < 2u || row >= TL_ROWS || row != tl_n) return;
	ngp_link(c);
	if (!holders[row - 2u]) { holders[row - 2u] = xrc_alloc(16, 16); ids[row - 2u] = as_guest_str(idn[row - 2u]); }
	holder = holders[row - 2u]; id = ids[row - 2u];
	a[0] = 0xe8u; it = xrc_call_guest(c, 0x008f8f00u, 1, a);
	if (!as_ok_ptr(it)) goto out;
	c->ecx = it; it = xrc_call_guest(c, 0x00a3a330u, 0, 0);
	if (!as_ok_ptr(it)) goto out;
	a[0] = it; c->ecx = M32(t + 0xf0u) + 4u; xrc_call_guest(c, 0x00abf4b0u, 1, a);
	{ float x = 110.0f + 30.0f * (float)row, y = 474.0f + 30.0f * (float)row, z = 0.0f, w = 1.0f; /* (NORMAL at 110,474, EASY 140,504: moved up after, title_layout) */
	  memcpy(xrc_mem + it + 0xa8u, &x, 4); memcpy(xrc_mem + it + 0xacu, &y, 4); memcpy(xrc_mem + it + 0xb0u, &z, 4); memcpy(xrc_mem + it + 0xb4u, &w, 4); }
	M32(it + 0xccu) |= 4u;
	tl_item[row] = it; tl_off[row] = 0; tl_n = row + 1u;
	a[0] = 0x12u; c->ecx = M32(t + 0x4cu); tx = xrc_call_guest(c, 0x00a0dfc0u, 1, a);
	if (as_ok_ptr(tx)) {
		c->ecx = holder; xrc_call_guest(c, 0x008fc7e0u, 0, 0);
		a[0] = id; a[1] = 0; c->ecx = holder; xrc_call_guest(c, 0x008fc870u, 2, a);
		a[0] = holder; /* (as the game: vfn 0x10 then 0x44 -- both "this" on a text node (b8cd40), no arguments -- then
		                * 00a3b920(&holder), the text set: the holder pushed before the casts is 00a3b920's argument) */
		o = ngp_vcall(c, M32(tx + 0xcu), 0x10u, 0, 0); o = ngp_vcall(c, o, 0x44u, 0, 0); c->ecx = o; xrc_call_guest(c, 0x00a3b920u, 1, a);
		k = M32(M32(tx + 0xcu) + 0x10u);
		o = ngp_vcall(c, k, 0x10u, 0, 0); o = ngp_vcall(c, o, 0x44u, 0, 0); c->ecx = o; xrc_call_guest(c, 0x00a3b920u, 1, a);
		for (k = M32(M32(k + 0x10u) + 8u); as_ok_ptr(k); k = M32(k + 0x14u)) {
			o = ngp_vcall(c, k, 0x10u, 0, 0); o = ngp_vcall(c, o, 0x44u, 0, 0); c->ecx = o; xrc_call_guest(c, 0x00a3b920u, 1, a);
		}
		a[0] = tx; c->ecx = it + 4u; xrc_call_guest(c, 0x00abf4b0u, 1, a);
		{ u32 gm = M32(0x02826a4cu), w; /* (the pointer's offset: -width/2, as 00a20d40 keeps NORMAL's / EASY's at +0x108 / +0x10c) */
		  a[0] = M32(gm + 0x1dcu); a[1] = M32(holder + 4u) + (u32)(int)(short)M16(holder + 0xeu); a[2] = 0;
		  c->ecx = gm + 0x1d8u; w = xrc_call_guest(c, 0x008e4dd0u, 3, a);
		  tl_off[row] = (u32)(-((int)w >> 1)); }
	}
	xrc_log("xrc: title: %s item added\n", row == 2u ? "HARD" : row == 3u ? "KAIZO" : "NEW GAME PLUS");
out:
	c->eax = eax; c->ecx = ecx; c->edx = edx;
}
/* the rows moved up by 30 a row past the two (the lowest row stays where EASY was, clear of the window's bottom edge) */
static void title_layout(u32 t) {
	u32 n = tl_n, k;
	float up = n > 2u ? 30.0f * (float)(n - 2u) : 0.0f;
	if (t != tl_t) return;
	for (k = 0; k < n; k++) {
		u32 it = tl_item[k];
		float y = 474.0f + 30.0f * (float)k - up;
		float cur;
		if (!as_ok_ptr(it)) continue;
		memcpy(&cur, xrc_mem + it + 0xacu, 4);
		if (cur != y) { memcpy(xrc_mem + it + 0xacu, &y, 4); M32(it + 0xccu) |= 4u; } /* (+0xcc bit 2: its transform made again, as 00a20d40 does) */
	}
}
#ifndef XRC_NO_TOOLS
/* (tools, XRC_ACT_LOG) the field actor manager's ([026e80dc]) five actor lists (+0x3ac + k*0xc: head, tail; a node's +4 next,
 * +8 prev) walked: each node there a live block (its allocator record 010d5894 at -0x10) -- the first that is not, said
 * once, with what it was when last seen whole (the ch8-visit leader-swap crash: a node freed while still linked) */
static struct { u32 n, vt, h; } act_seen[512];
static int act_nseen;
static void act_walk(const char *tag) {
	u32 m = M32(0x026e80dcu), k;
	static u32 said;
	static int peak[6];
	int tot = 0;
	if (!as_ok_ptr(m)) return;
	for (k = 0; k < 5; k++) {
		u32 n = M32(m + 0x3acu + k * 0xcu), prev = 0; int i, j;
		for (i = 0; n && i < 512; i++) {
			int ok = as_ok_ptr(n) && M32(n - 0x10u) == 0x010d5894u && M32(n + 8u) == prev;
			if (!ok) {
				if (said != n) {
					said = n;
					for (j = 0; j < act_nseen && act_seen[j].n != n; j++) ;
					xrc_log("xrc: act: %s: list %u node %d (%08x) bad: hdr %08x vt %08x h %08x prev %08x (want %08x); last seen whole: vt %08x h %08x\n",
					        tag, k, i, n, as_ok_ptr(n) ? M32(n - 0x10u) : 0, as_ok_ptr(n) ? M32(n) : 0, as_ok_ptr(n) ? M32(n + 0x14u) : 0,
					        as_ok_ptr(n) ? M32(n + 8u) : 0, prev, j < act_nseen ? act_seen[j].vt : 0, j < act_nseen ? act_seen[j].h : 0);
				}
				break;
			}
			for (j = 0; j < act_nseen && act_seen[j].n != n; j++) ;
			if (j == act_nseen && act_nseen < 512) act_nseen++;
			if (j < 512) { act_seen[j].n = n; act_seen[j].vt = M32(n); act_seen[j].h = M32(n + 0x14u); }
			prev = n; n = M32(n + 4u);
		}
		tot += i;
		if (i > peak[k]) { peak[k] = i; if (i >= 40) xrc_log("xrc: act: peak: kind %u: %d actors (%s)\n", k, i, tag); }
		{ static int last[5] = {-1, -1, -1, -1, -1}; if (i != last[k]) { if (last[k] >= 0 && (i > last[k] + 2 || i < last[k] - 2)) xrc_log("xrc: act: %s: list %u: %d actors (was %d)\n", tag, k, i, last[k]); last[k] = i; } }
	}
	if (tot > peak[5]) { peak[5] = tot; if (tot >= 100) xrc_log("xrc: act: peak: all kinds: %d actors (%s; handles: 256)\n", tot, tag); }
}
/* (tools, XRC_PS_LOG=1: the paradigm shift's two cinematics -- 00b30a20 (the first shift's, long) and 00b30570 (later
 * ones', short), each reached through a two-way dispatcher (call edx): who called, 8 frames up) */
static void ps_log(XCtx *c, u32 fn, XFn *orig) {
	static int on = -1;
	if (!*orig) *orig = xrc_translation_of(fn);
	if (on < 0) on = xrc_tool_env("XRC_PS_LOG") != 0;
	if (on) {
		static unsigned n;
		u32 f = c->ebp, r[8] = {0}, i;
		for (i = 0; i < 8 && as_ok_ptr(f); i++) { r[i] = M32(f + 4u); f = M32(f); }
		if (n++ < 400) xrc_log("xrc: ps: %08x ecx %08x ra %08x < %08x < %08x < %08x < %08x < %08x < %08x < %08x < %08x\n", fn, c->ecx, M32(c->esp), r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
	}
	(*orig)(c);
}
static void XRC_CC ps_camcmd(XCtx *c) { /* (tools, XRC_PS_LOG: 0058def0, the battle camera's script command (thiscall, cmd + 8 args, ret 0x24)) */
	static XFn orig; static int on = -1, skip = -1;
	u32 a = c->esp, cmd = M32(a + 4u);
	if (!orig) orig = xrc_translation_of(0x0058def0u);
	if (on < 0) { on = xrc_tool_env("XRC_PS_LOG") != 0; skip = xrc_tool_env("XRC_PS_SKIP0") != 0; }
	if (on) {
		char sb[4][24]; int k;
		for (k = 0; k < 4; k++) { u32 v = M32(a + 8u + 4u * k), j; sb[k][0] = 0;
			if (as_ok_ptr(v)) { for (j = 0; j < 23 && xrc_mem[v + j] >= 32 && xrc_mem[v + j] < 127; j++) sb[k][j] = (char)xrc_mem[v + j]; sb[k][j] = 0; } }
		xrc_log("xrc: ps: camcmd %u args %08x %08x %08x %08x %08x %08x ('%s' '%s' '%s' '%s') ra %08x\n", cmd, M32(a + 8u), M32(a + 12u), M32(a + 16u), M32(a + 20u), M32(a + 24u), M32(a + 28u), sb[0], sb[1], sb[2], sb[3], M32(a));
	}
	if (skip && cmd == 0u) { xrc_log("xrc: ps: camcmd 0 skipped\n"); c->eax = 0; c->eip = M32(c->esp); c->esp += 4u + 0x24u; return; }
	orig(c);
}
static void XRC_CC ps_long(XCtx *c) { static XFn o; ps_log(c, 0x00b30a20u, &o); }
static void XRC_CC ps_short(XCtx *c) { static XFn o; ps_log(c, 0x00b30570u, &o); }
static void XRC_CC ps_long0(XCtx *c) { static XFn o; ps_log(c, 0x00b309d0u, &o); }
static void XRC_CC ps_short0(XCtx *c) { static XFn o; ps_log(c, 0x00b30520u, &o); }
static void XRC_CC act_dtor(XCtx *c) { /* (tools: XRC_ACT_LOG=1 -- 007e5d10, a field actor's deleting destructor (vfn 0), each
	* call logged, the body (007e5540) and the free (0083ff00) apart: the ch8-visit leader-swap double free) */
	static int on = -1;
	u32 o = c->ecx, ra = M32(c->esp), fl = M32(c->esp + 4u), h0, h1, a[1];
	if (on < 0) on = xrc_tool_env("XRC_ACT_LOG") != 0;
	if (on) act_walk("dtor");
	h0 = as_ok_ptr(o) ? M32(o - 0x10u) : 0;
	if (on) {
		u32 f = c->ebp, r[4] = {0, 0, 0, 0}, i;
		for (i = 0; i < 4 && as_ok_ptr(f); i++) { r[i] = M32(f + 4u); f = M32(f); }
		xrc_log("xrc: act: dtor %08x vt %08x h %08x hdr %08x from %08x < %08x < %08x < %08x < %08x\n", o,
		        as_ok_ptr(o) ? M32(o) : 0, as_ok_ptr(o) ? M32(o + 0x14u) : 0, h0, ra, r[0], r[1], r[2], r[3]);
		if (as_ok_ptr(o) && M32(o + 0x14u) >= 0x30u) {
			char b[0xc0 * 2 + 1]; unsigned k;
			for (k = 0; k < 0xc0u; k++) snprintf(b + k * 2, 3, "%02x", xrc_mem[o - 0x40u + k]);
			xrc_log("xrc: act:   mem -40: %s\n", b);
		}
	}
	c->ecx = o; xrc_call_guest(c, 0x007e5540u, 0, 0);
	h1 = as_ok_ptr(o) ? M32(o - 0x10u) : 0;
	if (on && h1 != h0) xrc_log("xrc: act:   header changed by the body: %08x -> %08x\n", h0, h1);
	if (fl & 1u) {
		if (h1 == 0x010d5894u) { a[0] = o; xrc_call_guest(c, 0x0083ff00u, 1, a); }
		else xrc_log("xrc: act: free of %08x skipped (its header %08x)\n", o, h1);
	}
	c->eax = o; c->eip = M32(c->esp); c->esp += 8u; /* (ret 4) */
}
#endif
/* Hard Mode, the game itself: while a game marked HARD is loaded, the battle data made harder -- in memory, never the
 * files: the resident table bt_chara_spec (the record lookup 0081e830 on its database, [0282ad10] = resident id 4 of the
 * list 0282ad00 that 00b27de0 fills by name from 0282adb0) for the enemies of ovr_game_hard.h, and the battle constants
 * that 004d3b40 caches from bt_constants (id 1) into globals. Each value is written only while it is still the retail one
 * (or ours, going back): another mod's values are left alone. The rules (ours, after the Nexus Mods "Hard Mode" 1.16
 * mod's ReadMe -- its option set comes from the launcher, XRC_HARD = its 8 option values, the launcher's order; unset /
 * all 0: the ReadMe's "Hard"):
 *   0 Faster enemy ATB: iDefAtbVel 1250 x 1.3 / 1.5                           [027fd2ac]
 *   1 Chain bonus limit 600%: iChBonusMax / iBrChBonusMax 99999 -> 60000, iBrChBonusOnce 10000 -> 6000 ([027fd2d4],
 *     [027fd2dc], [027fd2ec]); enemies staggering at 600..998% stagger at 550%, their chain resistance raised to keep the
 *     pace (100 - (100 - r) x 450 / (point - 100))
 *   2 Enemy HP: under 100,000 x (1.5 - HP / 200,000) + 50 / x (1.75 - HP / 200,000) + 75; option 2 also 100,000 x 1.25
 *     falling to x 1.10 at 1,000,000 and over (logarithmic); enemies of under 10 HP (scripted) never
 *   3 Enemy Strength / Magic: a stat at least 1.5 x the other +20% / +35% alone, else both +15% / +25%
 *   4 Stagger gauge half gain: chain resistance 50 + r / 2
 *   5 Stagger time -25%: iBrTimeLimit 45000 -> 33750                          [027fd2e0]
 *   6 Vercingetorix (m201 and its 4w / 6w / 8w) Poison resistance 70 -> 90%
 *   (7 Fewer character HP: not done -- the Crystarium tables are not resident) */
#include "ovr_game_hard.h"
#define HARD_W 509             /* (G's Party work slot marking a Hard Mode game: kept in its saves) */
#define HARD_MARK 0x44524148u  /* ("HARD") */
static int hard_is(void) { u32 g = M32(AS_G); return as_ok_ptr(g) && M32(g + 0xd20u + 4u * HARD_W) == HARD_MARK; }
static unsigned char hard_o[8], hard_set[8]; /* (the options wanted / those the tables now have: hard_set all 0 = retail) */
/* --- Kaizo (12-09 user: "a new KAIZO difficulty option below Hard ... only speed hack and Max CP boosters ... disable all
 * NG+ features ... as well as Airship ... I want to be able to modify enemy stats ... and behavior"): a title difficulty
 * (normal difficulty underneath) marking the new game (G's Party work KZ_W = KZ_MARK, kept in its saves). While a
 * marked game is loaded: the boosters but game speed, max CP and max gil off, Airship (and so its NEW GAME PLUS / visits),
 * Accessorize, Quick Paradigm Shift off; and kaizo.bin (XRC_KAIZO: its path; else kaizo.bin in the working folder --
 * made by tools/kaizo from text) applied: its battle-table patches (kz_frame: the resident tables in memory, exact both
 * ways) and its enemy AI classes -- loaded with the game's own (after 00403a70, before 00403a10: the class library
 * btlclb's load / unload, which a database reload repeats) and called instead of btl/sys/ApiAi's three enemy getters
 * (kz_call: 00bb6fa0, the VM's static call by class and method names, given "btl/kz/ApiAi" for them). Without
 * kaizo.bin a Kaizo game plays the game's own enemies. */
#define KZ_NEW_MAX 4096u       /* (new records at most) */
#define KZ_W 508               /* (G's Party work slot marking a Kaizo game: kept in its saves) */
#define KZ_MARK 0x5a49414bu    /* ("KAIZ") */
extern int xrc_gui_battle_up(void); /* (hle_d3d9.c: the battle HUD up) */
static int kz_is(void) { u32 g = M32(AS_G); return as_ok_ptr(g) && M32(g + 0xd20u + 4u * KZ_W) == KZ_MARK; }
typedef struct {
	unsigned char db, kind; unsigned short word; char rec[16]; u32 mask, value, old; /* (as kaizo.bin has it) */
	u32 addr, saved, wrote; /* (applied: the word's address, its value before, ours) */
} KzPatch;
typedef struct { char name[64]; u32 size; const unsigned char *bytes; u32 buf; } KzClass;
/* a new record (kaizo.bin v2, 12-10 user: "make it so that we can add our own new ability records"): a copy of the
 * game's record from (table db) under a name of its own, kept in our memory (buf) -- the game finds it by name through
 * kz_find / kz_index / kz_name (its own lookups first: a new name is never one of the game's) */
typedef struct { unsigned char db; unsigned short words; char name[16], from[16]; u32 buf, logged; } KzNew;
static struct {
	int state;          /* (0 not read yet, 1 read, -1 none or unusable) */
	unsigned char *file;
	u32 ncls, npat;
	KzClass *cls;
	KzPatch *pat;
	u32 nnew, nstr;     /* (v2: new records; the texts kind 3 patches point at -- their bytes, strs) */
	KzNew *nw;
	unsigned char *strs;
	u32 handles;        /* (guest: the classes' handles, for 00bb6c10) */
	u32 api;            /* (guest: "btl/kz/ApiAi" -- 0 unless the classes are loaded and it is one of them) */
	int loaded, cls_bad, applied, tries;
	int new_on;         /* (the new records answered by the lookups: while the patches are applied) */
	u32 str_guest;      /* (strs in guest memory: made at the first apply) */
	u32 db_seen[32];    /* (the resident tables the patches were applied to: a table loaded again drops them) */
} kz;
/* hot swap (12-10 user: kaizo.bin made again while the game runs -- used without a restart; the user Retries the battle
 * to test it): its size / time looked at once a second (kz_watch). Table patches: the old ones reverted, the new ones
 * applied the next frame (a battle reads its tables as it starts: a Retry sees them). AI classes: swapped when no
 * battle is up (the old ones may be running) -- the new file kept aside (kz_next) until then */
#include <sys/stat.h>
static long long kz_mt = -1; static long kz_sz = -1;   /* (the file read: its time and size) */
static int kz_lib_up;                                   /* (the class library loaded: kz_clb_load / kz_clb_unload) */
static struct { unsigned char *file; KzClass *cls; u32 ncls; int pending; } kz_next;
static void kz_sig(const char *path, long long *mt, long *sz) {
	struct stat st;
	if (stat(path, &st) == 0) { *mt = (long long)st.st_mtime; *sz = (long)st.st_size; } else { *mt = -1; *sz = -1; }
}
static int kz_lg = -1;
#ifdef XRC_KZ_DIAG
static int kz_log_on(void) { return 1; }
#else
static int kz_log_on(void) { if (kz_lg < 0) kz_lg = xrc_tool_env("XRC_KAIZO_LOG") != 0; return kz_lg; }
#endif
static u32 kz_crc(const unsigned char *p, size_t n) {
	static u32 t[256]; static int made;
	u32 c = 0xffffffffu; size_t i;
	if (!made) { for (i = 0; i < 256; i++) { u32 v = (u32)i; int k; for (k = 0; k < 8; k++) v = v & 1u ? 0xedb88320u ^ (v >> 1) : v >> 1; t[i] = v; } made = 1; }
	for (i = 0; i < n; i++) c = t[(c ^ p[i]) & 0xffu] ^ (c >> 8);
	return c ^ 0xffffffffu;
}
static u32 kz_le32(const unsigned char *p) { return (u32)p[0] | (u32)p[1] << 8 | (u32)p[2] << 16 | (u32)p[3] << 24; }
/* kaizo.bin read and checked once: 1 there, -1 not (none, or unusable: said why) */
static int kz_read(void) {
	const char *path;
	FILE *f;
	long n;
	unsigned char *d = 0;
	u32 o, end, i, ver;
	if (kz.state) return kz.state;
	kz.state = -1;
	path = xrc_getenv("XRC_KAIZO");
	if (!path || !*path) path = "kaizo.bin";
	kz_sig(path, &kz_mt, &kz_sz);
	if (!(f = fopen(path, "rb"))) {
		if (xrc_getenv("XRC_KAIZO")) xrc_log("xrc: kaizo: %s not found: a Kaizo game plays the game's own enemies\n", path);
		return -1;
	}
	if (fseek(f, 0, SEEK_END) || (n = ftell(f)) < 20 || n > 64L << 20 || fseek(f, 0, SEEK_SET) || !(d = (unsigned char *)malloc((size_t)n)) || fread(d, 1, (size_t)n, f) != (size_t)n) {
		fclose(f); free(d);
		xrc_log("xrc: kaizo: %s: cannot be read (or over 64 MB): not used\n", path);
		return -1;
	}
	fclose(f);
	end = (u32)n - 4u;
#define KZ_BAD(why) do { xrc_log("xrc: kaizo: %s: %s: not used (made again with tools/kaizo?)\n", path, why); free(d); free(kz.cls); free(kz.pat); free(kz.nw); free(kz.strs); kz.cls = 0; kz.pat = 0; kz.nw = 0; kz.strs = 0; kz.ncls = kz.npat = kz.nnew = kz.nstr = 0; return -1; } while (0)
	kz.nw = 0; kz.strs = 0; kz.nnew = kz.nstr = 0;
	if (memcmp(d, "KZB1", 4)) KZ_BAD("not a kaizo.bin");
	if (kz_crc(d, end) != kz_le32(d + end)) KZ_BAD("damaged (its checksum)");
	ver = kz_le32(d + 4);
	if (ver != 1u && ver != 2u) KZ_BAD("of another version (a newer tools/kaizo than this game?)");
	if (ver == 2u && end < 24u) KZ_BAD("cut");
	kz.ncls = kz_le32(d + 8); kz.npat = kz_le32(d + 12);
	if (ver == 2u) { kz.nnew = kz_le32(d + 16); kz.nstr = kz_le32(d + 20); }
	if (kz.ncls > 64u || kz.npat > 200000u || kz.nnew > KZ_NEW_MAX || kz.nstr > (1u << 20)) KZ_BAD("too many classes, patches or new records");
	kz.cls = (KzClass *)calloc(kz.ncls ? kz.ncls : 1u, sizeof *kz.cls);
	kz.pat = (KzPatch *)calloc(kz.npat ? kz.npat : 1u, sizeof *kz.pat);
	kz.nw = (KzNew *)calloc(kz.nnew ? kz.nnew : 1u, sizeof *kz.nw);
	kz.strs = (unsigned char *)malloc(kz.nstr ? kz.nstr : 1u);
	if (!kz.cls || !kz.pat || !kz.nw || !kz.strs) KZ_BAD("out of memory");
	o = ver == 2u ? 24u : 16u;
	for (i = 0; i < kz.ncls; i++) {
		u32 l, s, k;
		if (o + 2u > end) KZ_BAD("cut");
		l = (u32)d[o] | (u32)d[o + 1] << 8; o += 2;
		if (!l || l >= sizeof kz.cls[i].name || o + l + 4u > end) KZ_BAD("a class name");
		memcpy(kz.cls[i].name, d + o, l); kz.cls[i].name[l] = 0; o += l;
		for (k = 0; k < l; k++) if (d[o - l + k] < 0x21u || d[o - l + k] > 0x7eu) KZ_BAD("a class name");
		s = kz_le32(d + o); o += 4;
		if (s < 10u || s > end - o || kz_le32(d + o) != 0xbebafecau) KZ_BAD("a class");
		kz.cls[i].size = s; kz.cls[i].bytes = d + o; o += s;
	}
	for (i = 0; i < kz.npat; i++) {
		KzPatch *p = &kz.pat[i];
		if (o + 32u > end) KZ_BAD("cut");
		p->db = d[o]; p->kind = d[o + 1]; p->word = (unsigned short)(d[o + 2] | d[o + 3] << 8);
		memcpy(p->rec, d + o + 4, 16);
		p->mask = kz_le32(d + o + 20); p->value = kz_le32(d + o + 24); p->old = kz_le32(d + o + 28);
		o += 32;
		if (p->db >= 32u || p->kind > (ver == 2u ? 3u : 2u) || p->word >= 1024u || !p->rec[0] || p->rec[15] || !p->mask || (p->value & ~p->mask)) KZ_BAD("a patch");
		if (p->kind == 3u && (p->mask != 0xffffffffu || p->value >= kz.nstr)) KZ_BAD("a patch's text");
	}
	for (i = 0; i < kz.nnew; i++) { /* (36 bytes: u8 table, 0, u16 words, char name[16], char from[16]) */
		KzNew *n = &kz.nw[i];
		u32 k;
		if (o + 36u > end) KZ_BAD("cut");
		n->db = d[o]; n->words = (unsigned short)(d[o + 2] | d[o + 3] << 8);
		memcpy(n->name, d + o + 4, 16); memcpy(n->from, d + o + 20, 16);
		o += 36;
		if (n->db >= 32u || d[o - 35] || !n->words || n->words > 1024u || !n->name[0] || n->name[15] || !n->from[0] || n->from[15]) KZ_BAD("a new record");
		for (k = 0; k < i; k++) if (kz.nw[k].db == n->db && !strncmp(kz.nw[k].name, n->name, 16)) KZ_BAD("a new record twice");
	}
	if (kz.nstr) {
		if (o + kz.nstr > end || d[o + kz.nstr - 1u]) KZ_BAD("its texts");
		memcpy(kz.strs, d + o, kz.nstr); o += kz.nstr;
	}
	if (o != end) KZ_BAD("extra bytes");
#undef KZ_BAD
	kz.file = d;
	kz.state = 1;
	xrc_log("xrc: kaizo: %s: %u AI classes, %u table patches, %u new records\n", path, kz.ncls, kz.npat, kz.nnew);
	return 1;
}
/* the classes into the game's class library (00bb6b50: from a buffer of the game's allocator, which it frees itself if
 * the class is refused) -- all or none */
static void kz_cls_load(XCtx *c) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip, a[2], i, api = 0; /* (eip: the caller's return, set by orig) */
	if (kz.loaded || kz.cls_bad || kz_read() <= 0 || !kz.ncls) return;
	if (!kz.handles) kz.handles = xrc_alloc(4u * 64u, 16);
	for (i = 0; i < kz.ncls; i++) {
		u32 buf, h;
		a[0] = kz.cls[i].size; buf = xrc_call_guest(c, 0x008404c0u, 1, a);
		if (!as_ok_ptr(buf)) { xrc_log("xrc: kaizo: no memory for class %s\n", kz.cls[i].name); break; }
		memcpy(xrc_mem + buf, kz.cls[i].bytes, kz.cls[i].size);
		a[0] = buf; a[1] = kz.cls[i].size; h = xrc_call_guest(c, 0x00bb6b50u, 2, a);
		if (!h) { xrc_log("xrc: kaizo: the game refused class %s\n", kz.cls[i].name); break; } /* (its buffer freed by the game) */
		kz.cls[i].buf = M32(h + 4u) ? 0 : buf; /* (h: its slot; +4 a buffer the library frees itself -- an archive's -- else ours to free) */
		M32(kz.handles + 4u * i) = h;
		if (!strcmp(kz.cls[i].name, "btl/kz/ApiAi")) api = 1;
	}
	if (i < kz.ncls) { /* (one refused: none kept -- the AI as the game's) */
		u32 k;
		if (i) { a[0] = kz.handles; a[1] = i; xrc_call_guest(c, 0x00bb6c10u, 2, a); }
		for (k = 0; k < i; k++) { a[0] = kz.cls[k].buf; xrc_call_guest(c, 0x00840530u, 1, a); kz.cls[k].buf = 0; M32(kz.handles + 4u * k) = 0; }
		kz.cls_bad = 1;
		xrc_log("xrc: kaizo: the AI classes not used (the enemies act as the game's own)\n");
	} else {
		kz.loaded = 1;
		if (api && !kz.api) kz.api = as_guest_str("btl/kz/ApiAi");
		if (!api) xrc_log("xrc: kaizo: no btl/kz/ApiAi among the classes: the AI not redirected\n");
		xrc_log("xrc: kaizo: %u AI classes loaded\n", kz.ncls);
	}
	c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
}
static void kz_cls_unload(XCtx *c) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip, a[2], i;
	if (!kz.loaded) return;
	kz.loaded = 0; /* (first: no call redirected to classes going away) */
	a[0] = kz.handles; a[1] = kz.ncls; xrc_call_guest(c, 0x00bb6c10u, 2, a);
	for (i = 0; i < kz.ncls; i++) {
		if (kz.cls[i].buf) { a[0] = kz.cls[i].buf; xrc_call_guest(c, 0x00840530u, 1, a); }
		kz.cls[i].buf = 0; M32(kz.handles + 4u * i) = 0;
	}
	if (kz_log_on()) xrc_log("xrc: kaizo: AI classes unloaded (the class library reloaded)\n");
	c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
}
static void XRC_CC kz_clb_load(XCtx *c) { /* (00403a70, thiscall: the class library loaded) */
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00403a70u);
	orig(c);
	kz_lib_up = 1;
	kz_cls_load(c);
}
static void XRC_CC kz_clb_unload(XCtx *c) { /* (00403a10, thiscall: the class library unloaded) */
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00403a10u);
	kz_cls_unload(c);
	kz_lib_up = 0;
	orig(c);
}
/* the guest members' unit handles (12-11: Chapter 1's Gadot / Lebreau are party side 0, slots 1 / 2 -- not side 3 -- with the
 * charaspec script class btl/charaspec/npc_muteki; any btl/charaspec/npc_* class's call (first argument: the unit's handle,
 * as the party AI's [ai]) marks one, its OnRelease / OnBattleEnd clears it). Kept in any game (cheap), used by kz_pc_ai in a Kaizo one. */
static u32 kz_guest_h[8], kz_npc_cls, kz_other_cls[4];
static int kz_guest(u32 h) { int k; for (k = 0; k < 8; k++) if (kz_guest_h[k] == h + 1u) return 1; return 0; }
static void kz_guest_track(u32 cls, u32 mm, u32 ar, u32 na) {
	u32 h; int k;
	if (!cls || cls == kz_other_cls[0] || cls == kz_other_cls[1] || cls == kz_other_cls[2] || cls == kz_other_cls[3]) return;
	if (cls != kz_npc_cls) {
		if (!as_ok_ptr(cls) || strncmp((const char *)xrc_mem + cls, "btl/charaspec/npc_", 18)) {
			static unsigned r; kz_other_cls[r++ & 3u] = cls; /* (a few recent other classes skipped without a compare) */
			return;
		}
		kz_npc_cls = cls;
	}
	if (!na || !as_ok_ptr(ar)) return;
	h = M32(ar + 4u);
	if (h > 0xffffu) return;
	if (as_ok_ptr(mm) && (!strcmp((const char *)xrc_mem + mm, "OnRelease") || !strcmp((const char *)xrc_mem + mm, "OnBattleEnd"))) { /* (the end: both, Release first) */
		for (k = 0; k < 8; k++) if (kz_guest_h[k] == h + 1u) kz_guest_h[k] = 0;
		return;
	}
	if (kz_guest(h)) return;
	for (k = 0; k < 8 && kz_guest_h[k]; k++) {}
	if (k < 8) kz_guest_h[k] = h + 1u;
}
/* 00bb6fa0 (cdecl: class, method, args, nargs, &result, 2): btl/sys/ApiAi's enemy getters (00a4cb520's three) to
 * btl/kz/ApiAi's in a Kaizo game */
static void XRC_CC kz_call(XCtx *c) {
	static XFn orig;
	u32 sp = c->esp, cls = M32(sp + 4u), m;
	if (!orig) orig = xrc_translation_of(0x00bb6fa0u);
#ifdef XRC_KZ_DIAG
	{ /* (diagnostic build: every distinct script class / method / first int argument, battle AI research) */
		static u32 seen[256][3]; static unsigned ns;
		u32 mm = M32(sp + 8u), ar = M32(sp + 12u), na = M32(sp + 16u), a0 = (na && as_ok_ptr(ar)) ? M32(ar + 4u) : 0xffffffffu, k;
		for (k = 0; k < ns && !(seen[k][0] == cls && seen[k][1] == mm && seen[k][2] == a0); k++) {}
		if (k == ns && ns < 256u) {
			seen[ns][0] = cls; seen[ns][1] = mm; seen[ns][2] = a0; ns++;
			xrc_log("xrc: kzdiag: call %s.%s nargs %u arg0 %08x\n", as_ok_ptr(cls) ? (const char *)xrc_mem + cls : "?", as_ok_ptr(mm) ? (const char *)xrc_mem + mm : "?", na, a0);
		}
	}
#endif
	kz_guest_track(cls, M32(sp + 8u), M32(sp + 12u), M32(sp + 16u));
	if (cls != 0x010a3e04u || !kz.api || !kz.loaded) { orig(c); return; }
	m = M32(sp + 8u);
	if ((m != 0x010a3e48u && m != 0x010a3e64u && m != 0x010a3e88u) || !kz_is()) { orig(c); return; }
	M32(sp + 4u) = kz.api;
	orig(c);
	M32(sp + 4u) = cls;
	if (kz_log_on()) {
		static unsigned n;
		u32 res = M32(sp + 20u), s = as_ok_ptr(res) ? M32(res + 4u) : 0;
		if (n++ < 2000u) xrc_log("xrc: kaizo: AI %s -> %s\n", m == 0x010a3e48u ? "boss" : m == 0x010a3e64u ? "zako by index" : "zako",
		                         as_ok_ptr(s) ? (const char *)xrc_mem + s : "?");
	}
}
static u32 kz_db(u32 id) { return id < 32u ? M32(0x0282ad00u + 4u * id) : 0; }
/* a new record of table db (its object) named by the 16-byte name at guest nm (0: none, or the new records not in use) */
static int kz_log_on(void);
static KzNew *kz_new_find(u32 db, u32 nm) {
	const char *s;
	u32 i;
	if (!kz.new_on || !kz.nnew || !as_ok_ptr(nm)) return 0;
	s = (const char *)xrc_mem + nm;
	for (i = 0; i < kz.nnew; i++) {
		KzNew *n = &kz.nw[i];
		if (n->buf && !strncmp(n->name, s, 16) && kz_db(n->db) == db) {
			if (kz_log_on() && n->logged < 6u) { n->logged++; xrc_log("xrc: kaizo: new record %.16s found (table %u)\n", n->name, n->db); }
			return n;
		}
	}
	if (kz_log_on() && s[0] == 'k' && s[1] == 'z') { static unsigned k; if (k++ < 50u) xrc_log("xrc: kaizo: %.16s: no such new record\n", s); }
	return 0;
}
/* the game's record lookups, each answering a new record's name after the game's own found nothing:
 * 0081e740 (thiscall table (name, overlays too) -> the record or 0; 0081e830's, the one nearly all use) */
static void XRC_CC kz_find(XCtx *c) {
	static XFn orig;
	u32 db = c->ecx, nm = M32(c->esp + 4u);
	if (!orig) orig = xrc_translation_of(0x0081e740u);
	orig(c);
	if (!c->eax && kz.new_on) { KzNew *n = kz_new_find(db, nm); if (n) c->eax = n->buf; }
}
/* 0081e3e0 (thiscall table (name, overlays too) -> its index: (overlay + 1) << 24 | i, or < 0; a damage source keeps
 * it): a new record's KZ_IDX | its number */
#define KZ_IDX 0x70000000u
static void XRC_CC kz_index(XCtx *c) {
	static XFn orig;
	u32 db = c->ecx, nm = M32(c->esp + 4u);
	if (!orig) orig = xrc_translation_of(0x0081e3e0u);
	orig(c);
	if ((int)c->eax < 0 && kz.new_on) { KzNew *n = kz_new_find(db, nm); if (n) c->eax = KZ_IDX | (u32)(n - kz.nw); }
}
/* 0081e2a0 (thiscall table (out, index, overlay-coded), ret 0xc: the record's 16-byte name into out): a KZ_IDX one ours */
static void XRC_CC kz_name(XCtx *c) {
	static XFn orig;
	u32 db = c->ecx, out = M32(c->esp + 4u), idx = M32(c->esp + 8u), k = idx & 0x00ffffffu;
	if (!orig) orig = xrc_translation_of(0x0081e2a0u);
	if ((idx & 0xff000000u) == KZ_IDX && kz.new_on && k < kz.nnew && kz.nw[k].buf && kz_db(kz.nw[k].db) == db && as_ok_ptr(out)) {
		memcpy(xrc_mem + out, kz.nw[k].name, 16);
		c->eax = out; c->eip = M32(c->esp); c->esp += 4u + 12u;
		return;
	}
	orig(c);
}
/* 0081e850 (thiscall table (index, overlay-coded), ret 8 -> the record or 0; b39550's, which makes a damage source
 * again from the index 0081e3e0 gave -- where a hit lands): a KZ_IDX one ours (12-10: without it a new damage
 * record's hits had no record: 0 damage, "BLOCKED") */
static void XRC_CC kz_by_index(XCtx *c) {
	static XFn orig;
	u32 db = c->ecx, idx = M32(c->esp + 4u), k = idx & 0x00ffffffu;
	if (!orig) orig = xrc_translation_of(0x0081e850u);
	if ((idx & 0xff000000u) == KZ_IDX && kz.new_on && k < kz.nnew && kz.nw[k].buf && kz_db(kz.nw[k].db) == db) {
		if (kz_log_on() && kz.nw[k].logged < 12u) { kz.nw[k].logged++; xrc_log("xrc: kaizo: new record %.16s by index\n", kz.nw[k].name); }
		c->eax = kz.nw[k].buf; c->eip = M32(c->esp); c->esp += 4u + 8u;
		return;
	}
	orig(c);
}
/* 00547f50 (thiscall party AI (k, b, out), ret 0xc: a party member's AI turn -- the ApiAi apiAiPc* script calls that
 * queue its next move; nonzero: one queued). The acting character = [027fd20c].004ed600([ai]). 12-10 user: in a Kaizo
 * game the guest members (Chapter 1's Gadot / Lebreau -- invincible, Lebreau's potions) do nothing: no move queued. Guests =
 * kz_guest's npc_* handles (12-11: side 3 was a wrong guess -- they are side 0) or side 3 */
static void XRC_CC kz_pc_ai(XCtx *c) {
	static XFn orig;
	static u32 seen[8];
	u32 ai = c->ecx, bm = M32(0x027fd20cu), ch = 0;
	if (!orig) orig = xrc_translation_of(0x00547f50u);
	if (kz_is() && as_ok_ptr(ai) && as_ok_ptr(bm)) {
		u32 eax = c->eax, edx = c->edx, eip = c->eip, a = M32(ai);
		c->ecx = bm; ch = xrc_call_guest(c, 0x004ed600u, 1, &a);
		c->eax = eax; c->ecx = ai; c->edx = edx; c->eip = eip;
	}
	if (as_ok_ptr(ch) && (bst_side(ch) == 3 || kz_guest(M32(ai)))) {
		unsigned k;
		for (k = 0; k < 8u && seen[k] && seen[k] != ch; k++) {}
		if (k < 8u && !seen[k]) { seen[k] = ch; xrc_log("xrc: kaizo: guest member %08x handle %x (side %d, slot %d): no AI moves\n", ch, M32(ai), bst_side(ch), bst_slot(ch)); }
		c->eax = 0; c->eip = M32(c->esp); c->esp += 4u + 12u;
		return;
	}
	if (kz_log_on() && as_ok_ptr(ch)) {
		static u32 pseen[32]; static unsigned np;
		unsigned k;
		for (k = 0; k < np && pseen[k] != ch; k++) {}
		if (k == np && np < 32u) {
			pseen[np++] = ch;
			xrc_log("xrc: kaizo: party AI turn %08x handle %08x side %d slot %d HP %d%s\n", ch, M32(ai), bst_side(ch), bst_slot(ch), (s32)M32(ch + 0x290u),
			        ch == M32(bm + 0x14cu) ? " (leader)" : "");
		}
	}
	orig(c);
}
/* a new record's memory: kept by name for the whole run (a battle may still hold it when kaizo.bin is made again) */
static struct { unsigned char db; char name[16]; u32 buf, words; } kz_bufs[KZ_NEW_MAX];
static u32 kz_nbufs;
static u32 kz_new_buf(const KzNew *n) {
	u32 i;
	for (i = 0; i < kz_nbufs; i++) if (kz_bufs[i].db == n->db && !strncmp(kz_bufs[i].name, n->name, 16) && kz_bufs[i].words >= n->words) return kz_bufs[i].buf;
	if (kz_nbufs >= KZ_NEW_MAX) return 0;
	kz_bufs[kz_nbufs].db = n->db; memcpy(kz_bufs[kz_nbufs].name, n->name, 16); kz_bufs[kz_nbufs].words = n->words;
	kz_bufs[kz_nbufs].buf = xrc_alloc(4u * n->words, 16);
	return kz_bufs[kz_nbufs++].buf;
}
/* a record of resident table db by name (0: none) -- 0081e830 (thiscall db, a 16-byte name object), as hard_rec; a new
 * record's own while they are in use */
static u32 kz_rec(XCtx *c, u32 db, const char *name) {
	static u32 nb;
	u32 a[1], r, eax = c->eax, ecx = c->ecx, edx = c->edx;
	if (!nb) nb = xrc_alloc(16, 16);
	memset(xrc_mem + nb, 0, 16); memcpy(xrc_mem + nb, name, strnlen(name, 15));
	{ KzNew *n = kz_new_find(db, nb); if (n) return n->buf; }
	memset(xrc_mem + nb, 0, 16); memcpy(xrc_mem + nb, name, strnlen(name, 15));
	c->ecx = db; a[0] = nb; r = xrc_call_guest(c, 0x0081e830u, 1, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return as_ok_ptr(r) ? r : 0;
}
/* the patches applied: 1, or 0 (a table not loaded yet: nothing written). The new records first: each a fresh copy of
 * its game record (from), then patched like the game's */
static int kz_apply(XCtx *c) {
	u32 i, miss = 0, n = 0, nn = 0;
	for (i = 0; i < kz.npat; i++) if (!as_ok_ptr(kz_db(kz.pat[i].db))) return 0;
	for (i = 0; i < kz.nnew; i++) if (!as_ok_ptr(kz_db(kz.nw[i].db))) return 0;
	memset(kz.db_seen, 0, sizeof kz.db_seen);
	if (kz.nstr && !kz.str_guest) { kz.str_guest = xrc_alloc(kz.nstr, 16); memcpy(xrc_mem + kz.str_guest, kz.strs, kz.nstr); }
	kz.new_on = 0; /* (the copies' sources: the game's own records) */
	for (i = 0; i < kz.nnew; i++) {
		KzNew *w = &kz.nw[i];
		u32 db = kz_db(w->db), t = kz_rec(c, db, w->from), b;
		w->buf = 0;
		kz.db_seen[w->db] = db;
		if (!t) { if (miss++ < 8u) xrc_log("xrc: kaizo: new record %.16s: table %u has no record %.16s to copy\n", w->name, w->db, w->from); continue; }
		if (!(b = kz_new_buf(w))) { if (miss++ < 8u) xrc_log("xrc: kaizo: new record %.16s: too many new records\n", w->name); continue; }
		memcpy(xrc_mem + b, xrc_mem + t, 4u * w->words);
		w->buf = b;
		nn++;
	}
	kz.new_on = 1;
	for (i = 0; i < kz.npat; i++) {
		KzPatch *p = &kz.pat[i];
		u32 db = kz_db(p->db), r = kz_rec(c, db, p->rec), a, cur, nv;
		p->addr = 0;
		kz.db_seen[p->db] = db;
		if (!r) { if (miss++ < 8u) xrc_log("xrc: kaizo: table %u has no record %s (its patch not applied)\n", p->db, p->rec); continue; }
		a = r + 4u * p->word; cur = M32(a);
		if (p->kind == 3u) nv = kz.str_guest + p->value; /* (a text of kaizo.bin's own: a pointer -- the game holds texts as pointers) */
		else if (p->kind == 1u) { /* (a text: the game's own as an offset or a pointer -- ours the same way) */
			u32 base = cur - p->old;
			if (base && !as_ok_ptr(cur)) { if (miss++ < 8u) xrc_log("xrc: kaizo: %s word %u not the game's text (changed by a mod?): not applied\n", p->rec, p->word); continue; }
			nv = p->value + base;
			if (base && !as_ok_ptr(nv)) { if (miss++ < 8u) xrc_log("xrc: kaizo: %s word %u: its text out of the table: not applied\n", p->rec, p->word); continue; }
		} else nv = (cur & ~p->mask) | p->value;
		p->saved = cur; p->wrote = nv; p->addr = a;
		M32(a) = nv;
		n++;
	}
	xrc_log("xrc: kaizo: %u table patches applied, %u new records%s\n", n, nn, miss ? " (some records missing)" : "");
	return 1;
}
static void kz_revert(int restore) {
	u32 i, n = 0;
	kz.new_on = 0;
	for (i = 0; i < kz.npat; i++) {
		KzPatch *p = &kz.pat[i];
		if (restore && p->addr && M32(p->addr) == p->wrote) { M32(p->addr) = p->saved; n++; }
		p->addr = 0;
	}
	if (restore) xrc_log("xrc: kaizo: %u table patches reverted\n", n);
}
/* the AI classes kept aside (kz_next) in: the old ones out of the class library, the new ones into it */
static void kz_cls_swap(XCtx *c) {
	kz_cls_unload(c);
	free(kz.cls); free(kz.file);
	kz.cls = kz_next.cls; kz.ncls = kz_next.ncls; kz.file = kz_next.file;
	memset(&kz_next, 0, sizeof kz_next);
	kz.cls_bad = 0;
	if (kz_lib_up) kz_cls_load(c);
	xrc_log("xrc: kaizo: hot swap: %u AI classes in use\n", kz.ncls);
}
static void kz_watch(XCtx *c) {
	static unsigned n, calm, fseq, quiet; static long long bad_mt = -1; static long bad_sz = -1;
	const char *path;
	long long mt; long sz;
	unsigned char *ofile; KzClass *ocls; KzPatch *opat; u32 oncls, onpat;
	KzNew *onw; unsigned char *ostrs; u32 onnew, onstr, ostrg;
	/* (frames in the field -- its per-frame update, fld_update, ran within the last few: never in a battle, a cutscene or
	 * a menu; the battle's HUD alone is gone at a party KO, the battle still there -- a second of them before the AI
	 * is swapped) */
	if (ngp_fld_seq != fseq) { fseq = ngp_fld_seq; quiet = 0; } else if (quiet < 1000u) quiet++;
	calm = quiet > 10u || xrc_gui_battle_up() ? 0u : calm < 1000u ? calm + 1u : calm;
	if (kz_next.pending && calm >= 60u) kz_cls_swap(c);
	if (kz.state != 1 || ++n % 60u) return; /* (once a second; a file read and used) */
	path = xrc_getenv("XRC_KAIZO");
	if (!path || !*path) path = "kaizo.bin";
	kz_sig(path, &mt, &sz);
	if (mt < 0 || (mt == kz_mt && sz == kz_sz) || (mt == bad_mt && sz == bad_sz)) return;
	ofile = kz.file; ocls = kz.cls; opat = kz.pat; oncls = kz.ncls; onpat = kz.npat;
	onw = kz.nw; ostrs = kz.strs; onnew = kz.nnew; onstr = kz.nstr; ostrg = kz.str_guest;
	kz.file = 0; kz.cls = 0; kz.pat = 0; kz.ncls = 0; kz.npat = 0; kz.state = 0;
	if (kz_read() != 1) { /* (cut short -- still being written? -- or damaged: the old one kept, tried again when it changes) */
		kz_sig(path, &bad_mt, &bad_sz);
		kz.file = ofile; kz.cls = ocls; kz.pat = opat; kz.ncls = oncls; kz.npat = onpat; kz.state = 1;
		kz.nw = onw; kz.strs = ostrs; kz.nnew = onnew; kz.nstr = onstr; kz.str_guest = ostrg;
		xrc_log("xrc: kaizo: hot swap: the new %s not used (the old one kept)\n", path);
		return;
	}
	/* tables: at once */
	{ KzPatch *np = kz.pat; u32 nn = kz.npat;
	  KzNew *nw = kz.nw; unsigned char *ns = kz.strs; u32 nnw = kz.nnew, nst = kz.nstr;
	  kz.pat = opat; kz.npat = onpat; kz.nw = onw; kz.nnew = onnew;
	  if (kz.applied) { kz_revert(1); kz.applied = 0; }
	  free(opat); free(onw); free(ostrs);
	  kz.pat = np; kz.npat = nn; kz.tries = 0;
	  kz.nw = nw; kz.nnew = nnw; kz.strs = ns; kz.nstr = nst; kz.str_guest = 0; } /* (the old texts left in guest memory: a battle may hold them) */
	/* AI classes: now if none is in, or no battle is up; else when the battle is over */
	if (kz_next.pending) { free(kz_next.cls); free(kz_next.file); }
	kz_next.file = kz.file; kz_next.cls = kz.cls; kz_next.ncls = kz.ncls; kz_next.pending = 1;
	kz.file = ofile; kz.cls = ocls; kz.ncls = oncls;
	if (!kz.loaded || calm >= 60u) kz_cls_swap(c);
	else xrc_log("xrc: kaizo: hot swap: the new AI classes wait for the battle's end\n");
	xrc_log("xrc: kaizo: hot swap: %s read again (%u table patches, %u new records)\n", path, kz.npat, kz.nnew);
}
static void kz_frame(XCtx *c) {
	static const unsigned char none[8];
	u32 g = M32(AS_G), i;
	int want;
	kz_watch(c);
	if (kz_pick && as_ok_ptr(g)) { /* (marked as Hard Mode's: as soon as the new game's records are) */
		u32 lr = g + 0x8be0u + 13u * 0xf30u;
		if (M32(g + 0x2590u) <= 10u && (M32(lr + 0xc6cu) & 1u) && M32(lr + 0xc70u) == 2u) {
			kz_pick = 0;
			M32(g + 0xd20u + 4u * KZ_W) = KZ_MARK;
			xrc_log("xrc: kaizo: the new game marked KAIZO\n");
		}
	}
#ifndef XRC_NO_TOOLS
	{ static int t = -1; static int done; /* (tools: XRC_KAIZO_TEST=1 -- a loaded game marked KAIZO; =2 -- unmarked again 30 s later) */
	  static unsigned long long t0;
	  if (t < 0) { const char *e = xrc_tool_env("XRC_KAIZO_TEST"); t = e ? atoi(e) : 0; }
	  if (t && as_ok_ptr(g) && M32(g + 0x2590u) > 10u) {
		if (!done) { done = 1; t0 = xrc_now_us(); if (!kz_is()) { M32(g + 0xd20u + 4u * KZ_W) = KZ_MARK; xrc_log("xrc: kaizo: test: the loaded game marked KAIZO\n"); } }
		else if (t == 2 && t0 && xrc_now_us() - t0 > 30000000ull) { t0 = 0; M32(g + 0xd20u + 4u * KZ_W) = 0; xrc_log("xrc: kaizo: test: the mark cleared\n"); }
		else if (t == 3 && t0 && xrc_now_us() - t0 > 20000000ull) { /* (=3: the class library reloaded 20 s later, as 00b27e70 does it) */
			extern int xrc_gui_battle_up(void);
			if (!xrc_gui_battle_up()) {
				u32 eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip;
				t0 = 0;
				xrc_log("xrc: kaizo: test: the class library reloaded\n");
				xrc_call_guest(c, 0x00b27e70u, 0, 0); /* (the game's own: its VM stopped first, the library unloaded and loaded again) */
				c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
			}
		}
	  } }
#endif
	if (kz.applied) { /* (a table loaded again since: our words gone with the old copy) */
		for (i = 0; i < 32u; i++) if (kz.db_seen[i] && kz_db(i) != kz.db_seen[i]) break;
		if (i < 32u) { kz_revert(0); kz.applied = 0; xrc_log("xrc: kaizo: a battle table was loaded again: patches made again\n"); }
	}
	want = kz_is() && kz_read() > 0 && (kz.npat > 0 || kz.nnew > 0) && !memcmp(hard_set, none, sizeof hard_set); /* (Hard Mode's own back first) */
	if (want && !kz.applied) {
		if (kz.tries > 0 && --kz.tries) return;
		if (!kz_apply(c)) { kz.tries = 60; return; }
		kz.tries = 0;
		kz.applied = 1;
	} else if (!want && kz.applied) { kz_revert(1); kz.applied = 0; }
}
static void hard_opts(void) {
	static const unsigned char def[8] = {2, 1, 2, 1, 0, 1, 0, 0}, max[8] = {2, 1, 2, 2, 1, 1, 1, 0};
	static unsigned g; static int done;
	const char *e; int k, any = 0;
	if (done && !XRC_ENV_CHANGED(g)) return;
	done = 1;
	memset(hard_o, 0, sizeof hard_o);
	if ((e = xrc_getenv("XRC_HARD"))) for (k = 0; k < 8 && *e; k++) {
		int v = atoi(e);
		hard_o[k] = (unsigned char)(v < 0 ? 0 : v > max[k] ? max[k] : v);
		any |= hard_o[k];
		while (*e && *e != ',') e++;
		if (*e == ',') e++;
	}
	if (!any) memcpy(hard_o, def, sizeof hard_o);
}
static u32 hard_hp(u32 hp, int o) {
	double r;
#ifndef XRC_NO_TOOLS
	{ static int m = -1; if (m < 0) { const char *e = xrc_tool_env("XRC_HARD_TEST_HP"); m = e ? atoi(e) : 0; } /* (tools: every enemy's HP x m -- the battles read the table) */
	  if (m > 0 && o && hp >= 10u) return hp * (u32)m > hp ? hp * (u32)m : hp; }
#endif
	if (!o || hp < 10u) return hp;
	if (hp < 100000u) r = o == 1 ? (double)hp * (1.5 - hp / 200000.0) + 50.0 : (double)hp * (1.75 - hp / 200000.0) + 75.0;
	else if (o == 1) return hp;
	else { double k = 1.25 - 0.15 * log10(hp / 100000.0); r = (double)hp * (k < 1.10 ? 1.10 : k); }
	return r > 4000000000.0 ? 4000000000u : (u32)(r + 0.5);
}
static u32 hard_stats(u32 w, int o) {
	u32 st = w >> 16, mg = w & 0xffffu;
	double fav = o == 1 ? 1.20 : 1.35, bal = o == 1 ? 1.15 : 1.25;
	if (!o) return w;
	if (st >= mg * 1.5 && st > mg) st = (u32)(st * fav + 0.5);
	else if (mg >= st * 1.5 && mg > st) mg = (u32)(mg * fav + 0.5);
	else { st = (u32)(st * bal + 0.5); mg = (u32)(mg * bal + 0.5); }
	if (st > 0xffffu) st = 0xffffu;
	if (mg > 0xffffu) mg = 0xffffu;
	return st << 16 | mg;
}
/* one enemy's words as the options make them (o all 0: retail) */
static void hard_rec_words(int i, const unsigned char *o, u32 *w4, u32 *w9, u32 *w67, u32 *w73, u32 *w77) {
	u32 res = hard_spec[i].w9 & 0xffffu, pt = hard_spec[i].w73 & 0xffffu;
	*w4 = hard_hp(hard_spec[i].hp, o[2]);
	*w67 = hard_stats(hard_spec[i].w67, o[3]);
	if (o[1] && pt >= 600u && pt < 999u) { int r = (int)floor(100.0 - (100.0 - res) * 450.0 / (pt - 100.0)); res = (u32)(r < 0 ? 0 : r > 100 ? 100 : r); pt = 550u; }
	if (o[4] && res <= 100u) res = 50u + res / 2u;
	*w9 = (hard_spec[i].w9 & 0xffff0000u) | res;
	*w73 = (hard_spec[i].w73 & 0xffff0000u) | pt;
	*w77 = hard_spec[i].w77;
	if (o[6] && (!strcmp(hard_spec[i].name, "m201") || !strcmp(hard_spec[i].name, "m201_4w") || !strcmp(hard_spec[i].name, "m201_6w") || !strcmp(hard_spec[i].name, "m201_8w")))
		*w77 = (*w77 & ~0xff00u) | 90u << 8;
}
/* bt_chara_spec's record of name (0: none) */
static u32 hard_rec(XCtx *c, const char *name) {
	static u32 nb;
	u32 db = M32(0x0282ad10u), a[1], r, eax = c->eax, ecx = c->ecx, edx = c->edx;
	if (!as_ok_ptr(db)) return 0;
	if (!nb) nb = xrc_alloc(16, 16);
	memset(xrc_mem + nb, 0, 16); memcpy(xrc_mem + nb, name, strnlen(name, 15)); /* (the name object: 16 bytes, 004112b0's) */
	c->ecx = db; a[0] = nb; r = xrc_call_guest(c, 0x0081e830u, 1, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return as_ok_ptr(r) ? r : 0;
}
/* the table from the options it has (from) to those wanted (to): -1 the table not there yet (try again), else the records changed */
static int hard_table(XCtx *c, const unsigned char *from, const unsigned char *to) {
	int i, n = 0, miss = 0;
	if (!as_ok_ptr(M32(0x0282ad10u))) return -1;
	for (i = 0; i < (int)HARD_SPEC_N; i++) {
		u32 a[5], b[5], r = hard_rec(c, hard_spec[i].name), k, ch = 0;
		static const u32 word[5] = {4, 9, 67, 73, 77};
		if (!r) { miss++; continue; }
		hard_rec_words(i, from, &a[0], &a[1], &a[2], &a[3], &a[4]);
		hard_rec_words(i, to, &b[0], &b[1], &b[2], &b[3], &b[4]);
		for (k = 0; k < 5; k++) if (a[k] != b[k] && M32(r + 4u * word[k]) == a[k]) { M32(r + 4u * word[k]) = b[k]; ch = 1; }
		n += (int)ch;
	}
	if (miss) xrc_log("xrc: hard: %d of %d enemies not in the table\n", miss, (int)HARD_SPEC_N);
	return n;
}
/* the cached battle constants, each frame (004d3b40 may cache them again) */
static void hard_consts(const unsigned char *o) {
	static const struct { u32 a, ret; int k; } cs[6] = {{0x027fd2acu, 1250u, 0}, {0x027fd2d4u, 99999u, 1}, {0x027fd2dcu, 99999u, 1}, {0x027fd2ecu, 10000u, 1}, {0x027fd2e0u, 45000u, 5}, {0, 0, 0}};
	static const u32 hv[6][3] = {{1250u, 1625u, 1875u}, {99999u, 60000u, 0}, {99999u, 60000u, 0}, {10000u, 6000u, 0}, {45000u, 33750u, 0}, {0}};
	int i;
	for (i = 0; cs[i].a; i++) {
		u32 want = hv[i][o[cs[i].k]], cur = M32(cs[i].a), j;
		if (cur == want) continue;
		for (j = 0; j < 3; j++) if (hv[i][j] && cur == hv[i][j]) {
			M32(cs[i].a) = want; /* (only from a value of ours or the retail one) */
#ifndef XRC_NO_TOOLS
			{ static int said; if (said++ < 40 && xrc_tool_env("XRC_HARD_TEST")) xrc_log("xrc: hard: constant %08x %u -> %u\n", cs[i].a, cur, want); }
#endif
			break;
		}
	}
}
static void hard_frame(XCtx *c) {
	static unsigned char none[8];
	static int tries;
	const unsigned char *want;
	u32 g = M32(AS_G);
	if (hard_pick && as_ok_ptr(g)) { /* (marked as soon as the new game's records are -- as New Game Plus: before its first battle) */
		u32 lr = g + 0x8be0u + 13u * 0xf30u;
		if (M32(g + 0x2590u) <= 10u && (M32(lr + 0xc6cu) & 1u) && M32(lr + 0xc70u) == 2u) {
			hard_pick = 0;
			M32(g + 0xd20u + 4u * HARD_W) = HARD_MARK;
			xrc_log("xrc: hard: the new game marked HARD\n");
		}
	}
#ifndef XRC_NO_TOOLS
	{ /* (tools: XRC_HARD_TEST=1 -- a loaded game marked HARD at once; =2 -- its mark flipped every 30 s, both ways tried) */
	  static int t = -1; static unsigned long long t0;
	  if (t < 0) { const char *e = xrc_tool_env("XRC_HARD_TEST"); t = e ? atoi(e) : 0; }
	  if (t && as_ok_ptr(g) && M32(g + 0x2590u) > 10u) {
		if (!t0) { t0 = xrc_now_us(); if (!hard_is()) { M32(g + 0xd20u + 4u * HARD_W) = HARD_MARK; xrc_log("xrc: hard: test: the loaded game marked HARD\n"); } }
		else if (t == 2 && xrc_now_us() - t0 > 30000000ull) { t0 = xrc_now_us(); M32(g + 0xd20u + 4u * HARD_W) = hard_is() ? 0 : HARD_MARK; xrc_log("xrc: hard: test: mark %s\n", hard_is() ? "set" : "cleared"); }
	  } }
#endif
	hard_opts();
	want = hard_is() && !kz.applied ? hard_o : none; /* (Kaizo's patches off first) */
	if (!kz_is()) hard_consts(want);
	if (memcmp(want, hard_set, sizeof hard_set)) {
		int n;
		if (tries > 0 && --tries) return; /* (the table not there: tried again a second later) */
		n = hard_table(c, hard_set, want);
		if (n < 0) { tries = 60; return; }
		tries = 0;
		xrc_log("xrc: hard: battle tables %s (%d enemies changed; options %d,%d,%d,%d,%d,%d,%d)\n", want == none ? "back to retail" : "made hard", n,
		        want[0], want[1], want[2], want[3], want[4], want[5], want[6]);
#ifndef XRC_NO_TOOLS
		{ static const char *const nm[3] = {"m001", "m176", "m201"}; int k; /* (tools: three records as the game now has them) */
		  if (xrc_tool_env("XRC_HARD_TEST")) for (k = 0; k < 3; k++) { u32 r = hard_rec(c, nm[k]);
			if (r) xrc_log("xrc: hard: %s hp %u w9 %08x w67 %08x w73 %08x w77 %08x; consts %u %u %u %u %u\n", nm[k], M32(r + 16u), M32(r + 36u), M32(r + 268u), M32(r + 292u), M32(r + 308u),
			               M32(0x027fd2acu), M32(0x027fd2d4u), M32(0x027fd2dcu), M32(0x027fd2ecu), M32(0x027fd2e0u)); } }
#endif
		memcpy(hard_set, want, sizeof hard_set);
	}
}
static void XRC_CC ngp_open(XCtx *c) { /* (00a23190, the title's vfn 0x108 (0, 1): called by 008f0aa9 right after the menu's
	* build 00a20d40 -- our items made there, before the title opens. (00a20d40 itself is a direct call: not hookable
	* without a regen) */
	static XFn orig;
	u32 t = c->ecx;
	if (!orig) orig = xrc_translation_of(0x00a23190u);
	if (as_on < 0) (void)as_active();
	if (as_ok_ptr(t) && M32(t) == 0x01199a20u && M32(t + 0xf4u) == 2u && as_ok_ptr(M32(t + 0xf0u)) && !M32(t + 0x100u) && !M32(t + 0x104u)) {
		tl_t = t; tl_w = 0; tl_n = 2; tl_c = M32(t + 0x118u); tl_act = 0;
		memset(tl_item, 0, sizeof tl_item); memset(tl_off, 0, sizeof tl_off);
		tl_item[0] = M32(t + 0xf8u); tl_item[1] = M32(t + 0xfcu); tl_off[0] = M32(t + 0x108u); tl_off[1] = M32(t + 0x10cu);
		title_item(c, t, 2u);                  /* (HARD: always) */
#ifdef XRC_TITLE_PREVIEW /* (KAIZO MODE and NEW GAME PLUS: held out of releases until the user lifts it (12-10) -- test
		                    builds: XRC_DEFS=-DXRC_TITLE_PREVIEW. A save already marked NG+ / Kaizo keeps working) */
		title_item(c, t, 3u);                  /* (KAIZO) */
		if (as_on > 0) title_item(c, t, 4u);   /* (NEW GAME PLUS: Airship on) */
#endif
		tl_sync(t);
		title_layout(t);
	}
	orig(c);
}
/* the cursor wrapped in the window (c0 -> c1: 3 -> 0 down, 0 -> 3 up; the game's own move, seen a frame later): on to the
 * next row past it, the window moved -- the highlight moved by the game's own 00a24b00 (thiscall (old, new): old's item
 * dimmed, new's lit, the cursor = new), the lit item put in a slot of the new window for it */
static void tl_wrap(XCtx *c, u32 t, u32 c0, u32 c1) {
	u32 row = tl_w + c0, r, lit, w, s, tmp, keep, a[2];
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip;
	if (!((c0 == 3u && c1 == 0u) || (c0 == 0u && c1 == 3u)) || row >= tl_n) return;
	r = c0 == 3u ? (row + 1u) % tl_n : (row + tl_n - 1u) % tl_n;
	lit = tl_item[tl_w + c1];
	w = r >= 4u ? r - 3u : r < tl_w ? r : tl_w;
	s = r - w; tmp = s == 3u ? 0u : 3u;
	tl_w = w; tl_sync(t);
	keep = M32(t + 0xf8u + 4u * tmp); M32(t + 0xf8u + 4u * tmp) = lit;
	a[0] = tmp; a[1] = s; c->ecx = t; xrc_call_guest(c, 0x00a24b00u, 2, a);
	M32(t + 0xf8u + 4u * tmp) = keep;
	if (kz_log_on()) xrc_log("xrc: title: row %u -> %u (window %u, slot %u)\n", row, r, w, s);
	c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
}
static void XRC_CC tl_light(XCtx *c) { /* (00a24b00, thiscall (old, new), ret 8: the list's highlight moved; old -1 = the
	* list (re)opened, the cursor set to new -- 0 / 1, NORMAL / EASY: the window back at row 0 first, the cursor seen there) */
	static XFn orig;
	u32 t = c->ecx, sp = c->esp;
	if (!orig) orig = xrc_translation_of(0x00a24b00u);
	if (t == tl_t && tl_n > 4u && M32(t + 0x80u) == 2u && M32(sp + 4u) == 0xffffffffu) { /* (the difficulty list's: other lists share it) */
		if (tl_w && kz_log_on()) xrc_log("xrc: title: the list reopened: window 0\n");
		tl_w = 0; tl_sync(t);
		orig(c);
		tl_c = M32(t + 0x118u);
		return;
	}
	orig(c);
}
static void hc_title(void); /* (Hardcore Mode, below) */
static void XRC_CC ngp_title(XCtx *c) { /* (00a234d0: the title menu's per-frame update) */
	static XFn orig;
	u32 t = c->ecx, cur, row;
	int ours, mine;
	if (!orig) orig = xrc_translation_of(0x00a234d0u);
	hc_title();
	if (as_on < 0) (void)as_active();
	mine = as_ok_ptr(t) && t == tl_t && M32(t) == 0x01199a20u && tl_n >= 3u && M32(t + 0x80u) == 2u; /* (our rows, the difficulty list up) */
	if (mine) {
		tl_sync(t);
		if (!tl_act) { tl_act = 1; tl_c = M32(t + 0x118u); if (kz_log_on()) xrc_log("xrc: title: rows up (window %u, cursor %u)\n", tl_w, tl_c); } /* (the list (re)opened: no move yet) */
		else if (tl_n > 4u && (cur = M32(t + 0x118u)) != tl_c) tl_wrap(c, t, tl_c, cur);
		tl_c = M32(t + 0x118u);
	} else tl_act = 0;
	cur = as_ok_ptr(t) ? M32(t + 0x118u) : 0;
	row = mine ? tl_w + cur : cur;
	ours = mine && row >= 2u && row < tl_n ? (int)row : 0; /* (2 HARD, 3 KAIZO, 4 NEW GAME PLUS) */
	if (mine) {
		ngp_link(c);
		if (M32(t + 0x70u) == 9u) M32(0x02829970u) = row == 1u; /* (the difficulty: 00a24c80 took cursor != 0 as easy) */
	}
	/* ("$dif_conf_e" -- the confirmation 00a234d0 shows for cursor != 0 -- read as "$dif_conf_h" / "_k" / "_p" on ours;
	 * "$dif_conf_n" (cursor 0) as "_e" when the window has EASY first) */
	img_set8(0x01199c18u + 10u, ours == 2 ? 'h' : ours == 3 ? 'k' : ours == 4 ? 'p' : 'e');
	img_set8(0x01199c24u + 10u, mine && cur == 0u && row == 1u ? 'e' : 'n');
	orig(c);
	if (mine && M32(t + 0x80u) == 2u) {
		u32 c1 = M32(t + 0x118u);
		if (tl_n > 4u && c1 != tl_c) { tl_wrap(c, t, tl_c, c1); c1 = M32(t + 0x118u); } /* (a move inside it, if so: tl_c as tl_light left it) */
		tl_c = c1;
		title_layout(t); /* (the game puts NORMAL / EASY back where 00a20d40 had them as the list opens: moved up again after it) */
	} else if (mine) tl_c = M32(t + 0x118u);
	if (as_ok_ptr(t) && M32(t + 0x70u) == 10u) { /* (a new game started: HARD, KAIZO, NEW GAME PLUS or neither -- the row confirmed) */
		int h = ours == 2, k = ours == 3, p = ours == 4;
		if (p && !ngp_pick) xrc_log("xrc: new game plus: picked\n");
		if (h && !hard_pick) xrc_log("xrc: hard: picked\n");
		if (k && !kz_pick) xrc_log("xrc: kaizo: picked\n");
		if (mine && kz_log_on()) { static u32 said; if (!said) { said = 1; xrc_log("xrc: title: row %u started, difficulty %u\n", row, M32(0x02829970u)); } }
		ngp_pick = p; hard_pick = h; kz_pick = k;
	}
}
/* New Game Plus, the game itself (G's Party work NGP_W = NGP_MARK, kept in its saves). Made once (ngp_apply, the new game's
 * first idle field): each of the six a l'Cie with the free nodes of stages 1..10 (ngp_free: 00b71000 on its record, roles = its three
 * primary ones -- the abilities those give, Libra among them -- then all six roles open), Summon (sm000, 00b71c70), the
 * Crystarium at stage 10, 5 TP, the paradigm deck (COM / COM first: roles SEN0 COM1 RAV2 SYN3 SAB4 MED5, 00b66f30 /
 * 00b67300). Kept each frame (ngp_keep): stage >= 10, all roles, Summon; HP / STR / MAG / accessory slots / ATB from the
 * nodes owned (base + their amounts, ovr_game_ngp.h -- the guests' stats and any reset by the story so replaced) and ATB
 * 40 (l'Cie + Eidolon) + 10 for the ATB node (an Eidolon won later adds nothing); every field menu and all shops' stock
 * open (M +0x2c, +0x188, the shop bits at +0x18c -- the story's sfSetShopOpenAllByScenarioFlag clears them) and their
 * passes (key_shop_NN) in the inventory; all six in the active party (block [G+0xbc0] = 0: members at G+0x68, 00b67570; the field told around it,
 * 00b50c10 / 00b50b10, as sfSetUpParty does) when the field is idle. */
#include "ovr_game_ngp.h"
static const u32 ngp_rec[6] = {13, 16, 14, 9, 17, 11};               /* (records: Lightning Snow Sazh Fang Vanille Hope = Crystarium 1..6) */
static const u32 ngp_prim[6] = {0x26, 0x07, 0x0e, 0x13, 0x34, 0x2c}; /* (their primary roles) */
static const char *const ngp_nm[6] = {"lightning", "snow", "sazz", "fang", "vanira", "hope"}; /* (as ngp_rec) */
static const u32 ngp_base[6][3] = {{200, 15, 15}, {350, 17, 7}, {220, 12, 12}, {390, 28, 22}, {350, 23, 35}, {170, 8, 20}};
static u32 ngp_buf; /* (32 guest bytes: a name for the game's calls) */
static int ngp_is(void) { u32 g = M32(AS_G); return as_ok_ptr(g) && M32(g + 0xd20u + 4u * NGP_W) == NGP_MARK; }
static int ngp_has(u32 r, const char *ab) {
	u32 i, n = M16(r + 0xc74u);
	for (i = 0; i < n && i < 0xc0u; i++) if (!strncmp((const char *)xrc_mem + r + 0x40u + 16u * i, ab, 16)) return 1;
	return 0;
}
static void ngp_add(XCtx *c, u32 r, const char *ab) { /* (an ability, as a node gives it: 00b71c70 on the record) */
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, a = ngp_buf;
	if (ngp_has(r, ab)) return;
	memset(xrc_mem + ngp_buf, 0, 32); strncpy((char *)xrc_mem + ngp_buf, ab, 15);
	c->ecx = r; xrc_call_guest(c, 0x00b71c70u, 1, &a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
}
static void ngp_free(XCtx *c, u32 r, u32 k) { /* (the Crystarium's free nodes of stages 1..10 in the primary roles -- as the
	* game gives them when a stage opens (00b71000(stage): a node owned is skipped, so again is harmless). 12-08: stage 1 alone
	* left Sazh without a Commando ability (his Attack c002_at010_00 is a stage-2+ free node) -- in the first battle's COM
	* paradigm his AI did nothing) */
	u32 a, eax = c->eax, ecx = c->ecx, edx = c->edx, roles = M32(r + 0xc70u);
	M32(r + 0xc70u) = ngp_prim[k];
	for (a = 1; a <= 10; a++) { u32 st = a; c->ecx = r; xrc_call_guest(c, 0x00b71000u, 1, &st); }
	M32(r + 0xc70u) = roles;
	c->eax = eax; c->ecx = ecx; c->edx = edx;
}
/* (12-08 user: the story's pre-l'Cie grants stayed -- Vanille COM level 1 with no COM node, Snow's Hand Grenade
 * (def100_00, his record reset at ch2: his Crystarium abilities gone), the *_at010_99 attacks (Sazh's usable as RAV).
 * New Game Plus, at the idle field once a second: each record's abilities = those of the Crystarium nodes it owns
 * (ovr_game_ngp.h, crystal_*.wdb's type-6 nodes) and the Eidolon (sm*), in the record's order, the rest dropped; its
 * role levels (+0xc40, SEN COM RAV SYN SAB MED) = 1 + its owned role-level nodes (type 7) for a primary role or one
 * with any node owned, else 0; and the paradigm deck (the active party block +0x78: 8 entries of 0x30, the three
 * team places' roles at +4) -- a role the character in that place has at level 0 -> its first role it has (00b66f30,
 * as ngp_apply) */
static int ngp_owned(u32 m, int k, u32 i) { u32 st = m + 0x1ccu + (u32)k * 0x900u + 3u * i; return (xrc_mem[st] | xrc_mem[st + 1u] | xrc_mem[st + 2u]) != 0; }
static void ngp_lcie(XCtx *c, u32 g, u32 m) {
	static unsigned long long t; static int nlog;
	static char want[NGP_ABIL + 4][16], keep[0xc0][16];
	u32 lv[6][6], k, i, j, eax = c->eax, ecx = c->ecx, edx = c->edx, blk;
	if (!as_ok_ptr(m) || xrc_now_us() - t < 1000000ull) return;
	t = xrc_now_us();
	for (k = 0; k < 6; k++) {
		u32 r = g + 0x8be0u + ngp_rec[k] * 0xf30u, n = M16(r + 0xc74u), nw = 0, nk = 0, any[6] = {0, 0, 0, 0, 0, 0}, ch = 0;
		for (i = 0; i < 6; i++) lv[k][i] = 0;
		for (i = 0; i < ngp_count[k]; i++) if (ngp_owned(m, (int)k, i)) {
			u32 ro = ngp_nrole[k][i] & 0x7fu;
			if (ro >= 1u && ro <= 6u) { any[ro - 1u] = 1; if (ngp_nrole[k][i] & 0x80u) lv[k][ro - 1u]++; }
		}
		for (i = 0; i < 6; i++) {
			lv[k][i] = (ngp_prim[k] >> i & 1u) || any[i] ? 1u + lv[k][i] : 0u;
			if (lv[k][i] > 5u) lv[k][i] = 5u;
			if (M32(r + 0xc40u + 4u * i) != lv[k][i]) {
				if (nlog < 48) { nlog++; xrc_log("xrc: new game plus: %s's role %u level %u -> %u (the Crystarium's)\n", ngp_nm[k], i, M32(r + 0xc40u + 4u * i), lv[k][i]); }
				M32(r + 0xc40u + 4u * i) = lv[k][i]; ch = 1;
			}
		}
		for (j = 0; j < ngp_abil_n[k]; j++) if (ngp_owned(m, (int)k, ngp_abil_node[k][j])) {
			for (i = 0; i < nw && strncmp(want[i], ngp_abil_name[k][j], 16); i++) {}
			if (i == nw) { memcpy(want[nw], ngp_abil_name[k][j], 16); nw++; }
		}
		if (n > 0xc0u) n = 0xc0u;
		for (i = 0; i < n; i++) { /* (the record's own, in order: those wanted or an Eidolon's) */
			const char *a = (const char *)xrc_mem + r + 0x40u + 16u * i; u32 q;
			for (q = 0; q < nw && strncmp(want[q], a, 16); q++) {}
			if (q == nw && strncmp(a, "sm", 2)) { if (nlog < 48) { nlog++; xrc_log("xrc: new game plus: %s's %.16s dropped (not from the Crystarium)\n", ngp_nm[k], a); } ch = 1; continue; }
			for (q = 0; q < nk && strncmp(keep[q], a, 16); q++) {}
			if (q < nk) { ch = 1; continue; }
			memcpy(keep[nk++], a, 16);
		}
		for (i = 0; i < nw && nk < 0xc0u; i++) { /* (the owned nodes' the record lacks) */
			u32 q; for (q = 0; q < nk && strncmp(keep[q], want[i], 16); q++) {}
			if (q == nk) { memcpy(keep[nk++], want[i], 16); ch = 1; if (nlog < 48) { nlog++; xrc_log("xrc: new game plus: %s's %.16s given back (a Crystarium node owned)\n", ngp_nm[k], want[i]); } }
		}
		if (ch) {
			for (i = 0; i < nk; i++) memcpy(xrc_mem + r + 0x40u + 16u * i, keep[i], 16);
			for (; i < n; i++) memset(xrc_mem + r + 0x40u + 16u * i, 0, 16);
			M16(r + 0xc74u) = (u16)nk;
			c->ecx = r; xrc_call_guest(c, 0x00b70f10u, 0, 0);
			c->eax = eax; c->ecx = ecx; c->edx = edx;
		}
	}
	blk = xrc_call_guest(c, 0x00b64b90u, 0, 0); c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (!as_ok_ptr(blk)) return;
	{ int kk[3]; u32 s2, e, nd = M32(blk + 0x78u);
	  if (nd < 1u || nd > 8u) nd = 6u;
	  for (s2 = 0; s2 < 3u; s2++) { u32 id = M32(blk + 0x44u + 4u * s2); kk[s2] = -1; for (k = 0; k < 6; k++) if (ngp_rec[k] == id) kk[s2] = (int)k; }
	  for (e = 0; e < nd; e++) {
		u32 rr[3], bad = 0, a[4];
		for (s2 = 0; s2 < 3u; s2++) {
			rr[s2] = M32(blk + 0x80u + 0x30u * e + 4u * s2);
			if (kk[s2] >= 0 && rr[s2] < 6u && !lv[kk[s2]][rr[s2]]) {
				u32 q; for (q = 0; q < 6u && !lv[kk[s2]][q]; q++) {}
				if (q < 6u) { if (nlog < 48) { nlog++; xrc_log("xrc: new game plus: paradigm %u: %s's role %u (level 0) -> %u\n", e, ngp_nm[kk[s2]], rr[s2], q); } rr[s2] = q; bad = 1; }
			}
		}
		if (bad) { a[0] = e; a[1] = rr[0]; a[2] = rr[1]; a[3] = rr[2]; xrc_call_guest(c, 0x00b66f30u, 4, a); c->eax = eax; c->ecx = ecx; c->edx = edx; }
	  }
#ifndef XRC_NO_TOOLS
	  { static int once; if (!once && xrc_tool_env("XRC_REC_LOG")) { once = 1; xrc_log("xrc: new game plus: deck block %08x (G+0x3c %08x) count %u:", blk, g + 0x3cu, M32(blk + 0x78u));
		for (e = 0; e < 8u; e++) xrc_log(" [%u %u %u]", M32(blk + 0x80u + 0x30u * e), M32(blk + 0x84u + 0x30u * e), M32(blk + 0x88u + 0x30u * e)); xrc_log("\n"); } }
#endif
	}
}
static void ngp_keep(XCtx *c, int idle) {
	static const char *const pass[] = {"key_shop_00", "key_shop_01", "key_shop_02", "key_shop_03", "key_shop_05", "key_shop_06",
	                                   "key_shop_07", "key_shop_08", "key_shop_09", "key_shop_10", "key_shop_11", "key_shop_12", "key_shop_13"};
	static unsigned long long items_t;
	u32 g = M32(AS_G), m = M32(0x0282b1f4u), k, i;
	if (M32(g + 0x258cu) < 10u) M32(g + 0x258cu) = 10;
	for (k = 0; k < 6; k++) {
		u32 r = g + 0x8be0u + ngp_rec[k] * 0xf30u, t[6] = {0, 0, 0, 0, 0, 0}, st = m + 0x1ccu + k * 0x900u, v;
		if (as_ok_ptr(m)) for (i = 0; i < ngp_count[k]; i++) {
			if (!ngp_kind[k][i] || !(xrc_mem[st + 3u * i] | xrc_mem[st + 3u * i + 1u] | xrc_mem[st + 3u * i + 2u])) continue;
			t[ngp_kind[k][i]] += ngp_kind[k][i] <= 3 ? ngp_amount[k][i] : 1u;
		}
		int ch = 0;
		if ((M32(r + 0xc70u) & 0x3fu) != 0x3fu) M32(r + 0xc70u) |= 0x3fu;
		if (M32(r + 0xc8cu) != (v = ngp_base[k][0] + t[1])) { M32(r + 0xc8cu) = v; ch = 1; }
		if (M32(r + 0xc9cu) != (v = ngp_base[k][1] + t[2])) { M32(r + 0xc9cu) = v; ch = 1; }
		if (M32(r + 0xca0u) != (v = ngp_base[k][2] + t[3])) { M32(r + 0xca0u) = v; ch = 1; }
		if (M32(r + 0xc94u) != (v = 40u + 10u * t[5])) { M32(r + 0xc94u) = v; ch = 1; }
		if (xrc_mem[r + 0xc7cu] != (v = t[4] + 1u > 4u ? 4u : t[4] + 1u)) { xrc_mem[r + 0xc7cu] = (unsigned char)v; ch = 1; }
		if (ch) { /* (the derived stats (+0xdb4.., what menus and battles read: these + equipment) made again, as the game does
		           * after a change (00b70f10) -- a guest's (Snow's 3260 HP at ch1) else stayed) */
			u32 eax = c->eax, ecx = c->ecx, edx = c->edx;
			c->ecx = r; xrc_call_guest(c, 0x00b70f10u, 0, 0);
			c->eax = eax; c->ecx = ecx; c->edx = edx;
		}
		if (idle) ngp_add(c, r, "sm000");
	}
	if (as_ok_ptr(m)) {
		M32(m + 0x2cu) |= 0x3ffu; M32(m + 0x188u) |= 7u;
		/* (the menu mask flags +0x184 (White.setMenuMaskFlag, fld/com sfSetMenuMask_*): bit 0 "You cannot change your team
		 * members at this time" ($f_opt_mes_04, set from Lake Bresha's start, cleared at ch9's reunion), bit 1 the leader
		 * ($f_opt_mes_03, ch9 until the Fifth Ark) -- New Game Plus changes the team anywhere: both kept clear. Bits 2 / 3
		 * (tutorials) left to the story. 12-08 NG+ tests: the Battle Team refused from ch3 on) */
		if (M32(m + 0x184u) & 3u) M32(m + 0x184u) &= ~3u;
		for (i = 0; i < 5; i++) xrc_mem[m + 0x18cu + i] = 0xff;
		xrc_mem[m + 0x191u] |= 0x3fu;
	}
	if (!idle) return;
	ngp_lcie(c, g, m);
	{ static unsigned long long free_t; /* (games made before 12-08 got stage 1's alone: topped up -- at the first idle field, then every 30 s) */
	  if (!free_t || xrc_now_us() - free_t > 30000000ull) { free_t = xrc_now_us(); for (k = 0; k < 6; k++) ngp_free(c, g + 0x8be0u + ngp_rec[k] * 0xf30u, k); } }
	if (xrc_now_us() - items_t > 2000000ull) { /* (the passes: every 2 s at most) */
		u32 eax = c->eax, ecx = c->ecx, edx = c->edx, a[3];
		items_t = xrc_now_us();
		for (i = 0; i < sizeof pass / sizeof *pass; i++) {
			a[0] = as_guest_str(pass[i]); /* (once each: kept) */
			memset(xrc_mem + ngp_buf, 0, 32); c->ecx = ngp_buf; xrc_call_guest(c, 0x004112b0u, 1, a);
			a[0] = ngp_buf;
			if (!xrc_call_guest(c, 0x00b268e0u, 1, a)) { a[1] = 1; a[2] = 1; xrc_call_guest(c, 0x00b268c0u, 3, a); }
		}
		c->eax = eax; c->ecx = ecx; c->edx = edx;
	}
	{ u32 p = g + 0x3cu, have = 0, miss[6], n = 0; /* (the active party: block [G+0xbc0] -- 0 in the story's field; others left alone) */
	  if (M32(g + 0xbc0u) != 0u) return;
	  for (i = 0; i < 6; i++) { int j = (int)M32(p + 0x2cu + 4u * i); if (j >= 0 && j < 32) have |= 1u << j; else if (j != -1) have |= 1u << 31; }
	  for (k = 0; k < 6; k++) if (!(have & (1u << ngp_rec[k]))) miss[n++] = ngp_rec[k];
	  { u32 six = 0; for (k = 0; k < 6; k++) six |= 1u << ngp_rec[k];
	    if (have & ~six) n = 0; } /* (someone else in the party -- the story's chocobo ride (z023 changePartyToChocobo: the
	                                  party = the leader's chocobo), the model change's "change_dummy": left as the story made it) */
	  if (n) {
		u32 eax = c->eax, ecx = c->ecx, edx = c->edx, a[3];
		rp_call(c, 0x00b50c10u);
		for (i = 0; i < n; i++) { a[0] = miss[i]; a[1] = a[2] = 0xffffffffu; xrc_call_guest(c, 0x00b67570u, 3, a); }
		rp_call(c, 0x00b50b10u);
		c->eax = eax; c->ecx = ecx; c->edx = edx;
		xrc_log("xrc: new game plus: %u joined the party (members %d %d %d %d %d %d, battle %d %d %d)\n", n,
		        (int)M32(p + 0x2cu), (int)M32(p + 0x30u), (int)M32(p + 0x34u), (int)M32(p + 0x38u), (int)M32(p + 0x3cu),
		        (int)M32(p + 0x40u), (int)M32(p + 0x44u), (int)M32(p + 0x48u), (int)M32(p + 0x4cu));
	  } }
}
/* New Game Plus: the story's party changes (cmn/common sfSetUpParty: Party.breakPartyAll, joinToParty(names),
 * joinToBattleParty(names), setPartyLeader(battle[0]), setStandPos(battle[k], k)) made a change among the six -- as the
 * Battle Team menu's: all six stay members, the story's guests (gado, lebro, ...) are left out, its battle team is the
 * six it names (in its order) filled to the size it asked for from the team before, then the rest. The natives' own
 * code does it: the argument slot (the VM's stack [vm+0x114], the last argument first: u16 type, u16 an array's byte
 * length, u32 the value) given our list. Only in the active party block 0 ([G+0xbc0]). 12-08 user: a skipped ch1
 * cutscene (ev_hang 225 -> Snow's party change, sfPartyChange02 snow / gado) left a black screen in NG+ */
static u32 ngp_nm_g[6], ngp_arr_p, ngp_arr_b;
static int ngp_prev[3], ngp_pick_b[3], ngp_nb = -1;
/* (the party guards -- a story character not on the field made, a guest left out, waits cut short -- in NG+ and in an
 * Airship chapter visit: both keep a party the chapter's story never set up; no side effects, any thread) */
static int ngp_any(void) {
	return ngp_is() || (rp_ch >= 0 && (rp_swapped || (as_ok_ptr(M32(AS_G)) && M32(AS_WORK(RP_MARK_W)) == RP_MARK)));
}
static int ngp_setup_on(void) { u32 g = M32(AS_G); return as_ok_ptr(g) && ngp_is() && M32(g + 0xbc0u) == 0u; }
static int ngp_nm_k(u32 str) { int k; for (k = 0; k < 6; k++) if (as_is(str, ngp_nm[k])) return k; return -1; }
static void ngp_nm_init(void) {
	int k;
	if (ngp_arr_p) return;
	for (k = 0; k < 6; k++) ngp_nm_g[k] = as_guest_str(ngp_nm[k]);
	ngp_arr_p = xrc_alloc(4u * 6u, 16); ngp_arr_b = xrc_alloc(4u * 3u, 16);
}
static const char *ngp_str(u32 p) { return as_ok_ptr(p) ? (const char *)xrc_mem + p : "?"; }
/* (the story's guests -- party members the NG+ party leaves out: gado, lebro, ... -- have no field actor: the story's waits
 * for them (z016 efCameraAfterEv150: gado, lebro) cut short, ngp_wait_create) */
static char ngp_guest[8][16] = {"gado", "lebro"}; /* (seeded: a save loaded after the story set its party) */
static void ngp_guest_add(const char *nm) {
	int i;
	if (!nm[0] || !strcmp(nm, "none") || !strcmp(nm, "dummy")) return;
	for (i = 0; i < 8; i++) { if (!strncmp(ngp_guest[i], nm, 15)) return; if (!ngp_guest[i][0]) { snprintf(ngp_guest[i], 16, "%s", nm); return; } }
}
static char ngp_skip[8][16]; /* (guests ngp_cine_create left out of a scene: the waits for them end at once) */
static int ngp_skip_is(u32 p) { int i; if (!as_ok_ptr(p)) return 0; for (i = 0; i < 8; i++) if (ngp_skip[i][0] && !strncmp(ngp_skip[i], (const char *)xrc_mem + p, 16)) return 1; return 0; }
static void ngp_skip_set(u32 p, int on) {
	int i, f = -1; if (!as_ok_ptr(p)) return;
	for (i = 0; i < 8; i++) { if (ngp_skip[i][0] && !strncmp(ngp_skip[i], (const char *)xrc_mem + p, 16)) { if (!on) ngp_skip[i][0] = 0; return; } if (!ngp_skip[i][0] && f < 0) f = i; }
	if (on && f >= 0) snprintf(ngp_skip[f], 16, "%s", (const char *)xrc_mem + p);
}
static int ngp_guest_is(u32 p) { int i; if (!as_ok_ptr(p)) return 0; for (i = 0; i < 8 && ngp_guest[i][0]; i++) if (!strncmp(ngp_guest[i], (const char *)xrc_mem + p, 16)) return 1; return 0; }
static void XRC_CC ngp_break_all(XCtx *c) { /* (00bdace0 Party.breakPartyAll: the battle team before, for the fill) */
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00bdace0u);
	if (ngp_setup_on()) {
		u32 p = M32(AS_G) + 0x3cu; int i;
		for (i = 0; i < 3; i++) ngp_prev[i] = (int)M32(p + 0x44u + 4u * (u32)i);
	} else ngp_prev[0] = ngp_prev[1] = ngp_prev[2] = -1;
	orig(c);
}
static int ngp_arr_special(u32 sp) { /* (a story party naming none of the six -- a chocobo "cho_*", "change_dummy" -- 1: left alone) */
	u32 arr = M32(sp + 4u), n = M32(sp) >> 18, i; int any = 0;
	if (!as_ok_ptr(arr)) return 1;
	for (i = 0; i < n && i < 16u; i++) { u32 nm = M32(arr + 4u * i); if (ngp_nm_k(nm) >= 0) return 0; if (as_ok_ptr(nm) && !ngp_guest_is(nm) && xrc_mem[nm]) any = 1; }
	return any;
}
static void XRC_CC ngp_join(XCtx *c) { /* (00bdbf00 Party.joinToParty(String[]): the six, the named first) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, arr, n, i; int k, have = 0, m = 0;
	if (!orig) orig = xrc_translation_of(0x00bdbf00u);
	if (ngp_setup_on() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(arr = M32(sp + 4u)) && ngp_arr_special(sp)) {
		xrc_log("xrc: new game plus: the story's party (%s ...) left as it is (a chocobo / a stand-in)\n", ngp_str(M32(arr)));
	} else if (ngp_setup_on() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(arr = M32(sp + 4u))) {
		char lg[160]; int o = 0;
		ngp_nm_init();
		n = M32(sp) >> 18;
		for (i = 0; i < n && i < 16u; i++) {
			u32 nm = M32(arr + 4u * i);
			o += snprintf(lg + o, sizeof lg - o, " %s", ngp_str(nm));
			if ((k = ngp_nm_k(nm)) >= 0 && !(have & 1 << k)) { have |= 1 << k; M32(ngp_arr_p + 4u * (u32)m++) = ngp_nm_g[k]; }
			else if (k < 0 && as_ok_ptr(nm)) ngp_guest_add((const char *)xrc_mem + nm);
		}
		for (k = 0; k < 6; k++) if (!(have & 1 << k)) M32(ngp_arr_p + 4u * (u32)m++) = ngp_nm_g[k];
		M32(sp) = (M32(sp) & 0xffffu) | ((u32)m * 4u) << 16; M32(sp + 4u) = ngp_arr_p;
		xrc_log("xrc: new game plus: the story's party (%s ) made the six\n", lg);
	}
	orig(c);
}
static void XRC_CC ngp_join_b(XCtx *c) { /* (00bdbfc0 Party.joinToBattleParty(String[]): the six it names, filled) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, arr, n, i; int k, j, have = 0, m = 0, want;
	if (!orig) orig = xrc_translation_of(0x00bdbfc0u);
	ngp_nb = -1;
	if (ngp_setup_on() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(arr = M32(sp + 4u)) && !ngp_arr_special(sp)) {
		char lg[160]; int o = 0;
		ngp_nm_init();
		n = M32(sp) >> 18; want = n < 1u ? 1 : n > 3u ? 3 : (int)n;
		for (i = 0; i < n && i < 16u; i++) {
			u32 nm = M32(arr + 4u * i);
			o += snprintf(lg + o, sizeof lg - o, " %s", ngp_str(nm));
			if ((k = ngp_nm_k(nm)) >= 0 && !(have & 1 << k) && m < want) { have |= 1 << k; ngp_pick_b[m++] = k; }
		}
		for (j = 0; j < 3 && m < want; j++) for (k = 0; k < 6; k++)
			if ((int)ngp_rec[k] == ngp_prev[j] && !(have & 1 << k)) { have |= 1 << k; ngp_pick_b[m++] = k; break; }
		for (k = 0; k < 6 && m < want; k++) if (!(have & 1 << k)) { have |= 1 << k; ngp_pick_b[m++] = k; }
		for (j = 0; j < m; j++) M32(ngp_arr_b + 4u * (u32)j) = ngp_nm_g[ngp_pick_b[j]];
		M32(sp) = (M32(sp) & 0xffffu) | ((u32)m * 4u) << 16; M32(sp + 4u) = ngp_arr_b;
		ngp_nb = m;
		xrc_log("xrc: new game plus: the story's battle team (%s ) -> %s %s %s\n", lg, ngp_nm[ngp_pick_b[0]],
		        m > 1 ? ngp_nm[ngp_pick_b[1]] : "-", m > 2 ? ngp_nm[ngp_pick_b[2]] : "-");
	}
	orig(c);
}
static void XRC_CC ngp_leader(XCtx *c) { /* (00bdc050 Party.setPartyLeader(String): a guest -> the team's first) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00bdc050u);
	if (ngp_setup_on() && ngp_nb > 0 && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && ngp_nm_k(M32(sp + 4u)) < 0) {
		xrc_log("xrc: new game plus: the story's leader %s -> %s\n", ngp_str(M32(sp + 4u)), ngp_nm[ngp_pick_b[0]]);
		M32(sp + 4u) = ngp_nm_g[ngp_pick_b[0]];
	}
	orig(c);
}
static void XRC_CC ngp_stand(XCtx *c) { /* (00bdc6f0 Party.setStandPos(String, int): a guest -> ours at that place) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, pos;
	if (!orig) orig = xrc_translation_of(0x00bdc6f0u);
	if (ngp_setup_on() && ngp_nb > 0 && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && ngp_nm_k(M32(sp + 12u)) < 0) {
		pos = M32(sp + 4u);
		if (pos < (u32)ngp_nb) M32(sp + 12u) = ngp_nm_g[ngp_pick_b[pos]];
	}
	orig(c);
}
/* 00bcc100 Field.waitCreate(String) -- fld/mon.sfWaitActivate: the script waits (00bcc160: a frame at a time, 0040fa50)
 * until the named object is created (00b27880), with no end. New Game Plus: at most 20 s -- the
 * story's waits for a party character the NG+ team leaves off the field (12-08: a skipped ch1 ev_hang_100 -- its end,
 * efCallEv100After, activates "sazz" and the leader as cinema characters and waits for both: a black screen forever).
 * A guest ngp_cine_create left out of the scene (ngp_skip_is) not waited for at all. The loop as the game's, the string
 * object on the guest stack (each script thread its own) */
static void XRC_CC ngp_wait_create(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, nm, ra, esp0, so, a[1], n = 0;
	unsigned long long t0 = 0;
	if (!orig) orig = xrc_translation_of(0x00bcc100u);
	if (!ngp_any() || !as_ok_ptr(vm) || !as_ok_ptr(sp = M32(vm + 0x114u)) || !as_ok_ptr(nm = M32(sp + 4u))) { orig(c); return; }
	M32(vm + 0x114u) = sp + 8u;
	ra = M32(c->esp); esp0 = c->esp;
	c->esp -= 0x40u; so = c->esp + 0x20u;
	a[0] = nm; c->ecx = so; xrc_call_guest(c, 0x004112b0u, 1, a);
	for (;;) {
		u32 m;
		a[0] = so; if (xrc_call_guest(c, 0x00b27880u, 1, a)) break;
		if (M32(vm + 0x120u) & 4u) break;
		m = M32(0x0281c9bcu);
		if (as_ok_ptr(m)) { c->ecx = M32(m + 0x36cu); if (xrc_call_guest(c, 0x0083e740u, 0, 0) == 0xbu) break; }
		if (!n++) t0 = xrc_now_us();
		if (ngp_skip_is(nm) || xrc_now_us() - t0 > 20000000ull) { xrc_log("xrc: new game plus: the story waited for %.40s to appear: not on the field -- went on\n", ngp_str(nm)); break; }
		a[0] = 1; c->ecx = M32(0x0281c9bcu); xrc_call_guest(c, 0x0040fa50u, 1, a);
	}
	c->esp = esp0 + 4u; c->eip = ra;
}
/* 00bc4ee0 Chara.waitState_l(Chara, int state, int timeout ms): waits until the character's state is the one asked, a
 * timeout < 0 = no end. New Game Plus: no end -> 20 s (a character the story expects but the team left off the field
 * never gets there). 00bda8f0 Party.waitPartyChange: until the party change is done (00b50ae0), yields 00807b00 -- NG+:
 * at most 60 s (six characters' specs loading: slow storage) */
static void XRC_CC ngp_wait_state(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp; int capped = 0; unsigned long long t0 = 0;
	if (!orig) orig = xrc_translation_of(0x00bc4ee0u);
	if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) {
		u32 ch = M32(sp + 20u);
		if (as_ok_ptr(ch) && M32(ch + 4u) == 0xffffffffu) { /* (a Chara with no object -- one the team left off the field:
			its state never comes; no wait) */
			u32 ra = M32(c->esp);
			M32(vm + 0x114u) = sp + 24u; c->esp += 4u; c->eip = ra;
			return;
		}
		if ((int)M32(sp + 4u) < 0) { M32(sp + 4u) = 20000u; capped = 1; t0 = xrc_now_us(); }
	}
	orig(c);
	if (capped && xrc_now_us() - t0 >= 19900000ull) xrc_log("xrc: new game plus: the story waited 20 s for a character's state -- went on\n");
}
/* 00bc50e0 Chara.getState(): a character not on the field (no handle) answers -1, and fld/mon.sfIsEndEmotion ("is it
 * idle": getState() == 0) never true -- a cutscene callback polling it (z016 efWaitPcAfter100: "sazz") waits forever.
 * New Game Plus: a character not there is idle (0) */
static void XRC_CC ngp_get_state(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00bc50e0u);
	orig(c);
	if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && M32(sp + 4u) == 0xffffffffu) {
		static int logged;
		M32(sp + 4u) = 0;
		if (!logged) { logged = 1; xrc_log("xrc: new game plus: the story asked the state of a character not on the field -- idle\n"); }
	}
}
/* A character not on the field turned to a place: fld/com sfSetPlayerLookEvent (Chara.lookAt_pos, then each frame until
 * its Chara.getZVec . the way to the place > 0.95; sfSetCharaStateCheckBase alike, > 0.2) never ends -- an absent
 * character's facing is no direction (z003 the Palamecia's door panels: "sazz", its bridge panels: "lightning",
 * pressed by name, not by the leader). NG+ / a visit: an absent character (the game's Chara.getState: -1) faces the
 * last place a lookAt_pos asked of one (the way there from where its getPos puts it), so the turn is done at once; its
 * hand event's waitStates end at once too (ngp_wait_state). Vector object: 3 slots of 8 bytes, the
 * floats at +4, +0xc, +0x14. */
static float ngp_look[3]; static int ngp_look_ok;
static u32 ngp_chara_native(XCtx *c, u32 vm, XFn fn) { /* (a one-slot Chara native run on the VM's top slot, the slot
	put back: its result's value -- getState's int, getPos's Vector) */
	u32 sp = M32(vm + 0x114u), t0 = M32(sp), v0 = M32(sp + 4u), ra = M32(c->esp), r;
	fn(c); /* (pops the Chara, pushes its result; returns to ra: the frame put back below) */
	r = M32(M32(vm + 0x114u) + 4u);
	M32(vm + 0x114u) = sp; M32(sp) = t0; M32(sp + 4u) = v0;
	c->esp -= 4u; M32(c->esp) = ra;
	return r;
}
static void XRC_CC ngp_look_at(XCtx *c) { /* 00bc8ac0 Chara.lookAt_pos(Vector, float): slots speed, Vector, Chara */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, v;
	if (!orig) orig = xrc_translation_of(0x00bc8ac0u);
	if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(v = M32(sp + 12u))) {
		u32 w[3] = {M32(v + 4u), M32(v + 0xcu), M32(v + 0x14u)};
		memcpy(ngp_look, w, sizeof w); ngp_look_ok = 1;
	}
	orig(c);
}
static void XRC_CC ngp_zvec(XCtx *c) { /* 00bc5b20 Chara.getZVec(): slot Chara -> Vector */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, v; int absent = 0;
	if (!orig) orig = xrc_translation_of(0x00bc5b20u);
	static XFn gs, gp;
	float pos[3] = {0.0f, 0.0f, 0.0f};
	if (!gs) { gs = xrc_translation_of(0x00bc50e0u); gp = xrc_translation_of(0x00bc5a70u); }
	if (ngp_any() && ngp_look_ok && as_ok_ptr(vm) && as_ok_ptr(M32(vm + 0x114u)) && ngp_chara_native(c, vm, gs) == 0xffffffffu) {
		u32 pv = ngp_chara_native(c, vm, gp); /* (where the story's getPos puts it: the way from there) */
		absent = 1;
		if (as_ok_ptr(pv)) { u32 w[3] = {M32(pv + 4u), M32(pv + 0xcu), M32(pv + 0x14u)}; memcpy(pos, w, sizeof w); }
	}
	orig(c);
	if (absent && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(v = M32(sp + 4u))) {
		static int logged;
		float d[3] = {ngp_look[0] - pos[0], 0.0f, ngp_look[2] - pos[2]}, n = sqrtf(d[0] * d[0] + d[2] * d[2]);
		u32 w[3];
		if (n < 1e-4f) { d[0] = 0.0f; d[2] = 1.0f; } else { d[0] /= n; d[2] /= n; }
		memcpy(w, d, sizeof w);
		M32(v + 4u) = w[0]; M32(v + 0xcu) = w[1]; M32(v + 0x14u) = w[2];
		if (logged < 4) { logged++; xrc_log("xrc: new game plus: a character not on the field turned to the story's place (%.1f %.1f) at once\n", ngp_look[0], ngp_look[2]); }
	}
}
/* 00bdab10 Party.getPartyMemberList(): the active party's members in their stored order. The story's scripts take the
 * first three as the characters on the field (z026 the elevator's riders, z019 / z027 / z029 cutscenes, fld/com's warp
 * cuts: getPartyMemberList()[0..2]); New Game Plus keeps all six there, the story's named first -- a team of others would
 * be left behind. NG+: the battle team first (its order: the leader first), the rest after, in their order */
static void XRC_CC ngp_member_list(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, arr, n, g, i, j, m = 0, out[16]; int used[16] = {0};
	if (!orig) orig = xrc_translation_of(0x00bdab10u);
	orig(c);
	if (!ngp_any() || !as_ok_ptr(vm) || !as_ok_ptr(sp = M32(vm + 0x114u)) || !as_ok_ptr(arr = M32(sp + 4u))) return;
	if (!as_ok_ptr(g = M32(AS_G)) || M32(g + 0xbc0u) != 0u) return;
	n = M32(sp) >> 18; if (n < 2u || n > 16u) return;
	for (i = 0; i < n; i++) if (!as_ok_ptr(M32(arr + 4u * i))) return;
	for (j = 0; j < 3u; j++) { /* (the team, in order) */
		u32 id = M32(g + 0x3cu + 0x44u + 4u * j); int k;
		for (k = 0; k < 6; k++) if (ngp_rec[k] == id) break;
		if (k == 6) continue;
		for (i = 0; i < n; i++) if (!used[i] && ngp_nm_k(M32(arr + 4u * i)) == k) { used[i] = 1; out[m++] = M32(arr + 4u * i); break; }
	}
	if (!m) return;
	for (i = 0; i < n; i++) if (!used[i]) out[m++] = M32(arr + 4u * i);
	{ int moved = 0; for (i = 0; i < n; i++) { if (M32(arr + 4u * i) != out[i]) moved = 1; M32(arr + 4u * i) = out[i]; }
	  static int nlog; if (moved && nlog < 8) { nlog++; xrc_log("xrc: new game plus: the party list -> %s %s %s ... (the battle team first)\n",
		ngp_str(out[0]), ngp_str(out[1]), n > 2u ? ngp_str(out[2]) : "-"); } }
}
static void XRC_CC ngp_wait_party(XCtx *c) {
	static XFn orig;
	u32 ra; unsigned long long t0 = xrc_now_us();
	if (!orig) orig = xrc_translation_of(0x00bda8f0u);
	if (!ngp_any()) { orig(c); return; }
	ra = M32(c->esp);
	if (xrc_call_guest(c, 0x00b50090u, 0, 0))
		while (xrc_call_guest(c, 0x00b50ae0u, 0, 0)) {
			if (xrc_now_us() - t0 > 60000000ull) { xrc_log("xrc: new game plus: the party change never finished -- went on\n"); break; }
			xrc_call_guest(c, 0x00807b00u, 0, 0);
		}
	c->esp += 4u; c->eip = ra;
}
/* 0040fa50 the script threads' yield (ECX scheduler, n frames; every native wait loop: waitCreate, waitState, Cinema's
 * createChara, waitSignal, ...): one of the waits (waitState_l, Cinema.createChara_l, waitCreate, waitActivateArea,
 * waitSignal -- not drawSync's or the menus', waiting is their job) yielding from the same place for 10 s is logged once
 * (which wait never ends: "xrc: script wait"); the key = the thread's stack (each script thread its own). 00b497d0
 * (ECX a creation request: 0 = not done) polled by Cinema.createChara_l (00bc9c10, return 00bc9e3f) until the cinema
 * character exists, no end: New Game Plus at most 20 s (a safety net -- ngp_cine_create makes the ones the team left off
 * the field) */
static struct { u32 key, ra; unsigned long long t0, last; int logged; } yw_s[16];
static void XRC_CC yw_yield(XCtx *c) {
	static XFn orig;
	u32 ra = M32(c->esp), key = c->esp >> 16, i, j = 0; unsigned long long now;
	if (!orig) orig = xrc_translation_of(0x0040fa50u);
	if (ra == 0x00bc5034u) { /* (waitState_l -- ebp its frame: -0x18 the state waited for, -0x14 the time limit in ms (-1 none;
		* past it the game sets the state itself, 006da730, and goes on). The Seventh Ark's course devices (zone 105, scr010
		* fsWarpStep01Start) are sent trigger 0x90012 and waited for in state 0x800d with no limit -- a state the shipped
		* devices never reach (cut content): Lightning idle, no control, for good. There: 4 s) */
		u32 g = M32(AS_G), f = c->ebp;
		if (as_ok_ptr(g) && M32(g + 0x1d68u) == 105u && as_ok_ptr(f) && M32(f - 0x18u) == 0x800du && (int)M32(f - 0x14u) < 0) {
			M32(f - 0x14u) = 4000u;
			xrc_log("xrc: seventh ark: a course device's state 0x800d (never reached: cut content) waited for 4 s at most\n");
		}
	}
	if (ra == 0x00bc5034u || ra == 0x00bc9e7bu || ra == 0x00bcc1d2u || ra == 0x00be011cu || ra == 0x00be3285u) {
		now = xrc_now_us();
		for (i = 0; i < 16u; i++) { if (yw_s[i].key == key) break; if (yw_s[i].t0 < yw_s[j].t0) j = i; }
		if (i == 16u) { i = j; yw_s[i].key = key; yw_s[i].ra = 0; }
		/* (a new wait: another place, or a pause -- the same wait yields each frame) */
		if (yw_s[i].ra != ra || now - yw_s[i].last > 250000ull) { yw_s[i].ra = ra; yw_s[i].t0 = now; yw_s[i].logged = 0; }
		else if (!yw_s[i].logged && now - yw_s[i].t0 > 10000000ull) {
			yw_s[i].logged = 1;
			xrc_log("xrc: script wait: a native at %08x has waited 10 s (thread stack %08x)%s\n", ra, c->esp, ngp_is() ? " [new game plus]" : "");
		}
		yw_s[i].last = now;
	}
	orig(c);
}
static void XRC_CC ngp_cine_poll(XCtx *c) {
	static XFn orig;
	static XRC_THREAD unsigned long long t0, last;
	u32 ra = M32(c->esp); unsigned long long now;
	if (!orig) orig = xrc_translation_of(0x00b497d0u);
	orig(c);
	if (ra != 0x00bc9e3fu) return;
	if (c->eax) { t0 = 0; return; }
	now = xrc_now_us();
	if (!t0 || now - last > 500000ull) t0 = now; /* (a new wait: the same one polls each frame) */
	last = now;
	if (ngp_any() && now - t0 > 20000000ull) { t0 = 0; c->eax = 1; xrc_log("xrc: new game plus: a cinema character the story asked for never appeared -- went on\n"); }
}
/* 00be3890 White.wait(int task): the script waits (yield 00807b00, not 0040fa50) while the task runs (0083cc00: a
 * character's action, a camera move, ...). The game's loop, a task still running after 30 s logged once ("xrc: script
 * wait"): which task a stuck script waits for */
static void XRC_CC ww_wait(XCtx *c) {
	u32 vm = M32(c->esp + 4), sp, id, ra = M32(c->esp), a[1];
	unsigned long long t0; int logged = 0;
	if (!as_ok_ptr(vm) || !as_ok_ptr(sp = M32(vm + 0x114u))) { static XFn orig; if (!orig) orig = xrc_translation_of(0x00be3890u); orig(c); return; }
	id = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
	if (xrc_call_guest(c, 0x00bf6f70u, 0, 0)) {
		t0 = xrc_now_us();
		for (;;) {
			a[0] = id;
			if (!xrc_call_guest(c, 0x0083cc00u, 1, a) || (M32(vm + 0x120u) & 4u)) break;
			if (!logged && xrc_now_us() - t0 > 30000000ull) { logged = 1; xrc_log("xrc: script wait: task %08x still running after 30 s (White.wait)%s\n", id, ngp_is() ? " [new game plus]" : ""); }
			xrc_call_guest(c, 0x00807b00u, 0, 0);
		}
	}
	c->esp += 4u; c->eip = ra;
}
/* 00bc9c10 Cinema.createChara_l(String name, String spec, int mode) -- slots: mode, spec, name (the last first). A story
 * character activated by name alone (spec null / the name: the character already on the field -- fld/mon's
 * sfActivateCinemaChara etc.) who is one of the six but not in the New Game Plus battle team (the Battle Team menu's
 * choice) has no field actor: the creation never completed and the story's waitCreate hung (12-08 ch1: Fang + Hope
 * team, ev_hang_100's end activates "sazz" and Lightning). Made from the character's player spec "p_<name>" instead
 * (as the story's own 2-argument calls do: efWaitPcAfter100 "sazz" / "p_sazz"), the spec loaded first if needed
 * (Resource.loadChara's 004475f0 on [[027fce04]+8], isLoadedChara's 00431070 on [02731224]; at most 300 frames) */
static int ngp_on_field(int k) {
	u32 g = M32(AS_G), i;
	if (!as_ok_ptr(g)) return 1;
	for (i = 0; i < 3u; i++) if (M32(g + 0x3cu + 0x44u + 4u * i) == ngp_rec[k]) return 1;
	return 0;
}
static u32 ngp_spec_g[6];
static int ngp_spec_load_s(XCtx *c, u32 spec_g) { /* (1: the spec -- a guest string -- loaded) */
	u32 esp0 = c->esp, eax = c->eax, ecx = c->ecx, edx = c->edx, obj, a[2], n = 0, rm, ok = 0;
	c->esp -= 0x40u; obj = c->esp + 0x10u;
	a[0] = spec_g; c->ecx = obj; xrc_call_guest(c, 0x004112b0u, 1, a);
	for (;;) {
		u32 lm = M32(0x02731224u);
		if (as_ok_ptr(lm)) { a[0] = obj; c->ecx = lm; if (xrc_call_guest(c, 0x00431070u, 1, a)) { ok = 1; break; } }
		if (n == 0u && as_ok_ptr(rm = M32(0x027fce04u)) && as_ok_ptr(M32(rm + 8u))) {
			a[0] = obj; a[1] = 0; c->ecx = M32(rm + 8u); xrc_call_guest(c, 0x004475f0u, 2, a);
			xrc_log("xrc: new game plus: loading %s for the story\n", ngp_str(spec_g));
		}
		if (++n > 300u) break;
		a[0] = 1; c->ecx = M32(0x0281c9bcu); xrc_call_guest(c, 0x0040fa50u, 1, a);
	}
	c->esp = esp0; c->eax = eax; c->ecx = ecx; c->edx = edx;
	return ok;
}
static int ngp_spec_load(XCtx *c, int k) {
	if (!ngp_spec_g[k]) { char nm[24]; snprintf(nm, sizeof nm, "p_%s", ngp_nm[k]); ngp_spec_g[k] = as_guest_str(nm); }
	return ngp_spec_load_s(c, ngp_spec_g[k]);
}
/* (a field / cinema object of that name: Chara.getHandleByName's lookup -- 00b27680(out, name id object), out+0xc the
 * handle, -1 = none (12-08 test, team Fang + Hope: fang, hope handles; the rest -1)) */
static int ngp_actor_exists(XCtx *c, u32 nm) {
	u32 esp0 = c->esp, eax = c->eax, ecx = c->ecx, edx = c->edx, obj, out, h = 0xffffffffu, e, a[2];
	c->esp -= 0x60u; obj = c->esp + 0x20u; out = c->esp + 0x40u;
	a[0] = nm; c->ecx = obj; xrc_call_guest(c, 0x004112b0u, 1, a);
	a[0] = out; a[1] = obj; e = xrc_call_guest(c, 0x00b27680u, 2, a);
	if (as_ok_ptr(e)) h = M32(e + 0xcu);
	c->esp = esp0; c->eax = eax; c->ecx = ecx; c->edx = edx;
	return h != 0xffffffffu;
}
/* An action cutscene (ac_*: the ch1 rail arm ac_hang_041, ladders, jumps) animates the characters the story names --
 * the story's leader carried to a new place -- and leaves the field leader there in the retail game, as that is who it
 * animated. New Game Plus / visits with another leader (12-08, ch1 Fang leading: Lightning and Sazh made for the rail
 * arm, rode it, Fang left behind at the old place -- the arm not usable again: stuck). Each frame out of the idle field
 * the party's other characters' places are kept (first, last); an ac_ cinema's end (WhiteResident.onCinemaEndCommon's
 * White.addString("end cinema !! ", name) -- 00be4f10, hooked) marked; the first idle field after it: if the leader did
 * not move and a character the cutscene took more than 3 m away from where it started ended more than 3 m from the
 * leader (the one that started nearest the leader), the leader is put there -- its facing too --, the team's others
 * beside (setPosFlash 006c3450, rotation 006c3ad0; place 006c3550, world matrix 006c3170, a Chara object's engine
 * handle 00bf69b0) */
static int ngp_ac_end; static char ngp_ac_name[32];
static void XRC_CC ngp_add_string(XCtx *c) { /* (00be4f10 White.addString(String, String)) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00be4f10u);
	if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_is(M32(sp + 12u), "end cinema !! ")) {
		u32 nm = M32(sp + 4u);
		if (as_ok_ptr(nm) && !strncmp((const char *)xrc_mem + nm, "ac_", 3)) { ngp_ac_end = 1; snprintf(ngp_ac_name, sizeof ngp_ac_name, "%s", (const char *)xrc_mem + nm); }
	}
	orig(c);
}
static u32 ngp_eh(XCtx *c, int k) { /* (the engine handle of character k's field / cinema object; -1 = none) */
	u32 esp0 = c->esp, eax = c->eax, ecx = c->ecx, edx = c->edx, obj, out, ob, sl, h = 0xffffffffu, eh = 0xffffffffu, e, a[2];
	ngp_nm_init();
	c->esp -= 0x80u; obj = c->esp + 0x20u; out = c->esp + 0x40u; ob = c->esp + 0x60u; sl = c->esp + 0x70u;
	a[0] = ngp_nm_g[k]; c->ecx = obj; xrc_call_guest(c, 0x004112b0u, 1, a);
	a[0] = out; a[1] = obj; e = xrc_call_guest(c, 0x00b27680u, 2, a);
	if (as_ok_ptr(e)) h = M32(e + 0xcu);
	if (h != 0xffffffffu) {
		M16(ob) = 1; M16(ob + 2u) = 0; M32(ob + 4u) = h; M16(sl) = 2; M16(sl + 2u) = 0; M32(sl + 4u) = ob; M32(out) = 0xffffffffu;
		a[0] = out; a[1] = sl; xrc_call_guest(c, 0x00bf69b0u, 2, a); eh = M32(out);
	}
	c->esp = esp0; c->eax = eax; c->ecx = ecx; c->edx = edx;
	return eh;
}
static void ngp_eh_get(XCtx *c, u32 eh, float *p, float *z) { /* (place; z: the facing -- the world matrix's z row) */
	u32 esp0 = c->esp, eax = c->eax, ecx = c->ecx, edx = c->edx, b, a[2], w[4]; int i;
	c->esp -= 0x80u; b = c->esp + 0x20u;
	a[0] = eh; a[1] = b; xrc_call_guest(c, 0x006c3550u, 2, a);
	for (i = 0; i < 3; i++) w[i] = M32(b + 4u * (u32)i);
	memcpy(p, w, 12);
	if (z) { a[0] = eh; a[1] = b; xrc_call_guest(c, 0x006c3170u, 2, a); for (i = 0; i < 3; i++) w[i] = M32(b + 0x20u + 4u * (u32)i); memcpy(z, w, 12); }
	c->esp = esp0; c->eax = eax; c->ecx = ecx; c->edx = edx;
}
static void ngp_eh_put(XCtx *c, u32 eh, const float *p, float ry) { /* (setPosFlash, setRotY in radians) */
	u32 esp0 = c->esp, eax = c->eax, ecx = c->ecx, edx = c->edx, b, a[3], w[3], r; int i; float one = 1.0f;
	c->esp -= 0x40u; b = c->esp + 0x20u;
	memcpy(w, p, 12); for (i = 0; i < 3; i++) M32(b + 4u * (u32)i) = w[i];
	memcpy(&r, &one, 4); M32(b + 12u) = r;
	a[0] = eh; a[1] = b; a[2] = 1; xrc_call_guest(c, 0x006c3450u, 3, a);
	memcpy(&r, &ry, 4); a[0] = eh; a[1] = r; xrc_call_guest(c, 0x006c3ad0u, 2, a);
	c->esp = esp0; c->eax = eax; c->ecx = ecx; c->edx = edx;
}
static float ngp_d2(const float *a, const float *b) { float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2]; return x * x + y * y + z * z; }
/* (ngp_fld_seq: fld_update's frames: the field's gameplay update ran) */
/* (the episode: ngp_ac_frame's tracking of the six's places through a scene -- see there) */
static int ep, seen[6], pres[6], nlog, cd = -1, lk_ep = -1, ep_off; static unsigned long long ep_gone_t; /* (ep_off: someone off the team there now; ep_gone_t: when they last all left) */
static float lead0[3], first[6][3], last[6][3], lastz[6][3], cur[6][3], curz[6][3];
static int ngp_ep_check(XCtx *c, int battle) { /* (1: the party put) */
	/* (the scene over (battle 0) or a battle starting from it (battle 1: White.startBattle -- a seamless battle, 8, is
	   fought where the field's characters stand: 12-08 ch2's Anima, ev_hgin_320 then battle 2017 -- the story's
	   Lightning / Sazh / Snow walked up to it, Fang (the leader) left behind the barrier Hope and Vanille stay behind,
	   unable to reach it). Scene: the leader to the place of the character carried away (more than 3 m from where it
	   started and from the leader), the others beside. Battle: the leader and the team to the places the scene left the
	   story's characters off the team (and team members it carried) -- one each, beside the leader's when fewer --, when
	   the leader is more than 3 m from all of them. Either: only when the leader did not move (< 1 m) since the scene began
	   -- a script that placed the party itself left alone) */
	u32 g = M32(AS_G), lead, eh, i; int k, lk = -1, b = -1, cand[6], nc = 0, j; float now[3], best, ry, q[3];
	if (!ep || !as_ok_ptr(g)) return 0;
	lead = M32(g + 0x3cu + 0x44u);
	for (k = 0; k < 6; k++) if (ngp_rec[k] == lead) lk = k;
	if (lk < 0 || lk != lk_ep || (eh = ngp_eh(c, lk)) == 0xffffffffu) return 0;
	ngp_eh_get(c, eh, now, 0);
	for (k = 0; k < 6; k++) { /* (candidates, the one that started nearest the leader first) */
		if (k == lk || !seen[k] || ngp_d2(now, last[k]) <= 9.0f) continue;
		if (battle ? !(ngp_on_field(k) ? ngp_d2(first[k], last[k]) > 9.0f : 1) : ngp_d2(first[k], last[k]) <= 9.0f) continue;
		for (j = nc++; j > 0 && ngp_d2(first[cand[j - 1]], lead0) > ngp_d2(first[k], lead0); j--) cand[j] = cand[j - 1];
		cand[j] = k;
	}
	if (battle && nc) { best = 1e30f; for (j = 0; j < nc; j++) if (ngp_d2(now, last[cand[j]]) < best) best = ngp_d2(now, last[cand[j]]); if (best <= 9.0f) nc = 0; }
	if (nc) b = cand[0];
	if (nlog < 32) { nlog++; xrc_log("xrc: new game plus: %s %s -- the leader %s moved %.1f m in it; %s%s\n", ngp_ac_name[0] ? ngp_ac_name : "a scene",
	                  battle ? "then a battle" : "ended", ngp_nm[lk], sqrtf(ngp_d2(now, lead0)), b >= 0 ? "the story's character there: " : "no one to follow", b >= 0 ? ngp_nm[b] : ""); }
	if (b < 0 || ngp_d2(now, lead0) >= 1.0f) return 0;
	ry = atan2f(lastz[b][0], lastz[b][2]);
	ngp_eh_put(c, eh, last[b], ry);
	for (i = 1; i < 3u; i++) { u32 r = M32(g + 0x3cu + 0x44u + 4u * i), fe; int f = -1;
		for (k = 0; k < 6; k++) if (ngp_rec[k] == r) f = k;
		if (f < 0 || (fe = ngp_eh(c, f)) == 0xffffffffu) continue;
		if (battle && (int)i < nc && cand[i] != f) { ngp_eh_put(c, fe, last[cand[i]], atan2f(lastz[cand[i]][0], lastz[cand[i]][2])); continue; }
		if (f == b) continue;
		memcpy(q, last[b], sizeof q); q[0] += i == 1u ? 1.0f : -1.0f; ngp_eh_put(c, fe, q, ry); }
	xrc_log("xrc: new game plus: the leader %s%s put where the scene left %s (%.1f %.1f %.1f) -- not left behind\n", ngp_nm[lk], battle ? " and the team" : "",
	        ngp_nm[b], last[b][0], last[b][1], last[b][2]);
	return 1;
}
static void XRC_CC ngp_start_battle(XCtx *c) { /* (00be3df0 White.startBattle(int id, int mode, String callback): first the
	* episode's check (battle 1), then it over -- not again in the battle) */
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00be3df0u);
	if (ngp_any() && ep && (ep_off || xrc_now_us() - ep_gone_t < 3000000ull)) /* (a battle the scene leads into: its
		characters there still or gone at most 3 s ago -- not an encounter met later) */
		ngp_ep_check(c, 1);
	ep = 0; cd = -1; ngp_ac_name[0] = 0;
	orig(c);
}
static void ngp_ac_frame(XCtx *c, u32 zm) {
	/* (12-08 second form: the field stays "idle" (0080d100 = 3) through an action cutscene -- the first form waited for
	   it to leave. Now: every other frame the six's places; a character off the team appearing starts an episode (the
	   leader's place then: lead0; within 2 s of its start more may join, later ones start it anew); an ac_ cinema's end
	   -> ~20 frames later the check; an episode with no one off the team for 10 s is over) */
	static unsigned n, quiet; static unsigned long long ep_t;
	u32 g = M32(AS_G), eax = c->eax, ecx = c->ecx, edx = c->edx, lead, eh; int k, lk = -1, idle, any_off = 0, appear = 0, was[6];
#ifndef XRC_NO_TOOLS
	static int dbg = -1; static unsigned long long dbg_t; static unsigned fld0; static int idle0 = -1;
	if (dbg < 0) dbg = xrc_tool_env("XRC_NGP_AC_LOG") != 0 || xrc_tool_env("XRC_NATIVE_TRACE") != 0;
#endif
	if (!ngp_any()) { ep = 0; cd = -1; ngp_ac_end = 0; return; }
	lead = M32(g + 0x3cu + 0x44u);
	for (k = 0; k < 6; k++) if (ngp_rec[k] == lead) lk = k;
	c->ecx = zm; idle = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u; c->eax = eax; c->ecx = ecx; c->edx = edx;
	n++;
	if (lk < 0 || n % 2u) return;
	for (k = 0; k < 6; k++) {
		was[k] = pres[k];
		pres[k] = (eh = ngp_eh(c, k)) != 0xffffffffu;
		if (pres[k]) { ngp_eh_get(c, eh, cur[k], curz[k]); if (cur[k][0] == 0.0f && cur[k][1] == 0.0f && cur[k][2] == 0.0f) pres[k] = 0; } /* (a
			character just made: at 0 0 0 its first frame (12-08 log) -- not there yet) */
		if (pres[k] && !ngp_on_field(k)) { any_off = 1; if (!was[k]) appear = 1; }
#ifndef XRC_NO_TOOLS
		if (dbg && pres[k] != was[k]) xrc_log("xrc: ac log: %s %s%s (%.1f %.1f %.1f) -- leader %s at (%.1f %.1f %.1f), field idle %d, field updates %u\n", ngp_nm[k],
		        pres[k] ? "appeared" : "gone", ngp_on_field(k) ? " (team)" : "", cur[k][0], cur[k][1], cur[k][2], ngp_nm[lk], cur[lk][0], cur[lk][1], cur[lk][2], idle, ngp_fld_seq - fld0);
#endif
	}
#ifndef XRC_NO_TOOLS
	if (dbg && (idle != idle0 || (ep && xrc_now_us() - dbg_t > 1000000ull))) {
		char lg[256]; int o = 0; lg[0] = 0; dbg_t = xrc_now_us();
		for (k = 0; k < 6; k++) if (pres[k]) o += snprintf(lg + o, sizeof lg - o, " %s(%.1f %.1f %.1f)", ngp_nm[k], cur[k][0], cur[k][1], cur[k][2]);
		xrc_log("xrc: ac log: idle %d ep %d field updates %u:%s\n", idle, ep, ngp_fld_seq - fld0, lg);
		idle0 = idle; fld0 = ngp_fld_seq;
	}
#endif
	if (appear && pres[lk] && cd < 0 && (!ep || xrc_now_us() - ep_t > 2000000ull)) { /* (an episode starts) */
		ep = 1; ep_t = xrc_now_us(); lk_ep = lk; quiet = 0;
		memcpy(lead0, cur[lk], sizeof lead0);
		for (k = 0; k < 6; k++) { seen[k] = pres[k]; if (pres[k]) { memcpy(first[k], cur[k], 12); memcpy(last[k], cur[k], 12); memcpy(lastz[k], curz[k], 12); } }
	} else if (ep) {
		for (k = 0; k < 6; k++) if (pres[k]) {
			if (!seen[k]) { seen[k] = 1; memcpy(first[k], cur[k], 12); }
			memcpy(last[k], cur[k], 12); memcpy(lastz[k], curz[k], 12);
		}
		quiet = any_off ? 0 : quiet + 1;
		if (quiet > 300u && cd < 0) ep = 0;
	}
	{ static int off_prev; /* (12-08 user log: the cinema-end hook never saw ac_hang_041's end -- the trigger is the scene's
	                          characters off the team all gone (Lightning, Sazh: gone together at its end); ~40 frames later,
	                          so a script placing the party after a scene has done it -- the leader moved: left alone) */
	  if (ep && off_prev && !any_off && cd < 0) cd = 20;
	  if (off_prev && !any_off) ep_gone_t = xrc_now_us();
	  off_prev = ep_off = any_off; }
	if (ngp_ac_end) { ngp_ac_end = 0; if (cd < 0) cd = 10; }
	if (cd >= 0 && cd-- == 0) {
		cd = -1;
		if (ngp_ep_check(c, 0)) { ep = 0; ngp_ac_name[0] = 0; } /* (else kept: a battle may follow -- ended by its 10 s quiet) */
	}
	if (idle) {
#ifndef XRC_NO_TOOLS
	{ static int t = -1; if (t < 0) t = xrc_tool_env("XRC_NGP_AC_TEST") != 0; /* (tools: XRC_NGP_AC_TEST=1 -- the leader's place / facing
			logged every 5 s, and once (at 20 s) put 3 m ahead of it, turned 90 degrees: the fix's own calls) */
		  static unsigned long long t0, tl; static int moved;
		  if (t && (eh = ngp_eh(c, lk)) != 0xffffffffu) { float p[3], z[3];
			if (!t0) t0 = xrc_now_us();
			if (xrc_now_us() - tl > 5000000ull) { tl = xrc_now_us(); ngp_eh_get(c, eh, p, z);
				xrc_log("xrc: ac test: %s handle %08x at %.2f %.2f %.2f facing %.3f %.3f %.3f (yaw %.1f)\n", ngp_nm[lk], eh, p[0], p[1], p[2], z[0], z[1], z[2], atan2f(z[0], z[2]) * 57.29578f); }
			if (!moved && xrc_now_us() - t0 > 20000000ull) { moved = 1; ngp_eh_get(c, eh, p, z); p[0] += 3.0f * z[0]; p[2] += 3.0f * z[2];
				ngp_eh_put(c, eh, p, atan2f(z[0], z[2]) + 1.5707963f); xrc_log("xrc: ac test: put 3 m ahead, turned 90\n"); } } }
#endif
	}
}
static void XRC_CC ngp_cine_create(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, nm, spec; int k;
	if (!orig) orig = xrc_translation_of(0x00bc9c10u);
	if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && (k = ngp_nm_k(nm = M32(sp + 20u))) >= 0 && !ngp_on_field(k) && !ngp_actor_exists(c, nm)) {
		spec = M32(sp + 12u);
		char pn[24]; snprintf(pn, sizeof pn, "p_%s", ngp_nm[k]);
		if (!as_ok_ptr(spec) || !xrc_mem[spec] || as_is(spec, ngp_nm[k]) || as_is(spec, pn)) { /* (by name, or the story's own
			"p_" spec -- not loaded with the character off the team) */
			if (ngp_spec_load(c, k)) {
				M32(sp + 12u) = ngp_spec_g[k]; M16(sp + 8u) = 5;
				xrc_log("xrc: new game plus: the story's %s (not in the battle team) made from p_%s\n", ngp_nm[k], ngp_nm[k]);
			} else xrc_log("xrc: new game plus: the story's %s (not in the battle team): p_%s did not load -- left to the wait's limit\n", ngp_nm[k], ngp_nm[k]);
		}
	} else if (ngp_any() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && ngp_guest_is(nm = M32(sp + 20u))
	           && (!as_ok_ptr(spec = M32(sp + 12u)) || !xrc_mem[spec] || as_is(spec, (const char *)xrc_mem + nm)) && !ngp_actor_exists(c, nm)) {
		/* (a guest the NG+ party left out -- gado, lebro: no field actor, and its party spec (n909_gado, even with
		   its field motions fam_sub_gado loaded) makes no cinema character (12-08 tests: the creation never
		   finished): not made -- the scene goes on without it, as with a character off the team; the waits for it
		   (ngp_wait_create) end at once) */
		u32 ra = M32(c->esp);
		xrc_log("xrc: new game plus: the story's guest %s (not in the party) left out of the scene\n", ngp_str(nm));
		ngp_skip_set(nm, 1);
		M32(vm + 0x114u) = sp + 24u; /* (its three slots: mode, spec, name) */
		c->esp += 4u; c->eip = ra;
		return;
	}
	if (ngp_skip[0][0] | ngp_skip[1][0] | ngp_skip[2][0] | ngp_skip[3][0] | ngp_skip[4][0] | ngp_skip[5][0] | ngp_skip[6][0] | ngp_skip[7][0])
		if (as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) ngp_skip_set(M32(sp + 20u), 0); /* (made now: waited for again) */
	orig(c);
}
#ifndef XRC_NO_TOOLS
/* tools: XRC_NGP_CINE_TEST=name -- 8 s after XRC_NGP_TEAM set the team, the story's "activate a character and wait for
 * it" (z016 efCallEv100After: Cinema.createChara(name, 0); Field.waitCreate(name)) run once from a script thread (the
 * next White.drawSync's VM: its stack given the slots), the character released 6 s later: the rescue's test */
static unsigned long long ct_at; static int ct_state;
static void ct_slot(u32 vm, u16 ty, u32 v) { u32 sp = M32(vm + 0x114u) - 8u; M16(sp) = ty; M16(sp + 2u) = 0; M32(sp + 4u) = v; M32(vm + 0x114u) = sp; }
static void XRC_CC ct_drawsync(XCtx *c) {
	static XFn orig; static u32 nm; static unsigned long long t_made;
	u32 vm = M32(c->esp + 4), a[1];
	if (!orig) orig = xrc_translation_of(0x00be3a90u);
	if (ct_at && as_ok_ptr(vm) && as_ok_ptr(M32(vm + 0x114u))) {
		u32 eax = c->eax, ecx = c->ecx, edx = c->edx;
		static u32 tk_id; static unsigned long long tk_t0;
		if (ct_state == 0 && xrc_now_us() >= ct_at && xrc_tool_env("XRC_NGP_SETUP")) { /* (XRC_NGP_SETUP=party|team|leader,
			names comma-separated: cmn/common sfSetUpParty's natives -- noticePartyChange(0), breakPartyAll, joinToParty,
			joinToBattleParty, setPartyLeader, noticePartyChange(1) --, then pollPartyChange -- true while busy -- each frame for 60 s) */
			char buf[160], *f[3] = {0, 0, 0}, *q; int nf = 0; u32 arr[2] = {0, 0}, cnt[2] = {0, 0}, k;
			snprintf(buf, sizeof buf, "%s", xrc_tool_env("XRC_NGP_SETUP"));
			for (q = buf; nf < 3; ) { f[nf++] = q; if (!(q = strchr(q, '|'))) break; *q++ = 0; }
			for (k = 0; k < 2u && f[k]; k++) { char *t = f[k], *e; arr[k] = xrc_alloc(4u * 8u, 16);
				while (t && *t && cnt[k] < 8u) { if ((e = strchr(t, ','))) *e++ = 0; M32(arr[k] + 4u * cnt[k]++) = as_guest_str(t); t = e; } }
			xrc_log("xrc: setup test: party %u, team %u, leader %s\n", cnt[0], cnt[1], f[2] ? f[2] : "-");
			ct_slot(vm, 1, 0); a[0] = vm; xrc_call_guest(c, 0x00bda910u, 1, a);
			a[0] = vm; xrc_call_guest(c, 0x00bdace0u, 1, a);
			{ u32 sp = M32(vm + 0x114u) - 8u; M16(sp) = 3; M16(sp + 2u) = (u16)(cnt[0] * 4u); M32(sp + 4u) = arr[0]; M32(vm + 0x114u) = sp; }
			a[0] = vm; xrc_call_guest(c, 0x00bdbf00u, 1, a);
			{ u32 sp = M32(vm + 0x114u) - 8u; M16(sp) = 3; M16(sp + 2u) = (u16)(cnt[1] * 4u); M32(sp + 4u) = arr[1]; M32(vm + 0x114u) = sp; }
			a[0] = vm; xrc_call_guest(c, 0x00bdbfc0u, 1, a);
			if (f[2]) { ct_slot(vm, 5, as_guest_str(f[2])); a[0] = vm; xrc_call_guest(c, 0x00bdc050u, 1, a); }
			ct_slot(vm, 1, 1); a[0] = vm; xrc_call_guest(c, 0x00bda910u, 1, a);
			tk_t0 = xrc_now_us(); ct_state = 5;
		} else if (ct_state == 5) {
			u32 sp, r;
			a[0] = vm; xrc_call_guest(c, 0x00bda890u, 1, a);
			sp = M32(vm + 0x114u); r = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
			if (!r || xrc_now_us() - tk_t0 > 60000000ull) { /* (pollPartyChange: true while the change is going on) */
				ct_state = 3;
				xrc_log("xrc: setup test: the party change %s after %.2f s\n", !r ? "done" : "NOT done", (xrc_now_us() - tk_t0) / 1e6);
				a[0] = vm; xrc_call_guest(c, 0x00bdab10u, 1, a);
				{ u32 sp2 = M32(vm + 0x114u), ar = M32(sp2 + 4u), n = M32(sp2) >> 18, i; char lg[128]; int o = 0;
				  for (i = 0; i < n && i < 8u && as_ok_ptr(ar); i++) o += snprintf(lg + o, sizeof lg - o, " %s", ngp_str(M32(ar + 4u * i)));
				  xrc_log("xrc: setup test: getPartyMemberList:%s\n", o ? lg : " (none)"); M32(vm + 0x114u) = sp2 + 8u; }
			}
		} else
		if (ct_state == 0 && xrc_now_us() >= ct_at && xrc_tool_env("XRC_NGP_TALK")) { /* (XRC_NGP_TALK=msg,speaker: Field.talk
			of a line by a character -- absent or not --, its task polled each frame (White.poll) for 20 s) */
			char buf[96], *cm; snprintf(buf, sizeof buf, "%s", xrc_tool_env("XRC_NGP_TALK"));
			if ((cm = strchr(buf, ','))) {
				u32 sp; *cm = 0;
				xrc_log("xrc: talk test: on the field: %s=%d\n", cm + 1, ngp_actor_exists(c, as_guest_str(cm + 1)));
				ct_slot(vm, 5, as_guest_str(buf)); ct_slot(vm, 5, as_guest_str(cm + 1)); ct_slot(vm, 5, as_guest_str("")); ct_slot(vm, 1, 0);
				a[0] = vm; xrc_call_guest(c, 0x00bd1f90u, 1, a);
				sp = M32(vm + 0x114u); tk_id = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
				tk_t0 = xrc_now_us(); ct_state = 4;
				xrc_log("xrc: talk test: talk(%s, %s) -> task %08x\n", buf, cm + 1, tk_id);
			} else ct_state = 3;
		} else if (ct_state == 4) {
			u32 sp, r;
			ct_slot(vm, 1, tk_id); a[0] = vm; xrc_call_guest(c, 0x00be3810u, 1, a);
			sp = M32(vm + 0x114u); r = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
			if (r) { ct_state = 3; xrc_log("xrc: talk test: the task done after %.2f s\n", (xrc_now_us() - tk_t0) / 1e6); }
			else if (xrc_now_us() - tk_t0 > 20000000ull) { ct_state = 3; xrc_log("xrc: talk test: the task NOT done after 20 s\n"); }
		} else if (ct_state == 0 && xrc_now_us() >= ct_at && xrc_tool_env("XRC_NGP_EXEC")) { /* (XRC_NGP_EXEC=fn: the zone's
			script function run as the story would -- White.execScript -- instead of the cine test) */
			const char *e = xrc_tool_env("XRC_NGP_EXEC");
			ct_state = 3;
			xrc_log("xrc: cine test: execScript(%s)\n", e);
			ct_slot(vm, 5, as_guest_str(e)); a[0] = vm; xrc_call_guest(c, 0x00be4940u, 1, a);
		} else if (ct_state == 0 && xrc_now_us() >= ct_at) {
			const char *e = xrc_tool_env("XRC_NGP_CINE_TEST"); unsigned long long t0 = xrc_now_us();
			ct_state = 1; nm = as_guest_str(e);
			{ static const char *const t[] = {"lightning", "snow", "sazz", "fang", "vanira", "hope", "gado"}; char lg[160]; int o = 0; unsigned q;
			  for (q = 0; q < 7u; q++) o += snprintf(lg + o, sizeof lg - o, " %s=%d", t[q], ngp_actor_exists(c, as_guest_str(t[q])));
			  xrc_log("xrc: cine test: on the field:%s\n", lg); }
			xrc_log("xrc: cine test: createChara(%s, 0)\n", e);
			ct_slot(vm, 5, nm); ct_slot(vm, 0, 0); ct_slot(vm, 2, 0); /* (name, spec null, mode 0: the last on top) */
			a[0] = vm; xrc_call_guest(c, 0x00bc9c10u, 1, a);
			xrc_log("xrc: cine test: createChara returned after %.2f s; waitCreate\n", (xrc_now_us() - t0) / 1e6);
			t0 = xrc_now_us();
			ct_slot(vm, 5, nm); a[0] = vm; xrc_call_guest(c, 0x00bcc100u, 1, a);
			xrc_log("xrc: cine test: waitCreate returned after %.2f s\n", (xrc_now_us() - t0) / 1e6);
			a[0] = vm; xrc_call_guest(c, 0x00bdab10u, 1, a); /* (getPartyMemberList: logged by ngp_member_list; its slot popped) */
			{ u32 sp = M32(vm + 0x114u), arr = M32(sp + 4u), n = M32(sp) >> 18, i; char lg[128]; int o = 0;
			  for (i = 0; i < n && i < 8u && as_ok_ptr(arr); i++) o += snprintf(lg + o, sizeof lg - o, " %s", ngp_str(M32(arr + 4u * i)));
			  xrc_log("xrc: cine test: getPartyMemberList:%s\n", o ? lg : " (none)"); M32(vm + 0x114u) = sp + 8u; }
			t_made = xrc_now_us();
			if (xrc_tool_env("XRC_NGP_LOOK_TEST")) { /* (a Chara object made from a handle -- getHandleByName --, as the
				VM's: fang's on the field, vanira's not; getState, lookAt_pos, getZVec through the hooks) */
				static const char *const tn[2] = {"fang", "vanira"}; unsigned q;
				for (q = 0; q < 2u; q++) {
					u32 h, ob = xrc_alloc(16, 16), vo = xrc_alloc(32, 16), sp, zv, st, tk; float f[3] = {10.0f, 2.0f, 5.0f}, z[3]; u32 w[3];
					ct_slot(vm, 5, as_guest_str(tn[q])); a[0] = vm; xrc_call_guest(c, 0x00bc6780u, 1, a);
					sp = M32(vm + 0x114u); h = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
					M16(ob) = 1; M16(ob + 2u) = 0; M32(ob + 4u) = h;
					ct_slot(vm, 2, ob); a[0] = vm; xrc_call_guest(c, 0x00bc50e0u, 1, a);
					sp = M32(vm + 0x114u); st = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
					memcpy(w, f, sizeof w); M16(vo) = 1; M32(vo + 4u) = w[0]; M16(vo + 8u) = 1; M32(vo + 0xcu) = w[1]; M16(vo + 0x10u) = 1; M32(vo + 0x14u) = w[2];
					{ float sp3 = 0.3f; u32 sw; memcpy(&sw, &sp3, 4);
					  ct_slot(vm, 2, ob); ct_slot(vm, 2, vo); ct_slot(vm, 1, sw); a[0] = vm; xrc_call_guest(c, 0x00bc8ac0u, 1, a); }
					sp = M32(vm + 0x114u); tk = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
					ct_slot(vm, 2, ob); a[0] = vm; xrc_call_guest(c, 0x00bc5b20u, 1, a);
					sp = M32(vm + 0x114u); zv = M32(sp + 4u); M32(vm + 0x114u) = sp + 8u;
					if (as_ok_ptr(zv)) { w[0] = M32(zv + 4u); w[1] = M32(zv + 0xcu); w[2] = M32(zv + 0x14u); memcpy(z, w, sizeof z); } else z[0] = z[1] = z[2] = -99.0f;
					xrc_log("xrc: look test: %s handle %d state %d lookAt task %d zvec %.3f %.3f %.3f (sp %08x)\n", tn[q], (int)h, (int)st, (int)tk, z[0], z[1], z[2], M32(vm + 0x114u));
				}
			}
		} else if (ct_state == 1 && xrc_now_us() - t_made > 6000000ull) {
			ct_state = 2;
			ct_slot(vm, 5, nm); a[0] = vm; xrc_call_guest(c, 0x00bc9ec0u, 1, a);
			xrc_log("xrc: cine test: released\n");
		}
		c->eax = eax; c->ecx = ecx; c->edx = edx;
	}
	orig(c);
}
#endif
static void ngp_apply(XCtx *c) {
	static const u32 deck[6][3] = {{1, 1, 1}, {1, 2, 2}, {2, 2, 2}, {1, 2, 5}, {0, 5, 5}, {0, 1, 5}};
	u32 g = M32(AS_G), k, a[4], eax = c->eax, ecx = c->ecx, edx = c->edx;
	for (k = 0; k < 6; k++) {
		u32 r = g + 0x8be0u + ngp_rec[k] * 0xf30u;
		M32(r + 0xc70u) = ngp_prim[k];
		ngp_free(c, r, k);
		for (a[1] = 0; a[1] < 6; a[1]++) if ((ngp_prim[k] >> a[1] & 1u) && !M32(r + 0xc40u + 4u * a[1])) M32(r + 0xc40u + 4u * a[1]) = 1; /* (primary roles at level 1) */
		M32(r + 0xc70u) = 0x3fu;
	}
	M32(g + 0x258cu) = 10; M32(g + 0x2588u) = 10000;
	for (k = 0; k < 6; k++) { a[0] = k; a[1] = deck[k][0]; a[2] = deck[k][1]; a[3] = deck[k][2]; xrc_call_guest(c, 0x00b66f30u, 4, a); }
	a[0] = 0; xrc_call_guest(c, 0x00b67300u, 1, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	M32(g + 0xd20u + 4u * NGP_W) = NGP_MARK;
	xrc_log("xrc: new game plus: made (story %u, zone %u)\n", M32(g + 0x2590u), M32(g + 0x1d68u));
}
#ifndef XRC_NO_TOOLS
/* tools: XRC_REC_LOG=1 -- the six records' roles / abilities logged whenever they change (+0xc6c, +0xc70, +0xc74, the names) */
static void rec_log(void) {
	static int on = -1; static u32 last[6][4];
	static const u32 rec[6] = {13, 16, 14, 9, 17, 11};
	u32 g = M32(AS_G), k, i;
	if (on < 0) on = xrc_tool_env("XRC_REC_LOG") != 0;
	if (!on || !as_ok_ptr(g)) return;
	{ static u32 lt[10]; u32 p = g + 0x3cu, t[10];
	  for (i = 0; i < 6; i++) t[i] = M32(p + 0x2cu + 4u * i);
	  for (i = 0; i < 3; i++) t[6 + i] = M32(p + 0x44u + 4u * i);
	  t[9] = M32(g + 0xbc0u);
	  if (memcmp(t, lt, sizeof t)) { memcpy(lt, t, sizeof t);
		xrc_log("xrc: party: block %u members %d %d %d %d %d %d, battle %d %d %d\n", t[9], (int)t[0], (int)t[1], (int)t[2], (int)t[3], (int)t[4], (int)t[5], (int)t[6], (int)t[7], (int)t[8]); } }
	for (k = 0; k < 6; k++) {
		u32 r = g + 0x8be0u + rec[k] * 0xf30u, n = M16(r + 0xc74u), h = 0;
		for (i = 0; i < n && i < 0xc0u; i++) h = h * 31u + M32(r + 0x40u + 16u * i) + M32(r + 0x44u + 16u * i) * 7u;
		if (last[k][0] == M32(r + 0xc6cu) && last[k][1] == M32(r + 0xc70u) && last[k][2] == n && last[k][3] == h) continue;
		last[k][0] = M32(r + 0xc6cu); last[k][1] = M32(r + 0xc70u); last[k][2] = n; last[k][3] = h;
		{ char b[4096]; int o = 0;
		  for (i = 0; i < n && i < 0xc0u && o < 4000; i++) o += snprintf(b + o, sizeof b - o, " %.16s", (const char *)xrc_mem + r + 0x40u + 16u * i);
		  b[o] = 0;
		  xrc_log("xrc: rec %u: story %u c6c %x c70 %x c40.. %u %u %u %u %u %u, %u abilities:%s\n", rec[k], M32(g + 0x2590u), M32(r + 0xc6cu), M32(r + 0xc70u),
		          M32(r + 0xc40u), M32(r + 0xc44u), M32(r + 0xc48u), M32(r + 0xc4cu), M32(r + 0xc50u), M32(r + 0xc54u), n, b); }
	}
}
#endif
#ifndef XRC_NO_TOOLS
static int xrc_walk_idle_now(XCtx *c, u32 zm) { u32 e3 = c->eax, c3 = c->ecx, d3 = c->edx, r; c->ecx = zm; r = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u; c->eax = e3; c->ecx = c3; c->edx = d3; return r; }
#endif
static void ngp_frame(XCtx *c) {
#ifndef XRC_NO_TOOLS
	rec_log();
#endif
	u32 zm, g = M32(AS_G), idle, eax, ecx, edx;
	if (!as_ok_ptr(g) || !as_ok_ptr(zm = M32(AS_ZMGR))) return;
#ifndef XRC_NO_TOOLS
	{ /* (tools tests: XRC_NGP_TEAM=name,name,.. -- New Game Plus's battle team set to those (the first the leader) at the
	     first idle field 2 s after a load, as the Battle Team menu would: the story's characters off the field) */
		static int tt = -1, done; static unsigned long long t_idle;
		if (tt < 0) tt = xrc_tool_env("XRC_NGP_TEAM") != 0;
		if (tt && !done && ngp_is() && xrc_walk_idle_now(c, zm)) {
			if (!t_idle) t_idle = xrc_now_us();
			else if (xrc_now_us() - t_idle > 2000000ull) {
				const char *e = xrc_tool_env("XRC_NGP_TEAM"); u32 id[3] = {0xffffffffu, 0xffffffffu, 0xffffffffu}, n = 0, i, a[1]; int k;
				char nm[16]; const char *q = e;
				while (*q && n < 3u) { int l = 0; while (*q && *q != ',' && l < 15) nm[l++] = *q++; nm[l] = 0; if (*q == ',') q++;
					for (k = 0; k < 6; k++) if (!strcmp(nm, ngp_nm[k])) id[n++] = ngp_rec[k]; }
				done = 1;
				if (n) {
					rp_call(c, 0x00b50c10u);
					for (i = 0; i < 3u; i++) M32(g + 0x3cu + 0x44u + 4u * i) = id[i];
					{ u32 eax = c->eax, ecx = c->ecx, edx = c->edx; a[0] = id[0]; xrc_call_guest(c, 0x00b25c00u, 1, a); c->eax = eax; c->ecx = ecx; c->edx = edx; }
					rp_call(c, 0x00b50b10u);
					xrc_log("xrc: new game plus test: battle team set to %s (ids %d %d %d)\n", e, (int)id[0], (int)id[1], (int)id[2]);
					if (xrc_tool_env("XRC_NGP_CINE_TEST") || xrc_tool_env("XRC_NGP_EXEC") || xrc_tool_env("XRC_NGP_TALK") || xrc_tool_env("XRC_NGP_SETUP")) ct_at = xrc_now_us() + 8000000ull;
				}
			}
		} else if (!done) t_idle = 0;
	}
	{ /* (tools tests: XRC_NGP_TEST=1 -- a loaded game made New Game Plus at its first idle field, for the story's split
	     parties) */
		static int tst = -1;
		extern int xrc_walk_idle; /* (hle_dinput.c: XRC_WALK's "I" step waits for it) */
		{ u32 e3 = c->eax, c3 = c->ecx, d3 = c->edx; c->ecx = zm; xrc_walk_idle = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u; c->eax = e3; c->ecx = c3; c->edx = d3; }
		if (tst < 0) tst = xrc_tool_env("XRC_NGP_TEST") != 0;
		if (tst && !ngp_is() && M32(g + 0x2590u) > 10u) {
			u32 e2 = c->eax, c2 = c->ecx, d2 = c->edx; c->ecx = zm;
			if (xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u) { tst = 0; ngp_apply(c); }
			c->eax = e2; c->ecx = c2; c->edx = d2;
		}
	}
#endif
	ngp_ac_frame(c, zm);
	if (!ngp_pick && !ngp_is()) return;
	if (!ngp_buf) ngp_buf = xrc_alloc(32, 16);
	eax = c->eax; ecx = c->ecx; edx = c->edx; c->ecx = zm;
	idle = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u;
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (ngp_pick) { /* (made as soon as the new game's records are: Lightning in use, a Commando alone -- before its first
	                   battle, which follows the opening without a field; a game loaded clears ngp_pick) */
		u32 lr = g + 0x8be0u + 13u * 0xf30u;
		if (M32(g + 0x2590u) > 10u || !(M32(lr + 0xc6cu) & 1u) || M32(lr + 0xc70u) != 2u) return;
		ngp_pick = 0;
		if (!ngp_is()) ngp_apply(c);
	}
	ngp_keep(c, (int)idle);
}
#if !defined(XRC_NO_TOOLS) && defined(_WIN32)
__declspec(dllimport) int __stdcall VirtualProtect(void *, unsigned long, unsigned long, unsigned long *);
static void rdata_guard(void) { /* (tools: XRC_RDATA_GUARD=1 -- the guest .rdata page 010d5000 (the allocator record's vtable)
	* made read-only on the host: a stray write there faults at once, the crash report naming its guest stack) */
	static int on = -1;
	unsigned long old;
	if (on < 0) on = xrc_tool_env("XRC_RDATA_GUARD") != 0;
	if (on == 1) { on = 2; xrc_log("xrc: rdata guard: %d\n", VirtualProtect(xrc_mem + 0x010d5000u, 0x1000u, 0x02u /* PAGE_READONLY */, &old)); }
}
#else
static void rdata_guard(void) {}
#endif
static void as_frame(XCtx *c) { /* (each frame: a portal's pick, the menu's RETURN TO ORPHAN'S CRADLE) */
	static int tst = -1, tst_back = -1; /* (tools tests: XRC_AIRSHIP_TEST=N:E -- zone N, entry E, 20 s after the field is
	                                       idle (N 0:K -- chapter visit K, as_ch's index); XRC_AIRSHIP_TEST_BACK=1 -- then the
	                                       return, 20 s after that zone is idle) */
	static unsigned long long t0;
	u32 zm, eax, ecx, edx, args[2], zone;
	const AsItem *t;
	if (tst < 0) { const char *e = xrc_tool_env("XRC_AIRSHIP_TEST"); tst = e ? atoi(e) + 1 : 0; tst_back = xrc_tool_env("XRC_AIRSHIP_TEST_BACK") != 0; }
	if (rp_swapped) return; /* (a save being written with the real progress in: nothing until it is done) */
	gm_dump(c);
	if (as_on < 0) (void)as_active();
	if (as_on > 0) { ark_loc(c); ngp_frame(c); rdata_guard(); }
#ifndef XRC_NO_TOOLS
	{ static int al = -1; if (al < 0) al = xrc_tool_env("XRC_ACT_LOG") != 0; if (al) act_walk("frame"); }
	{ /* (tools, XRC_ACT_DUMP=FILE: once, 4000 frames into zone XRC_ACT_DUMP_ZONE (105 default): for each name in
	   * XRC_ACT_DUMP_FIND (comma-separated), its copies in guest memory and each word pointing at one -- 0x200 bytes before
	   * and 0x200 after that word -- into FILE (text: "S addr name", "P addr -> target", then hex words). Run it with
	   * XRC_MEM_RELEASE=0: every guest page committed, so the scan reads none decommitted) */
	  static const char *f = (const char *)-1; static int zn, nf, done;
	  if (f == (const char *)-1) { const char *z = xrc_tool_env("XRC_ACT_DUMP_ZONE"); f = xrc_tool_env("XRC_ACT_DUMP"); zn = z ? atoi(z) : 105; }
	  if (f && !done && as_ok_ptr(M32(AS_G)) && (int)M32(M32(AS_G) + 0x1d68u) == zn && ++nf == 4000) {
		const char *names = xrc_tool_env("XRC_ACT_DUMP_FIND"); FILE *o; u32 hits[64], nh = 0, a, i, np = 0;
		char nm[64]; const char *q = names;
		done = 1;
		if (!xrc_getenv("XRC_MEM_RELEASE") || strcmp(xrc_getenv("XRC_MEM_RELEASE"), "0")) xrc_log("xrc: act: dump: needs XRC_MEM_RELEASE=0\n");
		else if (names && (o = fopen(f, "w"))) {
			while (*q) {
				size_t l = strcspn(q, ","); if (l && l < sizeof nm) { memcpy(nm, q, l); nm[l] = 0;
				for (a = 0x10000u; (unsigned long long)a + l + 1 < XRC_GUEST_SIZE && a < 0xfff00000u && nh < 64; a++) {
					if (xrc_mem[a] == (unsigned char)nm[0] && !memcmp(xrc_mem + a, nm, l + 1)) { hits[nh++] = a; fprintf(o, "S %08x %s\n", a, nm); }
					if ((a & 0xffffu) == 0 && !as_ok_ptr(a + 0x10000u)) a += 0xffffu; } }
				q += l; if (*q) q++;
			}
			for (a = 0x10000u; (unsigned long long)a + 4 < XRC_GUEST_SIZE && a < 0xfff00000u && np < 400; a += 4) {
				u32 v = M32(a);
				if ((a & 0xffffu) == 0 && !as_ok_ptr(a + 0x10000u)) { a += 0xfffcu; continue; }
				for (i = 0; i < nh; i++) if (v == hits[i]) {
					u32 b = a - 0x200u, k;
					fprintf(o, "P %08x -> %08x\n", a, v); np++;
					for (k = 0; k < 0x400u; k += 4) fprintf(o, "%08x%c", as_ok_ptr(b + k) ? M32(b + k) : 0u, (k & 0x1cu) == 0x1cu ? '\n' : ' ');
				}
			}
			fclose(o);
			xrc_log("xrc: act: dump: %u names, %u pointers to %s\n", nh, np, f);
		}
	  } }
#endif
	if (rp_ch >= 0) rp_live();
	if (rp_wait) { /* (the return's party change: until the field has the real party's models) */
		if (rp_call(c, 0x00b50090u) && rp_call(c, 0x00b50ae0u) && xrc_now_us() - rp_wait_t < 15000000ull) return;
		xrc_log("xrc: airship: the parties put back (%.1f s)\n", (double)(xrc_now_us() - rp_wait_t) / 1e6);
		rp_wait = 0; as_back = 1;
	}
	if (!as_go && !as_return && !as_back && !tst && !tst_back) return;
	if (!as_active() || !as_ok_ptr(zm = M32(AS_ZMGR))) { as_return = 0; as_go = 0; return; }
	eax = c->eax; ecx = c->ecx; edx = c->edx;
	c->ecx = zm;
	if (xrc_call_guest(c, 0x0080d100u, 0, 0) != 3u) { c->eax = eax; c->ecx = ecx; c->edx = edx; t0 = 0; return; } /* (not idle in the field) */
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	zone = M32(M32(AS_G) + 0x1d68u);
	if (as_back) { /* (a visit's end: its party change done) */
		as_back = 0;
		args[0] = as_back_zone; M32(AS_WORK(2)) = as_back_from;
		goto jump;
	}
	if (as_go) { /* (the item picked at a portal: the field idle again after its window) */
		t = as_go;
		as_go = 0;
		if (zone != 29u && !as_test_name) return;
		goto go;
	}
	if (!as_return) { /* (a test's step: after 20 s idle) */
		static AsItem ti;
		if (tst == 0 && zone == 29u) return;
		if (!t0) { t0 = xrc_now_us(); xrc_log("xrc: airship: test: zone %u idle, Crystarium stage %u\n", zone, M32(M32(AS_G) + 0x258cu)); }
		if (xrc_now_us() - t0 < 20000000ull) return;
		t0 = 0;
		if (tst) {
			const char *e = xrc_tool_env("XRC_AIRSHIP_TEST"), *f = e ? strchr(e, ':') : 0;
			ti.zone = (unsigned char)(tst - 1); ti.from = f ? (unsigned char)atoi(f + 1) : 0; ti.act = ti.zone ? 'j' : 'v'; ti.arg = ti.from;
			tst = 0;
			t = &ti;
			goto go;
		}
		tst_back = 0;
		as_return = 1;
	}
	as_return = 0;
	if (zone == 29u && rp_ch < 0) return;
	if (rp_ch >= 0) { rp_back(c, 29u, 21u); return; }
	/* (Orphan's Cradle's entry from Gran Pulse, 21: in front of its portal on the hub. NOT 105, the cut Seventh Ark's:
	 * its marker group 700 is a placeholder ~7 units under the floor -- the camera starts low -- and its warpOut02cb is
	 * an empty stub, so the minimap is never set up (warpOut01cb calls fs_naviMapSetting_lasd_AfterEV271_1/2); 12-07) */
	args[0] = 29; M32(AS_WORK(2)) = 21u;
	goto jump;
go:
	if (t->act == 'v') { /* (a chapter visit: its progress in, then the jump into its first zone) */
		if (!rp_start(t->arg)) return;
		args[0] = as_ch[t->arg].zone; M32(AS_WORK(2)) = as_ch[t->arg].from;
	} else {
		if (rp_ch >= 0) { rp_back(c, t->zone, t->from); return; } /* (a plain warp from a visit: the real progress first) */
		args[0] = t->zone; M32(AS_WORK(2)) = t->from;
	}
jump:
	args[1] = 4;
	xrc_log("xrc: airship: zone jump to %u (entry %u) from %u\n", args[0], M32(AS_WORK(2)), zone);
	c->ecx = zm;
	xrc_call_guest(c, 0x0080bcb0u, 2, args);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
}
/* 00a03310 GuiNaviMap's per-frame update (a virtual: its vtable 01156ac8). The Seventh Ark (zone 105, the cut DLC area:
 * the Airship's warp) shows no player arrow, no marks: its level data gives no area, so the field's current area
 * ([027ff414]: +4 the area, +0x18/+0x1c its floor numbers) stays -1 and every navimap icon fails the floor test of its
 * object's update (005c13b0 / 00818e00 -> 00a078c0 / 00a078e0: icon +0xea |= 4 or 0x10 when its floor differs) and is
 * hidden. The Ark is one floor: there those two bits are cleared before the update reads them. */
static void XRC_CC ark_navi(XCtx *c) {
	static XFn orig;
	u32 t = c->ecx, g = M32(AS_G), k, o;
	if (!orig) orig = xrc_translation_of(0x00a03310u);
#ifndef XRC_NO_TOOLS
	{ /* (tools: XRC_NAVI_DUMP=1 -- the icons' objects logged once, 40 s after the first update) */
		static int on = -1; static unsigned long long t0; static int done;
		if (on < 0) on = xrc_tool_env("XRC_NAVI_DUMP") != 0;
		if (on && !done && as_ok_ptr(t)) {
			if (!t0) t0 = xrc_now_us();
			else if (xrc_now_us() - t0 > 40000000ull) {
				done = 1;
				for (k = 0; k < 0x96u; k++) if (as_ok_ptr(o = M32(t + 0x1f98u + k * 4u))) {
					char b[0x200 * 3 + 1]; unsigned i;
					for (i = 0; i < 0x100u; i++) snprintf(b + i * 2, 3, "%02x", xrc_mem[o + i]);
					xrc_log("xrc: navi icon %u %08x %s\n", k, o, b);
				}
			}
		}
	}
#endif
	if (as_ok_ptr(g) && M32(g + 0x1d68u) == 105u && as_ok_ptr(t))
		for (k = 0; k < 0x96u; k++)
			if (as_ok_ptr(o = M32(t + 0x1f98u + k * 4u)) && M32(o + 0xe0u) != 0xffffffffu) xrc_mem[o + 0xeau] &= (unsigned char)~0x14u;
	orig(c);
}
#ifndef XRC_NO_TOOLS
/* tools: XRC_VM_PRINT=1 -- the scripts' debug prints (White.print3 an int, print4 a string: "VM STDOUT" lines the retail
 * game drops) logged, with the time */
static int vm_print_on(void) { static int on = -1; if (on < 0) on = xrc_tool_env("XRC_VM_PRINT") != 0; return on; }
static void XRC_CC vm_print3(XCtx *c) {
	static XFn orig; u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00be39e0u);
	if (vm_print_on() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) xrc_log("xrc: vm print %.2f: %d\n", xrc_now_us() / 1e6, (int)M32(sp + 4u));
	orig(c);
}
static void XRC_CC vm_print4(XCtx *c) {
	static XFn orig; u32 vm = M32(c->esp + 4), sp, p;
	if (!orig) orig = xrc_translation_of(0x00be3a30u);
	if (vm_print_on() && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)) && as_ok_ptr(p = M32(sp + 4u))) xrc_log("xrc: vm print %.2f: %.200s\n", xrc_now_us() / 1e6, (const char *)xrc_mem + p);
	orig(c);
}
#endif
/* --- Hardcore Mode (12-10 user: Features & Mods, "Leader Dies -> Reset" / "Any Character Dies -> Reset"). XRC_HARDCORE=1:
 * a battle lost -- the game over -- goes straight to the title (its Restart / Quit menu not waited for: Quit); =2: any
 * party member's KO does, the battle not ended (the leader KO'd for it: the game over follows). And no way out of a
 * battle: the pause menu's Retry dialog answers Cancel */
static int hc_lg = -1, hc_test = -1;
static int hc_log_on(void) {
	if (hc_lg < 0) { hc_lg = xrc_tool_env("XRC_HC_LOG") != 0; const char *e = xrc_tool_env("XRC_HC_TEST"); hc_test = e ? atoi(e) : 0; }
	return hc_lg;
}
static int hc_party_lethal(u32 ch) { (void)hc_log_on(); return hc_test == 1 || (hc_test == 2 && bst_slot(ch) != 0); }
static int hc_mode(void) {
	static unsigned g; static int m = -1;
	if (XRC_ENV_CHANGED(g) || m < 0) { const char *e = xrc_getenv("XRC_HARDCORE"); m = e ? atoi(e) : 0; if (m < 0 || m > 2) m = 0; }
	return m;
}
static int hc_fail;                 /* (the game lost: the title to come) */
static u32 hc_kill;                 /* (Any Character Dies: the leader to KO, the next frame) */
static int hc_kill_wait;            /* (frames since: no game over begun -- logged) */
static int hc_nch;                  /* (the battle's party characters seen: hc_seen) */
static void hc_loaded(void) { hc_fail = 0; hc_kill = 0; hc_kill_wait = 0; } /* (a save loaded: bst_load) */
static void hc_title(void) {        /* (each title frame: no game) */
	if (hc_fail && hc_log_on()) xrc_log("xrc: hardcore: at the title\n");
	hc_fail = 0; hc_kill = 0; hc_kill_wait = 0; hc_nch = 0;
}
static void hc_lost(const char *why) { if (!hc_fail) xrc_log("xrc: hardcore: %s: the game is lost, to the title\n", why); hc_fail = 1; }
/* The battle's characters as their parameters are first computed (bst_param, 004b8270 idx 1: every one, each battle):
 * the party's leader found among them for "Any Character Dies" */
#define HC_CH 16
static u32 hc_ch[HC_CH], hc_vt[HC_CH];
static void hc_seen(u32 ch) {
	int k;
	if (!bst_party(ch)) return;
	for (k = 0; k < hc_nch; k++) if (hc_ch[k] == ch) { hc_vt[k] = M32(ch); return; }
	if (hc_nch == HC_CH) { memmove(hc_ch, hc_ch + 1, sizeof hc_ch[0] * (HC_CH - 1)); memmove(hc_vt, hc_vt + 1, sizeof hc_vt[0] * (HC_CH - 1)); hc_nch--; }
	hc_ch[hc_nch] = ch; hc_vt[hc_nch] = M32(ch); hc_nch++;
}
static u32 hc_leader(void) { /* (the live party character in slot 0: its class, its parameter set still its own) */
	int k;
	for (k = hc_nch - 1; k >= 0; k--) {
		u32 ch = hc_ch[k];
		if (as_ok_ptr(ch) && M32(ch) == hc_vt[k] && M32(ch + 0x2c4u + 0x688u) == ch && bst_side(ch) == 0 && bst_slot(ch) == 0 && (s32)M32(ch + 0x290) > 0) return ch;
	}
	return 0;
}
/* a party member's HP change (bst_add_hp, after the game's): its KO. Any Character Dies: the game lost at once -- its
 * leader KO'd next (the game's own game over follows, hc_frame) */
static void hc_hp(XCtx *c, u32 ch, s32 got) {
	(void)c;
	if (got >= 0 || !bst_party(ch) || (s32)M32(ch + 0x290) > 0) return;
	if (hc_log_on()) xrc_log("xrc: hardcore: party member %08x KO (side %d slot %d, max %d)\n", ch, bst_side(ch), bst_slot(ch), (s32)M32(ch + 0x6c8));
	if (hc_mode() != 2 || hc_fail) return;
	hc_lost(bst_slot(ch) == 0 ? "the leader KO'd" : "a party member KO'd");
	hc_kill = bst_slot(ch) == 0 ? 0 : hc_leader();
	hc_kill_wait = 1;
}
/* each frame (bc_live): the leader KO'd as a lethal hit does it -- 004902e0's tail: its HP change (0046e6b0, -2^30: its
 * floor kept), then at HP <= 0 the KO -- 004e9cf0 on the battle's [027fd20c] (thiscall (&out, chara + 0x16c's, 2: the
 * party's side, 0)), the chara's 00465050 (*out), its 00476760 (0, 1): the game's own game over follows (the leader
 * down). None 5 s later (a battle that keeps its leader alive): logged */
static void hc_frame(XCtx *c) {
	static u32 out;
	u32 eax, ecx, edx, eip, a[4], r;
#ifndef XRC_NO_TOOLS
	if (hc_log_on()) { /* (tools: the GUI manager's game over / retry dialog states) */
		static u32 l50 = ~0u, l4c = ~0u, l44 = ~0u; u32 gm = M32(0x02826a4cu);
		if (as_ok_ptr(gm) && (M32(gm + 0xa50u) != l50 || M32(gm + 0xa4cu) != l4c || M32(gm + 0xa44u) != l44)) {
			l50 = M32(gm + 0xa50u); l4c = M32(gm + 0xa4cu); l44 = M32(gm + 0xa44u);
			xrc_log("xrc: hardcore: gui a50 %u a4c %u a44 %u\n", l50, l4c, l44);
		}
	}
#endif
	if (!hc_kill_wait) return;
	eax = c->eax; ecx = c->ecx; edx = c->edx; eip = c->eip;
	if (hc_kill) {
		u32 ch = hc_kill, bm = M32(0x027fd20cu);
		hc_kill = 0;
		if (as_ok_ptr(ch) && (s32)M32(ch + 0x290) > 0) {
			a[0] = 0xc0000001u; c->ecx = ch; xrc_call_guest(c, 0x0046e6b0u, 1, a);
			if (!out) { a[0] = 16u; out = xrc_call_guest(c, 0x008404c0u, 1, a); }
			if ((s32)M32(ch + 0x290) <= 0 && as_ok_ptr(bm) && out) {
				a[0] = out; a[1] = M32(ch + 0x16cu); a[2] = 2u; a[3] = 0; c->ecx = bm; r = xrc_call_guest(c, 0x004e9cf0u, 4, a);
				if (as_ok_ptr(r)) { a[0] = M32(r); c->ecx = ch; xrc_call_guest(c, 0x00465050u, 1, a); }
				a[0] = 0; a[1] = 1u; c->ecx = ch; xrc_call_guest(c, 0x00476760u, 2, a);
			}
			if (hc_log_on()) xrc_log("xrc: hardcore: the leader %08x KO'd (HP %d)\n", ch, (s32)M32(ch + 0x290));
		}
	} else {
		u32 gm = M32(0x02826a4cu);
		if (as_ok_ptr(gm) && M32(gm + 0xa50u) != 0u) hc_kill_wait = 0; /* (the game over begun) */
		else if (++hc_kill_wait > 300) { hc_kill_wait = 0; xrc_log("xrc: hardcore: no game over followed the leader's KO\n"); }
	}
	c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
}
/* 008e2360 (cdecl): the battle pause menu's Retry dialog's answer (the GUI manager [02826a4c]'s 008eef70) -- polled by
 * its task 008161d0: -1 none yet, 0 Restart (the battle again), 2 Quit (back to the field before it), other Cancel (the
 * battle goes on); and the game over's (008160c0: 0 Restart, other Quit -- to the title). Hardcore: no way out of a
 * battle -- Restart and Quit are taken as Cancel; the game lost (hc_fail), Quit at once */
static void XRC_CC hc_pause_retry(XCtx *c) {
	static XFn orig;
	u32 r;
	if (!orig) orig = xrc_translation_of(0x008e2360u);
	orig(c);
	r = c->eax;
#ifndef XRC_NO_TOOLS
	{ static u32 lr = 7; if (hc_log_on() && r != lr) { lr = r; xrc_log("xrc: hardcore: retry answer %d (ra %08x)\n", (int)r, M32(c->esp - 4u)); } }
#endif
	if (hc_fail && hc_mode() > 0) { /* (the game lost: the game over's task (008160c0) polls this too -- its Quit at once, no press) */
		if (r != 2u && hc_log_on()) xrc_log("xrc: hardcore: the game over's answer: Quit\n");
		c->eax = 2u;
		return;
	}
	if ((r == 0u || r == 2u) && hc_mode() > 0) {
		c->eax = 1u;
		xrc_log("xrc: hardcore: the pause menu's %s refused (Hardcore Mode: the battle goes on)\n", r == 0u ? "Restart" : "Quit");
	}
}
/* The game over menu's Quit, confirmed -- as 008ed130's state 6 does it (its question answered yes): the screen faded
 * (008f6030: thiscall (5, &rgba, seconds, 0) -- the color (0, 0, 0, 1) of 025a3c20 / 010aa950, 010cc32c's time), the
 * game over layer's controller ([this + 0x990]'s, 008ee9c0 -> its vfn 0x58) closed (vfn 0x10c (0)) with +0x70 clear --
 * Restart's sets it 1 --, state 7: the game goes to the title */
static void hc_quit(XCtx *c, u32 o) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip, a[4], col, it, r = 0;
	a[0] = 16u; col = xrc_call_guest(c, 0x008404c0u, 1, a); /* (the game's heap: kept -- the fade may hold it) */
	if (col) {
		M32(col) = M32(col + 4u) = M32(col + 8u) = M32(0x025a3c20u); M32(col + 12u) = M32(0x010aa950u);
		a[0] = 5u; a[1] = col; a[2] = M32(0x010cc32cu); a[3] = 0; c->ecx = o; xrc_call_guest(c, 0x008f6030u, 4, a);
	}
	a[0] = M32(o + 0x990u); a[1] = 1u; c->ecx = o; it = xrc_call_guest(c, 0x008ee9c0u, 2, a);
	if (as_ok_ptr(it)) { c->ecx = it; r = xrc_call_guest(c, M32(M32(it) + 0x58u), 0, 0); }
	if (as_ok_ptr(r)) { M32(r + 0x70u) = 0; a[0] = 0; c->ecx = r; xrc_call_guest(c, M32(M32(r) + 0x10cu), 1, a); }
	M32(o + 0xa50u) = 7u;
	c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
	if (hc_log_on()) xrc_log("xrc: hardcore: game over menu %08x: Quit (layer %08x, controller %08x)\n", o, it, r);
}
/* 008ed130 (thiscall): the game over menu's update -- [this + 0xa50] its state: 1 begun, 2-3 shown, 4 Restart / Quit up,
 * 5-6 Quit's question, 7 chosen (2 -> 3 -> 4 each wait for a press). Hardcore: the game is lost -- as soon as its layer is
 * up (2), Quit taken */
static void XRC_CC hc_gameover(XCtx *c) {
	static XFn orig;
	u32 o = c->ecx, s0 = M32(o + 0xa50u), s1;
	if (!orig) orig = xrc_translation_of(0x008ed130u);
	orig(c);
	s1 = M32(o + 0xa50u);
	if (hc_log_on() && s1 != s0) xrc_log("xrc: hardcore: game over menu %08x: state %u -> %u ([+0x990] %08x, [02826a4c] %08x)\n", o, s0, s1, M32(o + 0x990u), M32(0x02826a4cu));
	if (s1 >= 2u && s1 < 7u && hc_mode() > 0) { /* (12-10 user: at once -- not at the menu, which waits for a press to get there) */
		hc_lost("game over");
		hc_quit(c, o);
	}
}
/* ---- Photo Mode: per-character poses (12-11). The scene's objects: [[0281c9bc] + 0x92c] (the app's scene list) -> vfn
 * +0x04 its container -> vfn +0x0c(i) object i (the debug MotionList's walk, 008c8490); an object's vfn +0x34 its name,
 * +0x134 its motion controller (0: none) -> vfn +0x24 its layers' count, +0x28(i) layer i. A layer (mcc 02621b18 / acc
 * 02621d78): vfn +0x0c(&t) seek (t: frames x 10000), +0x10(&out) time, +0x14(&out) length, +0x34 status (1 run, 2 stop),
 * +0x40(float) / +0x44 speed. */
static int pose_fn_ok(u32 f) { return f >= 0x00401000u && f < 0x01094000u; }
static u32 pose_vcall(XCtx *c, u32 obj, u32 slot, int n, const u32 *a, int *ok) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, f, r;
	*ok = 0;
	if (!as_ok_ptr(obj) || !as_ok_ptr(M32(obj)) || !pose_fn_ok(f = M32(M32(obj) + slot))) return 0;
	c->ecx = obj; r = xrc_call_guest(c, f, n, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx; *ok = 1;
	return r;
}
#ifndef XRC_NO_TOOLS
static void pose_probe(XCtx *c) { /* (tools, XRC_POSE_PROBE=N: once, N frames into an idle field: the walk's objects, logged) */
	static int want = -2, frames; static u32 zero;
	u32 app = M32(0x0281c9bcu), l, ct, i, k, a[2]; int ok;
	char b[400]; int o;
	if (want == -2) { const char *e = xrc_tool_env("XRC_POSE_PROBE"); want = e ? atoi(e) : -1; }
	if (want < 0) return;
	{ u32 zm = M32(AS_ZMGR), eax = c->eax, ecx = c->ecx, edx = c->edx, idle;
	  if (!as_ok_ptr(zm)) return;
	  c->ecx = zm; idle = xrc_call_guest(c, 0x0080d100u, 0, 0) == 3u; c->eax = eax; c->ecx = ecx; c->edx = edx;
	  if (!idle || ++frames < want) return; }
	want = -1;
	if (!as_ok_ptr(app) || !as_ok_ptr(l = M32(app + 0x92cu))) { xrc_log("xrc: pose probe: no scene list (app %08x)\n", app); return; }
	o = snprintf(b, sizeof b, "xrc: pose probe: list %08x vt %08x:", l, M32(l));
	for (k = 0; k < 12; k++) o += snprintf(b + o, sizeof b - o, " %08x", M32(M32(l) + 4u * k));
	xrc_log("%s\n", b);
	ct = pose_vcall(c, l, 4u, 0, 0, &ok);
	if (!ok || !as_ok_ptr(ct)) { xrc_log("xrc: pose probe: no container\n"); return; }
	o = snprintf(b, sizeof b, "xrc: pose probe: container %08x vt %08x:", ct, M32(ct));
	for (k = 0; k < 16; k++) o += snprintf(b + o, sizeof b - o, " %08x", M32(M32(ct) + 4u * k));
	xrc_log("%s\n", b);
	for (k = 0; k < 8; k++) xrc_log("xrc: pose probe: container +%02x: %08x\n", 4u * k, M32(ct + 4u * k));
	for (i = 0; i < 6; i++) {
		u32 ob, nm, mc, n = 0, ly = 0, tm = 0, ln = 0;
		a[0] = i; ob = pose_vcall(c, ct, 0x0cu, 1, a, &ok);
		if (!ok || !as_ok_ptr(ob)) { xrc_log("xrc: pose probe: object %u: %08x\n", i, ob); continue; }
		nm = pose_vcall(c, ob, 0x34u, 0, 0, &ok);
		mc = pose_vcall(c, ob, 0x134u, 0, 0, &ok);
		if (as_ok_ptr(mc)) { n = pose_vcall(c, mc, 0x24u, 0, 0, &ok); if (n) { a[0] = 0; ly = pose_vcall(c, mc, 0x28u, 1, a, &ok); } }
		if (as_ok_ptr(ly)) {
			u32 t = xrc_alloc(16, 16);
			a[0] = t; pose_vcall(c, ly, 0x10u, 1, a, &ok); tm = M32(t);
			a[0] = t; pose_vcall(c, ly, 0x14u, 1, a, &ok); ln = M32(t);
		}
		xrc_log("xrc: pose probe: object %u %08x vt %08x '%.24s' mc %08x vt %08x layers %u, layer 0 %08x vt %08x status %u speed %08x time %d length %d\n", i, ob, M32(ob),
		        as_ok_ptr(nm) ? (const char *)xrc_mem + nm : "?", mc, as_ok_ptr(mc) ? M32(mc) : 0, n, ly, as_ok_ptr(ly) ? M32(ly) : 0,
		        as_ok_ptr(ly) ? M32(ly + 0x3cu) : 0, as_ok_ptr(ly) ? M32(ly + 0x48u) : 0, (s32)tm, (s32)ln);
	}
	(void)zero;
}
#else
static void pose_probe(XCtx *c) { (void)c; }
#endif
/* The poses (Cinematography on -- hle_dinput.c xrc_photo_pose_keys): the scene's characters with motions (party names
 * first) cycled with ';' / D-pad left; ' / X holds the selected one (its layers' speed 0 each frame, its own speeds kept
 * to give back), '[' ']' / LB RB held scrub a held one's frame (1 a frame, Shift 5), '\' lets all go. The world's own
 * stepping (',' '.' '/') moves the others. Cinematography off: all let go. */
int xrc_photo_cine(void);
unsigned xrc_photo_pose_keys(void); /* (1 next, 2 hold, 4 back, 8 forward, 16 faster, 32 release all) */
#define POSE_OBJ 24
#define POSE_LY 8
static struct { u32 ob, ly[POSE_LY], sp[POSE_LY]; int nly; char nm[20]; } pose_held[POSE_OBJ];
static int pose_nheld;
static u32 pose_cand[POSE_OBJ]; static char pose_cnm[POSE_OBJ][20]; static int pose_ncand, pose_sel;
static int pose_party_name(const char *n) { /* (a character: "actNN.cXXX" -- not its weapons' "....w0.wXXX"; the six's c0NN / c2NN first) */
	const char *d = strchr(n, '.');
	if (strncmp(n, "act", 3) || !d || d[1] != 'c' || strstr(d + 1, ".w")) return 0;
	return (d[2] == '2' || d[2] == '0') && d[3] == '0' && d[4] >= '1' && d[4] <= '6' ? 2 : 1;
}
static void pose_label(char *out, size_t sz, const char *n) { /* (the six by name, others by their model) */
	static const char *const six[6] = {"LIGHTNING", "SNOW", "SAZH", "HOPE", "VANILLE", "FANG"};
	const char *d = strchr(n, '.');
	if (pose_party_name(n) == 2) snprintf(out, sz, "%s", six[d[4] - '1']);
	else snprintf(out, sz, "%.19s", d ? d + 1 : n);
}
static u32 pose_container(XCtx *c) {
	u32 app = M32(0x0281c9bcu), l; int ok;
	if (!as_ok_ptr(app) || !as_ok_ptr(l = M32(app + 0x92cu))) return 0;
	l = pose_vcall(c, l, 4u, 0, 0, &ok);
	return ok && as_ok_ptr(l) ? l : 0;
}
static int pose_count(XCtx *c, u32 ct) { int ok; u32 n = pose_vcall(c, ct, 0x10u, 0, 0, &ok); return ok && n < 4096u ? (int)n : 0; } /* (vfn +0x10, 00e76ba0: its vector's size; +0x0c checks the index) */
static u32 pose_speed_at(u32 ly) { u32 v = M32(ly); return v == 0x02621b18u ? 0x48u : v == 0x02621d78u ? 0x1cu : 0; } /* (a layer's speed: mcc +0x48, acc +0x1c; 0: another class -- left alone) */
static void pose_scan(XCtx *c) { /* (the candidates: objects with a motion controller with layers; the party's first) */
	u32 ct = pose_container(c), a[1], ob, nm, mc; int n, i, ok, pass;
	pose_ncand = 0;
	if (!ct) return;
	n = pose_count(c, ct);
	for (pass = 0; pass < 2; pass++)
		for (i = 0; i < n && i < 512 && pose_ncand < POSE_OBJ; i++) {
			a[0] = (u32)i; ob = pose_vcall(c, ct, 0x0cu, 1, a, &ok);
			if (!ok || !as_ok_ptr(ob)) continue;
			nm = pose_vcall(c, ob, 0x34u, 0, 0, &ok);
			if (!ok || !as_ok_ptr(nm) || (xrc_mem[nm] == 'l' && xrc_mem[nm + 1] == 'b' && xrc_mem[nm + 2] == 'g')) continue;
			if (!pose_party_name((const char *)xrc_mem + nm) || (pose_party_name((const char *)xrc_mem + nm) == 2) != (pass == 0)) continue;
			mc = pose_vcall(c, ob, 0x134u, 0, 0, &ok);
			if (!ok || !as_ok_ptr(mc) || !pose_vcall(c, mc, 0x24u, 0, 0, &ok)) continue;
			pose_cand[pose_ncand] = ob; pose_label(pose_cnm[pose_ncand], sizeof pose_cnm[0], (const char *)xrc_mem + nm); pose_ncand++;
		}
}
static int pose_layers(XCtx *c, u32 ob, u32 *ly) {
	u32 mc, a[1]; int n, k, m = 0, ok;
	mc = pose_vcall(c, ob, 0x134u, 0, 0, &ok);
	if (!ok || !as_ok_ptr(mc)) return 0;
	n = (int)pose_vcall(c, mc, 0x24u, 0, 0, &ok);
	for (k = 0; ok && k < n && k < 16 && m < POSE_LY; k++) { a[0] = (u32)k; ly[m] = pose_vcall(c, mc, 0x28u, 1, a, &ok); if (ok && as_ok_ptr(ly[m])) m++; }
	return m;
}
static void pose_set_speed(XCtx *c, u32 ly, u32 f) { u32 a[1] = {f}; int ok; pose_vcall(c, ly, 0x40u, 1, a, &ok); }
static int pose_find(u32 ob) { int k; for (k = 0; k < pose_nheld; k++) if (pose_held[k].ob == ob) return k; return -1; }
static void pose_release(XCtx *c, int k, int live) { /* (live: the object still there -- its speeds given back) */
	int j;
	if (live) for (j = 0; j < pose_held[k].nly; j++) if (as_ok_ptr(pose_held[k].ly[j]) && pose_speed_at(pose_held[k].ly[j])) pose_set_speed(c, pose_held[k].ly[j], pose_held[k].sp[j]);
	pose_held[k] = pose_held[--pose_nheld];
}
static u32 pose_buf(void) { static u32 b; if (!b) b = xrc_alloc(16, 16); return b; } /* (an out-value's guest memory, made once) */
static int pose_alive(u32 ob) { int k; for (k = 0; k < pose_ncand; k++) if (pose_cand[k] == ob) return 1; return 0; }
static void pose_osd(XCtx *c, const char *what) {
	static char l0[32], l1[32]; const char *l[2]; u32 ly[POSE_LY], t = 0, n = 0, a[1]; int ok;
	if (pose_ncand == 0) { l[0] = "POSE: NO CHARACTERS HERE"; xrc_osd_show(l, 1, 2500); return; }
	snprintf(l0, sizeof l0, "POSE: %.18s %s", pose_cnm[pose_sel], pose_find(pose_cand[pose_sel]) >= 0 ? "HELD" : "LIVE");
	if (pose_layers(c, pose_cand[pose_sel], ly) > 0) {
		u32 tb = pose_buf();
		a[0] = tb; pose_vcall(c, ly[0], 0x10u, 1, a, &ok); t = M32(tb);
		a[0] = tb; pose_vcall(c, ly[0], 0x14u, 1, a, &ok); n = M32(tb);
	}
	snprintf(l1, sizeof l1, "%s FRAME %d / %d", what, (int)((s32)t / 10000), (int)((s32)n / 10000));
	l[0] = l0; l[1] = l1;
	xrc_osd_show(l, 2, 2500);
}
static void pose_frame(XCtx *c) {
	static unsigned prev, nscan; static int was_cine;
	unsigned keys, hit;
	int k, j;
	pose_probe(c);
	if (!xrc_photo_cine()) {
		if (was_cine) { for (k = pose_nheld - 1; k >= 0; k--) pose_release(c, k, 1); was_cine = 0; xrc_log("xrc: pose: cinematography off: all let go\n"); }
		prev = 0; return;
	}
	if (!was_cine || ++nscan % 30u == 0) pose_scan(c);
	was_cine = 1;
	for (k = pose_nheld - 1; k >= 0; k--) if (!pose_alive(pose_held[k].ob)) pose_release(c, k, 0); /* (gone: a field change) */
	if (pose_sel >= pose_ncand) pose_sel = 0;
	keys = xrc_photo_pose_keys();
#ifndef XRC_NO_TOOLS
	{ /* (tools, XRC_POSE_TEST=1: the keys scripted by the Cinematography frame -- 30 next, 60 hold, 90-119 forward, 150 next, 180-189
	   * forward (that one not held: nothing), 220 hold, 250 let all go; every 30 frames each candidate's layer 0 logged) */
		static int on = -1, f;
		if (on < 0) on = xrc_tool_env("XRC_POSE_TEST") != 0;
		if (on) {
			f++;
			if (f == 30 || f == 150) keys |= 1u;
			if (f == 60 || f == 220) keys |= 2u;
			if ((f >= 90 && f < 120) || (f >= 180 && f < 190)) keys |= 8u;
			if (f == 250) keys |= 32u;
			if (f % 30 == 0 && f <= 300) for (k = 0; k < pose_ncand; k++) {
				u32 ly[POSE_LY], a[1], tb = pose_buf(); int n = pose_layers(c, pose_cand[k], ly), ok; s32 t = 0;
				if (n) { a[0] = tb; pose_vcall(c, ly[0], 0x10u, 1, a, &ok); t = (s32)M32(tb); }
				xrc_log("xrc: pose test: frame %d: %d %s layers %d layer0 vt %08x speed %08x time %d%s\n", f, k, pose_cnm[k], n, n ? M32(ly[0]) : 0,
				        n && pose_speed_at(ly[0]) ? M32(ly[0] + pose_speed_at(ly[0])) : 0, (int)t, pose_find(pose_cand[k]) >= 0 ? " HELD" : "");
			}
		}
	}
#endif
	hit = keys & ~prev; prev = keys;
	if (hit & 32u) { for (k = pose_nheld - 1; k >= 0; k--) pose_release(c, k, 1); { const char *l[1] = {"POSE: ALL LET GO"}; xrc_osd_show(l, 1, 2000); } }
	if (hit & 1u) { pose_scan(c); if (pose_ncand) pose_sel = (pose_sel + 1) % pose_ncand; pose_osd(c, "SELECTED"); xrc_log("xrc: pose: selected %d of %d: %s\n", pose_sel, pose_ncand, pose_ncand ? pose_cnm[pose_sel] : "-"); }
	if ((hit & 2u) && pose_ncand) {
		u32 ob = pose_cand[pose_sel];
		if ((k = pose_find(ob)) >= 0) { pose_release(c, k, 1); pose_osd(c, "LET GO"); }
		else if (pose_nheld < POSE_OBJ) { pose_held[pose_nheld].ob = ob; pose_held[pose_nheld].nly = 0; snprintf(pose_held[pose_nheld].nm, sizeof pose_held[0].nm, "%s", pose_cnm[pose_sel]); pose_nheld++; pose_osd(c, "HELD AT"); }
		xrc_log("xrc: pose: %s %s\n", pose_cnm[pose_sel], pose_find(ob) >= 0 ? "held" : "let go");
	}
	for (k = 0; k < pose_nheld; k++) { /* (each frame: every layer of a held one at speed 0 -- a new layer's own speed kept on first sight) */
		u32 ly[POSE_LY]; int n = pose_layers(c, pose_held[k].ob, ly), i;
		for (i = 0; i < n; i++) {
			u32 so = pose_speed_at(ly[i]);
			if (!so) continue;
			for (j = 0; j < pose_held[k].nly && pose_held[k].ly[j] != ly[i]; j++) {}
			if (j == pose_held[k].nly) { if (j == POSE_LY) continue; pose_held[k].ly[j] = ly[i]; pose_held[k].sp[j] = M32(ly[i] + so); pose_held[k].nly++; }
			if (M32(ly[i] + so) != 0) pose_set_speed(c, ly[i], 0);
		}
	}
	if ((keys & 12u) && pose_ncand && (k = pose_find(pose_cand[pose_sel])) >= 0) { /* (scrub: the held one's layers sought) */
		u32 ly[POSE_LY], tb = pose_buf(), a[1]; int n = pose_layers(c, pose_held[k].ob, ly), i, ok;
		s32 d = (keys & 8u ? 10000 : -10000) * (keys & 16u ? 5 : 1);
		for (i = 0; i < n; i++) {
			s32 t, len;
			a[0] = tb; pose_vcall(c, ly[i], 0x14u, 1, a, &ok); len = (s32)M32(tb);
			a[0] = tb; pose_vcall(c, ly[i], 0x10u, 1, a, &ok); t = (s32)M32(tb) + d;
			if (len > 0) { while (t < 0) t += len; while (t > len) t -= len; } else if (t < 0) t = 0;
			M32(tb) = (u32)t; a[0] = tb; pose_vcall(c, ly[i], 0x0cu, 1, a, &ok);
#ifndef XRC_NO_TOOLS
			{ static unsigned ns; if (ns++ < 6u) { a[0] = tb; pose_vcall(c, ly[i], 0x10u, 1, a, &ok); xrc_log("xrc: pose: seek layer %08x to %d (len %d): reads %d (ok %d)\n", ly[i], (int)t, (int)len, (int)(s32)M32(tb), ok); } }
#endif
		}
		{ static unsigned nos; if (nos++ % 6u == 0) pose_osd(c, "HELD AT"); }
	}
}
/* ---- 13-2 Paradigms (XIII-2's Normal / Cross / Wide, XRC_PARADIGM_TUNE=1): the party's role AI asks the script native
 * apiAiGetRoleAiTarget (00bc2d40: VM slots type, unit id, x -> 00572f50(type, unit, x), cdecl: each unit of the
 * battle's list scored by 00573020(type, unit, candidate id, x), the best (> -1) its id; -1 none) for each action's
 * target. Cross: the leader's target when it scores; Wide: the best-scoring enemy no other party member picked last.
 * Units: the battle list (iterator 004aa0e0 (this, 0, 4) / next 004aa390 (this, 0); the unit at iter + 8); a unit's id
 * at +0x16c, side / slot at +0x270 (bst_side / bst_slot) */
static int px_lg = -1, px_tst;
static int px_log_on(void) { if (px_lg < 0) { const char *e = xrc_tool_env("XRC_PX_TEST"); px_lg = xrc_tool_env("XRC_PX_LOG") != 0; px_tst = e ? atoi(e) : 0; } return px_lg; }
#define PX_N 48
static u32 px_units(XCtx *c, u32 *u, int max) { /* (the battle's units now) */
	static u32 it;
	u32 a[2], eax = c->eax, ecx = c->ecx, edx = c->edx, n = 0, k;
	if (!it) it = xrc_alloc(32, 16);
	memset(xrc_mem + it, 0, 32);
	a[0] = 0; a[1] = 4; c->ecx = it; xrc_call_guest(c, 0x004aa0e0u, 2, a);
	for (k = 0; k < 256 && as_ok_ptr(M32(it + 8u)); k++) {
		if ((int)n < max) u[n++] = M32(it + 8u);
		a[0] = 0; c->ecx = it; xrc_call_guest(c, 0x004aa390u, 1, a);
	}
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return n;
}
static s32 px_score(XCtx *c, u32 type, u32 unit, u32 cand, u32 x) {
	u32 a[4] = {type, unit, cand, x}, eax = c->eax, ecx = c->ecx, edx = c->edx;
	s32 r = (s32)xrc_call_guest(c, 0x00573020u, 4, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return r;
}
/* the switch (XRC_PARADIGM_TUNE=1) and the tunes: G's Party work slot 507 (kept in saves) -- "PX" in its top 16 bits, 2 bits
 * per deck entry e (0..7): 0 normal, 1 Cross, 2 Wide */
#define PX_W 507
#define PX_MARK 0x50580000u
static unsigned px_g; static int px_on_c = -1;
static int px_on(void) {
#ifndef XRC_TITLE_PREVIEW /* (13-2 Paradigms: experimental, held out of releases (user, 12-11) -- test builds: -DXRC_TITLE_PREVIEW) */
	return 0;
#endif
	if (px_on_c < 0 || XRC_ENV_CHANGED(px_g)) { const char *e = xrc_getenv("XRC_PARADIGM_TUNE"); px_on_c = e && *e == '1'; }
	return px_on_c;
}
static int px_tune(int e) {
	u32 g = M32(AS_G), v;
	if (!px_on() || e < 0 || e > 7 || !as_ok_ptr(g)) return 0;
	v = M32(g + 0xd20u + 4u * PX_W);
	if ((v & 0xffff0000u) != PX_MARK) return 0;
	return (int)((v >> (2 * e)) & 3u) % 3;
}
static void px_set(int e, int t) {
	u32 g = M32(AS_G), v;
	if (e < 0 || e > 7 || !as_ok_ptr(g)) return;
	v = M32(g + 0xd20u + 4u * PX_W);
	if ((v & 0xffff0000u) != PX_MARK) v = PX_MARK;
	v = (v & ~(3u << (2 * e))) | ((u32)t << (2 * e));
	M32(g + 0xd20u + 4u * PX_W) = v;
}
/* the deck (00b64b90: +0x78 its count, +0x80 + 0x30 e + 4 s entry e's role for battle slot s) entry of roles r0 r1 r2 (-1: none) */
static int px_deck_of(XCtx *c, u32 r0, u32 r1, u32 r2) {
	u32 eax = c->eax, ecx = c->ecx, edx = c->edx, blk, n, e;
	blk = xrc_call_guest(c, 0x00b64b90u, 0, 0); c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (!as_ok_ptr(blk)) return -1;
	n = M32(blk + 0x78u); if (n > 8u) n = 8u;
	for (e = 0; e < n; e++) if (M32(blk + 0x80u + 0x30u * e) == r0 && M32(blk + 0x84u + 0x30u * e) == r1 && M32(blk + 0x88u + 0x30u * e) == r2) return (int)e;
	return -1;
}
/* The names: 0090a130 (cdecl (buf 16, r0, r1, r2) -> buf "$opt" + the roles' codes, "$opt_at_sc_he"): a tuned entry's id
 * gets 'x' / 'w' appended -- a text of ours (the game's name + "-X" / "-W", from 008f6dc0) at the GUI's tables' head. Not
 * for 009c9288's: it makes the help line's id from it ("%s_h", 16 bytes) */
#define PX_TX 64
static char px_id[PX_TX][16], px_tx[PX_TX][96]; static int px_ntx; static u32 px_tab, px_tab_lang = 99;
static int px_text(XCtx *c, const char *id) { /* (1: a text of ours for id, in the GUI's tables) */
	u32 lang = M32(0x026a19b8u), eax, ecx, edx, txt, gid, i;
	int k, j;
	char base[16];
	const char *ids[PX_TX], *tx[PX_TX]; u32 len[PX_TX];
	if (lang != px_tab_lang) { if (px_tab) gui_link(px_tab, 0); px_tab = 0; px_ntx = 0; px_tab_lang = lang; }
	for (k = 0; k < px_ntx; k++) if (!strcmp(px_id[k], id)) { if (px_tab) gui_link(px_tab, 1); return px_tab != 0; }
	if (px_ntx == PX_TX || !as_ok_ptr(M32(0x02826a4cu))) return 0;
	snprintf(base, sizeof base, "%s", id); base[strlen(base) - 1] = 0;
	gid = as_guest_str(base);
	eax = c->eax; ecx = c->ecx; edx = c->edx;
	c->ecx = M32(0x02826a4cu); txt = xrc_call_guest(c, 0x008f6dc0u, 1, &gid);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	if (!as_ok_ptr(txt)) return 0;
	for (i = 0; i < 80u && xrc_mem[txt + i]; i++) {}
	if (i >= 80u) return 0;
	snprintf(px_id[px_ntx], 16, "%s", id);
	memcpy(px_tx[px_ntx], xrc_mem + txt, i); snprintf(px_tx[px_ntx] + i, sizeof px_tx[0] - i, "-%c", id[strlen(id) - 1] == 'x' ? 'X' : 'W');
	px_ntx++;
	for (k = 0; k < px_ntx; k++) ids[k] = px_id[k]; /* (sorted, byte order) */
	for (k = 1; k < px_ntx; k++) for (j = k; j > 0 && strcmp(ids[j - 1], ids[j]) > 0; j--) { const char *t = ids[j]; ids[j] = ids[j - 1]; ids[j - 1] = t; }
	for (k = 0; k < px_ntx; k++) { for (j = 0; strcmp(px_id[j], ids[k]); j++) {} tx[k] = px_tx[j]; len[k] = (u32)strlen(px_tx[j]); }
	if (px_tab) gui_link(px_tab, 0);
	px_tab = gui_table((u32)px_ntx, ids, tx, len); /* (the old one left: a few hundred bytes) */
	gui_link(px_tab, 1);
	return 1;
}
static u32 px_rowp[8], px_rowv[8];
static u32 px_panel; static int px_panel_e = -1; /* (Customize: the edited deck row's panel (009c6260's this), its entry) */
static void XRC_CC px_name(XCtx *c) {
	static XFn orig;
	u32 ra = M32(c->esp), buf = M32(c->esp + 4), r0 = M32(c->esp + 8), r1 = M32(c->esp + 12), r2 = M32(c->esp + 16), ebp = c->ebp, eip;
	int e, t;
	size_t l;
	if (!orig) orig = xrc_translation_of(0x0090a130u);
	orig(c);
	if (!px_on() || ra == 0x009c928du || r0 == 0xffffffffu || !as_ok_ptr(buf)) return;
	eip = c->eip;
	e = px_deck_of(c, r0, r1, r2);
	if (ra == 0x009c6408u && e >= 0) { px_rowp[e] = M32(ebp - 0xbcu); px_rowv[e] = M32(px_rowp[e]); } /* (009c6260 names the deck rows: entry e's panel, its vtable) */
	t = px_tune(e);
	l = strnlen((const char *)xrc_mem + buf, 16);
	if (t && l >= 5u && l <= 14u && !memcmp(xrc_mem + buf, "$opt", 4)) { /* ("$opt" + the roles' codes: room for one more) */
		char id[16];
		memcpy(id, xrc_mem + buf, l); id[l] = t == 1 ? 'x' : 'w'; id[l + 1] = 0;
		if (px_text(c, id)) { xrc_mem[buf + l] = (u8)id[l]; xrc_mem[buf + l + 1u] = 0; }
	}
	if (px_log_on()) xrc_log("xrc: px: name at %08x: entry %d tune %d -> %.16s\n", ra, e, t, (const char *)xrc_mem + buf);
	c->eip = eip;
}
/* the Paradigms screen (gm_update, main menu screen 0): R3 / L3 or Page Down / Up (Accessorize's keys, hle_dinput.c: not
 * the game's while watched) step the shown paradigm's tune Normal -> Cross -> Wide; its name redrawn */
static unsigned px_seen_toggle;
static void px_osd(int e, int t) {
	static char l0[40];
	const char *l[2];
	static const char *const nm[3] = {"NORMAL", "CROSS (-X): ALL ON THE LEADER'S TARGET", "WIDE (-W): SPREAD OVER THE ENEMIES"};
	snprintf(l0, sizeof l0, "PARADIGM %d (13-2 PARADIGMS)", e + 1);
	l[0] = l0; l[1] = nm[t];
	xrc_osd_show(l, 2, 3000);
}
static void px_menu(XCtx *c, int screen) { /* (screen: unused -- the Paradigms screen reads -1 there, as the top list) */
	unsigned t = __atomic_load_n(&xrc_acz_toggle, __ATOMIC_ACQUIRE);
	static unsigned long long last;
	unsigned long long now = xrc_now_us();
	int e, dim = 0, lit = 0, edit = -1;
	(void)screen;
	if (now - last > 500000ull || screen >= 0) memset(px_rowp, 0, sizeof px_rowp); /* (the menu closed meanwhile, or another screen: the rows gone) */
	last = now;
	/* Customize: the paradigm being edited is the one deck row left lit, the others dimmed (+0xc4 0x10000) */
	for (e = 0; e < 8; e++) {
		u32 r = px_rowp[e];
		if (!r) continue;
		if (!as_ok_ptr(r) || M32(r) != px_rowv[e]) { px_rowp[e] = 0; continue; }
		if (M32(r + 0xc4u) == 0x10000u) dim++;
		else if (M32(r + 0xc4u) == 0) { lit++; edit = e; }
	}
	if (!px_on() || lit != 1 || dim < 1) { px_panel = 0; px_panel_e = -1; px_seen_toggle = t; return; }
	if (px_panel_e != edit) { px_panel_e = edit; px_panel = px_rowp[edit]; px_seen_toggle = t; px_osd(edit, px_tune(edit)); }
	__atomic_store_n(&xrc_acz_watch_us, now, __ATOMIC_RELEASE);
	if (t != px_seen_toggle) {
		int nt = (px_tune(px_panel_e) + 1) % 3;
		u32 blk, eax = c->eax, ecx = c->ecx, edx = c->edx, eip = c->eip, nb, node;
		px_seen_toggle = t;
		px_set(px_panel_e, nt);
		px_osd(px_panel_e, nt);
		xrc_log("xrc: 13-2 paradigms: deck entry %d %s\n", px_panel_e, nt == 1 ? "Cross" : nt == 2 ? "Wide" : "Normal");
		blk = xrc_call_guest(c, 0x00b64b90u, 0, 0);
		if (as_ok_ptr(blk) && as_ok_ptr(node = M32(px_panel + 0xe0u))) { /* (the row's name again, as 009c6260 sets it) */
			u32 a[4];
			static u32 b16;
			if (!b16) b16 = xrc_alloc(16, 16);
			a[0] = b16; a[1] = M32(blk + 0x80u + 0x30u * (u32)px_panel_e); a[2] = M32(blk + 0x84u + 0x30u * (u32)px_panel_e); a[3] = M32(blk + 0x88u + 0x30u * (u32)px_panel_e);
			nb = xrc_call_guest(c, 0x0090a130u, 4, a); /* (through the dispatcher: px_name, the suffix) */
			c->ecx = node; xrc_call_guest(c, 0x0093cf70u, 1, &nb);
		}
		c->eax = eax; c->ecx = ecx; c->edx = edx; c->eip = eip;
	}
}
/* the battle's paradigm now: [028337b4] the battle (+0xd78's 00c03010, thiscall: its index; 00bfde70 (thiscall (out, i)): its
 * roles) -- as the deck entry of those roles (px_deck_of), -1 when none */
static int px_now(XCtx *c) {
	u32 b = M32(0x028337b4u), eax = c->eax, ecx = c->ecx, edx = c->edx, i, a[2];
	static u32 out;
	int e = -1;
	if (!as_ok_ptr(b)) return -1;
	if (!out) out = xrc_alloc(16, 16);
	c->ecx = b + 0xd78u; i = xrc_call_guest(c, 0x00c03010u, 0, 0);
	if (i < 8u) {
		a[0] = out; a[1] = i; memset(xrc_mem + out, 0xff, 12);
		c->ecx = b; xrc_call_guest(c, 0x00bfde70u, 2, a);
		c->eax = eax; c->ecx = ecx; c->edx = edx;
		e = px_deck_of(c, M32(out), M32(out + 4u), M32(out + 8u));
	}
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return e;
}
static int px_valid(XCtx *c, u32 unit, u32 cand, u32 x) { /* (00564b90 check 4 (cdecl (check, unit, cand, x)): what every enemy target
	* type asks first -- a foe that unit can target) */
	u32 a[4] = {4u, unit, cand, x}, eax = c->eax, ecx = c->ecx, edx = c->edx, r;
	r = xrc_call_guest(c, 0x00564b90u, 4, a);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	return r == 1u;
}
static u32 px_pick_id[8], px_pick_t[8]; /* (each party slot's last pick, when (ms)) */
static void XRC_CC px_target(XCtx *c) {
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp, type = 0, unit = 0, x = 0, res, eip, u[PX_N], n, k, self = 0, lead = 0, now;
	int mode = 0;
	if (!orig) orig = xrc_translation_of(0x00bc2d40u);
	if (as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) { x = M32(sp + 4u); unit = M32(sp + 12u); type = M32(sp + 20u); }
	orig(c);
	(void)px_log_on();
	if (!as_ok_ptr(vm) || !as_ok_ptr(sp = M32(vm + 0x114u))) return;
	if (!px_lg && !px_tst && !px_on()) return;
	res = M32(sp + 4u);
	eip = c->eip;
	mode = px_tst ? px_tst : px_tune(px_now(c)); /* (the paradigm's tune: 0 normal, 1 Cross, 2 Wide) */
	if (!mode && !px_lg) { c->eip = eip; return; }
	n = px_units(c, u, PX_N);
	for (k = 0; k < n; k++) { if (M32(u[k] + 0x16cu) == unit) self = u[k]; if (bst_party(u[k]) && bst_slot(u[k]) == 0) lead = u[k]; }
	now = (u32)(xrc_now_us() / 1000u);
	if (mode && self && lead && self != lead && bst_party(self) && bst_slot(self) > 0 && bst_slot(self) < 8 && res != 0xffffffffu) {
		u32 ru = 0, lt = M32(lead + 0x1b8u), nr = res; /* (+0x1b8: the leader's target's id) */
		for (k = 0; k < n; k++) if (M32(u[k] + 0x16cu) == res) ru = u[k];
		if (ru && !bst_party(ru) && px_valid(c, unit, res, x)) { /* (only a foe chosen: heals, buffs untouched) */
			int ltok = lt != res && lt != 0xffffffffu && px_valid(c, unit, lt, x);
			if (mode == 1) { if (ltok) nr = lt; } /* (Cross: the leader's target, as all the party's) */
			else { /* (Wide: a foe the others have not taken -- the leader's target, the other members' last picks (3 s) -- the
				* fewest takers, the role's own choice on a tie) */
				int best = 9, cnt;
				u32 s2, me = (u32)bst_slot(self);
				for (k = 0; k < n; k++) {
					u32 id = M32(u[k] + 0x16cu);
					if (bst_party(u[k])) continue;
					cnt = id == M32(lead + 0x1b8u);
					for (s2 = 1; s2 < 8; s2++) if (s2 != me && px_pick_id[s2] == id && now - px_pick_t[s2] < 3000u) cnt++;
					if (cnt < best || (cnt == best && id == res)) {
						if (id != res && !px_valid(c, unit, id, x)) continue;
						best = cnt; nr = id;
					}
				}
			}
			if (nr != res) { M32(sp + 4u) = nr; if (px_lg) xrc_log("xrc: px: %s: slot %d type %u %x -> %x\n", mode == 1 ? "cross" : "wide", bst_slot(self), type, res, nr); res = nr; }
			px_pick_id[bst_slot(self)] = res; px_pick_t[bst_slot(self)] = now;
		}
	}
	if (px_lg) {
		char b[1200]; int o = 0;
		for (k = 0; k < n && o < 1100; k++) {
			s32 s = px_score(c, type, unit, M32(u[k] + 0x16cu), x);
			o += snprintf(b + o, sizeof b - o, " %x:s%d/%d=%d", M32(u[k] + 0x16cu), bst_side(u[k]), bst_slot(u[k]), (int)s);
		}
		xrc_log("xrc: px: type %u unit %x (slot %d) x %x -> %x mode %d lead tgt %x |%s\n", type, unit, self ? bst_slot(self) : -9, x, res, mode, lead ? M32(lead + 0x1b8u) : 0xffffffffu, b);
	}
	c->eip = eip;
}
#ifndef XRC_NO_TOOLS
#define ACT_HOOKS {0x00be3a90u, ct_drawsync, "script native White.drawSync (tools: XRC_NGP_CINE_TEST)"}, {0x007e5d10u, act_dtor, "a field actor's deleting destructor (tools: XRC_ACT_LOG)"}, \
	{0x00be39e0u, vm_print3, "script native White.print3 (tools: XRC_VM_PRINT)"}, {0x00be3a30u, vm_print4, "script native White.print4 (tools: XRC_VM_PRINT)"}, \
	{0x00b30a20u, ps_long, "paradigm shift: the first's cinematic (tools: XRC_PS_LOG)"}, {0x00b30570u, ps_short, "paradigm shift: a later one's (tools: XRC_PS_LOG)"}, \
	{0x0058def0u, ps_camcmd, "battle camera command (tools: XRC_PS_LOG)"}, {0x00b309d0u, ps_long0, "paradigm shift (tools: XRC_PS_LOG)"}, {0x00b30520u, ps_short0, "paradigm shift (tools: XRC_PS_LOG)"},
#else
#define ACT_HOOKS
#endif
#define BOOSTERS \
	{0x00e8b910u, bst_update, "update phases (Boosters: keys, game speed, max gil)"},                                   \
	{0x00b6c620u, bst_gil_add, "gil + delta (Boosters: max gil keeps the real gil)"},                                  \
	{0x00b6c5c0u, bst_gil_put, "gil = value (Boosters: max gil keeps the real gil)"},                                    \
	{0x00b6ffd0u, bst_cp_add, "a character's CP + delta (Boosters: max CP keeps the real CP)"},                           \
	{0x00b694e0u, bst_cp_spend, "CP spent in the Crystarium (Boosters: free with max CP)"},                               \
	{0x00b6e600u, bst_load, "party data from a save (Boosters: the real gil and CP)"},                                    \
	{0x00b40e90u, bst_rewards, "a battle's rewards summed up (Boosters: the CP multiplier)"},                               \
	{0x004f9e80u, bst_drop_roll, "the battle's drops rolled (Boosters: item drops)"},                                          \
	{0x00b34e90u, bst_drop_entry, "an enemy's drop entry (Boosters: item drops, its chance)"},                                   \
	{0x0046e6b0u, bst_add_hp, "battle HP change (Boosters: one-hit kills)"},                                          \
	{0x00bc2d40u, px_target, "script native apiAiGetRoleAiTarget (13-2 Paradigms: Cross / Wide targets)"},           \
	{0x0090a130u, px_name, "a paradigm's name text id from its roles (13-2 Paradigms: -X / -W)"},           \
	{0x004b8270u, bst_param, "battle parameter recompute (Boosters: max stats)"},                                      \
	{0x00f061e0u, m_tree_visible, "AABB tree visible objects (XRC_NEAR_DIST: every object near the camera listed)"}, \
	{0x00fde950u, cb_dof_setup, "cutscene DepthOfFieldClip: setup (XRC_CUTSCENE_BLUR=0: off)"},                        \
	{0x00fdf120u, cb_dof_frame, "cutscene DepthOfFieldClip: each frame (XRC_CUTSCENE_BLUR=0: off)"},                     \
	{0x00fdf1c0u, cb_dof_end, "cutscene DepthOfFieldClip: end (XRC_CUTSCENE_BLUR=0: off)"},                              \
	{0x00fe3cf0u, cb_blur_setup, "cutscene BlurClip: setup (XRC_CUTSCENE_BLUR=0: off)"},                                 \
	{0x00fe4230u, cb_blur_frame, "cutscene BlurClip: each frame (XRC_CUTSCENE_BLUR=0: off)"},                            \
	{0x00fe42d0u, cb_blur_end, "cutscene BlurClip: end (XRC_CUTSCENE_BLUR=0: off)"},                                   \
	{0x00b0d9f0u, cb_dof_set, "scene depth of field block set (XRC_CUTSCENE_BLUR=0: off from a cutscene clip)"},             \
	{0x00b0da50u, cb_blur_set, "scene blur block set (XRC_CUTSCENE_BLUR=0: off from a cutscene clip)"}, \
	{0x009b5720u, gm_update, "the main menu's per-frame update (GUI Scale: not in the main menu)"}, \
	{0x00b6bf60u, acz_get, "a character's equipment slot read (Accessorize: slots 5-7 on the second page)"}, \
	{0x00b6be30u, acz_set, "a character's equipment slot set (Accessorize)"}, \
	{0x00b6bdb0u, acz_count, "a character's accessory slot count (Accessorize: the extra slots on the second page)"}, \
	{0x00b4e410u, acz_passives, "a character's passives from 8 equipment ids (Accessorize: its lists kept within the game's 7)"}, \
	{0x009a9840u, acz_preview, "the Equipment screen's candidate preview (Accessorize: the chosen slot on the second page)"}, \
	{0x009aabb0u, acz_member, "the Equipment screen shows a member (Accessorize: its rows filled again on a page switch)"}, \
	{0x00d3ece0u, fld_update, "a per-frame update of the field's gameplay (GUI Scale: the field's part only then)"}, \
	{0x006b84e0u, pj_project, "a 3D point projected to the UI (GUI Scale, ultrawide HUD: which draws are world-attached)"}, \
	{0x00c09f80u, bt_update, "the battle HUD's per-frame update (GUI Scale, ultrawide HUD: the battle HUD is up)"}, \
	{0x00c19f30u, tb_place, "a world-attached label placed: the target's info box (ultrawide HUD: its clamp)"}, \
	{0x008dd030u, tb_position, "a widget's position set (ultrawide HUD: the target box's clamp widened)"}, \
	{0x00636090u, bc_select, "the field camera picks its record (Better Camera: its angle offset 0)"}, \
	{0x00be7420u, as_window, "script native Window.showMessageWindow (Airship: the portal's list)"}, \
	{0x00be7ce0u, as_selected, "script native Window.getSelectedItemIndex (Airship: the area picked)"}, \
	{0x00806d50u, rp_write, "a save's serialization (Airship: a save during a chapter visit holds the real game)"},       \
	{0x00be5a10u, as_config, "script native White.getConfigValue (Airship: no chapter-end save question during a chapter visit)"}, \
	{0x00be4170u, as_field, "script native White.startField (Airship: a chapter 12 story point's start)"}, \
	{0x00a234d0u, ngp_title, "the title menu's per-frame update (Airship: NEW GAME PLUS, a third difficulty)"}, \
	{0x00a23190u, ngp_open, "the title menu opened after its build (Airship: NEW GAME PLUS, its item)"}, \
	{0x00a24b00u, tl_light, "the title list's highlight moved (the difficulty rows: the window back at row 0 as the list reopens)"}, \
	{0x00403a70u, kz_clb_load, "the battle class library loaded (Kaizo: its AI classes with it)"}, \
	{0x00403a10u, kz_clb_unload, "the battle class library unloaded (Kaizo: its AI classes first)"}, \
	{0x00bb6fa0u, kz_call, "the VM's static call by names (Kaizo: the enemy AI getters to btl/kz/ApiAi)"}, \
	{0x0081e740u, kz_find, "a table's record by name (Kaizo: its new records too)"}, \
	{0x0081e3e0u, kz_index, "a table's record index by name (Kaizo: its new records too)"}, \
	{0x0081e2a0u, kz_name, "a table's record name by index (Kaizo: its new records too)"}, \
	{0x0081e850u, kz_by_index, "a table's record by index (Kaizo: its new records too)"}, \
	{0x00547f50u, kz_pc_ai, "a party member's AI turn (Kaizo: guest members idle)"}, \
	{0x00bdace0u, ngp_break_all, "script native Party.breakPartyAll (NEW GAME PLUS: the battle team before)"}, \
	{0x00bdbf00u, ngp_join, "script native Party.joinToParty (NEW GAME PLUS: the six stay)"}, \
	{0x00bdbfc0u, ngp_join_b, "script native Party.joinToBattleParty (NEW GAME PLUS: a team of the six)"}, \
	{0x00bdc050u, ngp_leader, "script native Party.setPartyLeader (NEW GAME PLUS: one of the six)"}, \
	{0x00bdc6f0u, ngp_stand, "script native Party.setStandPos (NEW GAME PLUS: one of the six)"}, \
	{0x00bdab10u, ngp_member_list, "Party.getPartyMemberList (ovr_game.c ngp_member_list: NG+, the battle team first)"}, {0x00bc50e0u, ngp_get_state, "Chara.getState (ovr_game.c ngp_get_state: NG+, a character not on the field is idle)"}, {0x00bc8ac0u, ngp_look_at, "Chara.lookAt_pos (ovr_game.c ngp_look_at: NG+, the place for ngp_zvec)"}, {0x00bc5b20u, ngp_zvec, "Chara.getZVec (ovr_game.c ngp_zvec: NG+, an absent character faces the place it was turned to)"}, {0x00bc4ee0u, ngp_wait_state, "script native Chara.waitState_l (NEW GAME PLUS: no endless wait)"}, {0x00bda8f0u, ngp_wait_party, "script native Party.waitPartyChange (NEW GAME PLUS: no endless wait)"}, \
	{0x0040fa50u, yw_yield, "script threads' yield (a native wait that never ends logged once; needs 'wrapped' + regen)"}, {0x00b497d0u, ngp_cine_poll, "Cinema.createChara_l's creation poll (NEW GAME PLUS: no endless wait; wrapped + regen)"}, \
	{0x00be3890u, ww_wait, "script native White.wait (a task still running after 30 s logged)"}, \
	{0x00be3df0u, ngp_start_battle, "script native White.startBattle (NEW GAME PLUS: a battle after a scene -- the team where the story\'s characters are)"}, \
	{0x00be4f10u, ngp_add_string, "script native White.addString (NEW GAME PLUS: an action cutscene's end -- the leader not left behind)"}, \
	{0x00bc9c10u, ngp_cine_create, "script native Cinema.createChara_l (NEW GAME PLUS: a story character off the team made from the player spec)"}, \
	{0x00bcc100u, ngp_wait_create, "script native Field.waitCreate (NEW GAME PLUS: a party character not on the field -- no endless wait)"}, \
	{0x008e2360u, hc_pause_retry, "the pause menu's Retry dialog's answer (Hardcore Mode: Restart / Quit taken as Cancel)"}, \
	{0x008ed130u, hc_gameover, "the game over menu's update (Hardcore Mode: the game lost -- straight to the title)"}, \
	{0x00a03310u, ark_navi, "GuiNaviMap's per-frame update (Seventh Ark: its icons and player arrow shown -- the area has no floors)"}, \
	ACT_HOOKS


#ifdef XRC_FRAME_LIMIT
const XrcManual xrc_manual_game[] = {
	BOOSTERS
	{0x00e8d220u, m_pacer_tick, "frame pacer tick (XRC_FRAME_LIMIT)"},
	{0x00e8d560u, m_frame_wait, "frame wait (XRC_FRAME_LIMIT: released at once if due)"},
	{0x00e8d490u, fps_step, "the frame time (XRC_FPS over 60: in 1/rate s ticks)"},
	{0x00ba7580u, fps_face, "a facial joint's blend (XRC_FPS over 60: by the step -- lip sync)"},
	{0x0079c5e0u, cc_move, "a character controller's move (XRC_FPS over 60: at 60 a second along walls -- #62)"},
	{0x00e8d5a0u, xo_00e8d5a0, "frame due (fast: a minimum of idle work)"},
};
#else
static void XRC_CC bc_frame(XCtx *c) { /* (00e8d490, once a frame -- fps_step with XRC_FRAME_LIMIT) */
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00e8d490u);
	bc_live(c);
	orig(c);
}
const XrcManual xrc_manual_game[] = {BOOSTERS {0x00e8d5a0u, xo_00e8d5a0, "frame due (fast: a minimum of idle work)"},
	{0x00e8d490u, bc_frame, "the frame time (Better Camera: once a frame)"}};
#endif
const unsigned xrc_manual_game_n = sizeof xrc_manual_game / sizeof xrc_manual_game[0];
