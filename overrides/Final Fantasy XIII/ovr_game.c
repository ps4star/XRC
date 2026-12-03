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
#include "xrc_rt.h"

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
	orig(c); /* (its own: the ring's lock, the result -- kept at 60) */
	if ((r = fl_rate()) > 61 && fl_rel[1] && fl_rel[0] > fl_rel[1]) {
		double ticks = (double)(fl_rel[0] - fl_rel[1]) * (double)r / 1e7;
		int n = (int)(ticks + 0.5);
		if (n < 1) n = 1;
		if (n > r / 4) n = r / 4;
		M32(out) = (u32)((300000 * n + r / 2) / r);
	}
}
/* 00ba7580 (thiscall (T *, R *, S *, float speed, float dt, float tmax), ret 0x18): a facial joint's blend toward its
 * new pose -- t += speed each update, dt (in 1/30 s frames: 0.5005 at 60 fps) passed but not read: lip sync and the
 * scripted expressions (00ba79b0, from 00ba9b60 / 00ba9e10) changed twice as fast at 120 fps, skipping their
 * transitions (FF13Fix issue #3 -- the lip-sync timeline itself, 00ba4f60's +0x198, already goes by dt). Over 60 fps
 * the speed is scaled by dt / 0.5005: the retail transition times at any rate (at 60 nothing changes). Not done: the
 * gaze smoothing in 00ba4f60 (x 0.8 + target x 0.2 an update: a little quicker over 60) */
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
		xrc_log("xrc: boosters%s: game speed %d%%%s%s%s%s, CP x%d, item drops %s\n", bst_keys ? " (F1-F4, F8-F10)" : "", bst_speed, bst_stats ? ", max stats" : "",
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
	snprintf(l[1], sizeof l[1], "%cF1 SPEED %d.%02dX", bst_speed > 100 ? '+' : '-', bst_speed / 100, bst_speed % 100);
	snprintf(l[2], sizeof l[2], "%cF2 MAX STATS %s", bst_stats ? '+' : '-', bst_stats ? "ON" : "OFF");
	snprintf(l[3], sizeof l[3], "%cF3 MAX GIL %s", bst_gil ? '+' : '-', bst_gil ? "ON" : "OFF");
	snprintf(l[4], sizeof l[4], "%cF4 ONE-HIT KILLS %s", bst_one_hit ? '+' : '-', bst_one_hit ? "ON" : "OFF");
	snprintf(l[5], sizeof l[5], "%cF8 MAX CP %s", bst_cp ? '+' : '-', bst_cp ? "ON" : "OFF");
	snprintf(l[6], sizeof l[6], "%cF9 CP MULTIPLIER %dX", bst_cpx > 1 ? '+' : '-', bst_cpx);
	snprintf(l[7], sizeof l[7], "%cF10 ITEM DROPS %s", bst_drops ? '+' : '-', bst_drops == 1 ? "100% COMMON" : bst_drops == 2 ? "100% RARE" : "DEFAULT");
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
static void XRC_CC bst_load(XCtx *c) {
	static XFn orig;
	u32 self = c->ecx;
	if (!orig) orig = xrc_translation_of(0x00b6e600u);
	orig(c);
	if (self != M32(0x0282b230u)) return; /* (only the game's own party data: not a copy read elsewhere) */
	bst_gil_have = 0;
	memset(bst_cp_have, 0, sizeof bst_cp_have);
	if (bst_log && (bst_gil || bst_cp)) xrc_log("xrc: boost: party data loaded: gil and CP taken as the real ones\n");
}
/* 00e8b910 (cdecl (first, last, &step)): the game's update phases first .. last with the step -- at the main loop's
 * logic update (the call at 00e8a652) the keys taken, the step x the game speed (the INTERVAL phases after it, 00e8a6af,
 * get the same step), the gil held (once a frame). The play time ([[0282b230] + 0x2580], the same units: it adds the
 * step) keeps the real time: a call that added the step x N to it gets the real step added instead. */
static void XRC_CC bst_update(XCtx *c) {
	static XFn orig;
	static s32 real, scaled;
	static s64 carry;
	u32 ra = M32(c->esp), stp = M32(c->esp + 12), b, pt = 0;
	if (!orig) orig = xrc_translation_of(0x00e8b910u);
	bst_read();
	if (ra == 0x00e8a657u) {
		static unsigned nlog, nupd, nframe;
		int n;
		if (bst_keys) {
			int sp = __atomic_load_n(&xrc_boost_speed, __ATOMIC_ACQUIRE);
			unsigned p = __atomic_exchange_n(&xrc_boost_press, 0u, __ATOMIC_SEQ_CST), k;
			for (k = 0; k < bst_nkey; k++) if (bst_key_at[k] == nframe) p |= bst_key_mask[k];
			if (nframe++ == 0) bst_osd(6000);
			if (p & 1u) { sp = sp >= 800 ? 100 : sp + 25; __atomic_store_n(&xrc_boost_speed, sp, __ATOMIC_RELEASE); } /* (tests, XRC_BOOST_KEYS mask 1: + 0.25x) */
			if (sp != bst_speed) { bst_speed = sp; p |= 1u; }
			if (p & 2u) { bst_stats = !bst_stats; bst_stats_apply(c); }
			if (p & 4u) bst_gil_set(!bst_gil);
			if (p & 8u) bst_one_hit = !bst_one_hit;
			if (p & 16u) bst_cp_set(!bst_cp);
			if (p & 32u) bst_cpx = bst_cpx >= 8 ? 1 : bst_cpx * 2;
			if (p & 64u) bst_drops = (bst_drops + 1) % 3;
			if (p & 127u) bst_osd(3000);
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
/* 0046e6b0 (thiscall (delta), ret 4): a battle character's HP + delta (returns the change made) */
static void XRC_CC bst_add_hp(XCtx *c) {
	static XFn orig;
	u32 ch = c->ecx, d = M32(c->esp + 4);
	int side = bst_side(ch);
	if (!orig) orig = xrc_translation_of(0x0046e6b0u);
	bst_read();
	if (bst_one_hit && (s32)d < 0 && ((1u << (side & 31)) & 0xa2u)) M32(c->esp + 4) = 0xc0000001u;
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
/* GUI Scale (2026-11-30): 009b5720, the main menu's per-frame update (thiscall (dt), ret 4) -- run every frame while
 * the main menu (E) is open, its submenus too, and never in the field, a battle or a cutscene (call counts). While it
 * runs, hle_d3d9.c's GUI Scale leaves every draw as it is (xrc_gui_menu_mark: the main menu is not scaled). */
static void XRC_CC gm_update(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x009b5720u);
	xrc_gui_menu_mark();
	orig(c);
}
/* GUI Scale (2026-11-30): 00d3ece0 (thiscall), a per-frame update of the field's gameplay -- every frame while the
 * player is in the field, and never in a battle, a cutscene, a movie, the title or while the main menu is open (call
 * counts). GUI Scale's field part scales only while it runs (xrc_gui_field_mark): not the title's menus, the subtitles. */
static void XRC_CC fld_update(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00d3ece0u);
	xrc_gui_field_mark();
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
static void bc_live(XCtx *c) { /* (each frame, c: the option changed in the in-game menu -- the camera set up again) */
	int i;
	if (c) { cd_live(); as_frame(c); }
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
 * two portals in Orphan's Cradle (zone 29) -- "Warp to Gran Pulse?" and "Warp to the Seventh Ark?", Yes/No -- become
 * a list of the game's areas once the Crystarium is at its last stage (Party capacity level, [G + 0x258c], 10: the
 * game's end): the portal's warp takes the party to the area chosen. The in-game menu's RETURN TO ORPHAN'S CRADLE row
 * (shown away from zone 29 while it is on and unlocked) takes them back to the portal they used.
 * How the game does it (its scripts: Java class files, zone/z029/scr010.clb etc., in white_scr; decrypted with the
 * key in their first 8 bytes): the portal asks through fld/com.sfCallAskChoiceWindow -> the native
 * Window.showMessageWindow (00be7420) with one string "title|item|item" of text ids; the answer from
 * Window.getSelectedItemIndex (00be7ce0) -- 0 (Yes) sets the portal's flag, its warp cinema runs, and its end calls
 * cmn/common.sfStartScriptZoneJumpModeGP("changeZone21" or "changeZone19", 29): Party work 2 = 29 (the zone the party
 * comes from), then White.startCinema (00be33d0) of that name -- the resident script table's changeZoneNN runs
 * sfZoneJump_ZoneNNN = Zone.doJump(NN). The new zone's entry script places the party by work 2 (scr255
 * sfGetZoneInitPosByZoneJumpFrom: 255 = the waystone's spot, as the Cie'th stone teleports use; 29 = the portal).
 * Here: the list's string replaces the portal's (the waystones' "Where would you like to go?", the resident area names
 * $m_res_mn_mNN -- every language's own, and their Cancel); the area picked answers Yes; the cinema's name is
 * changed to the area's changeZoneNN and work 2 to its entry. Back: work 2 = 21 or 19 (Orphan's Cradle's entries
 * from Gran Pulse and the Seventh Ark: in front of the portal) and Zone.doJump's own call (0080bcb0: 29, 4) once the
 * zone is idle in the field (Zone state 3, 0080d100).
 * The game's VM: a native gets the VM ([esp + 4]); its stack pointer at [vm + 0x114] -- 8-byte slots (u16 type, u32
 * value; a string's value its char pointer), the last argument first. XRC_AIRSHIP_LOG=1 (tools): what it does. */
#define AS_G 0x0282b230u      /* (the game's party/progress data) */
#define AS_ZMGR 0x02811190u   /* (the zone manager) */
#define AS_WORK(i) (M32(AS_G) + 0xd20u + 4u * (u32)(i))
typedef struct { unsigned char zone, from, area; } AsDest; /* (from: work 2 in the new zone; area: $m_res_mn_mNN) */
/* the Gran Pulse portal: Gran Pulse's areas (the waystones' spots) and Eden; the Seventh Ark portal: Cocoon's */
static const AsDest as_pulse[] = {{21, 255, 14}, {23, 255, 15}, {20, 255, 13}, {22, 255, 16}, {24, 255, 17}, {26, 255, 18},
	{27, 255, 19}, {30, 23, 20}, {19, 29, 21}};
/* (no Cocoon zones: their entry scripts start story or debug states -- Hanging Edge sets the scenario flag to 239 and the
 * party to Lightning + Sazh -- which would break a finished save; Gran Pulse's zones are the waystones' own, safe to revisit) */
static int as_on = -1, as_lg = -1, as_menu, as_pick = -1, as_back = 21;
static unsigned as_g;
static volatile int as_return; /* (the in-game menu's row: xrc_airship_return) */
static const char *as_test_name; /* (tools: XRC_AIRSHIP_TEST_AS's window, picked as the portal's) */
static u32 as_str[2], as_cine[64];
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
	return as_on && as_ok_ptr(g) && (int)M32(g + 0x258cu) >= 10;
}
/* (the in-game menu, xrc_menu.c: its row shown -- away from the portals' zone, on and unlocked -- and pressed) */
int xrc_airship_can_return(void) {
	u32 g = M32(AS_G);
	return as_active() && M32(g + 0x1d68u) != 29u;
}
void xrc_airship_return(void) { as_return = 1; }
static const AsDest *as_list(int m, int *n) { /* (both portals: the same list) */
	(void)m;
	*n = (int)(sizeof as_pulse / sizeof as_pulse[0]);
	return as_pulse;
}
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
		int m = 0, it = -1;
		if (as_lg) as_log_slots("window", sp);
		static const char *tst = (const char *)-1; /* (tools: XRC_AIRSHIP_TEST_AS=ID -- the choice window ID as the Gran Pulse portal's, anywhere) */
		if (tst == (const char *)-1) tst = xrc_tool_env("XRC_AIRSHIP_TEST_AS");
		if (tst) {
			int k;
			for (k = 0; k < AS_SLOTS; k++) {
				u32 o = sp + 8u * (u32)k, q = M32(o + 4);
				if ((M32(o) & 0xffffu) == 5u && as_ok_ptr(q) && !strncmp((const char *)xrc_mem + q, tst, strlen(tst)) && xrc_mem[q + strlen(tst)] == '|') { it = 8 * k; m = 1; as_test_name = tst; }
			}
		}
		if (!m && M32(M32(AS_G) + 0x1d68u) == 29u) {
			if ((it = as_slot(sp, "$m_z029fl_grap|$m_z029fl_sl001|$m_z029fl_sl002")) >= 0 && as_slot(sp, "$m_z029fl_grap") >= 0) m = 1;
			else if ((it = as_slot(sp, "$m_z029fl_eark|$m_z029fl_sl001|$m_z029fl_sl002")) >= 0 && as_slot(sp, "$m_z029fl_eark") >= 0) m = 2;
		}
		if (m) {
			if (!as_str[m - 1]) {
				char b[512];
				int n, i, k = snprintf(b, sizeof b, "$m_res_fl_tlp01");
				const AsDest *d = as_list(m, &n);
				for (i = 0; i < n; i++) k += snprintf(b + k, sizeof b - (size_t)k, "|$m_res_mn_m%02d", d[i].area);
				snprintf(b + k, sizeof b - (size_t)k, "|$m_res_fl_tla02");
				as_str[m - 1] = as_guest_str(b);
			}
			as_slot_set(sp, it, as_str[m - 1]);
			as_menu = m;
			as_pick = -1;
			if (as_lg) xrc_log("xrc: airship: the %s portal's list\n", m == 1 ? "Gran Pulse" : "Seventh Ark");
		}
	}
	orig(c);
}
static void XRC_CC as_selected(XCtx *c) { /* (00be7ce0 Window.getSelectedItemIndex: the answer) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	int mine = 0;
	if (!orig) orig = xrc_translation_of(0x00be7ce0u);
	if (as_menu && as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u)))
		mine = (M32(sp) & 0xffffu) == 5u && as_is(M32(sp + 4), as_test_name ? as_test_name : as_menu == 1 ? "$m_z029fl_grap" : "$m_z029fl_eark");
	orig(c);
	if (mine && as_ok_ptr(sp = M32(vm + 0x114u))) {
		int n, k = (int)M32(sp + 4);
		as_list(as_menu, &n);
		if (k >= 0 && k < n) { as_pick = as_menu * 100 + k; M32(sp + 4) = 0; } /* (Yes: the warp) */
		else { as_pick = -1; M32(sp + 4) = 1; } /* (Cancel: No) */
		if (as_lg) xrc_log("xrc: airship: picked %d (%s)\n", k, as_pick >= 0 ? "warp" : "cancel");
		as_menu = 0;
	}
}
static void XRC_CC as_cinema(XCtx *c) { /* (00be33d0 White.startCinema: the warp's zone jump) */
	static XFn orig;
	u32 vm = M32(c->esp + 4), sp;
	if (!orig) orig = xrc_translation_of(0x00be33d0u);
	if (as_lg < 0) as_lg = xrc_tool_env("XRC_AIRSHIP_LOG") != 0;
	if (as_ok_ptr(vm) && as_ok_ptr(sp = M32(vm + 0x114u))) {
		if (as_lg > 0) as_log_slots("cinema", sp);
		if (as_pick >= 0 && (M32(M32(AS_G) + 0x1d68u) == 29u || as_test_name)) {
			int s = as_slot(sp, "changeZone21"), n;
			if (s < 0) s = as_slot(sp, "changeZone19");
			if (s < 0 && as_test_name) { /* (the test: any zone jump) */
				int k;
				for (k = 0; k < AS_SLOTS && s < 0; k++) {
					u32 o = sp + 8u * (u32)k;
					if ((M32(o) & 0xffffu) == 5u && as_ok_ptr(M32(o + 4)) && !strncmp((const char *)xrc_mem + M32(o + 4), "changeZone", 10)) s = 8 * k;
				}
			}
			if (s >= 0) {
				const AsDest *d = as_list(as_pick / 100, &n), *t = &d[as_pick % 100];
				if (!as_cine[t->zone]) { char b[24]; snprintf(b, sizeof b, "changeZone%02d", t->zone); as_cine[t->zone] = as_guest_str(b); }
				as_slot_set(sp, s, as_cine[t->zone]);
				M32(AS_WORK(2)) = t->from;
				as_back = as_pick / 100 == 1 ? 21 : 19;
				if (as_lg) xrc_log("xrc: airship: to zone %d (entry %d)\n", t->zone, t->from);
				as_pick = -1;
			}
		}
	}
	orig(c);
}
static void as_frame(XCtx *c) { /* (each frame: the menu's RETURN TO ORPHAN'S CRADLE) */
	static int tst = -1, tst_back = -1; /* (tools tests: XRC_AIRSHIP_TEST=N:E -- zone N, entry E, 20 s after the field is
	                                       idle; XRC_AIRSHIP_TEST_BACK=1 -- then the return, 20 s after that zone is idle) */
	static unsigned long long t0;
	u32 zm, eax, ecx, edx, args[2], zone;
	if (tst < 0) { const char *e = xrc_tool_env("XRC_AIRSHIP_TEST"); tst = e ? atoi(e) : 0; tst_back = xrc_tool_env("XRC_AIRSHIP_TEST_BACK") != 0; }
	if (!as_return && !tst && !tst_back) return;
	if (!as_active() || !as_ok_ptr(zm = M32(AS_ZMGR))) { as_return = 0; return; }
	eax = c->eax; ecx = c->ecx; edx = c->edx;
	c->ecx = zm;
	if (xrc_call_guest(c, 0x0080d100u, 0, 0) != 3u) { c->eax = eax; c->ecx = ecx; c->edx = edx; t0 = 0; return; } /* (not idle in the field) */
	c->eax = eax; c->ecx = ecx; c->edx = edx;
	zone = M32(M32(AS_G) + 0x1d68u);
	if (!as_return) { /* (a test's step: after 20 s idle) */
		if (tst == 0 && zone == 29u) return;
		if (!t0) { t0 = xrc_now_us(); xrc_log("xrc: airship: test: zone %u idle, Crystarium stage %u\n", zone, M32(M32(AS_G) + 0x258cu)); }
		if (xrc_now_us() - t0 < 20000000ull) return;
		t0 = 0;
		if (tst) {
			const char *f = strchr(xrc_tool_env("XRC_AIRSHIP_TEST"), ':');
			args[0] = (u32)tst; M32(AS_WORK(2)) = f ? (u32)atoi(f + 1) : 0u;
			tst = 0;
			goto jump;
		}
		tst_back = 0;
		as_return = 1;
	}
	as_return = 0;
	if (zone == 29u) return;
	args[0] = 29; M32(AS_WORK(2)) = (u32)as_back;
jump:
	args[1] = 4;
	xrc_log("xrc: airship: zone jump to %u (entry %u) from %u\n", args[0], M32(AS_WORK(2)), zone);
	c->ecx = zm;
	xrc_call_guest(c, 0x0080bcb0u, 2, args);
	c->eax = eax; c->ecx = ecx; c->edx = edx;
}
#define BOOSTERS                                                                                                       \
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
	{0x00d3ece0u, fld_update, "a per-frame update of the field's gameplay (GUI Scale: the field's part only then)"}, \
	{0x006b84e0u, pj_project, "a 3D point projected to the UI (GUI Scale, ultrawide HUD: which draws are world-attached)"}, \
	{0x00c09f80u, bt_update, "the battle HUD's per-frame update (GUI Scale, ultrawide HUD: the battle HUD is up)"}, \
	{0x00c19f30u, tb_place, "a world-attached label placed: the target's info box (ultrawide HUD: its clamp)"}, \
	{0x008dd030u, tb_position, "a widget's position set (ultrawide HUD: the target box's clamp widened)"}, \
	{0x00636090u, bc_select, "the field camera picks its record (Better Camera: its angle offset 0)"}, \
	{0x00be7420u, as_window, "script native Window.showMessageWindow (Airship: the portal's list)"}, \
	{0x00be7ce0u, as_selected, "script native Window.getSelectedItemIndex (Airship: the area picked)"}, \
	{0x00be33d0u, as_cinema, "script native White.startCinema (Airship: the portal's zone jump)"},

#ifdef XRC_FRAME_LIMIT
const XrcManual xrc_manual_game[] = {
	BOOSTERS
	{0x00e8d220u, m_pacer_tick, "frame pacer tick (XRC_FRAME_LIMIT)"},
	{0x00e8d560u, m_frame_wait, "frame wait (XRC_FRAME_LIMIT: released at once if due)"},
	{0x00e8d490u, fps_step, "the frame time (XRC_FPS over 60: in 1/rate s ticks)"},
	{0x00ba7580u, fps_face, "a facial joint's blend (XRC_FPS over 60: by the step -- lip sync)"},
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
