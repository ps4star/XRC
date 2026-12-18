/* ovr_weiss.c - LIGHTNING RETURNS: FINAL FANTASY XIII (LRFF13.exe, WeissRecomp): the hand-written routines. None yet:
 * every function is translated. The runtime's tables (xrc_rt.c add_manual) are here, empty: the C runtime is a DLL
 * the runtime implements (hle_msvcr100.c), not code of the exe; the game's own fast routines come later. */
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <string.h>
#include "xrc.h"
#include "xrc_rt.h"

/* the runtime's frame statistics (vk_d3d9.c, vk_cs.h read and write them; FF13 has them in its ovr_game.c with its frame
 * limiter, which LIGHTNING RETURNS does not have yet) */
unsigned long long xrc_frame_wait_us, xrc_frame_block_us, xrc_acquire_wait_us;
unsigned xrc_swap_gen, xrc_swap_shown;
double xrc_gpu_busy_ms_total, xrc_rt_work_ms;
double xrc_gpu_ms_total = -1;

/* the static _ftol2 / _ftol2_sse (the rest of the CRT's math is MSVCR100's): st0 (c->fa[0], xrc.cfg x87_helper 1 0) to
 * edx:eax truncated / to eax -- as XIII-2's (AlbaRecomp ovr_alba.c) */
static void XRC_CC m_ftol2(XCtx *c) {
	u64 v = xrc_i64(xrc_rint(c->fa[0], 3));
	c->eax = (u32)v;
	c->edx = (u32)(v >> 32);
	xrc_cdecl_ret(c);
}
static void XRC_CC m_ftol2_sse(XCtx *c) {
	c->eax = cvt_trunc(c->fa[0]);
	xrc_cdecl_ret(c);
}
const XrcManual xrc_manual_crt_math[] = {
	{0x00cf1ce0u, m_ftol2_sse, "_ftol2_sse"},
	{0x00cf1d16u, m_ftol2, "_ftol2"},
};
const unsigned xrc_manual_crt_math_n = sizeof xrc_manual_crt_math / sizeof xrc_manual_crt_math[0];
const XrcManual xrc_manual_crt_sort[] = {{0, 0, 0}};
const unsigned xrc_manual_crt_sort_n = 0;
/* de8000 (the MSSMIXER section: Miles' CPU check -- pushfd / cpuid / push ds, which the translator does not do): the
 * features it reports: 1 MMX, 4 SSE, 8 SSE2 (2, AMD 3DNow!: no) -- as XIII-2's (AlbaRecomp ovr_alba.c) */
static void XRC_CC m_mss_cpu(XCtx *c) { c->eax = 0xd; xrc_cdecl_ret(c); }
/* the CRT's _CI* math thunks (jmp [IAT]: their x87 arguments are the caller's, xrc.cfg x87_helper): the import itself,
 * run with nothing pushed -- the jump (MSVCR100's _CI*: hle_msvcr100.c, reading c->fa) */
#define THUNK(a, iat) static void XRC_CC m_##a(XCtx *c) { xrc_dispatch(c, M32(0x##iat##u)); }
THUNK(00cf194c, 00de93f8) /* _CIcos */
THUNK(00cf1952, 00de93f4) /* _CIsin */
THUNK(00cf1a0e, 00de9214) /* _CIatan2 */
THUNK(00cf1a14, 00de9218) /* _CIsqrt */
THUNK(00cf1b7a, 00de9230) /* _CIacos */
THUNK(00cf1b80, 00de9238) /* _CIfmod */
THUNK(00cf1d8c, 00de9258) /* _CIatan */
THUNK(00cf1e16, 00de9264) /* _CIexp */
THUNK(00cf1e1c, 00de9270) /* _CItan */
THUNK(00cf1e54, 00de92e4) /* _CIasin */
THUNK(00cf2172, 00de92f4) /* _CIpow */
THUNK(00cf21a0, 00de9340) /* _CIlog10 */
THUNK(00cf21a6, 00de934c) /* _CIlog */
/* ---- the frame pacing (2026-12-02) ----
 * LIGHTNING RETURNS' own limiter, 00ac3040 (thiscall, the pacer at [0511555c]; per frame from 00ab93f0): the GPU
 * flushed (00a96090: an event query waited for), 00a96f20 and 00a933a0, then a wait until the last release
 * ([this + 0x30], QPC) + round([this] / [this + 4]) periods of QPF * 1001 / 60000 (1/59.94 s) -- [this] 59.94, [this + 4]
 * the game's target, set every frame by 00ac2fe0: 29.97 everywhere, so 2 periods, 30 fps -- by polling
 * GetRasterStatus for the vertical blanks (00a96590) or, when 00a96110 says so, by Sleep(1) / Sleep(0) and QPC. The
 * logic's step, 00ac33b0 (thiscall (u32 *out), from 00ab81b0): the release time into the ring [this + 8 + 8 i] (us, i =
 * [this + 0x28], 4 entries), snapped down to whole 1/59.94 s periods ([this + 0x38]: the last), and the step the
 * snapped times' difference in 1/300000 s, rounded to whole 5005s (1/59.94 s) -- the engine is variable-step, as
 * XIII-2's (the same pacer).
 * Here, as XIII-2's (AlbaRecomp ovr_alba.c) and FF13's: the game's 30 is not kept (XRC_GAME_RATE=1 keeps it); the frame
 * rate is the launcher's (lr_rate: 60, 30, or XRC_FPS=N / vsync). When the display's vsync paces the frames (FIFO, one
 * frame queued at most, the window shown, the display within 1 Hz of the rate: lr_vsync_paces) the limiter holds
 * nothing -- the present waits for the vertical blank -- and the game's clock goes by the display's refreshes: each
 * frame's step whole refreshes (5000 at 60 Hz), the rounding's remainder carried. Otherwise a limiter of our own at the
 * rate (the release on time, else at once), the step whole ticks of 1/rate s. XRC_LR_PACER=0: the game's own, as retail. */
static int lr_own = -1;     /* XRC_LR_PACER=0: the game's own limiter and step */
static int lr_fps_mode = -1; /* XRC_FPS: 0 the build's limit (60 / 30), -2 the display's rate, else N */
static int lr_rate(void) {
	extern int xrc_display_hz;
	static unsigned g;
	if (XRC_ENV_CHANGED(g)) lr_fps_mode = -1; /* (the in-game menu, xrc_menu.c, changed XRC_FPS) */
	if (lr_fps_mode == -1) {
		const char *e = xrc_getenv("XRC_FPS");
		int n = e ? atoi(e) : 0;
		lr_fps_mode = 0;
		if (e && (!strcmp(e, "vsync") || !strcmp(e, "max"))) lr_fps_mode = -2;
		else if (n > 61) lr_fps_mode = n > 360 ? 360 : n;
		{ static int said = -3; if (lr_fps_mode != said) xrc_log("xrc: frame rate: %s\n", lr_fps_mode == -2 ? "the display's refresh rate" : lr_fps_mode ? e : xrc_frame_limit() == 30 ? "30" : "60"); said = lr_fps_mode; }
	}
	if (!lr_fps_mode || xrc_frame_limit() != 60) return xrc_frame_limit();
	if (lr_fps_mode == -2) return xrc_display_hz > 61 ? (xrc_display_hz > 360 ? 360 : xrc_display_hz) : 60;
	return lr_fps_mode;
}
/* the game's target ([pacer + 4]): kept only with XRC_GAME_RATE=1 (logged when it changes) */
static int lr_game_rate_kept(float fps, int rate) {
	static int keep = -1;
	static float said = -1.0f;
	if (keep < 0) { const char *e = xrc_getenv("XRC_GAME_RATE"); keep = e && atoi(e) > 0; }
	if (fps != said) { said = fps; xrc_log("xrc: frame rate: the game asks %.2f fps here -- %s %d\n", fps, keep ? "kept (XRC_GAME_RATE=1), not" : "the launcher's rate instead:", rate); }
	return keep;
}
static int vs_on;  /* vsync pacing now (lr_vsync_paces, at each frame) */
static int vs_hz;  /* the display's rate it paces at */
static int vs_off; /* vsync found not pacing (lr_vsync_check): until a new swap chain or the window shown again */
static int lr_vsync_paces(unsigned long long period, int rate) {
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
		else xrc_log("xrc: frame limiter: on, %d fps (%s)\n", rate, why == 1 ? "XRC_VSYNC_PACE=0" : why == 2 ? "a 30 fps limit" :
		             why == 3 ? "no FIFO present with one frame queued at most, or the window not shown" : why == 4 ? "the display not at the frame rate" :
		             why == 5 ? "the game's own rate kept, under the frame rate" : "vsync not pacing the frames");
	}
	vs_on = !why;
	vs_hz = xrc_display_hz;
	return vs_on;
}
static void lr_vsync_check(unsigned long long now, int rate) {
	static unsigned long long win_at, win_n;
	if (!win_at) { win_at = now; win_n = 0; return; }
	win_n++;
	if (now - win_at >= 50000000ull) {
		double fps = (double)win_n * 1e7 / (double)(now - win_at);
		win_at = 0;
		if (fps > (double)rate * 1.1) { xrc_log("xrc: frame limiter: %.0f fps with vsync -- it is not pacing the frames (a driver setting?): the limiter\n", fps); vs_off = 1; }
	}
}
static int lr_pacer_own(void) {
	if (lr_own < 0) {
		const char *e = xrc_getenv("XRC_LR_PACER");
		lr_own = e && e[0] == '0';
		if (lr_own) xrc_log("xrc: frame limiter: the game's own (XRC_LR_PACER=0)\n");
	}
	return lr_own;
}
/* the guest's Sleep (its HLE: the GIL let go meanwhile) */
static void lr_sleep(XCtx *c, u32 ms) { u32 a = ms; xrc_call_guest(c, M32(0x00de90c4u), 1, &a); }
static void XRC_CC m_lr_limit(XCtx *c) {
	static XFn orig;
	static unsigned long long last_rel, unlock_at = 1; /* (unlock_at 1: not read yet; 0: never) */
	static unsigned seen_pf;
	extern unsigned xrc_vk_vsync_frames;
	u32 s = c->ecx;
	int rate;
	unsigned long long period, now;
	float fps;
	if (lr_pacer_own()) {
		if (!orig) orig = xrc_translation_of(0x00ac3040u);
		orig(c);
		return;
	}
	/* (what the original does first, in its vblank path's order: the GPU flushed, then its two per-frame calls) */
	xrc_call_guest(c, 0x00a96090u, 0, 0);
	xrc_call_guest(c, 0x00a96f20u, 0, 0);
	xrc_call_guest(c, 0x00a933a0u, 0, 0);
	if (unlock_at == 1) { const char *e = xrc_tool_env("XRC_UNLOCKED"); unlock_at = e ? xrc_now_us() + (unsigned long long)(atof(e) * 1e6) + 2 : 0; }
	rate = lr_rate();
	period = 10000000ull / (unsigned long long)rate;
	memcpy(&fps, xrc_mem + s + 4, 4);
	if (fps >= 1.0f && fps <= 1000.0f && (unsigned long long)(1e7 / fps) > period && lr_game_rate_kept(fps, rate)) period = (unsigned long long)(1e7 / fps);
	/* XRC_UNLOCKED=secs (tools builds; XRC_BENCH sets it): from secs on, no frame limit at all */
	if (unlock_at && xrc_now_us() >= unlock_at) period = 0;
	now = xrc_qpc();
	/* (vsync pacing: nothing held -- unless nothing was presented since the last frame: loading that draws nothing has
	 * no vsync to pace it, the limiter's period then) */
	if (period && lr_vsync_paces(period, rate) && xrc_vk_vsync_frames != seen_pf) {
		seen_pf = xrc_vk_vsync_frames;
		lr_vsync_check(now, rate);
		period = 0;
	}
	if (period && last_rel) {
		unsigned long long due = last_rel + period;
		while ((now = xrc_qpc()) < due) lr_sleep(c, due - now > 20000ull ? 1u : 0u); /* (Sleep(1) while 2 ms or more are left) */
		last_rel = now > due + period ? now : due; /* (on time: the cadence kept; a late frame: from now) */
	} else last_rel = now;
	M32(s + 0x30) = (u32)now; M32(s + 0x34) = (u32)(now >> 32); /* (the release: QPC, 10 MHz here) */
	xrc_cdecl_ret(c);
}
/* 00ac33b0 (thiscall (u32 *out), ret 4): the ring and [this + 0x38] as the original, the step ours -- the time since the
 * last release in whole ticks (vsync pacing: refreshes of the display; else 1/rate s; 59.94 Hz when the rate is the
 * game's own), the rounding's remainder carried to the next frame (the logic keeps the real time), at least one tick, a
 * hitch not paid back over the frames after */
static void lr_prompts(XCtx *c); /* (the button prompts: below) */
void lr_boost_frame(XCtx *c); /* (ovr_weiss_boost.c: the Boosters, once a frame) */
int lr_boost_speed(void);     /* (... their game speed, hundredths) */
/* the step x the Boosters' game speed (hundredths, 1x..8x by 0.25x): the remainder carried to the next frame */
void lr_boost_note_step(u32 units, u32 asked); /* (ovr_weiss_boost.c: XRC_BOOST_LOG's game-speed lines) */
static u32 lr_boost_step(u32 v) {
	static long long carry;
	int sp = lr_boost_speed();
	long long t;
	u32 r;
	if (sp == 100) { carry = 0; lr_boost_note_step(v, v); return v; }
	t = (long long)v * sp + carry;
	r = (u32)(t / 100);
	carry = t - (long long)r * 100;
	lr_boost_note_step(r, v);
	return r;
}
static void XRC_CC m_lr_step(XCtx *c) {
	static XFn orig;
	static unsigned long long prev_rel;
	static long long carry;
	static u32 last_step = 5005;
	u32 s = c->ecx, out = M32(c->esp + 4), i;
	unsigned long long rel, per = 166833ull; /* (QPF 10 MHz x 1001 / 60000: the game's 1/59.94 s) */
	long long dt, units, tick, total, n;
	{ u32 ra = M32(c->esp); if (ra >= 0x00ab93f0u && ra < 0x00ab9a00u) { lr_prompts(c); lr_boost_frame(c); } } /* (from TickFrame, ab94d3: once a frame) */
	if (lr_pacer_own()) {
		if (!orig) orig = xrc_translation_of(0x00ac33b0u);
		orig(c);
		if (lr_boost_speed() != 100) M32(out) = lr_boost_step(M32(out)); /* (Boosters: the game speed) */
		return;
	}
	rel = (unsigned long long)M32(s + 0x30) | (unsigned long long)M32(s + 0x34) << 32;
	if (rel == prev_rel) { M32(out) = last_step; c->eax = out; xrc_stdcall_ret(c, 1); return; } /* (asked twice for one frame) */
	i = M32(s + 0x28) & 3;
	{ unsigned long long us = rel / 10ull; M32(s + 8 + i * 8) = (u32)us; M32(s + 12 + i * 8) = (u32)(us >> 32); }
	M32(s + 0x28) = (i + 1) & 3;
	{ unsigned long long sn = rel / per * per; M32(s + 0x38) = (u32)sn; M32(s + 0x3c) = (u32)(sn >> 32); }
	dt = prev_rel ? (long long)(rel - prev_rel) : (long long)per;
	prev_rel = rel;
	{
		int r = lr_rate();
		tick = vs_on && vs_hz >= 30 ? (300000 + vs_hz / 2) / vs_hz : r > 0 ? (300000 + r / 2) / r : 5005;
		if (!vs_on && r == 60) tick = 5005; /* (the limiter at 60: the game's own 1/59.94 s ticks) */
	}
	if (dt <= 0 || dt >= 10000000) dt = tick * 10000000 / 300000;
	units = dt * 300000 / 10000000;
	total = units + carry;
	n = (total + tick / 2) / tick;
	if (n < 1) n = 1;
	carry = total - n * tick;
	if (carry > tick) carry = tick;
	if (carry < -tick) carry = -tick;
	last_step = lr_boost_step((u32)(n * tick)); /* (Boosters: x the game speed -- before the whole ms below) */
	{ /* (whole milliseconds -- 300 units -- with the remainder carried, 2026-12-03, WeissRecomp issue #2: the field's world
	   * clock takes each frame's step as whole ms, cut ([[0234f130] + 0x4c]): 5000 or 5005 units (16.67 ms) became 16 ms,
	   * the clock at 0.96 of real time at 60 fps (retail's 30: 0.989). In whole ms nothing is cut: the clock keeps real time;
	   * the step's sum the same. XRC_LR_MS_STEP=0: as before) */
		static int on = -1;
		static long long mcarry;
		if (on < 0) { const char *e = xrc_getenv("XRC_LR_MS_STEP"); on = !(e && *e == '0'); }
		if (on) {
			long long t = (long long)last_step + mcarry, w = t / 300 * 300;
			if (w < 300) w = 300;
			mcarry = t - w;
			last_step = (u32)w;
		}
	}
	{ /* (XRC_STEP_LOG=1: the logic's time against real time, every 600 frames) */
		static int lg = -1; static long long su, sd; static int sn;
		if (lg < 0) lg = xrc_tool_env("XRC_STEP_LOG") != 0;
		if (lg) { su += n * tick; sd += dt; if (++sn == 600) { xrc_log("xrc: frame step: logic %.2f s in %.2f s real (%.1f%%), %s\n", (double)su / 300000.0, (double)sd / 1e7, 100.0 * (double)su / 300000.0 / ((double)sd / 1e7), vs_on ? "vsync clock" : "limiter clock"); su = sd = 0; sn = 0; } }
	}
	M32(out) = last_step;
	c->eax = out;
	xrc_stdcall_ret(c, 1);
}
/* 00744820 (cdecl, the product GUID of a device DirectInput listed): 1 = an XInput controller -- Microsoft's IsXInputDevice
 * sample, which asks WMI for the "IG_" devices. The runtime's controllers (hle_dinput.c pad_enum: the Xbox 360
 * controller's product GUID 028e045e-0000-0000-0000-504944564944, "PIDVID") are XInput ones, read through
 * XInputGetState (xrc_xinput_state); anything else is not (WMI is not there) */
static void XRC_CC m_lr_is_xinput(XCtx *c) {
	u32 g = M32(c->esp + 4);
	c->eax = g && M32(g) == 0x028e045eu && M32(g + 4) == 0 && !memcmp(xrc_mem + g + 8, "\0\0PIDVID", 8);
	xrc_cdecl_ret(c);
}
/* ---- controller vibration (2026-12-03, WeissRecomp issue #2) ----
 * LRFF13.exe never vibrates a controller (it imports XInputGetState and XInputEnable only). The runtime does when
 * Lightning loses HP in battle (hle_dinput.c xrc_vibrate; XRC_VIBRATION=0: none). The battle code's two HP writers:
 *   004dc190 AddHp (thiscall (ecx chara; delta, flag), ret 8)   004dbff0 SetHp (thiscall (ecx chara; hp, flag, flag), ret 0xc)
 * HP as GetHp (004c7860) reads it: [chara + 0x2e8] when byte [chara + 0x285] & 8, else [chara + 0x2e0]. The leader:
 * bit 1 of byte [chara + 0x27d], not an enemy (side: signed bits 8..11 of [chara + 0x29c]; an enemy when (1 << side) &
 * 0xa2). Max HP is computed elsewhere, so the share lost is against the highest HP seen on this leader. A pulse's
 * strength from that share f: 0.3 + 2.1 f (at most 1), 120 + 280 min(1, 3 f) ms; HP reaching 0: full, 400 ms. Heals,
 * revives and regeneration (written directly, 004e0c90) do not vibrate. XRC_VIB_LOG=1 (tools): each pulse */
static int lr_hp_of(u32 ch) { return (int)M32(ch + ((M8(ch + 0x285) & 8) ? 0x2e8u : 0x2e0u)); }
static void lr_hp_seen(u32 ch, int old, int now) {
	static u32 peak_ch;
	static int peak;
	int side = (int)(M32(ch + 0x29c) << 20) >> 28, lead = M8(ch + 0x27d) >> 1 & 1;
	float f, st;
	if (!lead || (side >= 0 && side < 8 && ((1 << side) & 0xa2))) return;
	if (ch != peak_ch) { peak_ch = ch; peak = 0; }
	if (old > peak) peak = old;
	if (now > peak) peak = now;
	if (now >= old) return;
	f = peak > 0 ? (float)(old - now) / (float)peak : 1.0f;
	if (f > 1.0f) f = 1.0f;
	st = 0.3f + 2.1f * f;
	if (st > 1.0f) st = 1.0f;
	if (now <= 0) xrc_vibrate(1.0f, 0.75f, 400);
	else xrc_vibrate(st, st * 0.75f, 120u + (unsigned)(280.0f * (3.0f * f > 1.0f ? 1.0f : 3.0f * f)));
}
static int lr_hp_depth; /* (one writer inside the other: the outer one only -- the game thread's alone) */
int lr_boost_addhp(XCtx *c, u32 ch, int side, int hp); /* (ovr_weiss_boost.c: invincible, one-hit kills -- 1: answered there) */
static void lr_hp_wrap(XCtx *c, u32 addr, XFn *orig) {
	u32 ch = c->ecx;
	int ok = ch >= 0x10000u && ch < XRC_GUEST_SIZE - 0x400u && !lr_hp_depth, old = ok ? lr_hp_of(ch) : 0;
	if (!*orig) *orig = xrc_translation_of(addr);
	if (ok && addr == 0x004dc190u && lr_boost_addhp(c, ch, (int)(M32(ch + 0x29c) << 20) >> 28, old)) return; /* (Boosters: AddHp's delta) */
	lr_hp_depth++;
	(*orig)(c);
	lr_hp_depth--;
	if (ok) lr_hp_seen(ch, old, lr_hp_of(ch));
}
static void XRC_CC m_lr_addhp(XCtx *c) { static XFn o; lr_hp_wrap(c, 0x004dc190u, &o); }
static void XRC_CC m_lr_sethp(XCtx *c) { static XFn o; lr_hp_wrap(c, 0x004dbff0u, &o); }

/* ---- button prompts (2026-12-03, WeissRecomp issue #2) ----
 * LR shows keycaps or controller buttons by one saved flag, not by the device in use: flag 0x1a, bit 26 of [[050f69b0] +
 * 0x2c] (getter 009243a0 -> 0093e9c0; set: keycaps, clear: the controller's button_set01). The game's own way to change it
 * live, the key-assign screen's: SetOption(0x19, v) (007c0110 cdecl; case 0x19 writes flag 0x1a) then Apply(0x19)
 * (007c0330 -> 007a90d0 on the GUI [050f19f4]: the button texture reloaded). XRC_PROMPTS: auto (default; the device of the
 * last new press, hle_dinput.c xrc_input_device), keyboard, controller, game (the saved flag, untouched). Done once a
 * frame from the frame step (inside TickFrame, the game's thread), not while the key-assign screen is open (it forces
 * keycaps at 0080c327 and restores the saved value at 00807c93: seen by SetOption's return addresses) */
static volatile int lr_ks; /* (the key-assign screen open) */
static void XRC_CC m_lr_setopt(XCtx *c) {
	static XFn orig;
	u32 ra = M32(c->esp), id = M32(c->esp + 4);
	if (!orig) orig = xrc_translation_of(0x007c0110u);
	if (id == 0x19) { if (ra == 0x0080c32cu) lr_ks = 1; else if (ra == 0x00807c98u) lr_ks = 0; }
	orig(c);
}
static void lr_prompts(XCtx *c) {
	extern volatile int xrc_input_device;
	static int mode = -2, said = -1;
	static unsigned g;
	u32 db, gui, cur, keys;
	int want;
	if (mode == -2 || XRC_ENV_CHANGED(g)) {
		const char *e = xrc_getenv("XRC_PROMPTS");
		mode = !e || !*e || !strcmp(e, "auto") ? -1 : !strcmp(e, "keyboard") || !strcmp(e, "1") ? 1 : !strcmp(e, "controller") || !strcmp(e, "0") ? 0 : -3;
	}
	if (mode == -3 || lr_ks || !(db = M32(0x050f69b0u)) || db >= XRC_GUEST_SIZE - 0x40u) return;
	want = mode >= 0 ? mode : xrc_input_device == 1 ? 1 : xrc_input_device == 2 ? 0 : -1;
	cur = M32(db + 0x2cu) >> 26 & 1u;
	if (want < 0 || (int)cur == want) return;
	/* (007a90d0's inputs: the GUI, the texture manager [050f1e68], and for the keycaps [[02350974] + 0x690]) */
	gui = M32(0x050f19f4u);
	keys = M32(0x02350974u);
	if (!gui || !M32(0x050f1e68u) || (want && (!keys || keys >= XRC_GUEST_SIZE - 0x700u || !M32(keys + 0x690u)))) return;
	{
		u32 a[2] = {0x19u, (u32)want}, save[4] = {c->eax, c->ecx, c->edx, c->ebx};
		xrc_call_guest(c, 0x007c0110u, 2, a);
		xrc_call_guest(c, 0x007c0330u, 1, a);
		c->eax = save[0]; c->ecx = save[1]; c->edx = save[2]; c->ebx = save[3];
	}
	cur = M32(db + 0x2cu) >> 26 & 1u;
	if (want != said) { said = want; xrc_log("xrc: button prompts: %s (%s)%s\n", want ? "keyboard" : "controller", mode >= 0 ? "the launcher's choice" : "the last device used", (int)cur == want ? "" : " -- the game's flag did not change"); }
}

/* ---- Outerworld, offline (2026-12-03, WeissRecomp issue #2 item 13 -- the reporter's research, checked against LRFF13.exe)
 * The PC game leaves the console's Outerworld out: the main menu (00830830) lists id 19 only while [050f781c] is set (an
 * online / all-open flag the PC build never sets: 00830ba5 clears ebx, the caller's "allowed", tested at 00830bba after
 * 0094e780(19), the menu-open check), and its label key ($f_menu_63, the pointer at 022bdb80 + 19 * 4, read at 00830c9e) has
 * no PC text. Each SNS request page -- SnsLogin 0044ec10, SnsCheckNickname 0045a260, SnsPost 00459940, their updates --
 * has a worker thread that answers at once with an error with no server ("A system error has occurred."); the camera
 * works but its shutter writes nothing. XRC_SNAP_OFFLINE=1 (launcher, F1 menu; live), off by default -- every hook then
 * passes through:
 *  - 0094e780 at 00830bb6 with id 19: reported open, ebx 1, the label pointer a plain "Outerworld": the game's own code
 *    lists it (between Datalog and the shop, as on the console);
 *  - 00486eb0 (`[02351100] == 0`: no network) answers 1 at the three pages' calls (returns 0044ecc1 / 0045a310 /
 *    004599f0): no server request is started (a started one ends in an error even on success);
 *  - each page while it waits (state 1, nothing started): the worker's answer (complete + result) taken as success, result
 *    0, before the page's code reads it; no answer in 600 updates: completed here. The game takes its own success path
 *    (SnsMenu 00454b80; a post: "Information submitted.");
 *  - the SnsMenu ctor's nickname copy (00951770, return 00456845): an empty one reads "Lightning" in the menu's copy only
 *    (the menu ignores every command while it has none, and a new one needs the server); the save is not changed;
 *  - the camera's shutter (SnsCameraMode input 00448030, its +0x90 0 -> 1: the game asked for its snap) -> a PNG of the
 *    3D image without the HUD (vk_d3d9.c photo_snap) in Pictures\LIGHTNING RETURNS Outerworld (xrc_pictures_dir);
 *  - a post's message (subject, title, caption, message: SnsMenu's post window [menu + 0x9c]) as <last photo>.txt.
 * Compose message's text box is the name-box class (hle_user32.c osk_pump). Not handled: likes, reading posts, reports.
 * Offsets: SnsLogin state +0xfc, started +0x108, complete +0xec, result +0xf0; SnsCheckNickname +0xfc / +0x138 / +0xec /
 * +0xf0; SnsPost +0x114 / +0x138 / +0x104 / +0x108 */
static int sn_on(void) {
	static int on = -1;
	static unsigned g;
	if (on < 0 || XRC_ENV_CHANGED(g)) { const char *e = xrc_getenv("XRC_SNAP_OFFLINE"); on = e && *e && *e != '0'; }
	return on;
}
static char sn_last[1024]; /* (the last photo: the post's .txt goes beside it) */
static void sn_photo(void) {
	extern volatile int xrc_photo_pend;
	extern char xrc_photo_path[1024];
	int xrc_pictures_dir(char *p, size_t n, const char *sub);
	char dir[900], p[1024];
	time_t t = time(0);
	struct tm lt;
	FILE *f;
	int k;
	if (xrc_photo_pend) return; /* (the last one not written yet) */
	if (!xrc_pictures_dir(dir, sizeof dir, "LIGHTNING RETURNS Outerworld")) { xrc_log("xrc: Outerworld: no folder for the photo\n"); return; }
#ifdef _WIN32
	localtime_s(&lt, &t);
#define SN_SEP "\\"
#else
	localtime_r(&t, &lt);
#define SN_SEP "/"
#endif
	for (k = 1; k < 100; k++) {
		snprintf(p, sizeof p, "%s" SN_SEP "LR_%04d%02d%02d_%02d%02d%02d%s%.0d.png", dir, lt.tm_year + 1900, lt.tm_mon + 1, lt.tm_mday,
		         lt.tm_hour, lt.tm_min, lt.tm_sec, k > 1 ? "_" : "", k > 1 ? k : 0);
		if (!(f = fopen(p, "rb"))) break;
		fclose(f);
	}
	memcpy(xrc_photo_path, p, sizeof p);
	memcpy(sn_last, p, sizeof p);
	__atomic_store_n(&xrc_photo_pend, 1, __ATOMIC_RELEASE);
	xrc_log("xrc: Outerworld: shutter -> %s\n", p);
}
static u32 sn_menu; /* (the SnsMenu last updated or opened) */
static void sn_post_text(u32 page) {
	static const struct { const char *k; u32 p, o; } fl[] = {{"subject", 0x88, 0x92}, {"title", 0xa4, 0xae}, {"caption", 0xb0, 0xba}, {"message", 0xbc, 0xc6}};
	char path[1100];
	u32 win, i;
	FILE *f;
	if (!sn_last[0]) { xrc_log("xrc: Outerworld: a post without a photo taken in this session: its text not saved\n"); return; }
	if (!sn_menu || M32(sn_menu + 0x150u) != page || (win = M32(sn_menu + 0x9cu)) < 0x10000u || win >= XRC_GUEST_SIZE - 0x100u) {
		xrc_log("xrc: Outerworld: post: the menu's post window not found (menu %08x, page %08x): its text not saved\n", sn_menu, page);
		return;
	}
	snprintf(path, sizeof path, "%.*s.txt", (int)(strlen(sn_last) - 4), sn_last);
	if (!(f = fopen(path, "wb"))) return;
	for (i = 0; i < 4; i++) {
		u32 s = M32(win + fl[i].p) + (u32)(int)(short)M16(win + fl[i].o);
		size_t n = 0;
		if (s >= 0x10000u && s < XRC_GUEST_SIZE - 0x1000u) while (n < 4096 && M8(s + n)) n++;
		if (!n) continue; /* (the composed message is the post's "subject"; the others usually empty) */
		fprintf(f, "%s: ", fl[i].k);
		fwrite(xrc_mem + s, 1, n, f);
		fputc('\n', f);
	}
	fclose(f);
	xrc_log("xrc: Outerworld: post text saved: %s\n", path);
}
static const struct { u32 addr, st, started, done, res; const char *name; } sn_pages[3] = {
	{0x0044ec10u, 0xfcu, 0x108u, 0xecu, 0xf0u, "SnsLogin"},
	{0x0045a260u, 0xfcu, 0x138u, 0xecu, 0xf0u, "SnsCheckNickname"},
	{0x00459940u, 0x114u, 0x138u, 0x104u, 0x108u, "SnsPost"},
};
static void sn_page(XCtx *c, int k) {
	static XFn orig[3];
	static u32 who[3], ticks[3];
	u32 self = c->ecx;
	if (!orig[k]) orig[k] = xrc_translation_of(sn_pages[k].addr);
	if (sn_on() && self >= 0x10000u && self < XRC_GUEST_SIZE - 0x200u && M32(self + sn_pages[k].st) == 1 && !M32(self + sn_pages[k].started)) {
		if (who[k] != self) { who[k] = self; ticks[k] = 0; }
		if (M32(self + sn_pages[k].done) || ++ticks[k] >= 600) {
			xrc_log("xrc: Outerworld: %s done offline (%s %u -> success)\n", sn_pages[k].name, M32(self + sn_pages[k].done) ? "the worker's result" : "no answer, result", M32(self + sn_pages[k].res));
			M32(self + sn_pages[k].res) = 0;
			M32(self + sn_pages[k].done) = 1;
			who[k] = 0;
			if (k == 2) sn_post_text(self);
		}
	}
	orig[k](c);
}
static void XRC_CC m_sn_login(XCtx *c) { sn_page(c, 0); }
static void XRC_CC m_sn_nick(XCtx *c) { sn_page(c, 1); }
static void XRC_CC m_sn_post(XCtx *c) { sn_page(c, 2); }
static void XRC_CC m_sn_menu74(XCtx *c) { static XFn o; if (!o) o = xrc_translation_of(0x00454b80u); sn_menu = c->ecx; o(c); }
static void XRC_CC m_sn_menu79(XCtx *c) { static XFn o; if (!o) o = xrc_translation_of(0x00450480u); sn_menu = c->ecx; o(c); }
/* SnsCameraMode's input (cdecl (event, camera mode)): the shutter -- 00447ec0 sets the mode's +0x90 as it asks for the snap */
static void XRC_CC m_sn_cam(XCtx *c) {
	static XFn o;
	u32 self = M32(c->esp + 8), was = self >= 0x10000u && self < XRC_GUEST_SIZE - 0x100u ? M32(self + 0x90u) : 1;
	if (!o) o = xrc_translation_of(0x00448030u);
	o(c);
	if (!was && M32(self + 0x90u) && sn_on()) sn_photo();
}
static void XRC_CC m_sn_net(XCtx *c) {
	static XFn o;
	u32 ra = M32(c->esp);
	if (!o) o = xrc_translation_of(0x00486eb0u);
	o(c);
	if ((ra == 0x0044ecc1u || ra == 0x0045a310u || ra == 0x004599f0u) && sn_on()) c->eax = 1;
}
static void XRC_CC m_sn_nickcopy(XCtx *c) {
	static XFn o;
	u32 ra = M32(c->esp), buf = M32(c->esp + 4), n = M32(c->esp + 8);
	if (!o) o = xrc_translation_of(0x00951770u);
	o(c);
	if (ra == 0x00456845u && sn_on() && buf >= 0x10000u && buf < XRC_GUEST_SIZE - 0x40u && n > 10 && !M8(buf)) {
		memcpy(xrc_mem + buf, "Lightning", 10);
		xrc_log("xrc: Outerworld: no nickname stored: \"Lightning\" used (the save is not changed)\n");
	}
}
static void XRC_CC m_sn_menuopen(XCtx *c) {
	static XFn o;
	static u32 key0, lbl;
	u32 ra = M32(c->esp), id = M32(c->esp + 4), slot = 0x022bdb80u + 19u * 4u;
	if (!o) o = xrc_translation_of(0x0094e780u);
	o(c);
	if (ra != 0x00830bb6u || id != 19) return;
	if (!key0) key0 = M32(slot);
	if (sn_on()) {
		static int said;
		if (!lbl && (lbl = xrc_alloc(16, 4)) != 0) memcpy(xrc_mem + lbl, "Outerworld", 11);
		if (lbl) M32(slot) = lbl;
		c->eax = 1;
		c->ebx = 1; /* (the caller's "allowed", tested at 00830bba) */
		if (!said++) xrc_log("xrc: Outerworld: listed in the main menu (offline)\n");
	} else if (key0) M32(slot) = key0;
}

/* 00c21520 (cdecl (float x, int taper, int type) -> st0): the sound engine's volume curve (x clamped to 0..1; type 0 / 3
 * linear, 1 x^2, 2 a table taper, 4 a dB law, 5 the table when the sound asks, 6 a parabola -- WeissRecomp issue #2). At its
 * call in 00be8b80 (a track's volume to its XAudio2 voice: return address 00be8bce, esi the track, [track + 8] its sound,
 * byte [sound + 0x11] its bus) the result gets the launcher's category volume (hle_weiss.c xrc_lr_cat_gain): bus 1
 * music, 3 and 14 (VOICE's sub-bus) voices, 0 the master (none), the others sound effects -- the table at 020e40b0: 2 SE
 * with 8-13, 5 ENV with 15-16, 6 FOOT_STEP 17, 7 MENU 18. Every other caller (layout code) the curve as it is. */
extern float xrc_lr_cat_gain[3];
static void XRC_CC m_lr_curve(XCtx *c) {
	static XFn orig;
	u32 ra = M32(c->esp), trk = c->esi, snd;
	if (!orig) orig = xrc_translation_of(0x00c21520u);
	orig(c);
	if (ra != 0x00be8bceu || trk < 0x1000u || trk > XRC_GUEST_SIZE - 0x10u) return;
	snd = M32(trk + 8);
	if (snd >= 0x1000u && snd < XRC_GUEST_SIZE - 0x20u) {
		u32 bus = M8(snd + 0x11);
		int k = bus == 0 ? -1 : bus == 1 ? 0 : bus == 3 || bus == 14 ? 2 : 1;
		if (k >= 0 && xrc_lr_cat_gain[k] != 1.0f) c->st0 *= (double)xrc_lr_cat_gain[k];
	}
}
/* ---- Field of View (XRC_FOV 80..150 %, 100 = the game's own; the launcher's slider, the F1 menu row, F5 / F6 / F7):
 * 00b01f90 (thiscall (mode), ret 4) builds a projection object's matrix; mode 0 a perspective one from its fov y +0x1c,
 * aspect +0x10, near +0x14, far +0x18. The rendering camera's is built every frame by 0066fc90 in a local object
 * ([ebp - 0x1a0], return address 00670620), its fov from the camera's own state (00669560: +0xbc and its data, never
 * the copy below), then the whole object copied into the camera (+0x2c0: fov +0x2dc, matrix +0x2f0): there the fov is
 * scaled in tan space by k before the build and left scaled, so the camera's fov and matrix agree (as XIII-2's
 * SetPerspective gets the scaled one). Not the others: 0066fc90's second ([ebp - 0x250], 0067070d: a fixed 35 degrees
 * every frame, whatever the camera does -- not the view), 00906600 (the title's), 0060adf0 (a camera whose fov stays 0).
 * XRC_FOV_LOG=1: each call site's fov as it changes, and the calls per site, logged (2026-12-11, battle save) */
#define LR_FOV_SITE 0x00670620u
static float lr_fov_k(void) {
	static int seen = -1;
	static unsigned g;
	static float k = 1.0f;
	if (seen < 0 || XRC_ENV_CHANGED(g)) {
		const char *e = xrc_getenv("XRC_FOV");
		int n = e && *e ? atoi(e) : 100;
		if (n < 80 || n > 150) n = 100; /* (0, unset or nonsense: the game's own) */
		k = (float)n / 100.0f;
		seen = 1;
	}
	return k;
}
static float lr_rf(u32 a) { float f; u32 v = M32(a); memcpy(&f, &v, 4); return f; }
static void lr_wf(u32 a, float f) { u32 v; memcpy(&v, &f, 4); M32(a) = v; }
void XRC_CC m_lr_proj(XCtx *c) {
	static XFn orig;
	static int lg = -1;
	u32 p = c->ecx, ra = M32(c->esp), mode = M32(c->esp + 4);
	float k, fov;
	if (!orig) orig = xrc_translation_of(0x00b01f90u);
	if (p < 0x10000u || p > XRC_GUEST_SIZE - 0x40u) { orig(c); return; }
	if (lg < 0) lg = xrc_getenv("XRC_FOV_LOG") != 0;
	if (lg) {
		static u32 sites[16]; static float last[16]; static int ns, nl; int i; float f = lr_rf(p + 0x1c);
		for (i = 0; i < ns && sites[i] != ra; i++) {}
		static unsigned cnt[16], tot; static float cur[16];
		if (i == ns && ns < 16) { sites[ns++] = ra; last[i] = -9.0f; }
		if (i < ns) { cnt[i]++; cur[i] = f; }
		if (++tot % 3600u == 0) { /* (each site's calls since the last line, and its fov now) */
			char b[512]; int o = 0, j;
			for (j = 0; j < ns && o < 440; j++) { o += snprintf(b + o, sizeof b - o, " %08x %u (%.3f)", sites[j], cnt[j], (double)cur[j]); cnt[j] = 0; }
			xrc_log("xrc: fov: calls:%s\n", b);
		}
		if (i < ns && fabsf(f - last[i]) > 0.05f && nl < 64) { /* (each site's fov as it changes: 64 lines at most) */
			last[i] = f; nl++;
			xrc_log("xrc: fov: projection from %08x: mode %u, fov %.4f, aspect %.4f, near %.3f, far %.1f%s\n", ra, mode, (double)f, (double)lr_rf(p + 0x10), (double)lr_rf(p + 0x14), (double)lr_rf(p + 0x18), ra == LR_FOV_SITE && mode == 0 && lr_fov_k() != 1.0f && f >= 0.05f && f <= 3.0f ? " (scaled)" : "");
		}
	}
	k = lr_fov_k();
	fov = lr_rf(p + 0x1c);
	if (k == 1.0f || mode != 0 || ra != LR_FOV_SITE || !(fov >= 0.05f && fov <= 3.0f)) { orig(c); return; }
	lr_wf(p + 0x1c, 2.0f * atanf(tanf(fov * 0.5f) * k));
	orig(c);
	if (lg) { static float said; if (fabsf(fov - said) > 0.05f) { said = fov; xrc_log("xrc: fov: camera fov %.4f -> %.4f (x %.2f): matrix x %.4f, y %.4f\n", (double)fov, (double)lr_rf(p + 0x1c), (double)k, (double)lr_rf(p + 0x30), (double)lr_rf(p + 0x44)); } }
}
void XRC_CC lr_m_world_timer(XCtx *c), lr_m_gil_set(XCtx *c), lr_m_gil_add(XCtx *c), lr_m_ep_set(XCtx *c), lr_m_ep_add(XCtx *c), lr_m_epmax_add(XCtx *c),
	lr_m_param_set(XCtx *c), lr_m_quest_reward(XCtx *c), lr_m_save_party(XCtx *c), lr_m_save_record(XCtx *c); /* (ovr_weiss_boost.c) */
/* 009ddfe0 (thiscall, the script VM's native-method binder: this +0x20 the script's path, arg obj -- its word +2 a
 * method index into this's name list): the (class = the path's base name, method) pair looked up in the game's table of
 * natives at 023193f8 (12-byte entries: two names stored XOR 0xab, the native's address; 1782 of them). The game
 * decodes and compares every entry until one matches, each call: ~65 ms in one startup frame (2026-12-16 LR hitch
 * profile), more at script loads. Here the decoded table is hashed once; the result written as the game does --
 * obj +0xc the native (0: none), obj +0xa bit 2 from the bitset at 0231e790. Its odd paths (a path 512+ long, a native
 * found for an obj without flag 0x100: the game's own error report) left to the game's code. XRC_LR_BIND_CHECK=1
 * (tools): the game's code run after each lookup too, a difference logged */
#define LRB_TAB 0x023193f8u
#define LRB_BITS 0x0231e790u
#define LRB_HN 8192u
static u32 lrb_n, *lrb_h; /* (lrb_h: open addressing, entry index + 1) */
static char (*lrb_dec)[2][128];
static void lrb_decode(u32 g, char *d) { /* (as the game: XOR 0xab, at most 127 characters) */
	int k = 0;
	if (g) for (; k < 127 && M8(g + (u32)k); k++) d[k] = (char)(M8(g + (u32)k) ^ 0xab);
	d[k] = 0;
}
static u32 lrb_hash(const char *a, const char *b) {
	u32 h = 2166136261u;
	for (; *a; a++) h = (h ^ (unsigned char)*a) * 16777619u;
	h = (h ^ 0xffu) * 16777619u;
	for (; *b; b++) h = (h ^ (unsigned char)*b) * 16777619u;
	return h;
}
static int lrb_build(void) {
	u32 n = 0, i, cap = 0;
	while (n < 65536u && M32(LRB_TAB + 12u * n) && M8(M32(LRB_TAB + 12u * n))) n++;
	if (!n || !(lrb_h = (u32 *)calloc(LRB_HN, 4)) || n * 2u > LRB_HN || !(lrb_dec = malloc((size_t)n * sizeof *lrb_dec))) return 0;
	(void)cap;
	for (i = 0; i < n; i++) {
		u32 h;
		lrb_decode(M32(LRB_TAB + 12u * i), lrb_dec[i][0]);
		lrb_decode(M32(LRB_TAB + 12u * i + 4u), lrb_dec[i][1]);
		for (h = lrb_hash(lrb_dec[i][0], lrb_dec[i][1]) & (LRB_HN - 1); lrb_h[h]; h = (h + 1) & (LRB_HN - 1)) {
			u32 j = lrb_h[h] - 1;
			if (!strcmp(lrb_dec[j][0], lrb_dec[i][0]) && !strcmp(lrb_dec[j][1], lrb_dec[i][1])) break; /* (a repeat: the first kept) */
		}
		if (!lrb_h[h]) lrb_h[h] = i + 1;
	}
	lrb_n = n;
	return 1;
}
void XRC_CC m_lr_bind(XCtx *c) {
	static XFn orig;
	static int ok = -1, chk = -1;
	u32 self = c->ecx, obj = M32(c->esp + 4), path, cut = 0, k, mi, ms, found = 0, idx = 0;
	char cls[0x200], meth[128];
	if (!orig) orig = xrc_translation_of(0x009ddfe0u);
	if (ok < 0) ok = lrb_build();
	if (chk < 0) chk = xrc_tool_env("XRC_LR_BIND_CHECK") != 0;
	if (!ok || !self || !obj || !(path = M32(self + 0x20))) { orig(c); return; }
	for (k = 0; M8(path + k); k++) { if (k > 0x10000u) { orig(c); return; } if (M8(path + k) == '/') cut = k + 1; }
	if (cut >= 0x200u || k - cut >= 0x1ffu) { orig(c); return; }
	for (k = 0; M8(path + cut + k); k++) cls[k] = (char)M8(path + cut + k);
	cls[k] = 0;
	/* (the method's name: 009ddfb0 -- this +0x18's 16-byte records, kind 1 a name at +0xc; else the game's default) */
	mi = M16(obj + 2);
	ms = 0x00df4504u;
	if (mi < M16(self + 8) && M8(M32(self + 0x18) + mi * 16u) == 1) ms = M32(M32(self + 0x18) + mi * 16u + 0xcu);
	for (k = 0; k < 127 && M8(ms + k); k++) meth[k] = (char)M8(ms + k);
	if (M8(ms + k)) { orig(c); return; } /* (longer than any decoded name: no match -- the game's own way) */
	meth[k] = 0;
	{
		u32 h;
		for (h = lrb_hash(cls, meth) & (LRB_HN - 1); lrb_h[h]; h = (h + 1) & (LRB_HN - 1)) {
			u32 j = lrb_h[h] - 1;
			if (!strcmp(lrb_dec[j][0], cls) && !strcmp(lrb_dec[j][1], meth)) { found = 1; idx = j; break; }
		}
	}
	if (found && !(M16(obj) & 0x100u)) { orig(c); return; } /* (the game's error report) */
	if (chk) {
		u32 v0 = found ? M32(LRB_TAB + 12u * idx + 8u) : 0u, f0;
		orig(c);
		f0 = found ? ((M32(LRB_BITS + (idx >> 5) * 4u) >> (idx & 31u)) & 1u) : (M16(obj + 0xa) >> 1) & 1u;
		if (M32(obj + 0xc) != v0 || ((M16(obj + 0xa) >> 1) & 1u) != f0) {
			static int said;
			if (said++ < 20) xrc_log("xrc: LR bind check: %s.%s -> %08x (game %08x), flag %u (game %u)\n", cls, meth, v0, M32(obj + 0xc), f0, (M16(obj + 0xa) >> 1) & 1u);
		}
		return;
	}
	if (found) {
		M32(obj + 0xc) = M32(LRB_TAB + 12u * idx + 8u);
		if ((M32(LRB_BITS + (idx >> 5) * 4u) >> (idx & 31u)) & 1u) M16(obj + 0xa) |= 2u;
		else M16(obj + 0xa) &= 0xfffdu;
	} else M32(obj + 0xc) = 0;
	c->eax = 1;
	xrc_cdecl_ret(c);
}
/* 00420e90 (stdcall dst, src, n; 52 callers): src's last 15 characters (all of it when shorter) copied to dst, n bytes in
 * all -- after its end zeros -- and dst[n - 1] = 0 (n 0: dst[-1], as the game). Translated: a byte loop, ~10 ms of one
 * startup frame (2026-12-16 LR hitch profile). eax dst, ecx where src's copy stopped, edx n -- as the game's */
void XRC_CC m_lr_tail15(XCtx *c) {
	u32 dst = M32(c->esp + 4), src = M32(c->esp + 8), n = M32(c->esp + 12), len = 0, k;
	while (M8(src + len)) len++;
	if (len > 15u) src += len - 15u;
	for (k = 0; k < n; k++) {
		u8 b = M8(src);
		M8(dst + k) = b;
		if (b) src++;
	}
	M8(dst + n - 1u) = 0;
	c->eax = dst; c->ecx = src; c->edx = n;
	xrc_stdcall_ret(c, 3);
}
/* 00b07a10 (thiscall: this +4 an array of u32, +8 its count in the low 24 bits; arg *value, arg *found): the first index
 * holding the value (eax; *found 1), or 0 and *found 0. A container's "contains" check -- LR fills a set of up to 6000+
 * entries one by one, each insert scanning it (00b38588): 9 million entries in one frame, ~5 ms of a 22 ms spike at
 * the 2026-12-16 hitch profile's 45 s. Here 8 entries a step (vectorized). ecx / edx as the game's leaves them */
void XRC_CC m_lr_find32(XCtx *c) {
	u32 self = c->ecx, n = M32(self + 8) & 0xffffffu, out = M32(c->esp + 8), arr, v, i = 0;
	if (!n) { M8(out) = 0; c->eax = 0; c->edx = out; xrc_stdcall_ret(c, 2); return; }
	v = M32(M32(c->esp + 4)); /* (read only for a non-empty array, as the game) */
	arr = M32(self + 4);
	{
		const u32 *a = (const u32 *)(XM + arr);
		for (; i + 8 <= n; i += 8) {
			u32 m = (a[i] == v) | (a[i + 1] == v) | (a[i + 2] == v) | (a[i + 3] == v) | (a[i + 4] == v) | (a[i + 5] == v) | (a[i + 6] == v) | (a[i + 7] == v);
			if (m) break;
		}
		for (; i < n && a[i] != v; i++) {}
	}
	if (i < n) { M8(out) = 1; c->eax = i; c->ecx = out; c->edx = n; }
	else { M8(out) = 0; c->eax = 0; c->ecx = arr + n * 4u; c->edx = out; }
	xrc_stdcall_ret(c, 2);
}
const XrcManual xrc_manual_game[] = {
	{0x00cf194cu, m_00cf194c, "_CIcos thunk"},
	{0x00cf1952u, m_00cf1952, "_CIsin thunk"},
	{0x00cf1a0eu, m_00cf1a0e, "_CIatan2 thunk"},
	{0x00cf1a14u, m_00cf1a14, "_CIsqrt thunk"},
	{0x00cf1b7au, m_00cf1b7a, "_CIacos thunk"},
	{0x00cf1b80u, m_00cf1b80, "_CIfmod thunk"},
	{0x00cf1d8cu, m_00cf1d8c, "_CIatan thunk"},
	{0x00cf1e16u, m_00cf1e16, "_CIexp thunk"},
	{0x00cf1e1cu, m_00cf1e1c, "_CItan thunk"},
	{0x00cf1e54u, m_00cf1e54, "_CIasin thunk"},
	{0x00cf2172u, m_00cf2172, "_CIpow thunk"},
	{0x00cf21a0u, m_00cf21a0, "_CIlog10 thunk"},
	{0x00cf21a6u, m_00cf21a6, "_CIlog thunk"},
	{0x00de8000u, m_mss_cpu, "MSS CPU features"},
	{0x00ac3040u, m_lr_limit, "frame limiter (the launcher's rate, vsync pacing)"},
	{0x00744820u, m_lr_is_xinput, "IsXInputDevice (the runtime's controllers are XInput ones)"},
	{0x00ac33b0u, m_lr_step, "frame step (vsync clock / the rate's ticks, remainder carried)"},
	{0x00c21520u, m_lr_curve, "sound volume curve (the category volumes after it, at 00be8b80's call)"},
	{0x004dc190u, m_lr_addhp, "BattleChara::AddHp (vibration when the leader loses HP)"},
	{0x004dbff0u, m_lr_sethp, "BattleChara::SetHp (vibration when the leader loses HP)"},
	{0x007c0110u, m_lr_setopt, "SetOption (the key-assign screen's keycaps flag seen: button prompts)"},
	{0x0044ec10u, m_sn_login, "SnsLogin update (XRC_SNAP_OFFLINE: done offline)"},
	{0x0045a260u, m_sn_nick, "SnsCheckNickname update (XRC_SNAP_OFFLINE: done offline)"},
	{0x00459940u, m_sn_post, "SnsPost update (XRC_SNAP_OFFLINE: done offline, the text beside the photo)"},
	{0x00454b80u, m_sn_menu74, "SnsMenu update (the current menu: the post's text)"},
	{0x00450480u, m_sn_menu79, "SnsMenu open (the current menu: the post's text)"},
	{0x00448030u, m_sn_cam, "SnsCameraMode input (XRC_SNAP_OFFLINE: the shutter saves a PNG)"},
	{0x00486eb0u, m_sn_net, "network check (XRC_SNAP_OFFLINE: 'no network' at the three SNS pages)"},
	{0x00951770u, m_sn_nickcopy, "nickname copy (XRC_SNAP_OFFLINE: an empty one reads Lightning in SnsMenu's copy)"},
	{0x0094e780u, m_sn_menuopen, "menu-open check (XRC_SNAP_OFFLINE: Outerworld listed in the main menu)"},
	/* (the Boosters: ovr_weiss_boost.c) */
	{0x005e3c00u, lr_m_world_timer, "world timer update (Boosters: the time's speed)"},
	{0x009598c0u, lr_m_gil_set, "gil set (Boosters: max gil)"},
	{0x00959960u, lr_m_gil_add, "gil + delta (Boosters: max gil)"},
	{0x0095e0f0u, lr_m_ep_set, "EP set (Boosters: max EP)"},
	{0x0095e120u, lr_m_ep_add, "EP + delta (Boosters: max EP)"},
	{0x00959da0u, lr_m_epmax_add, "max EP + delta (Boosters: quest rewards, max EP)"},
	{0x00969920u, lr_m_param_set, "a record's base parameter set (Boosters: max stats, quest rewards)"},
	{0x007c7350u, lr_m_quest_reward, "a quest's rewards applied (Boosters: quest rewards)"},
	{0x00963bb0u, lr_m_save_party, "party data save writer (Boosters: the real values saved)"},
	{0x00969b00u, lr_m_save_record, "party record save writer (Boosters: the real values saved)"},
	{0x00420e90u, m_lr_tail15, "string tail copy (the last 15 characters, n bytes: a byte loop translated)"},
	{0x009ddfe0u, m_lr_bind, "script native binder (its table hashed once: the game decoded all 1782 names per lookup)"},
	{0x00b07a10u, m_lr_find32, "u32 array search (8 entries a step: a set's contains check, millions of entries a frame in bursts)"},
	{0x00b01f90u, m_lr_proj, "projection build (Field of View: the rendering camera's fov scaled)"},
};
const unsigned xrc_manual_game_n = sizeof xrc_manual_game / sizeof xrc_manual_game[0];
/* (xrc_manual_simd: ovr_simd.c) */
