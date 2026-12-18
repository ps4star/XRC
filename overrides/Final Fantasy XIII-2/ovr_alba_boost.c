/* ovr_alba_boost.c -- XIII-2's Boosters (the launcher's Features & Mods > Boosters: XRC_BOOST=1 in the .cfg). In the
 * game F1-F4 and F8 turn each one on and off (the window's key events take those keys from the game then: vk_d3d9.c
 * boost_key -> xrc_boost_press, taken here once a frame from the frame step, ovr_alba.c m_frame_step), all off at the
 * start; the start and each change show the states at the top left for a few seconds (xrc_osd_show). Each booster is
 * transient: off, the game is as it was. FF13's (overrides/Final Fantasy XIII/ovr_game.c), on XIII-2's engine -- the
 * same Crystal Tools layout moved around:
 *   F1  game speed 1x .. 8x by 0.25x (2026-11-30: a slider in the F1 menu -- xrc_boost_speed, hundredths; before, a 1,
 *       2, 4, 8 cycle): the logic's step (c02660, 1/300000 s units, whole 1/59.94 s ticks) x N (ovr_alba.c spd_step).
 *   F2  invincible party: damage dealt TO the party's side is 0 (FF13's F2 raises the battle stats instead; XIII-2's
 *       parameter recompute is not mapped). Healing, and damage the party deals, are unchanged.
 *   F3  max gil: 999,999,999 (the game's cap) in [[05151f98] + 0x2acc], held there each frame. The real gil is kept
 *       meanwhile (bst_gil_real): what the game adds through 987b70 (gil + delta, clamped; delta < 0 also adds to the
 *       gil-spent total at +0x2ad0) goes to it, what is spent is free; a value set (987b40, the scripts') is it; another
 *       value appearing there (a loaded save: 9942b8) is taken as the real gil. Off: the real gil back.
 *   F4  one-hit kills: damage the party's side deals to the enemies' (4701c0's result, the damage calculation -- 99,999
 *       or 999,999 at most) is 99,999,999: any enemy's HP gone at once (its HP floor, where a scene needs it alive,
 *       still holds).
 *   F8  max CP: every character's CP locked at 999,999 (the cap). The records: [05151f98] + 0x2b070 + n * 0xff8, n <
 *       32 (+0xc90 bit 0: the character is there), CP at +0xca8. Each one's real CP is kept meanwhile (bst_cp_real):
 *       CP earned (98eb60, one character's CP + delta; 98ebc0, the party's) goes to it as the game would add it, CP
 *       spent (98ed10, the Crystarium's) is free; any other value there (a loaded save, a new record) is taken as the
 *       real CP. Off: each one's real CP back.
 * Battle characters (43fb10: a handle -> the character): the side is bits 12..15 of +0x2a8 (FF13: +0x270), 0 and 3 the
 * party's, 1, 5 and 7 the enemies' (43fcf0 / 43fe10).
 * XRC_BOOST_SPEED=N (1..8, by 0.25: 1.25, 2, ..) / _INVINCIBLE=1 / _GIL=1 / _ONE_HIT=1 / _CP=1: the start states (tests; the launcher writes
 * only XRC_BOOST). Tools builds: XRC_BOOST_LOG=1 (each damage result with the sides, gil and CP changes), XRC_BOOST_KEYS=N:M,..
 * (at frame step N the keys of mask M pressed: 1 F1, 2 F2, 4 F3, 8 F4, 16 F8). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xrc_rt.h"

#define G_ROOT 0x05151f98u /* (the game's party data: gil, the character records) */
#define GIL_OFF 0x2acc
#define GIL_MAX 999999999u
#define CP_BASE 0x2b070u
#define CP_STRIDE 0xff8u
#define CP_N 32
#define CP_FLAG 0xc90u
#define CP_OFF 0xca8u
#define CP_MAX 999999u
#define DMG_ONE_HIT 99999999u

static int bst_ready, bst_keys, bst_speed = 100 /* (hundredths) */, bst_inv, bst_gil, bst_one_hit, bst_cp, bst_log;
/* Kaizo (dev / testing, 2026-12-11: XRC_KAIZO_MODE=1, written by a dev launcher while <data>/kaizo has tables --
 * launcher kaizo.odin): as WhiteRecomp's KAIZO MODE, only speed, max gil and max CP; invincible party and one-hit
 * kills stay off */
static int bst_kaizo;
static unsigned bst_nkey, bst_key_at[16], bst_key_mask[16], bst_frame; /* (XRC_BOOST_KEYS, tools builds) */
static u32 bst_gil_real;
static int bst_gil_have;
static u32 bst_cp_real[CP_N];
static unsigned char bst_cp_have[CP_N];

static void bst_read(void) {
	const char *e;
	if (bst_ready) return;
	bst_ready = 1;
	bst_keys = xrc_boost_on();
	e = xrc_getenv("XRC_BOOST_SPEED");
	if (e && *e) { /* (1..8: rounded to a quarter) */
		int v = (int)(atof(e) * 4.0 + 0.5) * 25;
		bst_speed = v < 100 ? 100 : v > 800 ? 800 : v;
		__atomic_store_n(&xrc_boost_speed, bst_speed, __ATOMIC_RELEASE);
	}
	bst_inv = (e = xrc_getenv("XRC_BOOST_INVINCIBLE")) != 0 && e[0] == '1';
	bst_gil = (e = xrc_getenv("XRC_BOOST_GIL")) != 0 && e[0] == '1';
	bst_one_hit = (e = xrc_getenv("XRC_BOOST_ONE_HIT")) != 0 && e[0] == '1';
	bst_cp = (e = xrc_getenv("XRC_BOOST_CP")) != 0 && e[0] == '1';
	bst_kaizo = (e = xrc_getenv("XRC_KAIZO_MODE")) != 0 && e[0] == '1';
	if (bst_kaizo) {
		if (bst_inv || bst_one_hit) xrc_log("xrc: Kaizo: invincible party and one-hit kills stay off\n");
		bst_inv = bst_one_hit = 0;
	}
	bst_log = xrc_tool_env("XRC_BOOST_LOG") != 0;
	if ((e = xrc_tool_env("XRC_BOOST_KEYS")) != 0) /* (N:M,..: at frame N the keys of mask M pressed -- 1 F1, 2 F2, 4 F3, 8 F4, 16 F8: tests without a keyboard) */
		while (*e && bst_nkey < 16) {
			char *end;
			bst_key_at[bst_nkey] = (unsigned)strtoul(e, &end, 10);
			if (*end != ':') break;
			bst_key_mask[bst_nkey++] = (unsigned)strtoul(end + 1, &end, 10);
			e = *end == ',' ? end + 1 : end;
		}
	if (bst_keys || bst_speed > 100 || bst_inv || bst_gil || bst_one_hit || bst_cp)
		xrc_log("xrc: boosters%s: game speed %d%%%s%s%s%s\n", bst_keys ? " (F1-F4, F8)" : "", bst_speed, bst_inv ? ", invincible party" : "",
		        bst_gil ? ", max gil" : "", bst_one_hit ? ", one-hit kills" : "", bst_cp ? ", max CP" : "");
}
static void bst_osd(int ms) {
	static char l[6][40];
	const char *p[6];
	int k;
	snprintf(l[0], sizeof l[0], "BOOSTERS");
	snprintf(l[1], sizeof l[1], "%cF1 SPEED %d.%02dX", bst_speed > 100 ? '+' : '-', bst_speed / 100, bst_speed % 100);
	snprintf(l[2], sizeof l[2], "%cF2 INVINCIBLE %s", bst_inv ? '+' : '-', bst_inv ? "ON" : "OFF");
	snprintf(l[3], sizeof l[3], "%cF3 MAX GIL %s", bst_gil ? '+' : '-', bst_gil ? "ON" : "OFF");
	snprintf(l[4], sizeof l[4], "%cF4 ONE-HIT KILLS %s", bst_one_hit ? '+' : '-', bst_one_hit ? "ON" : "OFF");
	snprintf(l[5], sizeof l[5], "%cF8 MAX CP %s", bst_cp ? '+' : '-', bst_cp ? "ON" : "OFF");
	for (k = 0; k < 6; k++) p[k] = l[k];
	xrc_osd_show(p, 6, ms);
	xrc_log("xrc: boosters: speed %d.%02dx, invincible %s, max gil %s, one-hit kills %s, max CP %s\n", bst_speed / 100, bst_speed % 100, bst_inv ? "on" : "off",
	        bst_gil ? "on" : "off", bst_one_hit ? "on" : "off", bst_cp ? "on" : "off");
}

/* ---- gil */
static u32 gil_at(void) { u32 g = M32(G_ROOT); return g ? g + GIL_OFF : 0; }
static void gil_hold(void) { /* (each frame while on: the real gil kept, the max shown) */
	u32 a = gil_at(), v;
	if (!a) return;
	v = M32(a);
	if (!bst_gil_have || v != GIL_MAX) { if (bst_log) xrc_log("xrc: boost: gil %u taken as the real gil\n", v); bst_gil_real = v; bst_gil_have = 1; } /* (a value the game put there itself: a loaded save) */
	M32(a) = GIL_MAX;
}
static void gil_off(void) {
	u32 a = gil_at();
	if (a && bst_gil_have) M32(a) = bst_gil_real;
	bst_gil_have = 0;
}
/* 987b40 (cdecl: gil = v, clamped to 0..999,999,999) */
void XRC_CC alba_m_gil_set(XCtx *c) {
	static XFn orig;
	u32 a;
	if (!orig) orig = xrc_translation_of(0x00987b40u);
	if (!bst_gil || !(a = gil_at())) { orig(c); return; }
	orig(c);
	bst_gil_real = M32(a); bst_gil_have = 1;
	if (bst_log) xrc_log("xrc: boost: gil set to %u (max gil on)\n", bst_gil_real);
	M32(a) = GIL_MAX;
}
/* 987b70 (cdecl: gil + delta, clamped; delta < 0: the spent total + -delta) */
void XRC_CC alba_m_gil_add(XCtx *c) {
	static XFn orig;
	s32 d = (s32)M32(c->esp + 4);
	u32 a;
	if (!orig) orig = xrc_translation_of(0x00987b70u);
	if (!bst_gil || !(a = gil_at())) { orig(c); return; }
	if (!bst_gil_have) { bst_gil_real = M32(a) == GIL_MAX ? 0 : M32(a); bst_gil_have = 1; }
	if (d > 0) M32(a) = bst_gil_real; /* (earned: added to the real gil, as the game adds it) */
	orig(c);
	if (d > 0) bst_gil_real = M32(a);
	if (bst_log) xrc_log("xrc: boost: gil %+d (%s; real gil %u)\n", d, d > 0 ? "earned" : "spent: free", bst_gil_real);
	M32(a) = GIL_MAX;
}

/* ---- CP */
static u32 cp_rec(int n) { u32 g = M32(G_ROOT); return g ? g + CP_BASE + (u32)n * CP_STRIDE : 0; }
static int cp_there(int n) { u32 r = cp_rec(n); return r && (M8(r + CP_FLAG) & 1); }
static void cp_hold(void) {
	int n;
	for (n = 0; n < CP_N; n++) {
		u32 r;
		if (!cp_there(n)) { bst_cp_have[n] = 0; continue; }
		r = cp_rec(n);
		if (!bst_cp_have[n] || M32(r + CP_OFF) != CP_MAX) { if (bst_log) xrc_log("xrc: boost: CP %u of record %d taken as its real CP\n", M32(r + CP_OFF), n); bst_cp_real[n] = M32(r + CP_OFF); bst_cp_have[n] = 1; }
		M32(r + CP_OFF) = CP_MAX;
	}
}
static void cp_off(void) {
	int n;
	for (n = 0; n < CP_N; n++) {
		if (bst_cp_have[n] && cp_there(n)) M32(cp_rec(n) + CP_OFF) = bst_cp_real[n];
		bst_cp_have[n] = 0;
	}
}
/* CP earned (98eb60: one character's, 98ebc0: the party's): the game's own add on the real values, which are then kept */
static void cp_earn(XCtx *c, XFn orig, const char *what) {
	int n;
	cp_hold(); /* (the records as they are now: real values known) */
	for (n = 0; n < CP_N; n++) if (bst_cp_have[n]) M32(cp_rec(n) + CP_OFF) = bst_cp_real[n];
	orig(c);
	for (n = 0; n < CP_N; n++) if (bst_cp_have[n] && cp_there(n)) {
		u32 r = cp_rec(n);
		if (bst_log && M32(r + CP_OFF) != bst_cp_real[n]) xrc_log("xrc: boost: CP of record %d: %u -> %u (%s)\n", n, bst_cp_real[n], M32(r + CP_OFF), what);
		bst_cp_real[n] = M32(r + CP_OFF);
		M32(r + CP_OFF) = CP_MAX;
	}
}
void XRC_CC alba_m_cp_add(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x0098eb60u);
	if (!bst_cp) { orig(c); return; }
	cp_earn(c, orig, "earned");
}
void XRC_CC alba_m_cp_add_all(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x0098ebc0u);
	if (!bst_cp) { orig(c); return; }
	cp_earn(c, orig, "earned by the party");
}
/* 98ed10 (cdecl: a character's CP - cost, the Crystarium): free while on */
void XRC_CC alba_m_cp_spend(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x0098ed10u);
	if (!bst_cp) { orig(c); return; }
	if (bst_log) xrc_log("xrc: boost: CP spent: %d (free)\n", (s32)M32(c->esp + 8));
	xrc_cdecl_ret(c);
}

/* ---- damage: 4701c0 (thiscall; 4 args, ret 0x10): the damage of one hit to `this` -- the battle character hit (its
 * statuses are looked at there: 440c70, 43fda0); arg 1 the hit's record (+0x6c: the attacker's handle, 0 for some
 * attackers), arg 2 the attack's (+0xfc: the attacker's handle). The boosters go by the side of the one hit.
 * (Guest calls only before the translation runs: after it the caller's return-address slot is free stack, and a call
 * would write over it -- the caller checks it.) */
static int side_bits(u32 ch) { return (int)((s32)(M32(ch + 0x2a8) << 16) >> 28); }
static int side_of(XCtx *c, u32 handle_at) {
	u32 ch, ecx = c->ecx;
	if (!handle_at || !M32(handle_at)) return -1;
	c->ecx = handle_at;
	ch = xrc_call_guest(c, 0x0043fb10u, 0, 0);
	c->ecx = ecx;
	return ch ? side_bits(ch) : -1;
}
static int side_party(int s) { return s == 0 || s == 3; }
static int side_enemy(int s) { return s >= 0 && s < 8 && ((1 << s) & 0xa2); }
void XRC_CC alba_m_damage(XCtx *c) {
	static XFn orig;
	u32 rec = M32(c->esp + 4), oth = M32(c->esp + 8), dmg, self = c->ecx;
	int st = c->ecx ? side_bits(c->ecx) : -1, sa = -2, sb = -2;
	if (!orig) orig = xrc_translation_of(0x004701c0u);
	if (bst_log) { sa = side_of(c, rec ? rec + 0x6c : 0); sb = side_of(c, oth ? oth + 0xfc : 0); }
	orig(c);
	dmg = c->eax;
	if ((s32)dmg <= 0) return;
	if (bst_log) xrc_log("xrc: boost: damage %d to side %d (the record's side %d, the attack's %d)\n", (s32)dmg, st, sa, sb);
	if (bst_one_hit && side_enemy(st)) c->eax = DMG_ONE_HIT;
	if (bst_inv && side_party(st)) c->eax = 0;
	{ /* controller vibration (hle_dinput.c xrc_vibrate, XRC_VIBRATION; 2026-11-30, as XIII's ovr_game.c bst_add_hp): a hit on the
	   * party's side, a pulse on both motors, stronger and longer the bigger its share of the character's max HP (+0x714:
	   * the parameter page's (1, 4), as 455f30 -- HP + delta -- clamps to); a hit on the enemies' (the party's landing), a
	   * light tick on the high motor */
		s32 got = (s32)c->eax, mx = self ? (s32)M32(self + 0x714) : 0;
		if (bst_log && got > 0) xrc_log("xrc: boost: vibration: damage %d to side %d, its HP %d of %d\n", got, st, self ? (s32)M32(self + 0x2d0) : 0, mx);
		if (got > 0 && side_party(st)) {
			float f = mx > 0 ? (float)got / (float)mx : 0.1f;
			if (f > 0.5f) f = 0.5f;
			xrc_vibrate(0.35f + f * 1.3f, 0.2f + f, 120u + (unsigned)(f * 560.0f));
		} else if (got > 0 && side_enemy(st)) xrc_vibrate(0.0f, 0.3f, 60u);
	}
}

/* ---- once a frame (ovr_alba.c m_frame_step, before the step is written): the keys, the held values; the step's
 * multiplier back */
int alba_boost_frame(void) {
	static int shown;
	unsigned k;
	bst_read();
	if (bst_keys && !shown) { shown = 1; bst_osd(6000); }
	k = bst_keys ? __atomic_exchange_n(&xrc_boost_press, 0u, __ATOMIC_ACQ_REL) : 0;
	{ unsigned q; bst_frame++; for (q = 0; q < bst_nkey; q++) if (bst_key_at[q] == bst_frame) k |= bst_key_mask[q]; }
	if (bst_keys) { /* (the F1 menu's slider; tests, XRC_BOOST_KEYS mask 1: + 0.25x) */
		int sp = __atomic_load_n(&xrc_boost_speed, __ATOMIC_ACQUIRE);
		if (k & 1) { sp = sp >= 800 ? 100 : sp + 25; __atomic_store_n(&xrc_boost_speed, sp, __ATOMIC_RELEASE); }
		if (sp != bst_speed) { bst_speed = sp; k |= 1; }
	}
	if (k) {
		if (k & 2) bst_inv = !bst_inv && !bst_kaizo;
		if (k & 4) { bst_gil = !bst_gil; if (!bst_gil) gil_off(); }
		if (k & 8) bst_one_hit = !bst_one_hit && !bst_kaizo;
		if (k & 16) { bst_cp = !bst_cp; if (!bst_cp) cp_off(); }
		bst_osd(3000);
	}
	if (bst_gil) gil_hold();
	if (bst_cp) cp_hold();
	return bst_speed;
}

