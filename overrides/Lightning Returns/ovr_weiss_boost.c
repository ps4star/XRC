/* ovr_weiss_boost.c -- LIGHTNING RETURNS' Boosters (2026-12-09; the launcher's Features & Mods > Boosters: XRC_BOOST=1 in
 * the .cfg). In the game F2-F4 and F8-F10 turn each one on and off, the F1 menu has them too (its rows, and the two
 * sliders: game speed and time); the window's key events take those keys from the game (vk_d3d9.c boost_key ->
 * xrc_boost_press), taken here once a frame from the frame step (ovr_weiss.c m_lr_step, from TickFrame). All off at the
 * start; the start and each change show the states at the top left for a few seconds (xrc_osd_show). Every one is
 * transient: off, the game is as it was -- and a save made while one is on holds the real values (the two save writers
 * below). FF13's set (overrides/Final Fantasy XIII/ovr_game.c) where LIGHTNING RETURNS has the same thing:
 *   F1  game speed 1x .. 8x by 0.25x (the F1 menu's slider: xrc_boost_speed, hundredths): the logic's step (00ac33b0,
 *       1/300000 s) x N, the remainder carried (ovr_weiss.c m_lr_step: lr_boost_step).
 *   F2  max stats: Lightning's Strength, Magic and HP at the game's caps (the database's, read at the start: [024c46f0],
 *       [024c46f4], [024c46ec] -- the quest-reward screen's "room left" uses the same, 00483100). Her base parameters are
 *       the party record's (DatabasePartyManager [050f79d8]; the leader's record + 0x16a70 + (id & 0xff) * 0x1070, id at
 *       [root + 0x9c]: 0095b190 / 0095f830), +0xca4 + 4 * index (1 HP, 3 ATB, 5 Strength, 6 Magic), set by 00969920
 *       (thiscall (index, value): the caps applied, then 009695c0 recomputes the effective ones at +0xe04 with the
 *       equipment). The real values are kept meanwhile: what the game adds (a quest's reward) goes to them, a value the
 *       game sets is them; one that appears otherwise (a loaded save) is taken as real. Off: the real values back.
 *   F3  max gil: 999,999,999 (the game's cap) in [050f79d8] + 0x2844, held each frame; the real gil kept (what 00959960
 *       adds goes to it, spending is free, 009598c0's value is it; another value -- a loaded save -- is taken as real).
 *   F4  one-hit kills: HP lost by an enemy (BattleChara::AddHp 004dc190, delta < 0; the side: bits 8..11 of +0x29c, an
 *       enemy when (1 << side) & 0xa2) is all of it -- the HP floor a scene sets (+0x2ec) still holds.
 *   F8  max EP: the current EP ([root + 0x2880], 0095e0f0 set, 0095e120 add (delta, category)) held at the maximum
 *       ([root + 0x2884]); EP spent is free (as the game's own debug switch, [050e75d4] bit 5, does it in 0095e120), EP
 *       gained goes to the real EP. Off: the real EP back.
 *   F9  quest rewards x1 / x2 / x4 / x8 -- LIGHTNING RETURNS has no EXP or CP: Lightning grows only by the stat bonuses
 *       quests give (007c7350 applies a quest's rewards: HP, ATB, Strength and Magic through 00969920, max EP through
 *       00959da0; the scripts' "add parameter" 009604b0 too). Each of those bonuses x N while it is applied (gil and items
 *       unchanged). What was given stays when it is turned off, as FF13's CP multiplier.
 *   F10 invincible: HP Lightning's side loses in battle (AddHp, delta < 0, not an enemy) is not taken -- as the game's
 *       own debug invulnerability (004cde50: the HP left as it is).
 *   TIME (the F1 menu's slider: xrc_boost_time, hundredths 0 .. 400 by 25): the Doomsday clock's speed. The world timer
 *       (FieldWorldTimerManager, [[024c9d00] + 0x18e74]; its update 005e3c00 thiscall (u32 *step) once a frame from
 *       005cf239, the step whole ms x 300) advances the world time (+0x50, u64, 1/12500 game second: 1.08e9 a day) by
 *       step x the game's own multipliers (+0xc..+0x28); while Chronostasis holds it ([+0x58] u64 left, 0079d1d0 /
 *       005e2fa0) the step counts that down instead. Here the step it gets is x N (the remainder carried) -- and given back
 *       to the caller, whose other managers get the same step after it; never while Chronostasis runs (its duration
 *       stays its own) or while the game fast-forwards to a time it waits for ([root + 0x2870], a rest). 0x: the clock
 *       stands still, nothing of Chronostasis (no ability used, no effect shown).
 * Start states (tests; the launcher writes only XRC_BOOST): XRC_BOOST_SPEED=N (1..8), XRC_BOOST_TIME=N (0..4),
 * XRC_BOOST_STATS / _GIL / _ONE_HIT / _EP / _INVINCIBLE=1, XRC_BOOST_REWARDS=2|4|8. Tools builds: XRC_BOOST_LOG=1 (each
 * change, HP changes in battle, the world clock every 5 s), XRC_BOOST_KEYS=N:M,.. (at frame N the keys of mask M: 1 F1
 * (+0.25x), 2 F2, 4 F3, 8 F4, 16 F8, 32 F9, 64 F10, 128 time +0.25x (4x -> 0x); and test actions: 256 +500 gil (00959960),
 * 512 EP -1 (0095e120), 1024 Strength +10 through the scripts' add (009604b0), 2048 Chronostasis (0079d1d0), 4096 / 8192
 * Strength +10 / max EP +100 as a quest's reward would give them, 16384 a 100 HP hit on Lightning once an enemy has hit her).
 * N: seconds since the game's start. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xrc.h"
#include "xrc_rt.h"

#define G_ROOT 0x050f79d8u /* (DatabasePartyManager: gil, EP, the party's records) */
#define GIL_OFF 0x2844u
#define GIL_MAX 999999999u
#define EP_OFF 0x2880u
#define EPMAX_OFF 0x2884u
#define REC_BASE 0x16a70u
#define REC_STRIDE 0x1070u
#define PAR_OFF 0xca4u
#define ONE_HIT (-0x3fffffff)

static int bst_ready, bst_keys, bst_speed = 100, bst_time = 100, bst_stats, bst_gil, bst_one_hit, bst_ep, bst_rwd = 1, bst_inv, bst_log;
static unsigned bst_nkey, bst_key_at[32], bst_key_mask[32], bst_frame;
/* Kaizo (dev / testing, 2026-12-11: XRC_KAIZO_MODE=1, written by a dev launcher while <data>/kaizo has tables --
 * WeissRecomp launcher kaizo.odin): as WhiteRecomp's KAIZO MODE nothing that gives an edge in battle -- max stats,
 * one-hit kills, invincible, max EP and the quest rewards' multiplier stay off; game speed, max gil and the Doomsday
 * clock's speed stay */
static int bst_kaizo;
static int bst_self;     /* (our own calls into the wrapped setters: passed through) */
static int bst_saving;   /* (a save being written: the real values in place, nothing held) */
static int bst_quest;    /* (a quest's rewards being applied: 007c7350) */
static u32 bst_gil_real; static int bst_gil_have;
static u32 bst_ep_real; static int bst_ep_have;
static const int st_idx[3] = {1, 5, 6};             /* HP, Strength, Magic */
static const u32 st_cap[3] = {0x024c46ecu, 0x024c46f0u, 0x024c46f4u};
static const char *const st_name[3] = {"HP", "Strength", "Magic"};
static u32 st_real[3], st_rec; static int st_have[3];

static u32 root(void) { u32 r = M32(G_ROOT); return r >= 0x10000u && r < XRC_GUEST_SIZE - 0x20000u ? r : 0; }
/* the leader's record (0095b190: the party's entry [root + 0x1840] -- only 0 there -- + 0x38, its id at + 0x64; 0095f830) */
static u32 leader_rec(void) {
	u32 r = root(), id, rec;
	if (!r || M32(r + 0x1840u) != 0) return 0;
	id = M32(r + 0x9cu);
	if (id == 0xffffffffu || (id & 0xff00u)) return 0;
	rec = r + REC_BASE + (id & 0xffu) * REC_STRIDE;
	if (rec + REC_STRIDE >= XRC_GUEST_SIZE || M32(rec + 0xc70u) != id || !(M8(rec + 0xc84u) & 1)) return 0;
	return rec;
}
static void bst_read(void) {
	const char *e;
	if (bst_ready) return;
	bst_ready = 1;
	bst_keys = xrc_boost_on();
	if ((e = xrc_getenv("XRC_BOOST_SPEED")) && *e) {
		int v = (int)(atof(e) * 4.0 + 0.5) * 25;
		bst_speed = v < 100 ? 100 : v > 800 ? 800 : v;
		__atomic_store_n(&xrc_boost_speed, bst_speed, __ATOMIC_RELEASE);
	}
	if ((e = xrc_getenv("XRC_BOOST_TIME")) && *e) {
		int v = (int)(atof(e) * 4.0 + 0.5) * 25;
		bst_time = v < 0 ? 0 : v > 400 ? 400 : v;
		__atomic_store_n(&xrc_boost_time, bst_time, __ATOMIC_RELEASE);
	}
	bst_stats = (e = xrc_getenv("XRC_BOOST_STATS")) != 0 && e[0] == '1';
	bst_gil = (e = xrc_getenv("XRC_BOOST_GIL")) != 0 && e[0] == '1';
	bst_one_hit = (e = xrc_getenv("XRC_BOOST_ONE_HIT")) != 0 && e[0] == '1';
	bst_ep = (e = xrc_getenv("XRC_BOOST_EP")) != 0 && e[0] == '1';
	bst_inv = (e = xrc_getenv("XRC_BOOST_INVINCIBLE")) != 0 && e[0] == '1';
	if ((e = xrc_getenv("XRC_BOOST_REWARDS")) != 0) { int n = atoi(e); bst_rwd = n >= 8 ? 8 : n >= 4 ? 4 : n >= 2 ? 2 : 1; }
	bst_kaizo = (e = xrc_getenv("XRC_KAIZO_MODE")) != 0 && e[0] == '1';
	if (bst_kaizo) {
		if (bst_stats || bst_one_hit || bst_ep || bst_inv || bst_rwd > 1) xrc_log("xrc: Kaizo: max stats, one-hit kills, max EP, invincible and quest reward boosts stay off\n");
		bst_stats = bst_one_hit = bst_ep = bst_inv = 0; bst_rwd = 1;
	}
	bst_log = xrc_tool_env("XRC_BOOST_LOG") != 0;
	if ((e = xrc_tool_env("XRC_BOOST_KEYS")) != 0)
		while (*e && bst_nkey < 32) {
			char *end;
			bst_key_at[bst_nkey] = (unsigned)strtoul(e, &end, 10);
			if (*end != ':') break;
			bst_key_mask[bst_nkey++] = (unsigned)strtoul(end + 1, &end, 10);
			e = *end == ',' ? end + 1 : end;
		}
	if (bst_keys || bst_speed != 100 || bst_time != 100 || bst_stats || bst_gil || bst_one_hit || bst_ep || bst_inv || bst_rwd > 1)
		xrc_log("xrc: boosters%s: game speed %d%%, time %d%%%s%s%s%s%s, quest rewards x%d\n", bst_keys ? " (F2-F4, F8-F10, the F1 menu)" : "", bst_speed, bst_time,
		        bst_stats ? ", max stats" : "", bst_gil ? ", max gil" : "", bst_one_hit ? ", one-hit kills" : "", bst_ep ? ", max EP" : "", bst_inv ? ", invincible" : "", bst_rwd);
}
static void bst_osd(int ms) {
	char l[9][32];
	const char *p[9];
	int k;
	snprintf(l[0], sizeof l[0], "BOOSTERS");
	snprintf(l[1], sizeof l[1], "%cSPEED %d.%02dX", bst_speed > 100 ? '+' : '-', bst_speed / 100, bst_speed % 100);
	snprintf(l[2], sizeof l[2], "%cMAX STATS %s", bst_stats ? '+' : '-', bst_stats ? "ON" : "OFF");
	snprintf(l[3], sizeof l[3], "%cMAX GIL %s", bst_gil ? '+' : '-', bst_gil ? "ON" : "OFF");
	snprintf(l[4], sizeof l[4], "%cONE-HIT KILLS %s", bst_one_hit ? '+' : '-', bst_one_hit ? "ON" : "OFF");
	snprintf(l[5], sizeof l[5], "%cMAX EP %s", bst_ep ? '+' : '-', bst_ep ? "ON" : "OFF");
	snprintf(l[6], sizeof l[6], "%cQUEST REWARDS %dX", bst_rwd > 1 ? '+' : '-', bst_rwd);
	snprintf(l[7], sizeof l[7], "%cINVINCIBLE %s", bst_inv ? '+' : '-', bst_inv ? "ON" : "OFF");
	snprintf(l[8], sizeof l[8], "%cTIME %d.%02dX", bst_time != 100 ? '+' : '-', bst_time / 100, bst_time % 100);
	for (k = 0; k < 9; k++) p[k] = l[k];
	xrc_osd_show(p, 9, ms);
	xrc_log("xrc: boosters (frame %u): speed %d.%02dx, max stats %s, max gil %s, one-hit kills %s, max EP %s, quest rewards x%d, invincible %s, time %d.%02dx\n",
	        bst_frame, bst_speed / 100, bst_speed % 100, bst_stats ? "on" : "off", bst_gil ? "on" : "off", bst_one_hit ? "on" : "off", bst_ep ? "on" : "off", bst_rwd,
	        bst_inv ? "on" : "off", bst_time / 100, bst_time % 100);
}

/* ---- gil (as XIII-2's: ovr_alba_boost.c) */
static u32 gil_at(void) { u32 r = root(); return r ? r + GIL_OFF : 0; }
static void gil_hold(void) {
	u32 a = gil_at(), v;
	if (!a) return;
	v = M32(a);
	if (!bst_gil_have || v != GIL_MAX) { if (bst_log) xrc_log("xrc: boost: gil %u taken as the real gil\n", v); bst_gil_real = v; bst_gil_have = 1; }
	M32(a) = GIL_MAX;
}
static void gil_off(void) {
	u32 a = gil_at();
	if (a && bst_gil_have) { M32(a) = bst_gil_real; if (bst_log) xrc_log("xrc: boost: gil back to %u\n", bst_gil_real); }
	bst_gil_have = 0;
}
/* 009598c0 (cdecl: gil = v, clamped to 0..999,999,999) */
void XRC_CC lr_m_gil_set(XCtx *c) {
	static XFn orig;
	u32 a;
	if (!orig) orig = xrc_translation_of(0x009598c0u);
	if (!bst_gil || bst_saving || !(a = gil_at())) { orig(c); return; }
	orig(c);
	bst_gil_real = M32(a); bst_gil_have = 1;
	if (bst_log) xrc_log("xrc: boost: gil set to %u (max gil on)\n", bst_gil_real);
	M32(a) = GIL_MAX;
}
/* 00959960 (cdecl: gil + delta, clamped; delta < 0: the spent total [root + 0x2848] + -delta, else the earned total +0x12a48) */
void XRC_CC lr_m_gil_add(XCtx *c) {
	static XFn orig;
	s32 d = (s32)M32(c->esp + 4);
	u32 a;
	if (!orig) orig = xrc_translation_of(0x00959960u);
	if (!bst_gil || bst_saving || !(a = gil_at())) { orig(c); return; }
	if (!bst_gil_have) { bst_gil_real = M32(a) == GIL_MAX ? 0 : M32(a); bst_gil_have = 1; }
	if (d > 0) M32(a) = bst_gil_real; /* (earned: added to the real gil, as the game adds it) */
	orig(c);
	if (d > 0) bst_gil_real = M32(a);
	if (bst_log) xrc_log("xrc: boost: gil %+d (%s; real gil %u)\n", d, d > 0 ? "earned" : "spent: free", bst_gil_real);
	M32(a) = GIL_MAX;
}

/* ---- EP */
static void ep_hold(void) {
	u32 r = root(), v, mx;
	if (!r) return;
	v = M32(r + EP_OFF); mx = M32(r + EPMAX_OFF);
	if ((s32)mx <= 0) return;
	if (!bst_ep_have || v != mx) { if (bst_log && v != mx) xrc_log("xrc: boost: EP %u of %u taken as the real EP\n", v, mx); bst_ep_real = v; bst_ep_have = 1; }
	M32(r + EP_OFF) = mx;
}
static void ep_off(void) {
	u32 r = root();
	if (r && bst_ep_have) {
		u32 mx = M32(r + EPMAX_OFF);
		M32(r + EP_OFF) = bst_ep_real > mx ? mx : bst_ep_real;
		if (bst_log) xrc_log("xrc: boost: EP back to %u of %u\n", M32(r + EP_OFF), mx);
	}
	bst_ep_have = 0;
}
/* 0095e0f0 (cdecl: EP = v, at most the max) */
void XRC_CC lr_m_ep_set(XCtx *c) {
	static XFn orig;
	u32 r;
	if (!orig) orig = xrc_translation_of(0x0095e0f0u);
	if (!bst_ep || bst_saving || !(r = root())) { orig(c); return; }
	orig(c);
	bst_ep_real = M32(r + EP_OFF); bst_ep_have = 1;
	if (bst_log) xrc_log("xrc: boost: EP set to %u (max EP on)\n", bst_ep_real);
	M32(r + EP_OFF) = M32(r + EPMAX_OFF);
}
/* 0095e120 (cdecl (delta, category): EP + delta, 0..max; a use (delta < 0, category < 6) counted in [root + 0x10550 + 4 cat]) */
void XRC_CC lr_m_ep_add(XCtx *c) {
	static XFn orig;
	s32 d = (s32)M32(c->esp + 4);
	u32 r;
	if (!orig) orig = xrc_translation_of(0x0095e120u);
	if (!bst_ep || bst_saving || !(r = root())) { orig(c); return; }
	if (d < 0) { if (bst_log) xrc_log("xrc: boost: EP %d (spent: free)\n", d); xrc_cdecl_ret(c); return; }
	if (!bst_ep_have) { bst_ep_real = M32(r + EP_OFF); bst_ep_have = 1; }
	M32(r + EP_OFF) = bst_ep_real;
	orig(c);
	bst_ep_real = M32(r + EP_OFF);
	if (bst_log) xrc_log("xrc: boost: EP %+d (gained; real EP %u)\n", d, bst_ep_real);
	M32(r + EP_OFF) = M32(r + EPMAX_OFF);
}
/* 00959da0 (cdecl: max EP + delta, clamped; the EP at most the new max): a quest's reward -- x N (F9) */
void XRC_CC lr_m_epmax_add(XCtx *c) {
	static XFn orig;
	s32 d = (s32)M32(c->esp + 4);
	if (!orig) orig = xrc_translation_of(0x00959da0u);
	if (bst_quest && bst_rwd > 1 && d > 0) {
		M32(c->esp + 4) = (u32)(d * bst_rwd);
		if (bst_log) xrc_log("xrc: boost: quest reward: max EP %+d x %d\n", d, bst_rwd);
	}
	orig(c);
	if (bst_ep && root()) M32(root() + EP_OFF) = M32(root() + EPMAX_OFF);
}

/* ---- stats */
static void st_set(XCtx *c, u32 rec, int idx, u32 v) { /* (00969920, thiscall: the caps, then the effective ones recomputed) */
	u32 a[2] = {(u32)idx, v}, save[4] = {c->eax, c->ecx, c->edx, c->ebx};
	bst_self++;
	c->ecx = rec;
	xrc_call_guest(c, 0x00969920u, 2, a);
	bst_self--;
	c->eax = save[0]; c->ecx = save[1]; c->edx = save[2]; c->ebx = save[3];
}
static void st_hold(XCtx *c) {
	u32 rec = leader_rec();
	int k;
	if (!rec) return;
	if (rec != st_rec) { st_rec = rec; st_have[0] = st_have[1] = st_have[2] = 0; }
	for (k = 0; k < 3; k++) {
		u32 cap = M32(st_cap[k]), v = M32(rec + PAR_OFF + 4u * (u32)st_idx[k]);
		if ((s32)cap <= 0) continue;
		if (!st_have[k] || v != cap) {
			if (bst_log && v != cap) xrc_log("xrc: boost: %s %u taken as the real value (cap %u)\n", st_name[k], v, cap);
			st_real[k] = v; st_have[k] = 1;
		}
		if (v != cap) st_set(c, rec, st_idx[k], cap);
	}
}
static void st_off(XCtx *c) {
	u32 rec = leader_rec();
	int k;
	if (rec && rec == st_rec)
		for (k = 0; k < 3; k++) if (st_have[k]) {
			st_set(c, rec, st_idx[k], st_real[k]);
			if (bst_log) xrc_log("xrc: boost: %s back to %u (now %u)\n", st_name[k], st_real[k], M32(rec + PAR_OFF + 4u * (u32)st_idx[k]));
		}
	st_have[0] = st_have[1] = st_have[2] = 0;
}
static int st_slot(int idx) { return idx == 1 ? 0 : idx == 5 ? 1 : idx == 6 ? 2 : -1; }
/* 00969920 (thiscall (index, value), ret 8): a base parameter of a record set. Return addresses: 009604a5 the setter
 * 00960470 (a quest's rewards -- get + bonus, set -- and the scripts' "set"), 009604ec the scripts' "add" (009604b0),
 * 0096a755 the record made from the database (a new game) */
void XRC_CC lr_m_param_set(XCtx *c) {
	static XFn orig;
	u32 rec = c->ecx, ra = M32(c->esp), idx = M32(c->esp + 4), v = M32(c->esp + 8), cur;
	int add, k;
	if (!orig) orig = xrc_translation_of(0x00969920u);
	if (bst_self || bst_saving || idx >= 0x46u || rec != leader_rec() || !rec) { orig(c); return; }
	cur = M32(rec + PAR_OFF + 4u * idx);
	add = bst_quest || ra == 0x009604ecu; /* (a bonus on top of what the game read -- the cap while max stats is on) */
	if (add && bst_rwd > 1 && (s32)v > (s32)cur && (idx == 1 || idx == 3 || idx == 5 || idx == 6)) {
		s64 nv = (s64)(s32)cur + (s64)((s32)v - (s32)cur) * bst_rwd;
		if (bst_log) xrc_log("xrc: boost: quest reward: parameter %u %+d x %d\n", idx, (s32)v - (s32)cur, bst_rwd);
		v = (u32)(nv > 0x3fffffff ? 0x3fffffff : nv);
		M32(c->esp + 8) = v;
	}
	if (bst_stats && (k = st_slot((int)idx)) >= 0 && st_have[k] && rec == st_rec) {
		u32 cap = M32(st_cap[k]);
		if (ra == 0x0096a755u || !add) st_real[k] = v; /* (set: the value is the real one) */
		else st_real[k] = (u32)((s32)st_real[k] + ((s32)v - (s32)cur)); /* (added: the bonus to the real one) */
		if ((s32)st_real[k] > (s32)cap) st_real[k] = cap;
		if ((s32)st_real[k] < 0) st_real[k] = 0;
		if (bst_log) xrc_log("xrc: boost: %s %u -> real %u (max stats on: held at %u)\n", st_name[k], cur, st_real[k], cap);
		M32(c->esp + 8) = cap;
	}
	orig(c);
}
/* 007c7350 (cdecl (quest, kind)): a quest's rewards applied -- its stat bonuses x N while it runs (F9) */
void XRC_CC lr_m_quest_reward(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x007c7350u);
	if (bst_log) xrc_log("xrc: boost: quest rewards (%08x, kind %u)%s\n", M32(c->esp + 4), M32(c->esp + 8), bst_rwd > 1 ? " -- stat bonuses multiplied" : "");
	bst_quest++;
	orig(c);
	bst_quest--;
}

/* ---- the two save writers: the real values in what is written (the database's Write methods, virtual: 00963bb0 the
 * party manager -- gil, EP --, 00969b00 a record -- its base parameters, big-endian), the held ones back after */
static void save_real(u32 rec, int put) {
	u32 r = root();
	int k;
	if (!rec) {
		if (r && bst_gil && bst_gil_have) M32(r + GIL_OFF) = put ? bst_gil_real : GIL_MAX;
		if (r && bst_ep && bst_ep_have) M32(r + EP_OFF) = put ? (bst_ep_real > M32(r + EPMAX_OFF) ? M32(r + EPMAX_OFF) : bst_ep_real) : M32(r + EPMAX_OFF);
		return;
	}
	if (bst_stats && rec == st_rec && rec == leader_rec())
		for (k = 0; k < 3; k++) if (st_have[k]) M32(rec + PAR_OFF + 4u * (u32)st_idx[k]) = put ? st_real[k] : M32(st_cap[k]);
}
static void save_wrap(XCtx *c, u32 addr, XFn *orig, int is_rec) {
	u32 self = c->ecx;
	int any = bst_gil || bst_ep || bst_stats;
	if (!*orig) *orig = xrc_translation_of(addr);
	if (!any) { (*orig)(c); return; }
	bst_saving++;
	save_real(is_rec ? self : 0, 1);
	if (bst_log) xrc_log("xrc: boost: save: %s written with the real values\n", is_rec ? "a party record" : "the party data");
	(*orig)(c);
	save_real(is_rec ? self : 0, 0);
	bst_saving--;
}
void XRC_CC lr_m_save_party(XCtx *c) { static XFn o; save_wrap(c, 0x00963bb0u, &o, 0); }
void XRC_CC lr_m_save_record(XCtx *c) { static XFn o; save_wrap(c, 0x00969b00u, &o, 1); }

/* ---- battle HP (ovr_weiss.c lr_hp_wrap, AddHp 004dc190 thiscall (delta, flag), ret 8): 1 = the call is answered here
 * (invincible: no HP lost, as the game's debug invulnerability), else the delta maybe changed (one-hit kills) */
static u32 bst_pc_ch, bst_pc_flag; /* (tests: Lightning's battle character, as an enemy's hit last named it) */
int lr_boost_addhp(XCtx *c, u32 ch, int side, int hp) {
	s32 d = (s32)M32(c->esp + 4);
	int enemy = side >= 0 && side < 8 && ((1 << side) & 0xa2);
	if (!enemy && d < 0 && bst_nkey) { bst_pc_ch = ch; bst_pc_flag = M32(c->esp + 8); }
	if (bst_log && d) xrc_log("xrc: boost: HP %+d to side %d (HP %d; from %08x; frame %u)%s\n", d, side, hp, M32(c->esp), bst_frame,
	                          d < 0 && bst_inv && !enemy ? " -- invincible: not taken" : d < 0 && bst_one_hit && enemy ? " -- one-hit kill" : "");
	if (d >= 0) return 0;
	if (bst_inv && !enemy) { c->eax = 0; xrc_stdcall_ret(c, 2); return 1; }
	if (bst_one_hit && enemy && d > ONE_HIT) M32(c->esp + 4) = (u32)ONE_HIT;
	(void)ch;
	return 0;
}

/* ---- the world clock (005e3c00) */
int xrc_lr_world_time(u32 *day, u32 *hour, u32 *min, u32 *sec); /* (below: the clock now, for logs) */
static u32 wt_self;
static u32 wt_mgr(void) { u32 f = M32(0x024c9d00u), m; if (!f || f >= XRC_GUEST_SIZE - 0x19000u) return 0; m = M32(f + 0x18e74u); return m >= 0x10000u && m < XRC_GUEST_SIZE - 0x200u ? m : 0; }
static u64 wt_now(u32 m) { return (u64)M32(m + 0x50u) | (u64)M32(m + 0x54u) << 32; }
int xrc_lr_world_time(u32 *day, u32 *hour, u32 *min, u32 *sec) {
	u32 m = wt_mgr();
	u64 t, s;
	if (!m) return 0;
	t = wt_now(m);
	s = t / 12500u; /* (game seconds) */
	*day = (u32)(s / 86400u); *hour = (u32)(s / 3600u % 24u); *min = (u32)(s / 60u % 60u); *sec = (u32)(s % 60u);
	return 1;
}
void XRC_CC lr_m_world_timer(XCtx *c) {
	static XFn orig;
	static s64 carry;
	u32 self = c->ecx, p = M32(c->esp + 4), old = 0, r = root();
	int scaled = 0, t = __atomic_load_n(&xrc_boost_time, __ATOMIC_ACQUIRE);
	if (!orig) orig = xrc_translation_of(0x005e3c00u);
	wt_self = self;
	if (t != 100 && p >= 0x10000u && p < XRC_GUEST_SIZE - 4u && self >= 0x10000u && self < XRC_GUEST_SIZE - 0x200u) {
		u64 stop = (u64)M32(self + 0x58u) | (u64)M32(self + 0x5cu) << 32, want = r ? (u64)M32(r + 0x2870u) | (u64)M32(r + 0x2874u) << 32 : 0;
		if (!stop && !(want && want > wt_now(self))) {
			s64 v;
			old = M32(p);
			v = (s64)(s32)old * t + carry;
			M32(p) = (u32)(s32)(v / 100);
			carry = v - (v / 100) * 100;
			scaled = 1;
		}
	}
	{ /* (tools test, XRC_BOOST_TEST_CLOCK=1: the clock's two scenario stops ([root + 0x269c], [+0x26a8]: the prologue's
	   * cutscenes) lifted for the call -- the only saves at hand are the prologue's, where the clock never runs) */
		static int tc = -1;
		u32 s1 = 0, s2 = 0;
		if (tc < 0) tc = xrc_tool_env("XRC_BOOST_TEST_CLOCK") != 0;
		u32 s3 = 0, s4 = 0, fm = M32(0x024c9b38u);
		if (tc && r) {
			s1 = M32(r + 0x269cu); s2 = M32(r + 0x26a8u); s3 = M32(self + 0x18u); M32(r + 0x269cu) = 0; M32(r + 0x26a8u) = 0; M32(self + 0x18u) = 1;
			if (fm) { s4 = M32(fm + 0x14cu); if ((s32)s4 < 1) M32(fm + 0x14cu) = 1; }
		}
		orig(c);
		if (tc && r) { M32(r + 0x269cu) = s1; M32(r + 0x26a8u) = s2; M32(self + 0x18u) = s3; if (fm && (s32)s4 < 1) M32(fm + 0x14cu) = s4; }
	}
	if (scaled) M32(p) = old; /* (the caller's other managers get the step it had) */
	if (bst_log) { /* (the clock every 300 updates, with the real time between) */
		static unsigned n;
		static u64 t0, w0;
		static u32 who;
		u64 now = wt_now(self), q = xrc_qpc();
		static unsigned others, run;
		if (!who) who = self;
		if (who != self) {
			if (!others++) xrc_log("xrc: boost: another world timer %08x (logged: %08x)\n", self, who);
			if (++run >= 120) { xrc_log("xrc: boost: world timer now %08x\n", self); who = self; n = 0; run = 0; }
		} else run = 0;
		if (who == self && (!n || now < w0)) { t0 = q; w0 = now; }
		if (who == self && ++n % 300u == 0) {
			u64 s = now / 12500u;
			double real = (double)(q - t0) / 1e7, game = (double)(now - w0) / 12500.0;
			u64 stop = (u64)M32(self + 0x58u) | (u64)M32(self + 0x5cu) << 32;
			xrc_log("xrc: boost: world clock day %u %02u:%02u:%02u -- %.1f game s in %.2f s real (%.2f per s), time %d.%02dx%s [timer %08x flags %x factors %d %d %d %d %d %d %d %d]\n", (u32)(s / 86400u),
			        (u32)(s / 3600u % 24u), (u32)(s / 60u % 60u), (u32)(s % 60u), game, real, real > 0 ? game / real : 0.0, t / 100, t % 100,
			        stop ? " (Chronostasis)" : "", self, M32(self + 8), (s32)M32(self + 0xc), (s32)M32(self + 0x10), (s32)M32(self + 0x14), (s32)M32(self + 0x18),
			        (s32)M32(self + 0x1c), (s32)M32(self + 0x20), (s32)M32(self + 0x24), (s32)M32(self + 0x28));
			if (r) xrc_log("xrc: boost: (clock stops: [root+269c] %x [+26a4] %x [+26a8] %x; frame %u)\n", M32(r + 0x269cu), M32(r + 0x26a4u), M32(r + 0x26a8u), bst_frame);
			t0 = q; w0 = now;
		}
	}
}

/* ---- once a frame (ovr_weiss.c m_lr_step, from TickFrame, before the step is made): the keys, the held values */
static void bst_test_actions(XCtx *c, unsigned k) {
	u32 save[4] = {c->eax, c->ecx, c->edx, c->ebx}, a[3];
	if (k & 256) { a[0] = 500; xrc_call_guest(c, 0x00959960u, 1, a); xrc_log("xrc: boost: test: +500 gil\n"); }
	if (k & 512) { a[0] = (u32)-1; a[1] = 0; xrc_call_guest(c, 0x0095e120u, 2, a); xrc_log("xrc: boost: test: EP -1\n"); }
	if (k & 1024) { u32 r = root(); if (r) { a[0] = M32(r + 0x9cu); a[1] = 5; a[2] = 10; xrc_call_guest(c, 0x009604b0u, 3, a); xrc_log("xrc: boost: test: Strength +10 (scripts' add)\n"); } }
	if (k & 2048) { xrc_call_guest(c, 0x0079d1d0u, 0, 0); xrc_log("xrc: boost: test: Chronostasis\n"); }
	if (k & 4096) { u32 r = root(); if (r) { a[0] = M32(r + 0x9cu); a[1] = 5; a[2] = 10; bst_quest++; xrc_call_guest(c, 0x009604b0u, 3, a); bst_quest--; xrc_log("xrc: boost: test: Strength +10 as a quest's reward\n"); } }
	if ((k & 16384) && bst_pc_ch) { /* (a 100 HP hit on Lightning, through AddHp as an enemy's is) */
		u32 ch = bst_pc_ch, h0 = M8(ch + 0x285u) & 8 ? M32(ch + 0x2e8u) : M32(ch + 0x2e0u), h1;
		a[0] = (u32)-100; a[1] = bst_pc_flag; c->ecx = ch;
		xrc_call_guest(c, 0x004dc190u, 2, a);
		h1 = M8(ch + 0x285u) & 8 ? M32(ch + 0x2e8u) : M32(ch + 0x2e0u);
		xrc_log("xrc: boost: test: a 100 HP hit on Lightning (invincible %s): HP %d -> %d\n", bst_inv ? "on" : "off", (s32)h0, (s32)h1);
	}
	if (k & 8192) { a[0] = 100; bst_quest++; xrc_call_guest(c, 0x00959da0u, 1, a); bst_quest--; xrc_log("xrc: boost: test: max EP +100 as a quest's reward\n"); }
	c->eax = save[0]; c->ecx = save[1]; c->edx = save[2]; c->ebx = save[3];
}
void lr_boost_frame(XCtx *c) {
	static int shown, said_caps;
	unsigned k;
	bst_read();
	if (bst_keys && !shown) { shown = 1; bst_osd(6000); }
	k = bst_keys ? __atomic_exchange_n(&xrc_boost_press, 0u, __ATOMIC_ACQ_REL) : 0;
	{ /* (tests: XRC_BOOST_KEYS's times are seconds since the game's start) */
		static unsigned long long q0;
		unsigned q, sec;
		unsigned long long now = xrc_qpc();
		if (!q0) q0 = now;
		sec = (unsigned)((now - q0) / 10000000ull);
		bst_frame++;
		for (q = 0; q < bst_nkey; q++) if (bst_key_at[q] && bst_key_at[q] <= sec) { k |= bst_key_mask[q]; bst_key_at[q] = 0; xrc_log("xrc: boost: test keys %u at %u s (frame %u)\n", bst_key_mask[q], sec, bst_frame); }
	}
	if (bst_keys) { /* (the F1 menu's sliders; tests: masks 1 and 128) */
		int sp = __atomic_load_n(&xrc_boost_speed, __ATOMIC_ACQUIRE), tm = __atomic_load_n(&xrc_boost_time, __ATOMIC_ACQUIRE);
		if (k & 1) { sp = sp >= 800 ? 100 : sp + 25; __atomic_store_n(&xrc_boost_speed, sp, __ATOMIC_RELEASE); }
		if (k & 128) { tm = tm >= 400 ? 0 : tm + 25; __atomic_store_n(&xrc_boost_time, tm, __ATOMIC_RELEASE); }
		if (sp != bst_speed) { bst_speed = sp; k |= 1; }
		if (tm != bst_time) { bst_time = tm; k |= 1; }
	}
	if (bst_log && !said_caps && M32(0x024c46ecu) && leader_rec()) {
		u32 r = root(), rec = leader_rec();
		said_caps = 1;
		xrc_log("xrc: boost: caps HP %d Strength %d Magic %d; ", (s32)M32(0x024c46ecu), (s32)M32(0x024c46f0u), (s32)M32(0x024c46f4u));
		if (rec) xrc_log("Lightning HP %d ATB %d Strength %d Magic %d (effective %d / %d / %d); ", (s32)M32(rec + PAR_OFF + 4), (s32)M32(rec + PAR_OFF + 12), (s32)M32(rec + PAR_OFF + 20),
		                 (s32)M32(rec + PAR_OFF + 24), (s32)M32(rec + 0xe04u + 4), (s32)M32(rec + 0xe04u + 20), (s32)M32(rec + 0xe04u + 24));
		if (r) xrc_log("gil %u, EP %d of %d\n", M32(r + GIL_OFF), (s32)M32(r + EP_OFF), (s32)M32(r + EPMAX_OFF)); else xrc_log("\n");
	}
	if (k & 0x7e) {
		if (k & 2) { bst_stats = !bst_stats; if (!bst_stats) st_off(c); }
		if (k & 4) { bst_gil = !bst_gil; if (!bst_gil) gil_off(); }
		if (k & 8) bst_one_hit = !bst_one_hit;
		if (k & 16) { bst_ep = !bst_ep; if (!bst_ep) ep_off(); }
		if (k & 32) bst_rwd = bst_rwd >= 8 ? 1 : bst_rwd * 2;
		if (k & 64) bst_inv = !bst_inv;
		if (bst_kaizo) { if (bst_stats) { bst_stats = 0; st_off(c); } if (bst_ep) { bst_ep = 0; ep_off(); } bst_one_hit = bst_inv = 0; bst_rwd = 1; } /* (Kaizo: above) */
	}
	if (k & 0x7f) bst_osd(3000);
	if (!bst_saving) {
		if (bst_gil) gil_hold();
		if (bst_ep) ep_hold();
		if (bst_stats) st_hold(c);
	}
	if (k & 0x7f00) bst_test_actions(c, k);
	if (bst_log && (k & 0x7f)) {
		u32 r = root(), rec = leader_rec();
		if (r) xrc_log("xrc: boost: now gil %u (real %u), EP %d of %d (real %d)\n", M32(r + GIL_OFF), bst_gil_have ? bst_gil_real : M32(r + GIL_OFF), (s32)M32(r + EP_OFF), (s32)M32(r + EPMAX_OFF),
		               bst_ep_have ? (s32)bst_ep_real : (s32)M32(r + EP_OFF));
		if (rec) xrc_log("xrc: boost: now HP %d Strength %d Magic %d (effective %d / %d / %d)\n", (s32)M32(rec + PAR_OFF + 4), (s32)M32(rec + PAR_OFF + 20), (s32)M32(rec + PAR_OFF + 24),
		                 (s32)M32(rec + 0xe04u + 4), (s32)M32(rec + 0xe04u + 20), (s32)M32(rec + 0xe04u + 24));
	}
}
/* (XRC_BOOST_LOG: the logic's time against the real time every 5 s -- the game speed's evidence) */
void lr_boost_note_step(u32 units, u32 asked) {
	static unsigned long long t0, sum, sum_asked;
	unsigned long long q = xrc_qpc();
	if (!bst_log) return;
	if (!t0) t0 = q;
	sum += units; sum_asked += asked;
	if (q - t0 >= 50000000ull) {
		double real = (double)(q - t0) / 1e7;
		xrc_log("xrc: boost: game speed %d.%02dx: logic steps %llu units in %.2f s real (%.0f per s; unscaled %.0f per s, ratio %.2f)\n", bst_speed / 100, bst_speed % 100,
		        sum, real, (double)sum / real, (double)sum_asked / real, sum_asked ? (double)sum / (double)sum_asked : 0.0);
		t0 = q; sum = sum_asked = 0;
	}
}
/* the game's speed for the frame step (hundredths) */
int lr_boost_speed(void) { return bst_speed; }
