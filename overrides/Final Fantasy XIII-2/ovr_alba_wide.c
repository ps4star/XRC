/* ovr_alba_wide.c (FINAL FANTASY XIII-2): screens of other shapes than 16:9 (2026-11-30) -- the launcher's ultrawide
 * (21:9, 32:9), 16:10 and 4:3 resolutions (-Width= / -Height=).
 *
 * The retail game stretches everything to the back buffer: its cameras keep the 16:9 aspect (D85754), its 2D runs in
 * a 1280 x 720 space mapped onto the whole screen. Here, as the FFXIII2UW 1.4.0 mod does it (its VERSION.dll's hooks,
 * read statically -- scratch_mods/x2uw_re/REPORT.md; not run):
 *   - the 3D: a camera's 16:9 aspect replaced by the screen's (00669cd0 SetPerspective, and the three default-aspect
 *     loads: xrc.cfg `patch`, reading X2_ASP16). Wider than 16:9: Hor+ (the same vertical view, more at the sides).
 *     Narrower (16:10, 4:3): Vert+ -- the field of view widened so the width stays 16:9's (FF13's 16:10 way).
 *   - the 2D: every GUI tree without a parent drawn through a squeezed parent matrix -- 1280 x 720 in the middle at
 *     16:9 (x' = k x + xo, k = (16/9) / aspect), or at 16:10 / 4:3 in a band as wide as the screen (y' = ky y + yo, ky =
 *     aspect / (16/9)); the full-screen map's layer and (ultrawide) the Historia Crux's tree as wide as the screen, as
 *     the mod has them. Then its fixes for what does not inherit the tree's matrix: the sprites and the text drawn with
 *     a matrix of their own (008e6cf0, 008eab50), the layout cache (008dc090), the counters (008c19c0), the menu
 *     cursor's position (0078d970: the mod's, made general -- un-squeezed by the same k at any ratio).
 *   - the minimap: 00890ab0 draws its whole tree (the frame, the map, the player and the markers) through a camera of
 *     its own that maps the 1280 x 720 GUI onto the screen -- its tree left as the game has it (its layer a map_parent:
 *     identity, at any shape), the viewport narrowed instead while it draws to 16:9 proportions: with the HUD Layout
 *     Normal (the default; issue #60) where it is in the 16:9 middle with the rest of the GUI -- x' = k x + xo (16:10,
 *     4:3: y' = ky y + yo); Adjusted (XRC_UW_HUD=1) at the screen's top-right corner, as FFXIII's ultrawide fix has it --
 *     x' = k x + 2 xo (y' = ky y, the top). Read live (the F1 menu). (Not the camera's matrix: the map's pixel shaders
 *     clip it to the disk in clip space, a circle in their code.)
 *   - movies: the game's display mode (the GraphicsManager's +0x30: 0 full screen, 1 letterbox) letterbox while a
 *     Bink movie is open (pillarboxed / letterboxed, never stretched), full screen otherwise; the full-screen
 *     composite quad (00c24e20's) in the 16:9 middle.
 * Not taken from the mod: its title-screen and "cinema" vertex-shader constant scaling (hard-wired values), its FOV
 * keys, bloom / DoF / minimap / volume options.
 * Switches: XRC_ULTRAWIDE=0 the retail stretch at any shape; XRC_UW_OFF=bits (tests): 1 the 3D, 2 the GUI trees,
 * 4 the sprite / text / layout / counter fixes, 8 the cursor, 16 the movie letterbox and the composite quad, 32 the
 * cull of the GUI off the canvas, 64 the cut of the GUI across its edge, 128 the Historia Crux's fov past 32:9.
 * Addresses: the GraphicsManager [0516720c] (+0xc width, +0x10 height, +0x30 display mode). */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "xrc_rt.h"

#define X2_GM       0x0516720cu /* the GraphicsManager */
#define X2_ASP16    0x0519ef00u /* the cameras' default aspect: the screen's (16/9 at load: xrc_rt.c) -- past .data's end */
#define X2_CNT      0x0519ef40u /* the counter widget's squeezed matrix (0x50 bytes) */
#define X2_VP       0x0519efa0u /* the viewport while the minimap draws: the game's (0x18 bytes), then the minimap's */
#define X2_DEV      0x0516ba88u /* the IDirect3DDevice9 */
#define VT_LAYOUT   0x00e48828u /* a GUI layout node */
#define VT_RES_HIST 0x00e48d58u /* the resource type of the Historia Crux's trees */
#define VT_RES_MAP  0x00e4b020u /* the full-screen map's */
#define VT_XNODE    0x00e41818u /* a node with an x at +0xa8 (the Historia's glyph rows) */

extern volatile int xrc_bink_open_n; /* (xrc_bink_dll.c: Bink movies open) */

static float rf(u32 a) { float f; memcpy(&f, xrc_mem + a, 4); return f; }
static void wf(u32 a, float f) { memcpy(xrc_mem + a, &f, 4); }
static u32 f32bits(float f) { u32 u; memcpy(&u, &f, 4); return u; }
/* Field of View (XRC_FOV: the launcher's Display > Field of View, the in-game menu's FIELD OF VIEW, F5 / F6 / F7 --
 * 80 .. 150 %, 100 the game's own). Every camera's vertical fov scaled about its own, in tan space: fov' = 2 atan(tan(fov
 * / 2) x k), k = XRC_FOV / 100, in alba_uw_proj below -- 00669cd0 is the one way a 3D camera's perspective is set, so the
 * field, a battle and a cutscene each keep the framing its author gave it, only wider or narrower. The HUD, the menus and
 * the movies are not cameras of it (the movie: skipped, as the aspect's widening is). Live (XRC_ENV_CHANGED): a frame at
 * most behind the launcher's setting, the in-game menu's row or the keys. (guitaripod, PR #21, 2026-12-06) */
static float fov_k(void) {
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
/* (the game's heap is above 2 GB too -- the guest has all 4 GB: below 0x7fff0000 only, every node there failed the
 * checks, 2026-12-01: the map layer's exemption never ran, the minimap's frame and map apart) */
static int ptr_ok(u32 p) { return p >= 0x10000u && p < 0xfff00000u && !(p & 3); }

static int uw_off = -1;  /* XRC_UW_OFF */
static int uw_mode;      /* 0 16:9 (or off), 1 wider, 2 narrower */
static float uw_k = 1.0f, uw_xo, uw_ky = 1.0f, uw_yo, uw_asp = 16.0f / 9.0f;
static u32 uw_w, uw_h;
static unsigned uw_n[12]; /* (XRC_UW_LOG=1: each hook's calls and changes, logged every 600 frames) */
/* the screen's shape (the GraphicsManager's size; cheap: every hook asks) */
static int uw_on(int grp) {
	u32 gm = M32(X2_GM), w, h;
	if (uw_off < 0) {
		const char *e = xrc_getenv("XRC_ULTRAWIDE"), *o = xrc_getenv("XRC_UW_OFF");
		uw_off = e && *e == '0' ? 0x7fffffff : o ? (int)strtol(o, 0, 0) : 0;
		if (o) xrc_log("xrc: aspect: groups off %#x (XRC_UW_OFF)\n", uw_off);
	}
	if (!gm) return 0;
	w = M32(gm + 0xc); h = M32(gm + 0x10);
	if (w != uw_w || h != uw_h) {
		uw_w = w; uw_h = h; uw_mode = 0; uw_k = uw_ky = 1.0f; uw_xo = uw_yo = 0.0f; uw_asp = 16.0f / 9.0f;
		if (w >= 320u && h >= 240u && uw_off != 0x7fffffff) {
			float a = (float)w / (float)h;
			if (a > 16.0f / 9.0f * 1.01f) { uw_mode = 1; uw_asp = a; uw_k = 16.0f / 9.0f / a; uw_xo = (1.0f - uw_k) * 640.0f; }
			else if (a < 16.0f / 9.0f * 0.99f) { uw_mode = 2; uw_asp = a; uw_ky = a / (16.0f / 9.0f); uw_yo = (1.0f - uw_ky) * 360.0f; }
		}
		xrc_log("xrc: aspect: the screen %ux%u (%.3f): %s (display mode %u, +0x14 %.3f, +0x20 %.3f)\n", w, h, h ? (double)w / h : 0.0,
		        uw_mode == 1 ? "wider than 16:9 -- the 3D Hor+, the 2D 16:9 in the middle" : uw_mode == 2 ? "narrower than 16:9 -- the 3D Vert+, the 2D 16:9 in a band" : "16:9 (or XRC_ULTRAWIDE=0): as the game draws it",
		        M32(gm + 0x30), (double)rf(gm + 0x14), (double)rf(gm + 0x20));
	}
	return uw_mode && !(uw_off & grp);
}
/* the squeeze of a row-vector 4 x 4 matrix (m30 / m31 its translation) into the 16:9 part of the screen */
static void squeeze(u32 m) {
	if (uw_mode == 1) {
		wf(m + 0x00, rf(m + 0x00) * uw_k); wf(m + 0x10, rf(m + 0x10) * uw_k); wf(m + 0x20, rf(m + 0x20) * uw_k);
		wf(m + 0x30, rf(m + 0x30) * uw_k + uw_xo);
	} else if (uw_mode == 2) {
		wf(m + 0x04, rf(m + 0x04) * uw_ky); wf(m + 0x14, rf(m + 0x14) * uw_ky); wf(m + 0x24, rf(m + 0x24) * uw_ky);
		wf(m + 0x34, rf(m + 0x34) * uw_ky + uw_yo);
	}
}
/* (the glyph's: only the scale on the axis and the translation) */
static void squeeze_axis(u32 m) {
	if (uw_mode == 1) { wf(m, rf(m) * uw_k); wf(m + 0x30, rf(m + 0x30) * uw_k + uw_xo); }
	else if (uw_mode == 2) { wf(m + 0x14, rf(m + 0x14) * uw_ky); wf(m + 0x34, rf(m + 0x34) * uw_ky + uw_yo); }
}
static void identity(u32 m) {
	memset(xrc_mem + m, 0, 64);
	wf(m, 1.0f); wf(m + 0x14, 1.0f); wf(m + 0x28, 1.0f); wf(m + 0x3c, 1.0f);
}
/* the root of a node (up to 16 parents up: +4) */
static u32 root_of(u32 n) {
	int i;
	for (i = 0; i < 16 && ptr_ok(n) && M32(n + 4); i++) n = M32(n + 4);
	return ptr_ok(n) ? n : 0;
}
/* the root's world matrix not squeezed (its scale on the axis about 1: a tree the root hook left alone) */
static int root_unscaled(u32 n) {
	u32 r = root_of(n);
	float s;
	if (!r) return 0;
	s = rf(r + 0x18 + (uw_mode == 2 ? 0x14 : 0));
	return s >= 0.98f && s <= 1.04f;
}
/* the mod's HistoriaRootMatch: 1 the Historia Crux's tree, 2 a tree whose child holds it, 0 another */
static int hist_child(u32 ch, u32 parent) { return ptr_ok(ch) && M32(ch) == VT_LAYOUT && M32(ch + 4) == parent && M32(ch + 0xf0) == 0x100u; }
static int hist_root(u32 r) {
	u32 res, ch;
	if (!ptr_ok(r) || M32(r) != VT_LAYOUT) return 0;
	res = M32(r + 0xc);
	if (ptr_ok(res) && M32(res) == VT_RES_HIST && (hist_child(M32(r + 8), r) || hist_child(M32(r + 0x124), r))) return 1;
	ch = M32(r + 8);
	if (hist_child(ch, r) && ptr_ok(M32(ch + 0xc)) && M32(M32(ch + 0xc)) == VT_RES_HIST) return 2;
	return 0;
}
/* the full-screen map's layer: a top-level layout node over a layout child, its resource the map's */
static int map_parent(u32 p) {
	u32 ch, res;
	if (!ptr_ok(p) || M32(p) != VT_LAYOUT || M32(p + 4)) return 0;
	ch = M32(p + 8); res = M32(p + 0xc);
	return ptr_ok(ch) && M32(ch) == VT_LAYOUT && ptr_ok(res) && M32(res) == VT_RES_MAP;
}
/* the mod's ancestor x fix: a VT_XNODE up to 4 parents up gets its x (+0xa8) squeezed when it is not yet */
static void anc_x(u32 n) {
	int i;
	for (i = 0; i < 4; i++) {
		n = M32(n + 4);
		if (!ptr_ok(n)) return;
		if (M32(n) == VT_XNODE) {
			float x = rf(n + 0xa8), y = x * uw_k + uw_xo, d = x - y;
			if (d > 0.5f || d < -0.5f) wf(n + 0xa8, y);
			return;
		}
	}
}
/* the minimap's layer (00890ab0's object +0x34, noted each frame by alba_uw_mmcam) */
static u32 mm_root;
/* the Historia Crux's sprites drawn (alba_uw_sprite: a count, its change once a frame -- hist_on -- the Crux open) */
static unsigned long long hist_seen;
static int hist_on;
/* rep movsd of 16 dwords from esi into the caller's [esp + off] (the instructions a hook's call replaced) */
static u32 copy16(XCtx *c, u32 off) {
	u32 d = c->esp + 4u + off;
	memmove(xrc_mem + d, xrc_mem + c->esi, 64);
	c->esi += 64; c->edi = d + 64; c->ecx = 0;
	return d;
}


/* the GUI drawn off the 1280 x 720 canvas (2026-12-15): at 16:9 off the screen, but in the pillars (wider) or the bars
 * (narrower) once the canvas is squeezed into the middle -- the menus' panes slid out to the left (the main menu's
 * list under a submenu, list rows parked at x -512 / -912, a highlight at -600) and, at 4:3, the battle HUD's
 * ATB gauge stem below the bottom edge. A sprite (its quad: the matrix's translation + w x row 0 + h x row 1, w h the
 * node's +0x100 / +0x104) or a text (its width the node's +0x138, either side of its origin; 64 high) that lies wholly
 * outside the canvas, measured before the squeeze, is moved far off the screen. Not the trees drawn as wide as the
 * screen (the Historia Crux's, the map's) nor the minimap's. XRC_UW_OFF bit 32: off. */
static int uw_cull_tree(u32 n) {
	u32 p = n;
	int i;
	if (uw_off & 32) return 0;
	if (uw_mode == 1 && hist_root(root_of(n))) return 0;
	for (i = 0; i < 16 && ptr_ok(p); i++, p = M32(p + 4)) if (p == mm_root || map_parent(p)) return 0;
	return 1;
}
static float ux(float x) { return uw_mode == 1 ? (x - uw_xo) / uw_k : x; }
static float uy(float y) { return uw_mode == 2 ? (y - uw_yo) / uw_ky : y; }
static int uw_out(float x0, float x1, float y0, float y1) {
	const float mg = 2.0f;
	return x1 < -mg || x0 > 1280.0f + mg || y1 < -mg || y0 > 720.0f + mg;
}
static void uw_hide(u32 m) { wf(m + 0x30, -1.0e5f); wf(m + 0x34, -1.0e5f); uw_n[10]++; }
/* a GUI sprite across the canvas's edge (2026-12-16: the Monsters page's list rows slid out to the left, the header
 * rules running into the pillar): at 16:9 the screen's edge cuts it; here its quad is cut at the canvas's edge instead
 * -- its 6 vertices (32 bytes each: x y u v in the GUI's 1280 x 720 space after the squeeze, then the color), the uvs
 * interpolated along the cut edge. The writers: 008e6cf0 (a sprite: its quad at its first argument, cut when the next
 * GUI hook runs or before the next draw -- hle_d3d9.c xrc_draw_pre: the game writes it after the hook, draws it later in
 * a batch), 008dc090's loop (alba_uw_lquad) and 008dfeb0 (a 9-piece panel: alba_uw_nine). An axis-aligned quad only (a
 * rotated one is left as it is). XRC_UW_OFF bit 64: off */
static u32 vx_pend;
/* v: 6 vertices, two triangles of an axis-aligned quad in any order (a corner may repeat, a side may be 0 long). Cut
 * along axis ax (0 x, 1 y) to lo..hi: each vertex moved to the range, its uv from the vertex across the quad on the same
 * line (the same other coordinate, the other end) -- none such, or a vertex off the quad's two ends: left as it is */
static int vx_cut(u32 v, int ax, float lo, float hi) {
	float p[6][4], np[6][4], a0 = 1e30f, a1 = -1e30f;
	int i, j, ch = 0;
	for (i = 0; i < 6; i++) for (j = 0; j < 4; j++) p[i][j] = rf(v + 32 * i + 4 * j);
	for (i = 0; i < 6; i++) {
		if (!(p[i][ax] > -1e5f && p[i][ax] < 1e5f && p[i][ax ^ 1] > -1e5f && p[i][ax ^ 1] < 1e5f)) return 0;
		a0 = fminf(a0, p[i][ax]); a1 = fmaxf(a1, p[i][ax]);
	}
	if (a0 >= lo - 0.01f && a1 <= hi + 0.01f) return 0;
	if (!(a1 - a0 > 1e-3f)) return 0;
	for (i = 0; i < 6; i++) {
		float na;
		int q = -1;
		if (fabsf(p[i][ax] - a0) > 1e-3f && fabsf(p[i][ax] - a1) > 1e-3f) return 0; /* (not a corner: rotated) */
		for (j = 0; j < 6; j++) if (fabsf(p[j][ax ^ 1] - p[i][ax ^ 1]) < 1e-3f && fabsf(p[j][ax] - p[i][ax]) > 1e-3f) { q = j; break; }
		if (q < 0) return 0;
		memcpy(np[i], p[i], sizeof np[i]);
		na = fminf(fmaxf(p[i][ax], lo), hi);
		if (na != p[i][ax]) {
			float t = (na - p[i][ax]) / (p[q][ax] - p[i][ax]);
			np[i][ax] = na; np[i][2] = p[i][2] + (p[q][2] - p[i][2]) * t; np[i][3] = p[i][3] + (p[q][3] - p[i][3]) * t;
			ch = 1;
		}
	}
	if (!ch) return 0;
	for (i = 0; i < 6; i++) for (j = 0; j < 4; j++) wf(v + 32 * i + 4 * j, np[i][j]);
	return 1;
}
static void vx_quad(u32 v) {
	if (!v || !ptr_ok(v) || v > 0xfffffe00u || !uw_mode) return;
	if (uw_mode == 1 ? vx_cut(v, 0, uw_xo, uw_xo + uw_k * 1280.0f) : vx_cut(v, 1, uw_yo, uw_yo + uw_ky * 720.0f)) uw_n[11]++;
}
static void vx_clip(void) { u32 v = vx_pend; vx_pend = 0; vx_quad(v); }
static void uw_cull_sprite(u32 n, u32 m) {
	float tx, ty, ax, ay, bx, by, x0, x1, y0, y1, w, h;
	if (!ptr_ok(n) || !uw_cull_tree(n)) return;
	w = (float)(int)M32(n + 0x100); h = (float)(int)M32(n + 0x104);
	if (M32(n + 0x108) & 8) return; /* (its height scaled by a constant: not measured) */
	if (w <= 0.0f || h <= 0.0f || w > 8192.0f || h > 8192.0f) return;
	tx = rf(m + 0x30); ty = rf(m + 0x34);
	ax = tx + w * rf(m); ay = ty + w * rf(m + 4); bx = tx + h * rf(m + 0x10); by = ty + h * rf(m + 0x14);
	{ float cx = ax + bx - tx, cy = ay + by - ty;
	  x0 = fminf(fminf(tx, ax), fminf(bx, cx)); x1 = fmaxf(fmaxf(tx, ax), fmaxf(bx, cx));
	  y0 = fminf(fminf(ty, ay), fminf(by, cy)); y1 = fmaxf(fmaxf(ty, ay), fmaxf(by, cy)); }
	if (!(x0 == x0) || !(y0 == y0) || !(x1 == x1) || !(y1 == y1)) return;
	if (uw_out(ux(x0), ux(x1), uy(y0), uy(y1))) uw_hide(m);
}
static void uw_cull_text(u32 n, u32 m) {
	float x, y, w, sx, sy;
	if (!ptr_ok(n) || !uw_cull_tree(n)) return;
	w = rf(n + 0x138);
	if (!(w > 0.0f && w < 8192.0f)) return;
	sx = fabsf(rf(m)); sy = fabsf(rf(m + 0x14));
	if (!(sx > 0.0f && sx < 64.0f && sy > 0.0f && sy < 64.0f)) return;
	x = rf(m + 0x30); y = rf(m + 0x34);
	if (uw_out(ux(x - w * sx), ux(x + w * sx), uy(y - 64.0f * sy), uy(y + 64.0f * sy))) uw_hide(m);
}
/* 00778493 (in 00777ad0, a GUI node's world matrix: ebx the node, esi its parent): the parent matrix in eax -- the
 * parent's world one, or (no parent) an identity at [esp + 0x2c0] -- squeezed for a root; identity for the map's layer
 * (ultrawide) and the minimap's (any shape: its camera is squeezed, alba_uw_mmcam) (patched: call here, then jmp 007784ac) */
void XRC_CC alba_uw_root(XCtx *c) {
	u32 buf = c->esp + 4u + 0x2c0u, p = c->esi;
	uw_n[0]++;
	if (p) {
		c->eax = p + 0x18;
		if (uw_on(2) && (uw_mode == 1 || p == mm_root) && map_parent(p)) { identity(buf); c->eax = buf; }
	} else {
		identity(buf);
		if (uw_on(2) && !(uw_mode == 1 && hist_root(c->ebx) == 1)) { squeeze(buf); uw_n[1]++; }
		c->eax = buf;
	}
	xrc_cdecl_ret(c);
}
/* 008e6d2e (in 008e6cf0, a sprite's draw: ebx the node, eax the matrix passed or 0): the copy to [esp + 0x60], then a
 * matrix passed squeezed; else in the Historia's trees as the mod has them */
void XRC_CC alba_uw_sprite(XCtx *c) {
	u32 m = copy16(c, 0x60);
	vx_clip(); /* (the last sprite's quad, written by now) */
	uw_n[2]++;
	if (uw_on(4)) {
		if (c->eax) squeeze(m);
		else if (uw_mode == 1) {
			int g = hist_root(root_of(c->ebx));
			if (g) hist_seen++;
			if (g == 1) squeeze(m);
			else if (g == 2 && rf(m + 0x30) >= 295.0f) wf(m + 0x30, rf(m + 0x30) + 40.0f);
		}
		uw_cull_sprite(c->ebx, m);
		if (!(uw_off & 64) && ptr_ok(c->ebx) && uw_cull_tree(c->ebx)) { /* (its quad cut at the canvas's edge once written: vx_clip) */
			extern void (*xrc_draw_pre)(void);
			xrc_draw_pre = vx_clip;
			vx_pend = M32(c->esp + 4u + 0x1cu);
		}
	}
	xrc_cdecl_ret(c);
}
/* 008eab80 (in 008eab50, text: ebx the node): the copy to [esp + 0xd0], then the mod's glyph gates */
void XRC_CC alba_uw_glyph(XCtx *c) {
	u32 m = copy16(c, 0xd0), n = c->ebx;
	vx_clip();
	uw_n[3]++;
	if (uw_on(4)) {
		int g = uw_mode == 1 ? hist_root(root_of(n)) : 0;
		if (g == 2) anc_x(n);
		else if (g == 1) { squeeze_axis(m); anc_x(n); }
		else if (ptr_ok(n) && !M32(n + 4)) {
			float s = rf(m + (uw_mode == 2 ? 0x14 : 0));
			if (s >= 0.98f && s <= 1.04f) squeeze_axis(m);
		}
		uw_cull_text(n, m);
	}
	xrc_cdecl_ret(c);
}
/* 008dc10e (in 008dc090, the layout cache: ebx the node): the copy to [esp + 0x240], squeezed when its tree is not */
void XRC_CC alba_uw_layout(XCtx *c) {
	u32 m = copy16(c, 0x240);
	vx_clip();
	uw_n[4]++;
	if (uw_on(4) && root_unscaled(c->ebx)) squeeze(m);
	xrc_cdecl_ret(c);
}
/* 0078da40 (in 0078d970, the menu cursor: ecx the pane, [esp] its out vector): the pane's cursor position (its
 * vtable's +0x198), un-squeezed for the panes that give it in screen space -- the cursor is drawn in a squeezed tree
 * (the mod's pane list and thresholds, which it had for 32:9, as positions before the squeeze: any ratio); then the
 * movq xmm0, [eax] it replaced (patched: call eax; movq -> call here; nop) */
void XRC_CC alba_uw_cursor(XCtx *c) {
	static const u32 pane200[] = {0x00df1b58u, 0x00df9350u, 0x00df4068u, 0x00def860u, 0x00df12d8u, 0x00df89b0u}, pane400[] = {0x00df5f60u, 0x00dfcfc8u},
	                 skip[] = {0x00dfd4d8u, 0x00df4508u, 0x00df8538u};
	static const float rng[][2] = {{85.0f, 97.0f}, {111.0f, 117.0f}, {444.0f, 452.0f}, {805.0f, 811.0f}, {104.5f, 105.5f}}; /* (the mod's x ranges at 32:9, un-squeezed) */
	u32 pane = c->ecx, fn = c->eax, sp = c->esp, ra = M32(sp), out = M32(sp + 4), vt, i, v;
	/* the pane's method (thiscall (out), ret 4), as the call eax did: afterwards esp past the pushed out */
	c->esp = sp + 8;
	v = xrc_call_guest(c, fn, 1, &out);
	c->esp = sp + 8; c->eip = ra;
	uw_n[5]++;
	if (uw_on(8) && ptr_ok(v)) {
		float x = rf(v), y = rf(v + 4);
		int k = -1;
		vt = ptr_ok(pane) ? M32(pane) : 0;
		for (i = 0; i < sizeof skip / sizeof skip[0]; i++) if (vt == skip[i]) k = -2;
		if (k == -1) for (i = 0; i < sizeof pane200 / sizeof pane200[0]; i++) if (vt == pane200[i]) k = 200;
		if (k == -1) for (i = 0; i < sizeof pane400 / sizeof pane400[0]; i++) if (vt == pane400[i]) k = 400;
		if (uw_mode == 1) {
			float u = (x - uw_xo) / uw_k;
			if ((k == 200 && u > -240.0f) || (k == 400 && u > 160.0f)) wf(v, u);
			else if (k == -1 && y >= 100.0f && y <= 700.0f)
				for (i = 0; i < sizeof rng / sizeof rng[0]; i++) if (u >= rng[i][0] && u <= rng[i][1]) { wf(v, u); break; }
		} else if (uw_mode == 2 && (k == 200 || k == 400)) {
			float u = (y - uw_yo) / uw_ky;
			if (x > (k == 200 ? -240.0f : 160.0f)) wf(v + 4, u);
		}
	}
	c->eax = v;
	if (ptr_ok(v)) { memcpy(&c->x[0].q[0], xrc_mem + v, 8); c->x[0].q[1] = 0; } /* (movq xmm0, [eax]: the high half zeroed) */
}
/* the device's viewport (GetViewport, vtable +0xc0) narrowed to the minimap's corner (SetViewport, +0xbc), or (set 0)
 * the game's back -- the guest's registers kept */
static int mm_vp;
static int hud_adj = -1; /* (the HUD Layout: 1 Adjusted -- XRC_UW_HUD=1 -- the minimap at the screen's corner; 0 Normal, in the 16:9 middle) */
static void mm_viewport(XCtx *c, int set) {
	u32 dev = M32(X2_DEV), a[2], ecx = c->ecx, edx = c->edx, eax = c->eax, w, h;
	if (!ptr_ok(dev) || !ptr_ok(M32(dev))) return;
	/* (the viewport set on the device the game's wrapper holds (+8): the wrapper, 00c2ff00, as xrc.cfg patches it, gives
	 * a 1280 x 720 viewport the whole screen on any other screen size -- the game's 720p-authored passes -- and the
	 * minimap's is exactly 1280 x 720 on every screen 720 high wider than 16:9 (2560 x 720, 1560 x 720) or 1280 wide
	 * narrower (1280 x 800): drawn across the whole screen, off its right edge / stretched (2026-12-15)) */
	if (ptr_ok(M32(dev + 8)) && ptr_ok(M32(M32(dev + 8)))) dev = M32(dev + 8);
	a[0] = dev;
	if (set) {
		a[1] = X2_VP;
		xrc_call_guest(c, M32(M32(dev) + 0xc0), 2, a);
		memcpy(xrc_mem + X2_VP + 0x18, xrc_mem + X2_VP, 0x18);
		w = M32(X2_VP + 8); h = M32(X2_VP + 12);
		{ static unsigned g; if (hud_adj < 0 || XRC_ENV_CHANGED(g)) { const char *v = xrc_getenv("XRC_UW_HUD"); hud_adj = v && atoi(v) != 0; } }
		if (uw_mode == 1) { u32 nw = (u32)(w * uw_k + 0.5f); M32(X2_VP + 0x18) += hud_adj ? w - nw : (w - nw) / 2u; M32(X2_VP + 0x20) = nw; }
		else { u32 nh = (u32)(h * uw_ky + 0.5f); if (!hud_adj) M32(X2_VP + 0x1c) += (h - nh) / 2u; M32(X2_VP + 0x24) = nh; }
		a[1] = X2_VP + 0x18;
		{ static int lg = -1; static unsigned fr; if (lg < 0) lg = xrc_getenv("XRC_UW_LOG") != 0;
		  if (lg && fr++ % 600 == 0) xrc_log("xrc: aspect: minimap viewport %u,%u %ux%u -> %u,%u %ux%u (k %.3f, adjusted %d; the GraphicsManager +0x18 %d +0x1c %d)\n", M32(X2_VP), M32(X2_VP + 4), w, h,
		                                    M32(X2_VP + 0x18), M32(X2_VP + 0x1c), M32(X2_VP + 0x20), M32(X2_VP + 0x24), (double)uw_k, hud_adj, (int)M32(M32(X2_GM) + 0x18), (int)M32(M32(X2_GM) + 0x1c)); }
		xrc_call_guest(c, M32(M32(dev) + 0xbc), 2, a);
		mm_vp = 1;
	} else if (mm_vp) {
		a[1] = X2_VP;
		xrc_call_guest(c, M32(M32(dev) + 0xbc), 2, a);
		mm_vp = 0;
	}
	c->ecx = ecx; c->edx = edx; c->eax = eax;
}
/* 00890d1d / 008910a9 (in 00890ab0, the minimap: esi the minimap; its camera's view-projection, then at its end an
 * identity, pushed, set with 0079c340 (thiscall (matrix), ret 4)): the viewport to the corner while it draws, back
 * after (patched: call here) */
void XRC_CC alba_uw_mmcam(XCtx *c) {
	static XFn set;
	if (!set) set = xrc_translation_of(0x0079c340u);
	if (ptr_ok(c->esi)) mm_root = M32(c->esi + 0x34);
	if (uw_on(2)) mm_viewport(c, 1);
	set(c);
}
void XRC_CC alba_uw_mmend(XCtx *c) {
	static XFn set;
	if (!set) set = xrc_translation_of(0x0079c340u);
	mm_viewport(c, 0);
	set(c);
}
/* 00c250d9 (in 00c24e20, the full-screen composite: its DrawPrimitiveUP(fan, 2, xyz + tex1, 20, vertices)): the quad
 * in the 16:9 part of the screen (the mod's, unless a 3D inset is up: [050f185c], [0515185c]). Not while a Bink movie
 * is open: the game's letterbox display mode (alba_uw_frame) already boxes the movie to 16:9 -- squeezed here as well,
 * an ultrawide movie came out 4:3 (2026-12-09: 1440 x 1080 at 2560 x 1080, k applied twice) */
void XRC_CC alba_uw_fmv(XCtx *c) {
	u32 a[5], i, v;
	for (i = 0; i < 5; i++) a[i] = M32(c->esp + 4 + 4 * i);
	v = a[4];
	uw_n[6]++;
	if (uw_on(16) && !xrc_bink_open_n && !M32(0x050f185cu) && !M32(0x0515185cu) && ptr_ok(v) && a[2] == 0x102u && a[3] == 20u)
		for (i = 0; i < 4; i++) {
			if (uw_mode == 1) wf(v + 20 * i, rf(v + 20 * i) * uw_k);
			else wf(v + 20 * i + 4, rf(v + 20 * i + 4) * uw_ky);
		}
	c->eax = xrc_call_guest(c, 0x00c24a60u, 5, a);
	xrc_cdecl_ret(c);
}
/* 00669cd0 (thiscall SetPerspective(fov y, near, far, aspect, flag), ret 0x14): a 16:9 aspect the screen's (Hor+), and
 * narrower than 16:9 the fov widened (Vert+: the width 16:9's) -- not while a movie is open (the mod's). Then Field of
 * View (XRC_FOV): the fov scaled in tan space about whatever the two above left it at -- one factor for every camera, so
 * the shape's own framing is kept, a frame at most behind the setting (fov_k) */
void XRC_CC alba_uw_proj(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x00669cd0u);
	if (uw_on(1) && !xrc_bink_open_n) {
		float fov = rf(c->esp + 4), asp = rf(c->esp + 0x10);
		{ static float seen[8]; static int ns, lg = -1; int i; if (lg < 0) lg = xrc_getenv("XRC_UW_LOG") != 0; for (i = 0; i < ns && seen[i] != asp; i++) {} if (lg && i == ns && ns < 8) { seen[ns++] = asp; xrc_log("xrc: aspect: a camera's perspective: fov %.3f, aspect %.4f, near %.3f, far %.1f (from %08x)\n", (double)fov, (double)asp, (double)rf(c->esp + 8), (double)rf(c->esp + 12), M32(c->esp)); } }
		uw_n[9]++;
		if (asp >= 1.7578125f && asp <= 1.796875f) {
			uw_n[7]++;
			wf(c->esp + 0x10, uw_asp);
			if (uw_mode == 2 && fov >= 0.1f && fov <= 3.0f) wf(c->esp + 4, 2.0f * atanf(tanf(fov * 0.5f) * (16.0f / 9.0f) / uw_asp));
		}
	}
	{ /* (Field of View: at any shape, the movies left as they are) */
		float k = fov_k(), fov = rf(c->esp + 4);
		if (k != 1.0f && !xrc_bink_open_n && fov >= 0.1f && fov <= 3.0f) wf(c->esp + 4, 2.0f * atanf(tanf(fov * 0.5f) * k));
	}
	orig(c);
}
/* 008c19c0 (thiscall, a counter widget's draw (matrix or 0, ...)): no matrix and its tree not squeezed -- its own
 * world matrix squeezed, passed (the mod's) */
void XRC_CC alba_uw_counter(XCtx *c) {
	static XFn orig;
	if (!orig) orig = xrc_translation_of(0x008c19c0u);
	if (uw_on(4) && !M32(c->esp + 4) && ptr_ok(c->ecx) && root_unscaled(c->ecx)) {
		memcpy(xrc_mem + X2_CNT, xrc_mem + c->ecx + 0x18, 0x50);
		squeeze(X2_CNT);
		uw_n[8]++;
		M32(c->esp + 4) = X2_CNT;
	}
	orig(c);
}
/* 008dcd2d (in 008dc090, the layout cache's loop: one quad of a panel -- a list row's bar, a header's rule -- written at
 * ebx, 6 vertices as 008e6cf0's; the node at [esp + 0x38]): the add it replaced (add dword [esp + 0x3c], 0x18: its flags
 * unused -- the loop's sub sets them), then the quad cut at the canvas's edge (vx_quad) when its tree is culled */
void XRC_CC alba_uw_lquad(XCtx *c) {
	u32 a = c->esp + 4u;
	M32(a + 0x3c) += 0x18u;
	if (uw_on(4) && !(uw_off & 64) && ptr_ok(M32(a + 0x38)) && uw_cull_tree(M32(a + 0x38))) vx_quad(c->ebx);
	xrc_cdecl_ret(c);
}
/* 008dfeb0 (thiscall, a panel drawn as 9 pieces -- a list row's bar, a header's rule, a frame: ecx the node, 54 vertices
 * written to its first argument): its quads cut at the canvas's edge afterwards when its tree is culled (vx_quad) */
void XRC_CC alba_uw_nine(XCtx *c) {
	static XFn orig;
	u32 n = c->ecx, d = M32(c->esp + 4), k;
	if (!orig) orig = xrc_translation_of(0x008dfeb0u);
	orig(c);
	if (uw_on(4) && !(uw_off & 64) && ptr_ok(n) && ptr_ok(d) && d <= 0xfffff000u && uw_cull_tree(n))
		for (k = 0; k < 9; k++) vx_quad(d + k * 0xc0u);
}
/* 00669f60 (thiscall, a scene camera's perspective out: fov, near, far, aspect -- floats through the 4 pointers, the
 * fov the camera's +0x2a8): wider than 32:9 while the Historia Crux is open, the camera's fov narrowed in place so its
 * width is 32:9's (2026-12-16: the Crux's room is 3D -- Hor+ showed past its walls at 48:9). In place: the projection is
 * made from the camera's fields (00669c40 reads them too); the game writes the fov once, as the Crux opens. Put back when
 * the Crux closes, unless the game has set another meanwhile (hist_fov_back). XRC_UW_OFF bit 128: off */
static u32 hist_cam;
static float hist_fov0, hist_fov1; /* (the game's fov, ours) */
static void hist_fov_back(void) {
	if (hist_cam && ptr_ok(hist_cam) && rf(hist_cam + 0x2a8) == hist_fov1) wf(hist_cam + 0x2a8, hist_fov0);
	hist_cam = 0;
}
void XRC_CC alba_uw_persp(XCtx *c) {
	static XFn orig;
	u32 cam = c->ecx;
	if (!orig) orig = xrc_translation_of(0x00669f60u);
	if (hist_on && uw_mode == 1 && uw_on(1) && !(uw_off & 128) && !xrc_bink_open_n && uw_asp > 32.0f / 9.0f + 0.01f && ptr_ok(cam)) {
		float fov = rf(cam + 0x2a8);
		if (cam != hist_cam || fov != hist_fov1) { /* (another camera, or the game set it again) */
			if (cam != hist_cam) hist_fov_back();
			if (fov >= 0.1f && fov <= 3.0f) {
				hist_cam = cam; hist_fov0 = fov;
				hist_fov1 = 2.0f * atanf(tanf(fov * 0.5f) * (32.0f / 9.0f) / uw_asp);
				wf(cam + 0x2a8, hist_fov1);
			}
		}
	} else if (hist_cam) hist_fov_back();
	orig(c);
}
/* once a frame (ovr_alba.c's frame wait): the display mode letterbox while a movie is open, the cameras' default aspect */
void alba_uw_frame(void) {
	u32 gm = M32(X2_GM);
	int on = uw_on(0);
	{ static unsigned long long last; hist_on = hist_seen != last; last = hist_seen; }
	{ static int lg = -1; static unsigned fr; if (lg < 0) lg = xrc_getenv("XRC_UW_LOG") != 0; if (lg && ++fr % 600 == 0) xrc_log("xrc: aspect: hooks: root %u (squeezed %u), sprite %u, glyph %u, layout %u, cursor %u, composite %u, perspective %u (16:9 replaced), counter %u squeezed, perspective calls %u, off the canvas %u, cut at its edge %u; bink open %d, mode %u\n", uw_n[0], uw_n[1], uw_n[2], uw_n[3], uw_n[4], uw_n[5], uw_n[6], uw_n[7], uw_n[8], uw_n[9], uw_n[10], uw_n[11], xrc_bink_open_n, gm ? M32(gm + 0x30) : 9u); }
	M32(X2_ASP16) = f32bits(on && !(uw_off & 1) && !xrc_bink_open_n ? uw_asp : 16.0f / 9.0f);
	if (on && !(uw_off & 16) && gm) {
		u32 want = xrc_bink_open_n ? 1u : 0u;
		if (M32(gm + 0x30) != want) {
			static int said;
			if (said < 6) { said++; xrc_log("xrc: aspect: display mode %u -> %u (%s)\n", M32(gm + 0x30), want, want ? "a movie: letterboxed" : "full screen"); }
			M32(gm + 0x30) = want;
		}
	}
}
