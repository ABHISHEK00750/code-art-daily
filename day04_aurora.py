"""Northern lights over a frozen lake, like a long-exposure night photograph.

The aurora is a few folded curtains of light. Each curtain has a lower edge that winds
across the sky (a sum of slow sines); where the curtain folds back on itself we look along
it edge-on, so it glows brighter. Above the edge the light is oxygen green, fading up into
magenta and violet, and fine vertical rays shimmer as they slide along the fold.
Behind it: thousands of stars and the Milky Way. Below: snowy mountains, a pine treeline,
and a still lake that mirrors everything with faint ripples.

CLI:  py day04_aurora.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, TAU, glow_sprite, run, smoothstep, to_surface

SEED = 4
SKY_SCALE = 3              # the aurora is soft: render the sky at a third of the resolution
HORIZON = 0.615            # shoreline, as a fraction of the height
STARS = 6500
TWINKLERS = 60

NIGHT_TOP, NIGHT_LOW = (1.0, 2.0, 6.0), (6.0, 10.0, 21.0)
DUSK_TOP, DUSK_LOW = (12.0, 22.0, 48.0), (64.0, 56.0, 82.0)
GREEN = np.array([0.20, 1.00, 0.45], np.float32)     # oxygen, 557.7 nm
MAGENTA = np.array([0.85, 0.14, 0.62], np.float32)   # oxygen high up, 630 nm, plus nitrogen
VIOLET = np.array([0.45, 0.18, 0.85], np.float32)    # nitrogen at the very top
PINK = np.array([1.00, 0.26, 0.48], np.float32)      # nitrogen fringe on the lower edge in a storm
ROCK, TREE = (5, 7, 12), (1, 2, 4)

# curtains: lower edge (fraction of height) at left and right, ray height, brightness,
#           fold amplitude, fold frequency, drift speed, horizontal extent
CURTAINS = (
    dict(edge=(0.37, 0.45), height=0.22, gain=1.00, fold=0.040, freq=1.9, drift=0.06, span=(-0.1, 1.1)),
    dict(edge=(0.24, 0.19), height=0.12, gain=0.50, fold=0.030, freq=2.7, drift=-0.05, span=(0.0, 0.75)),
    dict(edge=(0.50, 0.52), height=0.07, gain=0.40, fold=0.010, freq=3.6, drift=0.04, span=(0.25, 1.1)),
)


def ss(lo, hi, x):
    """float32 smoothstep (the shared one works in float64, which is slower per frame)."""
    x = np.clip((x - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


def value_noise(h, w, cells_y, cells_x, rng):
    """Smooth random field in 0..1: random grid values blended with smoothstep weights."""
    grid = rng.random((cells_y + 2, cells_x + 2))
    y = np.linspace(0, cells_y, h, endpoint=False)[:, None]
    x = np.linspace(0, cells_x, w, endpoint=False)[None, :]
    iy, ix = y.astype(int), x.astype(int)
    fy, fx = smoothstep(0, 1, y - iy), smoothstep(0, 1, x - ix)
    top = grid[iy, ix] * (1 - fx) + grid[iy, ix + 1] * fx
    low = grid[iy + 1, ix] * (1 - fx) + grid[iy + 1, ix + 1] * fx
    return top * (1 - fy) + low * fy


def fbm(h, w, cells, rng, octaves=5):
    """Fractal noise: octaves of value noise, each twice as fine and half as strong."""
    total, amp = np.zeros((h, w)), 0.5
    for i in range(octaves):
        c = cells * 2 ** i
        total += amp * value_noise(h, w, max(1, round(c * h / w)), c, rng)
        amp *= 0.5
    return total / (1 - 0.5 ** octaves)


def ridge(n, rng, base, rough, cells):
    """A 1D mountain ridge line (pixel rows): octaves of noise folded into sharp peaks."""
    line = np.zeros(n)
    for i in range(6):
        noise = value_noise(1, n, 1, cells * 2 ** i, rng)[0]
        line += (1 - np.abs(2 * noise - 1)) * rough / 2.1 ** i
    return base - line


class Aurora(Scene):
    TITLE, DAY = "aurora \u00b7 solar wind, rendered", 4
    LINES = ("the sky has its own way of dancing",
             "a storm from the sun, arriving as silence",
             "the lake keeps a copy of everything",
             "look up. it won't wait.")
    BACKGROUND = (1, 2, 6)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.horizon = round(height * HORIZON)
        self.sky_size = (width // SKY_SCALE, self.horizon // SKY_SCALE)
        sw, sh = self.sky_size
        # sky coordinates in fractions of the full height, so curtain numbers read naturally
        self.sx = np.linspace(0, 1, sw).astype(np.float32)
        self.sy = ((np.arange(sh) + 0.5) * SKY_SCALE / height).astype(np.float32)
        grad = smoothstep(0.0, HORIZON, self.sy)[:, None, None]              # 0 top, 1 horizon
        dusk = np.asarray(DUSK_TOP) + (np.asarray(DUSK_LOW) - DUSK_TOP) * grad ** 1.5
        night = np.asarray(NIGHT_TOP) + (np.asarray(NIGHT_LOW) - NIGHT_TOP) * grad ** 1.5
        night = night + np.array([1.5, 6.0, 3.0]) * grad ** 8                 # faint green airglow
        self.sky_dusk = np.broadcast_to(dusk, (sh, sw, 3)).astype(np.float32)
        self.sky_night = (night + self._milky_way(rng, grad[..., 0])).astype(np.float32)
        self.table_u = np.linspace(-0.6, 1.6, 2400).astype(np.float32)
        self.ray_waves = [self._ray_waves(rng) for _ in CURTAINS]
        self._build_stars(rng)
        self._build_land(rng)

    # ------------------------------------------------------------------ static layers
    def _band(self, x, y):
        """Signed distance (in heights) from the Milky Way's diagonal axis."""
        return x * 0.62 + y * 0.78 - 0.80

    def _milky_way(self, rng, grad):
        """A dusty band of unresolved stars with a dark rift running along it."""
        sw, sh = self.sky_size
        d = self._band(self.sx[None, :] * self.size[0] / self.size[1], self.sy[:, None])
        clouds, dust = fbm(sh, sw, 5, rng), fbm(sh, sw, 8, rng)
        band = np.exp(-(d / 0.12) ** 2) * (0.3 + 1.0 * clouds ** 2)
        rift = np.exp(-((d + 0.015 + 0.04 * (dust - 0.5)) / 0.03) ** 2) * smoothstep(0.35, 0.65, dust)
        glow = np.clip(band * (1 - 0.85 * rift), 0, None)[..., None]
        return glow * np.array([8.0, 8.5, 11.0]) * (1 - 0.7 * grad[..., None])

    def _build_stars(self, rng):
        """Full-resolution star field: most stars are faint, a few are bright and coloured."""
        w, h = self.size[0], self.horizon
        aspect = w / self.size[1]
        px, py = rng.random(STARS * 3), rng.random(STARS * 3) * HORIZON
        dense = np.exp(-(self._band(px * aspect, py) / 0.14) ** 2)        # crowded in the band
        keep = rng.random(len(px)) < 0.25 + 0.75 * dense
        px, py = px[keep][:STARS], py[keep][:STARS]
        mag = rng.pareto(2.4, len(px)) * 0.16 + 0.04
        temp = rng.random(len(px))[:, None]                               # blue-white to amber
        color = (np.array([170, 200, 255]) * (1 - temp) + np.array([255, 212, 168]) * temp)
        color = color * mag[:, None] * 1.4 * smoothstep(HORIZON, HORIZON - 0.12, py)[:, None]
        field = np.zeros((h, w, 3))
        # bilinear splat, so faint stars sit between pixels instead of snapping to them
        fx, fy = px * (w - 2), py * self.size[1]
        ix, iy = fx.astype(int), np.clip(fy.astype(int), 0, h - 2)
        ax, ay = (fx - ix)[:, None], (fy - iy)[:, None]
        for dx, dy, wt in ((0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)),
                           (0, 1, (1 - ax) * ay), (1, 1, ax * ay)):
            np.add.at(field, (iy + dy, ix + dx), color * wt)
        self.stars = to_surface(field)
        # the brightest stars twinkle: prebuild a few intensity levels of each one's glow
        self.twinklers = []
        for i in np.argsort(mag)[-TWINKLERS:]:
            c = np.clip(color[i] / color[i].max(), 0, 1) * 150
            sprites = [glow_sprite(2.6 * self.k, c * f, 2.8) for f in (0.35, 0.6, 0.85, 1.1)]
            self.twinklers.append((fx[i], fy[i], rng.random() * TAU, 1.5 + 3 * rng.random(), sprites))

    def _ray_waves(self, rng):
        """Random sine components for one curtain's rays, and slow swells in their height."""
        return dict(freq=rng.uniform(30, 190, 16).astype(np.float32), phase=rng.random(16) * TAU,
                    speed=rng.uniform(-1.4, 1.4, 16), amp=rng.uniform(0.3, 1, 16),
                    swell=rng.uniform(4, 13, 4), swell_phase=rng.random(4) * TAU)

    def _build_land(self, rng):
        """Mountains, shore and the snowy foreground: a dark base plus a snow-light map."""
        w, h, hz = self.size[0], self.size[1], self.horizon
        top = round(hz - 0.21 * h)                     # nothing above this row is land
        rows = np.arange(top, h, dtype=float)[:, None]
        cols = np.arange(w)[None, :]
        noise = fbm(h - top, w, 10, rng, 6)
        streak = fbm(h - top, w // 3, 30, rng, 4)       # fine gullies, stretched downhill
        base, light, alpha = np.zeros((h - top, w, 3)), np.zeros((h - top, w)), np.zeros((h - top, w))
        layers = ((ridge(w, rng, hz - 0.035 * h, 0.085 * h, 3), 1.0, (14, 18, 30)),
                  (ridge(w, rng, hz - 0.004 * h, 0.024 * h, 6), 0.55, ROCK))
        for line, snow, rock in layers:
            depth = rows - line[None, :]
            inside = smoothstep(-0.7, 0.7, depth) * (rows < hz + 2)
            # faces turned toward the aurora (the left) catch more of its light
            slope = np.convolve(np.gradient(line), np.ones(15) / 15, "same")
            shift = np.clip(cols - (depth * 0.5).astype(int), 0, w - 1)
            facing = 0.5 + 0.5 * np.tanh(slope[shift] * 1.2)
            gully = streak[np.clip(depth * 0.25, 0, h - top - 1).astype(int),
                           np.clip((cols + depth * 0.45) / 3, 0, w // 3 - 1).astype(int)]
            cover = smoothstep(0.42, 0.62, 0.6 * gully + 0.4 * noise + 0.25 * np.exp(-depth / (0.03 * h)))
            lit = cover * (0.25 + 0.75 * facing) * np.exp(-np.clip(depth, 0, None) / (0.07 * h))
            base = base * (1 - inside[..., None]) + inside[..., None] * np.array(rock)
            light = light * (1 - inside) + inside * lit * snow
            alpha = np.maximum(alpha, inside)
        # a thin snowy bank where the land meets the water
        light = np.maximum(light, 0.35 * np.exp(-((rows - hz + 2) / 2.0) ** 2) * noise)
        alpha = np.maximum(alpha, (rows <= hz + 1) & (rows > hz - 12))
        # a snowdrift in the foreground, rippled by the wind
        xs = cols / w
        edge = h * (0.935 + 0.03 * np.sin(xs * 2.4 + 0.4) + 0.008 * np.sin(xs * 13 + 1))
        fore = smoothstep(edge - 1.2, edge + 1.2, rows)
        crest = np.exp(-(rows - edge) / (0.012 * h))
        drift = (0.55 + 0.45 * noise) * (0.35 + 0.65 * crest) * (0.9 + 0.1 * np.sin(rows * 0.9 + xs * 40))
        base = base * (1 - fore[..., None]) + fore[..., None] * np.array([9.0, 12, 20])
        light = light * (1 - fore) + fore * (0.2 + 0.7 * drift)
        alpha = np.maximum(alpha, fore)
        land = to_surface(base).convert_alpha()
        pygame.surfarray.pixels_alpha(land)[:] = (alpha.T * 255).astype(np.uint8)
        lit = to_surface(np.repeat(light[..., None], 3, 2) * 255)
        # split into the upper part (mountains) and lower part (drift), skipping the empty lake
        cut = hz + 2 - top
        self.land_top = top
        self.land = (land.subsurface((0, 0, w, cut)).copy(), land.subsurface((0, cut, w, h - top - cut)).copy())
        self.light = (lit.subsurface((0, 0, w, cut)).copy(), lit.subsurface((0, cut, w, h - top - cut)).copy())
        self._build_trees(rng)

    def _build_trees(self, rng):
        """A pine treeline on the shore, drawn at 2x and scaled down for clean edges."""
        w, hz, k = self.size[0], self.horizon, self.k
        tall = round(0.10 * self.size[1])
        layer = pygame.Surface((w * 2, tall * 2), pygame.SRCALPHA)
        x = -20.0
        while x < w + 20:
            woods = 0.5 + 0.5 * math.sin(x / w * 6.1 + 0.6)        # the forest thickens and thins
            height = (22 + 30 * woods + 85 * woods * rng.random() ** 1.5) * k * 1.2
            self._pine(layer, x * 2, tall * 2, height * 2, rng)
            x += (3 + 12 * (1 - woods) * rng.random()) * k
        self.trees = pygame.transform.smoothscale(layer, (w, tall))
        self.trees_pos = (0, hz - tall + 1)

    @staticmethod
    def _pine(surf, x, base, height, rng):
        """A spruce: stacked, slightly ragged tiers that get wider toward the ground."""
        tiers = 7 + int(rng.random() * 5)
        width = height * rng.uniform(0.22, 0.32)
        for i in range(tiers):
            f = (i + 1) / tiers
            top = base - height * (1.0 - 0.9 * f) - height * 0.1 * (i == 0)
            low = base - height * (1 - f) * 0.88
            half = width * 0.5 * f ** 0.8 * rng.uniform(0.75, 1.1)
            pygame.draw.polygon(surf, TREE, [(x, top), (x - half, low), (x + half * 0.9, low + 2)])
        pygame.draw.line(surf, TREE, (x, base - height), (x, base), max(2, int(height * 0.03)))

    # ------------------------------------------------------------------ the aurora
    def _rays(self, i, seconds, storm):
        """Striation brightness along curtain i, as a 1D table over table_u."""
        r, u = self.ray_waves[i], self.table_u
        arg = r["freq"][:, None] * u[None, :] + (r["phase"] + r["speed"] * seconds * (1 + 2 * storm))[:, None]
        stripes = ((0.5 + 0.5 * np.sin(arg)) ** 4 * r["amp"][:, None]).sum(0) / r["amp"].sum()
        return (0.12 + 3.2 * stripes).astype(np.float32)

    def aurora(self, seconds, level, storm):
        """Green, upper (magenta/violet) and pink light over the low-res sky."""
        sw, sh = self.sky_size
        xs, ys = self.sx, self.sy
        fields = np.zeros((3, sh, sw), np.float32)
        for i, c in enumerate(CURTAINS):
            # lower edge: a slanted line plus slow folds that drift and breathe
            t = seconds * c["drift"]
            fold = (0.7 * np.sin(TAU * (c["freq"] * xs + t) + i)
                    + 0.3 * np.sin(TAU * (c["freq"] * 2.3 * xs - 1.4 * t) + 2 * i)).astype(np.float32)
            edge = c["edge"][0] + (c["edge"][1] - c["edge"][0]) * xs + c["fold"] * (1 + 0.6 * storm) * fold
            # where the edge turns steeply we look along the fold: light piles up there
            slope = np.abs(np.gradient(edge)) * sw
            ends = ss(c["span"][0], c["span"][0] + 0.3, xs) * ss(c["span"][1], c["span"][1] - 0.3, xs)
            gain = c["gain"] * (0.55 + 0.8 * np.clip(slope * 2.0, 0, 1.5)) * ends
            # ray heights swell slowly along the curtain
            r = self.ray_waves[i]
            swell = np.sin(r["swell"][:, None] * xs + r["swell_phase"][:, None] + seconds * 0.35).mean(0)
            height = c["height"] * (0.8 + 0.5 * swell) * (1 + 0.3 * storm)
            # only the rows this curtain can reach need any work
            lo = np.searchsorted(ys, float((edge - 3.2 * height).min()))
            hi = np.searchsorted(ys, float(edge.max()) + 0.06)
            if hi <= lo:
                continue
            d = edge[None, :] - ys[lo:hi, None]                 # height above the lower edge
            dn = np.maximum(d, 0) / height[None, :]
            # rays lean a little and follow the fold; their brightness is a 1D lookup
            u = xs[None, :] + d * 0.3 + 0.12 * c["fold"] * 10 * fold[None, :]
            rays = np.interp(u, self.table_u, self._rays(i, seconds, storm)).astype(np.float32)
            body = ss(-0.004, 0.003, d) * ss(3.1, 2.0, dn) * rays * gain[None, :]
            fields[0, lo:hi] += body * (np.exp(-dn * 2.6) + 0.9 * np.exp(-dn * 14))   # bright rim
            fields[1, lo:hi] += body * ss(0.25, 0.85, dn) * np.exp(-np.maximum(dn - 0.85, 0) * 2.0) * 0.8
            fields[2, lo:hi] += body * np.exp(-dn * 25) * storm
            fields[0, lo:hi] += 0.16 * ss(-0.06, 0, d) ** 2 * (d < 0) * gain[None, :]   # glow below the edge
        return fields * level

    # ------------------------------------------------------------------ frame
    def draw(self, seconds):
        w, h = self.size
        hz = self.horizon
        dark = float(smoothstep(0.0, 3.5, seconds))                    # dusk deepens into night
        storm = float(smoothstep(11.0, 14.0, seconds) * (1 - smoothstep(18.0, 22.0, seconds)))
        level = float(smoothstep(1.0, 7.5, seconds)) * (0.8 + 0.1 * math.sin(seconds * 0.7))
        level *= 1 + 0.45 * storm

        # --- sky: gradient, Milky Way and aurora, with a soft film-like highlight roll-off
        g, m, p = self.aurora(seconds, level, storm)
        crown = ss(0.1, 0.6, m - 0.3 * g)[..., None]                   # violet above the magenta
        light = (g[..., None] * GREEN + m[..., None] * (MAGENTA + (VIOLET - MAGENTA) * crown)
                 + p[..., None] * PINK)
        sky = self.sky_night if dark >= 1 else self.sky_dusk + (self.sky_night - self.sky_dusk) * dark
        rgb = sky + 255 * (1 - np.exp(-1.15 * light))
        self.canvas.blit(to_surface(rgb, (w, hz)), (0, 0))

        # --- stars (fading in as the sky darkens), twinkling bright ones, a shooting star
        stars = self.stars
        if dark < 1:
            stars = stars.copy()
            stars.fill((int(255 * dark),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(stars, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        for x, y, ph, speed, sprites in self.twinklers:
            v = 0.5 + 0.5 * math.sin(seconds * speed + ph) * math.sin(seconds * speed * 0.37 + 2 * ph)
            s = sprites[min(3, int(v * 4 * dark))]
            self.canvas.blit(s, s.get_rect(center=(x, y)), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_meteor(seconds)

        # --- land: dark silhouettes, snow lit by starlight plus the aurora's green
        glow = float(g.mean() + 0.4 * m.mean())
        tint = np.array([22.0, 28, 44]) * (0.4 + 0.6 * dark) + np.array([12.0, 70, 46]) * min(glow, 0.5) * 2.4
        tint = tuple(int(c) for c in np.clip(tint, 0, 255))
        lit = [s.copy() for s in self.light]
        for s in lit:
            s.fill(tint, special_flags=pygame.BLEND_RGB_MULT)
        top = self.land_top
        self.canvas.blit(self.land[0], (0, top))
        self.canvas.blit(lit[0], (0, top), special_flags=pygame.BLEND_RGB_ADD)
        self.canvas.blit(self.trees, self.trees_pos)

        # --- lake: mirror everything above the shoreline, then the drift in front of it
        self.draw_lake(seconds)
        low = top + self.land[0].get_height()
        self.canvas.blit(self.land[1], (0, low))
        self.canvas.blit(lit[1], (0, low), special_flags=pygame.BLEND_RGB_ADD)

        self.draw_glow(70)
        self.draw_vignette(0.5)
        kp = 2.0 + 3.5 * level + 1.2 * storm
        self.draw_text(seconds, hud=[f"Kp {kp:.1f}", "557.7 nm \u00b7 oxygen"])
        return self.canvas

    def draw_lake(self, seconds):
        """Reflection at third resolution: mirrored rows, rippled sideways, softened, darkened."""
        w, h = self.size
        hz = self.horizon
        lw, sh, lh = w // 3, hz // 3, (h - hz) // 3
        src = pygame.transform.smoothscale(self.canvas.subsurface((0, 0, w, hz)), (lw, sh))
        arr = pygame.surfarray.pixels3d(src).swapaxes(0, 1)
        j = np.arange(lh, dtype=np.float32)[:, None]
        near = j / lh                                          # 0 at the shore, 1 at our feet
        rows = np.clip(sh - 1 - j.astype(int), 0, sh - 1)
        xs = np.arange(lw, dtype=np.float32)[None, :]
        amp = 0.3 + 2.2 * near ** 1.5
        wave = np.sin(j * (1.6 - 0.9 * near) + seconds * 1.3) + 0.5 * np.sin(xs * 0.05 + j * 0.5 - seconds * 0.8)
        cols = np.clip((xs + amp * wave).astype(int), 0, lw - 1)
        img = arr[np.broadcast_to(rows, cols.shape), cols].astype(np.float32)
        del arr
        # water reflects more at grazing angles (by the far shore) and less at our feet
        fresnel = 0.55 - 0.33 * near ** 0.7
        img = img * fresnel[..., None] * np.array([0.9, 0.96, 1.05], np.float32) + np.float32(2)
        surf = to_surface(img)
        surf = pygame.transform.smoothscale(surf, (lw, lh * 2 // 3))   # blur a little, mostly up-down
        self.canvas.blit(pygame.transform.smoothscale(surf, (w, h - hz)), (0, hz))

    def draw_meteor(self, seconds):
        """A single shooting star around 17 s: a bright head and a fading trail."""
        t = (seconds - 16.8) / 0.8
        if not 0 <= t <= 1:
            return
        w, h = self.size
        x0, y0, x1, y1 = 0.74 * w, 0.13 * h, 0.52 * w, 0.27 * h
        bright = math.sin(math.pi * t) ** 0.6
        for n in range(40):
            s = t - n * 0.007
            if s < 0:
                break
            f = (1 - n / 40) ** 2 * bright * 200
            sprite = glow_sprite(2.5 * self.k * (1 - n / 60), (f, f * 1.05, f * 1.1), 2.0)
            self.canvas.blit(sprite, sprite.get_rect(center=(x0 + (x1 - x0) * s, y0 + (y1 - y0) * s)),
                             special_flags=pygame.BLEND_RGB_ADD)


if __name__ == "__main__":
    run(Aurora, "day04_aurora", "Northern lights over a frozen lake, with stars and the Milky Way")
