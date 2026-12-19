"""Fireflies at blue hour: a forest clearing fills with fireflies that slowly learn to flash together.

Some fireflies (Photinus carolinus) synchronise: every male nudges his rhythm toward the flashes
he sees, and after a while the whole forest blinks as one. Here each of the 480 fireflies is a
Kuramoto oscillator,  dθi/dt = ωi + K(t)·r·sin(ψ − θi),  where r·e^(iψ) is the mean of all the
phases. The coupling K rises over the reel, so r (the HUD "in sync") climbs from noise to ~100 %.
The phases are integrated once at a fixed step, so every frame is a pure function of time.

Depth: misty far trunks fade into blue haze, nearer trunks and grass are silhouettes, fireflies
in front of the focal plane turn into soft bokeh discs, and their glow lights the grass and fog.

CLI:  py day06_fireflies.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, TAU, box_blur, mix, run, smoothstep, to_surface

SEED = 6
REEL = 25.0
EYE_HEIGHT = 1.0                    # camera height above the forest floor, metres
HORIZON = 0.60                      # horizon height as a fraction of the frame
FOCUS = 6.5                         # metres to the focal plane
COC = 110                           # circle of confusion scale (bokeh size), px at 1080 wide
CAMERA_SLIDE = 0.30                 # metres of slow sideways dolly, each way
HAZE_METRES = 30.0                  # depth at which the air has swallowed ~63 % of a trunk

# firefly groups: count, nearest z, farthest z (metres). Drawn far -> near between the layers.
GROUPS = ((250, 13.0, 42.0), (130, 5.0, 13.0), (70, 2.4, 5.0), (24, 1.1, 2.4))
PERIOD, SPREAD = 1.55, 0.10         # mean flash period (s) and its relative spread
K_MAX, K_START, K_FULL = 1.5, 3.0, 18.0     # coupling ramps up between these seconds
DT = 1 / 120
LEVELS, E_MAX = 14, 1.9             # sprite brightness steps, brightest energy
DUSK_SECONDS = 7.0                  # the sky darkens from dusk to night over the intro
PLANT_RES = 1 / 2                   # grass is drawn at half size, then blurred: it is far out of focus

FIREFLY = np.array([232.0, 250.0, 78.0])           # Photinus yellow-green
HOT = np.array([90.0, 60.0, 140.0])               # what an over-exposed core adds (towards white)
SKY_TOP, SKY_MID, SKY_LOW = (9, 15, 38), (28, 50, 98), (78, 106, 158)
HAZE, FOG, MOON = np.array([70.0, 96.0, 146.0]), np.array([128.0, 146.0, 190.0]), (236, 240, 252)
GROUND, BARK = np.array([10.0, 13.0, 19.0]), np.array([10.0, 12.0, 17.0])
GRASS_ALBEDO = np.array([0.36, 0.52, 0.24])          # how plant leaves return the firefly light


def kuramoto(rng, n: int):
    """Integrate n coupled oscillators over the whole reel. Returns phases (steps, n) and r (steps)."""
    omega = TAU / (PERIOD * (1 + SPREAD * rng.standard_normal(n)))
    theta = rng.uniform(0, TAU, n)
    steps = int(REEL / DT) + 2
    phases, order = np.empty((steps, n)), np.empty(steps)
    for i in range(steps):
        mean = np.exp(1j * theta).mean()                  # r·e^(iψ)
        phases[i], order[i] = theta, abs(mean)
        k = K_MAX * smoothstep(K_START, K_FULL, i * DT)
        # K·r·sin(ψ − θ) = K·Im(mean·e^(−iθ))
        theta = theta + DT * (omega + k * np.imag(mean * np.exp(-1j * theta)))
    return phases, order


def flash(theta):
    """Light output over one cycle: a quick rise, a fade, then only a faint ember until the next."""
    f = (theta % TAU) / TAU
    return 0.04 + 0.96 * smoothstep(0.0, 0.04, f) * np.exp(-np.maximum(f - 0.04, 0.0) / 0.10)


def soft_noise(rng, size, cells, octaves=4):
    """Smooth value noise in 0..1, shape (h, w): random grids scaled up and summed."""
    w, h = size
    out, total = np.zeros((h, w)), 0.0
    for o in range(octaves):
        grid = rng.random((cells[1] * 2 ** o + 1, cells[0] * 2 ** o + 1)) * 255
        surf = to_surface(np.repeat(grid[..., None], 3, 2), (w, h))
        out += pygame.surfarray.array_red(surf).T / 255 * 0.5 ** o
        total += 0.5 ** o
    return out / total


def rgba_surface(rgb, alpha) -> pygame.Surface:
    surf = pygame.Surface((rgb.shape[1], rgb.shape[0]), pygame.SRCALPHA)
    pixels = pygame.surfarray.pixels3d(surf)
    pixels[...] = np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1)
    del pixels
    a = pygame.surfarray.pixels_alpha(surf)
    a[...] = np.clip(alpha * 255, 0, 255).astype(np.uint8).T
    del a
    return surf


class Fireflies(Scene):
    TITLE = "fireflies \u00b7 learning to blink together"
    DAY = 6
    LINES = ("alone, each one keeps its own small time",
             "then they start to watch each other",
             "a blink answered becomes a rhythm",
             "alone they flicker, together they shine")
    BACKGROUND = (4, 6, 12)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self.w, self.h = width, height
        self.focal = 0.72 * height
        self.horizon = HORIZON * height
        self.margin = int(0.09 * width)          # baked layers are wider, for the dolly parallax
        self.cell = max(4, round(16 * self.k))   # light-map resolution
        rng = np.random.default_rng(SEED)
        self.phases, self.order = kuramoto(rng, sum(g[0] for g in GROUPS))
        self.make_fireflies(rng)
        self.far = self.bake_far(rng)                 # dusk; fades into the darker night copy
        self.night = self.far.copy()
        self.night.fill((150, 150, 150), special_flags=pygame.BLEND_RGB_MULT)
        self.trunks = self.bake_layer(rng, 13.0, (-7.4, -4.7, 4.5, 7.7), (0.62, 0.5, 0.56, 0.8), 0.55)
        self.frame = self.bake_layer(rng, 5.0, (-3.05, 3.45), (0.78, 0.62), 0.25)
        self.fog = self.bake_fog(rng)
        self.make_grass(rng)
        self.half = (round(width * PLANT_RES), round(height * PLANT_RES))
        self.plants = pygame.Surface(self.half)       # grass + ferns coverage mask, low resolution
        self.sprites: dict = {}

    # ------------------------------------------------------------ world
    def project(self, x, y, z, camx):
        s = self.focal / z
        return self.w / 2 + (x - camx) * s, self.horizon - (y - EYE_HEIGHT) * s

    def make_fireflies(self, rng) -> None:
        z = np.concatenate([rng.uniform(lo, hi, n) for n, lo, hi in GROUPS])
        half = (self.w / 2 + 0.05 * self.w) / self.focal * z + CAMERA_SLIDE
        self.base = np.stack([rng.uniform(-1, 1, z.size) * half,
                              0.15 + 3.0 * rng.random(z.size) ** 1.5, z], 1)
        near = z < 5.0                             # the close ones: in frame, many down in the grass
        self.base[near, 1] = 0.3 + 1.8 * rng.random(near.sum()) ** 1.3
        # smooth wandering: three sine octaves per axis, random frequencies and phases
        self.freq = rng.uniform(0.08, 0.35, (z.size, 3, 3)) * np.array([1.0, 1.7, 2.9])
        self.wave_phase = rng.uniform(0, TAU, (z.size, 3, 3))
        self.wave_amp = np.clip(0.1 + 0.03 * z, 0.1, 0.45)[:, None, None] * \
            np.array([1.0, 0.6, 1.0])[None, :, None] * np.array([1.0, 0.45, 0.2])
        self.amp = rng.uniform(0.55, 1.0, z.size)                    # how bright each one is
        self.appear = 0.6 + 7.0 * rng.random(z.size) ** 1.6          # dusk: they switch on one by one

    def camera_x(self, seconds: float) -> float:
        return CAMERA_SLIDE * (2 * float(smoothstep(0.0, REEL, seconds)) - 1)

    # ------------------------------------------------------------ baked backdrop
    def paint_trunks(self, img, alpha, z, xs, widths, color, rng, rim) -> None:
        """Rasterise tree trunks at depth z into img (and alpha): tapered, leaning, root flare,
        bark grooves, lit a little from the moon side (right) with a thin rim.
        `color` is one colour per row, shape (h, 1, 3), so trunks fade into the sky behind them."""
        h, w = img.shape[:2]
        foot = self.horizon + EYE_HEIGHT * self.focal / z
        ys = np.arange(int(min(foot, h)))[:, None]
        for x_m, w_m in zip(xs, widths):
            cx = w / 2 + x_m * self.focal / z + rng.normal(0, 0.025) * (foot - ys)
            hw = 0.5 * w_m * self.focal / z
            half = hw * (0.85 + 0.15 * ys / foot) * (1 + 0.8 * smoothstep(foot - 3 * hw, foot, ys) ** 2)
            x0, x1 = int(max(0, (cx - half).min() - 2)), int(min(w, (cx + half).max() + 3))
            if x1 <= x0:
                continue
            u = (np.arange(x0, x1)[None, :] - cx) / half
            cover = np.clip((1 - np.abs(u)) * half, 0, 1)
            ph = rng.uniform(0, TAU)
            bark = 1 + 0.07 * np.sin(u * 13 + ph) + 0.05 * np.sin(ys * 0.011 + ph)
            light = (0.8 + 0.3 * u) * bark
            col = color[:len(ys)] * light[..., None] + rim * HAZE * smoothstep(0.55, 0.95, u)[..., None]
            region = img[:len(ys), x0:x1]
            img[:len(ys), x0:x1] = mix(region, col, cover)
            if alpha is not None:
                alpha[:len(ys), x0:x1] = np.maximum(alpha[:len(ys), x0:x1], cover)

    def haze(self, z):
        return 1 - np.exp(-np.asarray(z) / HAZE_METRES)

    def sky_rows(self) -> np.ndarray:
        """The blue-hour gradient, one colour per row (h, 1, 3); below the horizon it stays at the horizon tone."""
        v = np.minimum(np.arange(self.h) / self.h, HORIZON)
        return np.stack([np.interp(v, (0, 0.33, HORIZON), (SKY_TOP[c], SKY_MID[c], SKY_LOW[c]))
                         for c in range(3)], -1)[:, None, :]

    def trunk_color(self, z, amount=1.0) -> np.ndarray:
        """Aerial perspective: bark blends into whatever sky lies behind it, more with distance."""
        return mix(BARK, self.sky_rows()[:, 0] * 0.9, float(self.haze(z)) * amount)[:, None, :]

    def bake_far(self, rng) -> pygame.Surface:
        """Sky, moon, forest floor and three ranks of trunks dissolving into blue haze and fog."""
        w, h, hz = self.w + 2 * self.margin, self.h, self.horizon
        y = np.arange(h)[:, None] * np.ones((1, w))
        img = self.sky_rows() * np.ones((1, w, 1))
        # moon low over the clearing, with a wide halo in the moist air
        mx, my = 0.70 * w, 0.31 * h
        d = np.hypot(np.arange(w)[None, :] - mx, y - my)
        rm = 0.017 * self.w
        img += (FOG * 0.75)[None, None] * (0.45 * np.exp(-d / (0.04 * self.w)) + 0.3 * np.exp(-d / (0.2 * self.w)))[..., None]
        img = mix(img, np.array(MOON, float) * (1 - 0.12 * (d / rm) ** 2)[..., None], np.clip(rm - d + 0.5, 0, 1))
        # forest floor: each row lies at a depth, hazier with distance
        below = y > hz
        zrow = EYE_HEIGHT * self.focal / np.maximum(y - hz, 1e-3)
        floor = mix(GROUND, np.array(SKY_LOW, float), self.haze(zrow))
        img = np.where(below[..., None], floor, img)
        fog_x = soft_noise(rng, (w, 1), (10, 1))[0]
        band = lambda spread: np.exp(-((y - hz + 0.015 * h) / (spread * h)) ** 2) * (0.45 + 0.75 * fog_x)
        for z, spacing in ((62, 4.0), (40, 4.2), (25, 4.6)):
            img = mix(img, FOG, band(0.075) * 0.22)
            span = w / self.focal * z
            xs = np.sort(rng.uniform(-span / 2, span / 2, int(span / spacing)))
            self.paint_trunks(img, None, z, xs, rng.uniform(0.35, 0.8, xs.size), self.trunk_color(z), rng, 0.12)
        # the moonlit ground fog that hides the feet of the trees
        img = mix(img, FOG, band(0.06) * 0.42)
        img = mix(img, FOG * 0.8, np.exp(-((y - hz - 0.06 * h) / (0.07 * h)) ** 2) * (0.25 + 0.3 * fog_x))
        # lens vignette, baked in (the light layers on top stay bright to the edges)
        edge = np.hypot((np.arange(w)[None, :] / w - 0.5) * 1.6, (y / h - 0.5) * 1.2)
        img *= (1 - 0.5 * smoothstep(0.35, 1.0, edge))[..., None]
        return to_surface(img)

    def bake_layer(self, rng, z, xs, widths, rim) -> pygame.Surface:
        """A transparent layer of nearer trunks, drawn between groups of fireflies."""
        w, h = self.w + 2 * self.margin, self.h
        img, alpha = np.zeros((h, w, 3)), np.zeros((h, w))
        self.paint_trunks(img, alpha, z, xs, widths, self.trunk_color(z, 0.6), rng, rim)
        return rgba_surface(img, alpha)

    def bake_fog(self, rng) -> pygame.Surface:
        """A long strip of moonlit fog that drifts sideways along the ground."""
        w, h = 2 * self.w, int(0.30 * self.h)
        n = soft_noise(rng, (w, h), (14, 3), 5)
        y = np.linspace(-1, 1, h)[:, None]
        fog = smoothstep(0.35, 0.85, n) * np.exp(-(y / 0.45) ** 2)
        return to_surface(fog[..., None] * FOG * 0.30)

    # ------------------------------------------------------------ foreground plants
    def make_grass(self, rng) -> None:
        n = 460
        z = np.sort(rng.uniform(1.5, 3.4, n))[::-1]          # far first
        half = self.w / 2 / self.focal * z + CAMERA_SLIDE + 0.2
        self.blades = dict(z=z, x=rng.uniform(-1, 1, n) * half, h=rng.uniform(0.35, 1.0, n),
                           width=rng.uniform(0.014, 0.032, n), curve=rng.normal(0, 0.12, n),
                           phase=rng.uniform(0, TAU, n), soft=rng.uniform(0.6, 1.4, n))
        tall = rng.random(n) < 0.12
        self.blades["h"][tall] *= 1.35
        self.seed_heads = tall
        self.s = np.linspace(0, 1, 6)[None, :]
        self.ferns = [dict(x=x, z=z, fronds=[(rng.uniform(0.45, 0.8), a + rng.normal(0, 0.08),
                                              rng.uniform(1.0, 1.6) * np.sign(a or 1), rng.uniform(0, TAU))
                                             for a in np.linspace(-1.0, 1.0, 7)])
                      for x, z in ((-1.25, 2.1), (0.15, 2.7), (1.35, 1.9), (-0.45, 3.1))]

    @staticmethod
    def plant_cover(z):
        """Mask value for a plant at depth z: farther stems are veiled a little by the ground fog."""
        return np.round(255 * (1 - 0.3 * np.clip((np.asarray(z) - 1.5) / 1.9, 0, 1))).astype(int)

    def draw_grass(self, seconds: float, camx: float) -> None:
        """Grass blades and ferns as silhouettes into the low-resolution plant layer. They are far
        in front of the focal plane, so the soft upscale doubles as their depth-of-field blur."""
        g, s, t, q = self.blades, self.s, seconds, PLANT_RES
        scale = q * self.focal / g["z"]
        bx, by = self.project(g["x"], 0.0, g["z"], camx)
        bx, by = bx * q, by * q
        length = (g["h"] * scale)[:, None]
        wind = 0.07 * np.sin(0.7 * t - 0.4 * g["x"]) + 0.03 * np.sin(1.9 * t + g["phase"])
        bend = (g["curve"] + wind * g["soft"])[:, None]
        cx = bx[:, None] + length * bend * s ** 2
        cy = by[:, None] - length * s * (1 - 0.3 * bend ** 2 * s)
        half = 0.5 * (g["width"] * scale)[:, None] * (1 - s) ** 0.8 + 0.3
        poly = np.concatenate([np.stack([cx - half, cy], -1), np.stack([cx + half, cy], -1)[:, ::-1]], 1)
        cover = self.plant_cover(g["z"])
        for i in range(len(poly)):
            color = (cover[i],) * 3
            pygame.draw.polygon(self.plants, color, poly[i].tolist())
            if self.seed_heads[i]:
                tip = (cx[i, -1], cy[i, -1])
                rect = pygame.Rect(0, 0, max(2, half[i, 0] * 1.6), max(4, length[i, 0] * 0.045))
                rect.center = tip
                pygame.draw.ellipse(self.plants, color, rect)
        for fern in self.ferns:
            self.draw_fern(fern, t, camx)

    def draw_fern(self, fern, t, camx) -> None:
        """Arching fronds; each frond is a curved rachis carrying paired leaflets (pinnae)."""
        q = PLANT_RES
        scale = q * self.focal / fern["z"]
        bx, by = self.project(fern["x"], 0.0, fern["z"], camx)
        bx, by = bx * q, by * q
        color = (self.plant_cover(fern["z"]),) * 3
        steps = 22
        s = np.linspace(0, 1, steps)
        for length, a0, curl, ph in fern["fronds"]:
            sway = 0.05 * math.sin(0.8 * t + ph) + 0.03 * math.sin(0.7 * t - 0.4 * fern["x"])
            angle = a0 + sway + curl * 0.9 * s ** 1.6
            step = length * scale / steps
            px = bx + np.cumsum(np.sin(angle)) * step
            py = by - np.cumsum(np.cos(angle)) * step
            pygame.draw.lines(self.plants, color, False, np.stack([px, py], 1).tolist(), max(1, int(0.006 * scale)))
            for i in range(2, steps - 1):
                size = 0.26 * length * scale * math.sin(math.pi * s[i]) ** 0.6 * (1 - 0.5 * s[i])
                for side in (-1, 1):
                    d = angle[i] + side * 1.15
                    tip = (px[i] + size * math.sin(d), py[i] - size * math.cos(d))
                    mid = (px[i] + 0.5 * size * math.sin(d), py[i] - 0.5 * size * math.cos(d))
                    wx, wy = 0.16 * size * math.cos(d), 0.16 * size * math.sin(d)
                    leaf = [(px[i], py[i]), (mid[0] + wx, mid[1] + wy), tip, (mid[0] - wx, mid[1] - wy)]
                    pygame.draw.polygon(self.plants, color, leaf)

    # ------------------------------------------------------------ fireflies
    def sprite(self, rb: int, level: int):
        """Cached light sprite: a tiny hot point (in focus / far) or a soft bokeh disc (defocused)."""
        key = (rb, level)
        if key not in self.sprites:
            r, gain = 0.8 * 1.08 ** rb, level / LEVELS * E_MAX
            size = int(6 * r + 14) if r < 3 else int(1.5 * r + 6)
            yy, xx = np.mgrid[-size:size + 1, -size:size + 1]
            d = np.hypot(xx, yy)
            if r < 3:
                sigma = max(0.9, 0.55 * r)
                f = 2.2 * np.exp(-d ** 2 / (2 * sigma ** 2)) + 0.32 * np.exp(-d / (3 * sigma + 3))
            else:
                edge = max(1.0, 0.05 * r)
                cover = np.clip((r - d) / edge + 0.5, 0, 1)
                rim = 1 + 0.45 * smoothstep(0.7 * r, r, d)
                f = min(0.6, 1.5 * (4 / r) ** 0.7) * cover * rim + 0.05 * (4 / r) ** 0.5 * np.exp(-np.maximum(d - r, 0) / (0.25 * r))
            f = f * gain
            img = f[..., None] * FIREFLY + np.clip(f - 0.9, 0, None)[..., None] * HOT
            self.sprites[key] = (to_surface(img), size)
        return self.sprites[key]

    def fireflies(self, seconds: float, camx: float):
        """Screen position, bokeh radius, depth and light of every firefly at this moment."""
        t = seconds
        wander = (self.wave_amp * np.sin(self.freq * t + self.wave_phase)).sum(2)
        p = self.base + wander
        i = min(seconds / DT, len(self.phases) - 2.0)
        i0, frac = int(i), i - int(i)
        theta = self.phases[i0] * (1 - frac) + self.phases[i0 + 1] * frac
        b = flash(theta)
        p[:, 1] += 0.05 * b                                # the little upward swoop while lit
        sx, sy = self.project(p[:, 0], p[:, 1], p[:, 2], camx)
        z = p[:, 2]
        inv = 1 / z - 1 / FOCUS
        r = np.where(inv > 0, COC * self.k * inv, np.minimum(-inv * COC * self.k * 0.35, 2.0 * self.k))
        r = np.maximum(r, 1.0 * self.k)
        energy = np.clip((6.0 / z) ** 0.6, 0.5, E_MAX)
        light = b * self.amp * energy * smoothstep(self.appear, self.appear + 0.9, t)
        return sx, sy, r, z, light

    def draw_fireflies(self, sx, sy, r, light, pick) -> None:
        rb = np.clip(np.round(np.log(r / 0.8) / math.log(1.08)), 0, None).astype(int)
        level = np.clip(np.round(light / E_MAX * LEVELS), 0, LEVELS).astype(int)
        for i in np.flatnonzero(pick & (level > 0)):
            surf, half = self.sprite(rb[i], level[i])
            self.canvas.blit(surf, (int(sx[i]) - half, int(sy[i]) - half), special_flags=pygame.BLEND_RGB_ADD)

    def light_map(self, sx, sy, weight, radius) -> np.ndarray:
        """Firefly light splatted on a coarse grid and blurred: how much glow reaches each area."""
        c = self.cell
        gw, gh = self.w // c + 1, self.h // c + 1
        grid = np.zeros((gh, gw))
        gx = np.clip(sx // c, 0, gw - 1).astype(int)
        gy = np.clip(sy // c, 0, gh - 1).astype(int)
        inside = (sx > -c) & (sx < self.w + c) & (sy > -c) & (sy < self.h + c)   # off-screen light is lost
        np.add.at(grid, (gy, gx), np.where(inside, weight, 0.0))
        for _ in range(2):
            grid = box_blur(box_blur(grid, radius, 0), radius, 1)
        return grid

    # ------------------------------------------------------------ frame
    def draw(self, seconds: float) -> pygame.Surface:
        t = seconds
        camx = self.camera_x(t)
        layer_x = lambda z: -self.margin - camx * self.focal / z
        c = self.canvas
        # sky, far forest and fog; the dusk darkens into night
        c.blit(self.night, (layer_x(30.0), 0))
        dusk = 1.0 - float(smoothstep(0.0, DUSK_SECONDS, t))
        if dusk > 0:
            self.far.set_alpha(round(255 * dusk))
            c.blit(self.far, (layer_x(30.0), 0))
        drift = (t * 0.018 * self.w) % self.w
        c.blit(self.fog, (-drift, int(self.horizon - 0.17 * self.h)), special_flags=pygame.BLEND_RGB_ADD)

        sx, sy, r, z, light = self.fireflies(t, camx)
        # far -> near, with the trunks, the framing trunks and the grass in between
        self.draw_fireflies(sx, sy, r, light, z >= 13.0)
        c.blit(self.trunks, (layer_x(13.0), 0))
        self.draw_fireflies(sx, sy, r, light, (z >= 5.0) & (z < 13.0))
        c.blit(self.frame, (layer_x(5.0), 0))
        self.draw_fireflies(sx, sy, r, light, (z >= 2.4) & (z < 5.0))
        self.plants.fill((0, 0, 0))
        self.draw_grass(t, camx)
        # soften the mask a little (anti-aliasing and defocus), then darken the canvas through it
        cover = pygame.surfarray.array_red(self.plants) / 255.0
        cover = box_blur(box_blur(cover, 1, 0), 1, 1)
        shadow = np.repeat((255 * (1 - 0.96 * cover))[..., None], 3, 2).astype(np.uint8)
        c.blit(pygame.transform.smoothscale(pygame.surfarray.make_surface(shadow), self.size), (0, 0),
               special_flags=pygame.BLEND_RGB_MULT)
        self.draw_fireflies(sx, sy, r, light, z < 2.4)

        # light that is not a sprite, built at low resolution and added in one pass:
        # the glow of the closest fireflies falling on the grass and ferns around them ...
        close = np.where(z < 6.0, light * (3.0 / z), 0.0)
        lit = self.light_map(sx, sy, close, max(2, round(4 * 16 / self.cell)))
        bounce = to_surface(np.clip(lit * 420, 0, 160)[..., None] * GRASS_ALBEDO, self.half)
        px = pygame.surfarray.pixels3d(bounce)
        px[...] = px * cover[..., None]
        del px
        # ... and a halo around each flash plus a wide lift of the fog when they flash together
        local = self.light_map(sx, sy, light, 2)
        wide = self.light_map(sx, sy, light, 9)
        glow = np.clip(local * 45 + wide * 34, 0, 140)
        bounce.blit(to_surface(glow[..., None] * np.array([0.85, 1.0, 0.55]), self.half), (0, 0),
                    special_flags=pygame.BLEND_RGB_ADD)
        c.blit(pygame.transform.smoothscale(bounce, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        i = min(int(t / DT), len(self.order) - 1)
        self.draw_text(seconds, hud=[f"fireflies {len(z)}", f"in sync {self.order[i]:.0%}"])
        return c


if __name__ == "__main__":
    run(Fireflies, "day06_fireflies", "Fireflies at blue hour learning to flash together (Kuramoto)")
