"""Day 05 - a fireworks show over a city river, shot like a long-lens night photo.

Every star is launched once with a position p0, a velocity v0, air drag k and gravity g, so where it
is at any age a has a closed form (no frame-to-frame state, any frame renders on its own):
    v(a) = v0·e^(-k·a) + g/k·(1 - e^(-k·a))
    p(a) = p0 + v0·(1 - e^(-k·a))/k + g/k·(a - (1 - e^(-k·a))/k)
Trails are the same star sampled a little back in time. Real shell types: peony, chrysanthemum,
willow, palm, ring, crossette (stars that split) and strobing glitter. Smoke clouds drift with the
wind and are lit from inside by the bursts; the river mirrors it all, stretched and rippled.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day05_fireworks.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import numpy as np
import pygame

from daily_common import Scene, mix, run, smoothstep

SEED = 5
GRAVITY = 230.0           # px/s² at the 1440 px reference width
WIND = (22.0, -4.0)       # px/s, drifts the smoke
TRAIL_SAMPLES = 32        # points per trail: the star sampled back in time
SPARK_GAIN = 7.5          # light of one spark sample
EXPOSURE = 1.3
HORIZON = 0.775           # the river bank, as a fraction of the height
EMBER = (1.0, 0.36, 0.08)

COLORS = {"red": (1.0, 0.14, 0.08), "gold": (1.0, 0.60, 0.20), "green": (0.30, 1.0, 0.36),
          "blue": (0.25, 0.40, 1.0), "violet": (0.70, 0.28, 1.0), "silver": (0.92, 0.94, 1.0),
          "cyan": (0.22, 0.88, 1.0), "orange": (1.0, 0.40, 0.06), "pink": (1.0, 0.32, 0.60)}

# kind: stars, speed (px/s), drag k, life (s), trail (s), trail brightness, head brightness
SHELLS = {"peony": (580, 430, 1.55, 1.8, 0.10, 0.35, 1.0),
          "chrysanthemum": (480, 450, 1.45, 1.9, 0.50, 0.45, 0.8),
          "willow": (300, 380, 2.30, 3.9, 2.20, 0.30, 0.5),
          "palm": (14, 340, 0.95, 1.9, 0.90, 1.00, 3.0),
          "ring": (180, 420, 1.40, 1.7, 0.18, 0.45, 1.2),
          "crossette": (20, 360, 1.05, 0.75, 0.30, 0.80, 2.0),
          "strobe": (650, 300, 1.60, 2.6, 0.0, 0.0, 1.4)}

# (start, end, seconds between launches, kinds): calm opening, build-up, finale, golden canopy
ACTS = ((0.2, 7.0, 1.30, ("peony", "chrysanthemum", "ring", "willow", "palm")),
        (7.0, 14.0, 0.62, ("peony", "chrysanthemum", "crossette", "ring", "strobe", "palm")),
        (14.0, 19.5, 0.36, ("chrysanthemum", "crossette", "strobe", "peony", "willow", "ring")),
        (19.5, 22.4, 0.10, ("chrysanthemum", "peony", "strobe", "crossette", "palm", "ring")),
        (22.4, 23.4, 0.09, ("willow",)))


def fly(x, y, vx, vy, k, g, a):
    """Closed-form position after age a under drag k and gravity g (y points down)."""
    decay = (1 - np.exp(-k * a)) / k
    return x + vx * decay, y + vy * decay + g / k * (a - decay)


def speed(vx, vy, k, g, a):
    """Closed-form velocity after age a."""
    e = np.exp(-k * a)
    return vx * e, vy * e + g / k * (1 - e)


def resize_matrix(n_out: int, n_in: int) -> np.ndarray:
    """(n_out, n_in) bilinear resampling weights, so an image resizes with two matrix products."""
    pos = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
    lo = pos.astype(int)
    m = np.zeros((n_out, n_in), np.float32)
    m[np.arange(n_out), lo] = 1 - (pos - lo)
    m[np.arange(n_out), np.minimum(lo + 1, n_in - 1)] += pos - lo
    return m


def box(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Box blur of radius r along one axis of an array of any rank (running sum)."""
    pad = [(r + 1, r) if i == axis else (0, 0) for i in range(a.ndim)]
    total = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
    n = a.shape[axis]
    out = np.take(total, np.arange(2 * r + 1, 2 * r + 1 + n), axis) - np.take(total, np.arange(n), axis)
    return (out / (2 * r + 1)).astype(np.float32)


def blur(a: np.ndarray, r: int) -> np.ndarray:
    return box(box(a, r, 0), r, 1)


def hash01(*v):
    """Cheap deterministic noise in 0..1 from any number of arrays."""
    x = sum(np.asarray(p) * f for p, f in zip(v, (12.9898, 78.233, 37.719)))
    return np.sin(x) * 43758.5453 % 1.0


class Fireworks(Scene):
    TITLE, DAY = "fireworks · 40,000 sparks of physics", 5
    LINES = ("here's to the small wins too", "to every quiet comeback",
             "light it up, you earned this", "same sky, brighter year")
    LINE_START = 2.0
    BACKGROUND = (2, 3, 8)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self.s = width / 1440                       # world units scale with the canvas
        self.half = (height // 2, width // 2)       # sparks are splatted at half resolution
        self.low = (height // 8, width // 8)        # smoke and glow live at 1/8 resolution
        self.up_y = resize_matrix(self.half[0], self.low[0])
        self.up_x = resize_matrix(self.half[1], self.low[1]).T.copy()
        self.bank = int(height * HORIZON)
        self.rng = np.random.default_rng(SEED)
        self.stars: dict[str, list] = {key: [] for key in ("tb", "x", "y", "vx", "vy", "k", "life", "trail",
                                                           "trail_rt", "head", "c0", "c1", "strobe", "seed")}
        self.bursts = []                            # (time, x, y, radius, r, g, b) for smoke and flashes
        for start, end, step, kinds in ACTS:
            for i, t in enumerate(np.arange(start, end, step)):
                self.shell(kinds[(i + int(start)) % len(kinds)], t + self.rng.uniform(-0.2, 0.2) * step)
        self.stars = {key: np.concatenate(v).astype(np.float32) for key, v in self.stars.items()}
        self.bursts = np.array(self.bursts, np.float32)
        self.total = len(self.stars["tb"])
        trail = self.stars["trail"]                 # long trails get many samples, glitter just one
        self.groups = [(np.nonzero(trail == 0)[0], 1), (np.nonzero((trail > 0) & (trail < 0.2))[0], 6),
                       (np.nonzero((trail >= 0.2) & (trail < 1.5))[0], TRAIL_SAMPLES),
                       (np.nonzero(trail >= 1.5)[0], 3 * TRAIL_SAMPLES // 2)]
        self.build_city()
        self.build_sky()
        hdr = np.linspace(0, 12, 4096)              # tone curve as a lookup table
        self.lut = (np.clip((1 - np.exp(-hdr * EXPOSURE)) ** 0.8, 0, 1) * 255).astype(np.uint8)

    # ------------------------------------------------------------------ choreography
    def add(self, tb, x, y, vx, vy, k, life, trail, trail_rt, head, c0, c1, strobe=0.0):
        n = len(vx)
        for key, value in (("tb", tb), ("x", x), ("y", y), ("vx", vx), ("vy", vy), ("k", k), ("life", life),
                           ("trail", trail), ("trail_rt", trail_rt), ("head", head), ("strobe", strobe)):
            self.stars[key].append(np.broadcast_to(np.asarray(value, float), (n,)).copy())
        self.stars["c0"].append(np.broadcast_to(np.asarray(c0, float), (n, 3)).copy())
        self.stars["c1"].append(np.broadcast_to(np.asarray(c1, float), (n, 3)).copy())
        self.stars["seed"].append(self.rng.random(n))

    def shell(self, kind: str, launch: float) -> None:
        """One mortar: a rocket with a sparkling tail, then a burst of `kind` stars."""
        rng, s, g = self.rng, self.s, GRAVITY * self.s
        w, h = self.size
        finale = launch > 19.5
        size = rng.uniform(0.8, 1.15) * (1.05 if finale else 1.0)
        rise = rng.uniform(1.1, 1.5)
        x0, y0 = w * rng.uniform(0.15, 0.85), self.bank - 40 * s
        bx, by = x0 + rng.uniform(-60, 60) * s, h * rng.uniform(0.22, 0.44)
        k_r = 0.6                                   # rocket: solve v0 so it reaches (bx, by) at `rise`
        decay = (1 - np.exp(-k_r * rise)) / k_r
        vx0 = (bx - x0) / decay
        vy0 = (by - y0 - g / k_r * (rise - decay)) / decay
        gold = COLORS["gold"]
        self.add(launch, x0, y0, [vx0], vy0, k_r, rise, 0.30, 0.9, 1.5, (1.0, 0.85, 0.6), gold)
        ages = rng.uniform(0, rise, 50)             # sparks shed along the rocket's path
        px, py = fly(x0, y0, vx0, vy0, k_r, g, ages)
        dvx, dvy = speed(vx0, vy0, k_r, g, ages)
        kick = rng.normal(0, 30, (2, 50)) * s
        self.add(launch + ages, px, py, dvx * 0.1 + kick[0], dvy * 0.1 + kick[1],
                 2.5, rng.uniform(0.2, 0.6, 50), 0.1, 0.5, 0.5, gold, EMBER)

        count, v, k, life, trail, trail_rt, head = SHELLS[kind]
        names = list(COLORS)
        c0, c1 = (COLORS[names[i]] for i in rng.integers(len(names), size=2))
        if kind in ("willow", "palm"):
            c0, c1 = (1.0, 0.70, 0.32), gold
        if kind == "strobe":
            c0 = c1 = COLORS["silver"]
        tb = launch + rise
        n = int(count * (1.45 if finale else 1.0))
        if kind == "ring":                          # a circle in a randomly tilted plane
            ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
            tilt, spin = rng.uniform(0.2, 1.2), rng.uniform(0, np.pi)
            dx, dy = np.cos(ang), np.sin(ang) * np.cos(tilt)
            dx, dy = dx * np.cos(spin) - dy * np.sin(spin), dx * np.sin(spin) + dy * np.cos(spin)
        else:                                       # Fibonacci sphere, jittered, seen from the side
            i = np.arange(n) + 0.5
            z = 1 - 2 * i / n
            phi = i * np.pi * (3 - 5 ** 0.5) + rng.normal(0, 0.08, n)
            dx, dy = np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi)
        sp = v * s * size * rng.uniform(0.92, 1.06, n)
        bvx, bvy = speed(vx0, vy0, k_r, g, rise)
        lives = life * rng.uniform(0.85, 1.15, n)
        self.add(tb, bx, by, bvx * 0.2 + dx * sp, bvy * 0.2 + dy * sp, k, lives, trail, trail_rt,
                 head, c0, c1, 1.0 if kind == "strobe" else 0.0)
        if kind == "crossette":                     # each star splits in four at the end of its life
            sx, sy = fly(bx, by, dx * sp, dy * sp, k, g, lives)
            svx, svy = speed(dx * sp, dy * sp, k, g, lives)
            for j in range(4):
                a = np.arctan2(svy, svx) + np.pi / 4 + j * np.pi / 2
                self.add(tb + lives, sx, sy, svx + np.cos(a) * 170 * s, svy + np.sin(a) * 170 * s,
                         1.7, 1.0, 0.30, 0.7, 1.3, c0, gold)
        if kind in ("peony", "ring", "palm"):       # a pistil: small inner sphere of a second colour
            m = n // 3 + 40
            ang = rng.uniform(0, 2 * np.pi, m)
            rad = np.sqrt(rng.random(m)) * 0.45 * v * s * size
            self.add(tb, bx, by, np.cos(ang) * rad, np.sin(ang) * rad, 1.5, 1.3, 0.06, 0.3, 0.8, c1, c1)
        self.bursts.append((tb, bx, by, v * s * size / k, *mix(np.array(c0), np.array(c1), 0.5)))

    # ------------------------------------------------------------------ static layers
    def build_city(self) -> None:
        """Skyline in two depth layers, floors of lit windows, setbacks, spires and street lamps."""
        rng, (w, h), s = self.rng, self.size, self.s
        top = int(h * 0.40)
        band, bank = h - top, self.bank - top
        albedo, glow = np.zeros((band, w, 3), np.float32), np.zeros((band, w, 3), np.float32)
        mask = np.zeros((band, w), np.float32)
        self.beacons = []
        for layer, (base, tone, dim) in enumerate(((90, 0.022, 0.45), (15, 0.010, 1.0))):
            x = -rng.uniform(0, 80) * s
            while x < w:
                bw, tall = rng.uniform(45, 160) * s, rng.random() < 0.12
                bh = (rng.uniform(190, 300) if tall else rng.uniform(20, 140)) * s + base * s
                x0, x1, y0 = int(max(x, 0)), int(min(x + bw, w)), int(bank - bh)
                cut = int((x1 - x0) * rng.uniform(0.15, 0.3)) if rng.random() < 0.35 else 0
                albedo[y0:bank, x0:x1] = tone * rng.uniform(0.7, 1.3) * np.array([0.8, 0.9, 1.2])
                mask[y0:bank, x0:x1], glow[y0:bank, x0:x1] = 1, 0
                if cut:                             # a setback: the top floors are narrower
                    for xs in (slice(x0, x0 + cut), slice(x1 - cut, x1)):
                        mask[y0:y0 + int(bh * 0.2), xs] = 0
                        albedo[y0:y0 + int(bh * 0.2), xs] = 0
                if tall:                            # spire with a red aviation light
                    cx = (x0 + x1) // 2
                    mask[y0 - int(55 * s):y0, cx - 1:cx + 2] = 1
                    self.beacons.append((cx, top + y0 - int(55 * s)))
                office = rng.random() < 0.4         # offices: cool strips; homes: scattered warm
                cw, ch = int(rng.uniform(7, 11) * s), int(rng.uniform(10, 14) * s)
                hue = np.array((0.75, 0.88, 1.0) if office else (1.0, 0.68, 0.38))
                for wy in range(y0 + ch, bank - ch, ch):
                    floor = rng.uniform(0, 0.5 if office else 0.3) * (rng.random() < 0.7)
                    lit = rng.random(max(0, (x1 - x0 - 2 * cw) // cw)) < floor
                    for wx in x0 + cw + cw * np.nonzero(lit)[0]:
                        glow[wy:wy + ch // 2, wx:wx + max(2, cw // 2)] = hue * rng.uniform(0.06, 0.35) * dim
                x += bw + rng.uniform(-12, 10) * s
        mask[bank:] = 0                             # the embankment with a row of warm street lamps
        wall = slice(bank - int(12 * s), bank)
        mask[wall], albedo[wall], glow[bank - int(16 * s):bank] = 1, 0.01, 0
        lamps = np.arange(20 * s, w, 70 * s)
        self.lamps = (lamps + rng.uniform(-18, 18, len(lamps)) * s).astype(int).clip(4, w - 4)
        for lx in self.lamps:
            glow[bank - int(17 * s):bank - int(13 * s), lx - 2:lx + 2] = (1.6, 1.0, 0.45)
        self.city_top = top
        rgba = np.dstack([self.tone(albedo * 0.4 + glow), mask * 255]).astype(np.uint8)
        self.city = pygame.image.frombuffer(rgba.tobytes(), (w, band), "RGBA").convert_alpha()
        lit = albedo * (smoothstep(band, 0, np.arange(band)) ** 0.5)[:, None, None] * 5
        lit = (np.clip(lit, 0, 1) * 255).astype(np.uint8)
        self.city_lit = pygame.surfarray.make_surface(lit.swapaxes(0, 1))
        hw = self.half[1]                           # half-res copies for the reflection
        self.half_mask = mask[::2, ::2][:, :hw, None]
        self.half_city = (albedo * 0.4 + glow)[::2, ::2][:, :hw]
        self.half_albedo = albedo[::2, ::2][:, :hw]

    def build_sky(self) -> None:
        """Night sky with city light pollution, a smoke-noise texture and lamp streaks on the water."""
        hh, hw = self.half
        y = np.linspace(0, 1, hh)[:, None]
        self.sky = (mix(np.array([0.004, 0.006, 0.016]), np.array([0.05, 0.032, 0.04]),
                        smoothstep(0.25, HORIZON, y) ** 2) * np.ones((hw, 1))).astype(np.float32)
        ly, lx = self.low
        noise = np.zeros((ly * 2, lx * 2), np.float32)
        for octave in (3, 6, 12, 24, 48):           # fractal value noise, tiles twice the frame
            grid = self.rng.random((octave * 2, octave * 2)).astype(np.float32)
            up = resize_matrix(ly * 2, octave * 2), resize_matrix(lx * 2, octave * 2)
            noise += up[0] @ grid @ up[1].T / octave ** 0.6
        self.noise = smoothstep(0.3, 1.0, noise / noise.max()) ** 1.5
        rows = hh - self.bank // 2                  # each street lamp leaves a long streak on the water
        r = np.arange(rows)[:, None]
        xs = np.arange(hw)[None, :]
        streaks = sum(np.exp(-((xs - lx / 2) / 1.4) ** 2) * self.rng.uniform(0.1, 0.4) for lx in self.lamps)
        streaks = streaks * np.exp(-r / (rows * 0.35))
        self.streaks = (streaks[..., None] * np.array([0.5, 0.3, 0.12])).astype(np.float32)

    def tone(self, hdr: np.ndarray) -> np.ndarray:
        """Film-like tone curve, linear light -> 0..255 (exact form of the lookup table)."""
        return np.clip((1 - np.exp(-hdr * EXPOSURE)) ** 0.8, 0, 1) * 255

    def upsample(self, a: np.ndarray) -> np.ndarray:
        """1/8-res (h, w, 3) -> half-res, bilinear, as two matrix products."""
        a = a.astype(np.float32)
        return np.stack([self.up_y @ a[..., c] @ self.up_x for c in range(3)], -1)

    # ------------------------------------------------------------------ per frame
    def points(self, seconds: float, live: np.ndarray, samples: int):
        """Positions, weights and colours of `samples` points along each live star's trail."""
        st, g = self.stars, GRAVITY * self.s
        a0, life, seed = seconds - st["tb"][live, None], st["life"][live, None], st["seed"][live, None]
        j = np.arange(samples, dtype=np.float32) / samples
        jitter = hash01(seed * 91 + j * 7, np.floor(seconds * 30)) * (j > 0) / samples  # trails shimmer
        a = a0 - (j + jitter) * st["trail"][live, None]                     # the star, back in time
        x, y = fly(st["x"][live, None], st["y"][live, None], st["vx"][live, None], st["vy"][live, None],
                   st["k"][live, None], g, np.maximum(a, 0))
        u = a / life                                                         # 0..1 through its burn
        burn = smoothstep(0, 0.05, a) * (1 - smoothstep(0.7, 1.0, u))
        flicker = 1 + 0.6 * np.sin(a * 47 + seed * 60) * smoothstep(0.5, 1.0, u) * (j == 0)  # burn-out
        blink = 1.0
        if st["strobe"][live].any():                                         # glitter: on/off at 14 Hz
            tick = np.floor((st["tb"][live, None] + a) * 14)
            blink = 2.5 * (hash01(seed * 50, tick) > 0.6) * smoothstep(0.4, 0.8, a)
        fade = np.where(j == 0, st["head"][live, None], st["trail_rt"][live, None] * (1 - j) ** 1.5)
        color = mix(st["c0"][live, None], st["c1"][live, None], smoothstep(0.3, 0.7, u))
        color = mix(color, np.array(EMBER, np.float32), 0.6 * j)            # trails cool to embers
        return x.ravel(), y.ravel(), (burn * flicker * blink * fade).ravel(), color.reshape(-1, 3)

    def sparks(self, seconds: float) -> tuple[np.ndarray, int]:
        """Every live star and its trail, splatted with bilinear weights into a half-res buffer."""
        hh, hw = self.half
        age = seconds - self.stars["tb"]
        alive = (age >= 0) & (age < self.stars["life"] + self.stars["trail"])
        parts = [self.points(seconds, ids[alive[ids]], n) for ids, n in self.groups if alive[ids].any()]
        if not parts:
            return np.zeros((hh, hw, 3), np.float32), 0
        x, y, wgt, col = (np.concatenate(p) for p in zip(*parts))
        px, py, wgt = x / 2 - 0.5, y / 2 - 0.5, wgt * SPARK_GAIN
        keep = (wgt > 0.02) & (px >= 0) & (px < hw - 1) & (py >= 0) & (py < hh - 1)
        px, py, wgt, col = px[keep], py[keep], wgt[keep], col[keep]
        ix, iy = px.astype(int), py.astype(int)
        fx, fy = px - ix, py - iy
        idx = np.concatenate([iy * hw + ix, iy * hw + ix + 1, (iy + 1) * hw + ix, (iy + 1) * hw + ix + 1])
        corner = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        corner *= np.tile(wgt, 4)
        light = np.stack([np.bincount(idx, corner * np.tile(col[:, c], 4), hh * hw) for c in range(3)], -1)
        return light.reshape(hh, hw, 3).astype(np.float32), int(alive.sum())

    def smoke(self, seconds: float, glow_wide: np.ndarray, flash: np.ndarray) -> np.ndarray:
        """Drifting smoke clouds and a growing haze bank, lit by the bursts' own light."""
        ly, lx = self.low
        yy, xx = np.mgrid[0:ly, 0:lx].astype(np.float32) * 8
        density = 0.5 * smoothstep(0.5, HORIZON, yy / self.size[1]) * (0.2 + 0.8 * seconds / 25)
        for t0, bx, by, radius, *_ in self.bursts[self.bursts[:, 0] < seconds][-40:]:
            age = seconds - t0
            cx, cy = bx + WIND[0] * self.s * age, by + WIND[1] * self.s * age
            r = radius * (0.3 + 0.55 * (1 - np.exp(-age * 1.1))) + 10 * self.s * age
            density = density + 0.9 * np.exp(-age / 9) * smoothstep(0, 0.6, age) * \
                np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r))
        ox, oy = int(seconds * WIND[0] / 8) % lx, int(-seconds * WIND[1] / 8) % ly
        density = (1 - np.exp(-density)) * self.noise[oy:oy + ly, lx - ox:2 * lx - ox]   # optical depth
        light = 0.004 + np.minimum(glow_wide, 0.8) * 2.2 + flash * 0.01
        return density[..., None] * light

    def flash(self, seconds: float) -> np.ndarray:
        """Colour of the light thrown on smoke and buildings: a sharp flash plus the burning stars."""
        age = np.maximum(seconds - self.bursts[:, 0], 0)
        power = np.where(seconds >= self.bursts[:, 0], 2.0 * np.exp(-age * 7) + 0.3 * np.exp(-age * 1.3), 0)
        return (power[:, None] * self.bursts[:, 4:7]).sum(0).astype(np.float32)

    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.size
        hh, hw = self.half
        light, live = self.sparks(seconds)
        small = light.reshape(hh // 4, 4, hw // 4, 4, 3).mean((1, 3))      # 1/8 res copy for the glow
        glow_wide = blur(blur(small, 16), 16)
        flash = self.flash(seconds)
        haze = blur(blur(small, 2), 2) * 0.35 + glow_wide * 0.45 + self.smoke(seconds, glow_wide, flash)
        hdr = self.sky + light + self.upsample(haze)
        top, bank = self.city_top // 2, self.bank // 2                     # the city at half res
        n = hh - top
        city = self.half_city[:n] + self.half_albedo[:n] * np.minimum(flash, 3) * 0.8
        hdr[top:] += (city - hdr[top:]) * self.half_mask[:n]
        rows = np.arange(hh - bank)                                         # river: a stretched mirror
        src = np.clip(bank - 1 - (rows * 1.7).astype(int), 0, hh - 1)
        depth = rows + 4.0
        ripple = (1.5 + rows * 0.05) * np.sin(700 / depth + seconds * 1.7)
        ripple += 1.2 * np.sin(rows * 0.7 - seconds * 3)
        cols = np.clip(np.arange(hw)[None, :] + ripple.astype(int)[:, None], 0, hw - 1)
        mirror = blur(box(hdr[src[:, None], cols], 6, 0), 1)
        bands = (0.5 + 0.5 * np.sin(1100 / depth - seconds * 2.3) ** 2)[:, None, None]
        hdr[bank:] = 0.003 + (mirror * (0.8 - 0.4 * rows / len(rows))[:, None, None] + self.streaks) * bands
        index = np.minimum(hdr * (4095 / 12), 4095).astype(np.int16)
        frame = pygame.surfarray.make_surface(self.lut[index].swapaxes(0, 1))
        self.canvas.blit(pygame.transform.smoothscale(frame, (w, h)), (0, 0))
        self.canvas.blit(self.city, (0, self.city_top))                     # crisp silhouettes on top
        lit = self.city_lit.copy()
        lit.fill(tuple(int(v) for v in np.clip(flash * 45, 0, 255)), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(lit, (0, self.city_top), special_flags=pygame.BLEND_RGB_ADD)
        for i, (bx, by) in enumerate(self.beacons):                         # blinking aviation lights
            if (seconds * 0.8 + i * 0.37) % 1 < 0.4:
                pygame.draw.circle(self.canvas, (255, 50, 30), (bx, by), max(2, round(2.5 * self.s)))
        self.draw_vignette(0.4)
        shells = int((self.bursts[:, 0] <= seconds).sum())
        self.draw_text(seconds, hud=[f"shells {shells:>3}/{len(self.bursts)}", f"stars  {live:>6,}"])
        return self.canvas


if __name__ == "__main__":
    run(Fireworks, "day05_fireworks", "Fireworks over a city river: closed-form spark physics")
