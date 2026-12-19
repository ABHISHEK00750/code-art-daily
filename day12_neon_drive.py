"""Day 12 - neon drive, a night road that never ends.

An old CRT clicks on: a dot, a line, then the picture. A striped sun sinks behind
wireframe mountains while the car glides down an endless neon grid. Palms and a
far skyline slide past, oncoming headlights streak by, and the road sways gently
through long curves. Everything sits under bloom, scanlines and a little colour
fringing, like a tape that was played one time too many.

How it works:
  * the floor is never drawn as lines: every pixel below the horizon is inverted
    back onto the ground plane (z = height * focal / y), and the grid, the road
    edges and the dashes are measured there in world units, then converted to
    pixels so each line is anti-aliased and keeps its true perspective width;
  * the bend of the road is a sideways offset that grows with distance, and the
    camera rolls into each curve - every layer uses the same roll and pan;
  * palms, cars and mountains are projected with the same camera, the sky is
    shaded at 1/6 resolution (it is smooth), then bloom, scanlines and the CRT power-on.

    python day12_neon_drive.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day12_neon_drive.py --landscape  # 16:9 scene only
    python day12_neon_drive.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, run, smoothstep, glow_sprite

# ---------------------------------------------------------------- the world (units ~ 2 m)
CAM_HEIGHT = 3.2        # eye height above the road
GRID = 2.0              # size of a floor tile
LINE = 0.045            # half width of a grid line
ROAD = 2.6              # half width of the road
DASH = 4.0              # centre dash period
SPEED = 14.0            # cruising speed, units per second
BEND = 0.0015           # strength of the curves
ROLL = 24.0             # camera roll per unit of bend (radians)
FLOOR_RES = 0.75        # floor and sun are shaded at 3/4 resolution, then smooth-scaled

MAGENTA = np.array([255, 46, 196], np.float32)
CYAN = np.array([50, 225, 255], np.float32)
GOLD = np.array([255, 196, 90], np.float32)
HAZE = np.array([120, 34, 112], np.float32)
SKY_TOP, SKY_MID = np.array([5, 3, 22], np.float32), np.array([52, 12, 82], np.float32)
SUN_TOP, SUN_BOTTOM = np.array([255, 238, 120], np.float32), np.array([255, 40, 150], np.float32)


def ss(lo, hi, x):
    """float32 smoothstep for the big per-pixel arrays (the shared one works in float64)."""
    t = np.clip((x - lo) * (1.0 / (hi - lo)), 0, 1)
    return t * t * (3 - 2 * t)


def blur(image: np.ndarray, r: int) -> np.ndarray:
    """Two-pass box blur of an (w, h, 3) image (close to a gaussian)."""
    out = np.empty_like(image)
    for c in range(3):
        f = image[..., c]
        for _ in range(2):
            f = box_blur(box_blur(f, r, 0), r, 1)
        out[..., c] = f
    return out


def ridge(rng, x: np.ndarray, octaves: int = 5) -> np.ndarray:
    """Fractal mountain profile in 0..1 from random-phase sines."""
    h = np.zeros_like(x)
    for o in range(octaves):
        f = 0.018 * 2.0 ** o
        h += (1 - np.abs(np.sin(x * f + rng.uniform(0, TAU)))) / 1.8 ** o
    h -= h.min()
    return h / h.max()


class NeonDrive(Scene):
    TITLE, DAY = "neon drive  ·  one ground plane, inverted per pixel", 12
    LINES = ("the road hums in a colour with no name",
             "every mile is drawn in light",
             "we never catch the sun",
             "and nobody wants the night to end")
    BACKGROUND = (5, 3, 18)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        w, h = self.size
        rng = np.random.default_rng(12)
        self.cx, self.hy = w / 2, h * (0.53 if portrait else 0.58)    # roll pivot = horizon centre
        self.focal = 1100 * w / 1440 if portrait else 1.1 * h
        self.sun_r = 0.23 * w if portrait else 0.16 * w
        # distance travelled: speed ramps up during the intro, integrated once
        self.t_tab = np.linspace(0, 30, 3001)
        speed = SPEED * smoothstep(0.6, 3.8, self.t_tab)
        self.d_tab = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 * 0.01)])
        # the floor is shaded level (so depth is per row) and then rotated by the roll,
        # with a margin so the rotated corners stay covered; columns x rows, like surfarray
        q, mx = FLOOR_RES, int(0.07 * (h - self.hy)) + 8
        rows = h - self.hy + int(0.06 * w) + 8
        self.fu = ((np.arange(int((w + 2 * mx) * q), dtype=np.float32) + 0.5) / q - w / 2 - mx)[:, None]
        self.fv = ((np.arange(int(rows * q), dtype=np.float32) + 0.5) / q - 1.5)[None, :]
        q = 6
        su, sv = np.meshgrid((np.arange(w // q, dtype=np.float32) + 0.5) * q - self.cx,
                             (np.arange(h // q, dtype=np.float32) + 0.5) * q - self.hy, indexing="ij")
        self.su, self.sv = su, sv
        self.stars = np.column_stack([rng.uniform(-w, w, 340), -self.hy * rng.uniform(0.05, 1.0, 340) ** 0.8,
                                      rng.uniform(0.2, 1.0, 340) ** 2, rng.uniform(0, TAU, 340)])
        self.star_sprites = [glow_sprite(r, c) for r, c in ((1.6, (150, 140, 190)), (2.4, (210, 200, 255)),
                                                           (3.4, (255, 235, 255)))]
        self._mountains(rng)
        self.cities = [self._city(rng, 28, 82, 86, 18), self._city(rng, -80, -46, 104, 11)]
        # palms: two rows, far apart enough to keep coming for the whole reel
        n = 36
        side = np.tile([-1, 1], n // 2)
        self.palms = [(int(sd), 50 + i * 13 + rng.uniform(-3, 3), ROAD + 3.4 + rng.uniform(0, 2.5),
                       self._palm(rng, sd)) for i, sd in enumerate(side)]
        # oncoming cars: spawn times, and two cars ahead in our own lane
        self.cars = np.cumsum(rng.uniform(2.2, 4.2, 12)) + 3.2
        self.glows: dict[tuple, pygame.Surface] = {}
        # CRT mask: scanlines x darker bottom (for the text) x vignette, built once
        rows = np.array([1.0, 0.97, 0.88, 0.97], np.float32)[np.arange(h) % 4]
        bottom = 1 - 0.42 * smoothstep(0.7, 1.0, np.arange(h) / h)
        y, x = np.mgrid[0:h, 0:w]
        d = np.hypot((x / w - 0.5) * 1.5, (y / h - 0.5) * 1.15)
        mask = (rows * bottom)[:, None] * (1 - 0.55 * smoothstep(0.38, 0.95, d))
        self.crt_mask = pygame.surfarray.make_surface((np.repeat(mask.T[..., None], 3, 2) * 255).astype(np.uint8))

    # ------------------------------------------------------------ precomputed geometry
    def _mountains(self, rng) -> None:
        """Wireframe mountain mesh: rows far -> near, low in the middle so the sun shows."""
        self.mx = np.linspace(-170, 170, 58)
        self.mz = np.array([132, 118, 104, 92, 82])
        profile = [0.9, 1.0, 0.75, 0.4, 0.0]
        valley = 0.3 + 0.7 * smoothstep(8, 75, np.abs(self.mx))
        self.mh = np.array([26 * p * valley * (0.25 + 0.75 * ridge(rng, self.mx)) for p in profile])

    def _city(self, rng, x0, x1, z, tallest) -> tuple:
        """A far skyline pre-rendered with lit windows; returns (surface, world anchor)."""
        s = self.focal / z
        w, h = int((x1 - x0) * s) + 4, int((tallest + 3) * s)
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        x = 0.0
        while x < (x1 - x0) - 1:
            bw = rng.uniform(1.6, 4.4)
            bh = tallest * rng.uniform(0.25, 1.0) ** 1.4
            r = pygame.Rect(int(x * s), int(h - bh * s), max(2, int(bw * s) - 1), int(bh * s))
            surf.fill((12, 6, 30, 255), r)
            for wy in range(r.top + 4, r.bottom - 3, 5):
                for wx in range(r.left + 3, r.right - 2, 4):
                    if rng.random() < 0.22:
                        c = ((255, 196, 120), (120, 220, 255), (255, 90, 200))[rng.integers(3)]
                        surf.fill((*c, int(rng.uniform(90, 230))), (wx, wy, 2, 2))
            if rng.random() < 0.4:
                pygame.draw.line(surf, (*(int(v) for v in (CYAN if rng.random() < 0.5 else MAGENTA)), 220),
                                 r.topleft, (r.right - 1, r.top), 2)
            x += bw + rng.uniform(0, 0.6)
        return surf, (x0, z, w, h)

    def _palm(self, rng, side) -> list[np.ndarray]:
        """Palm silhouette in world units (x right, y up, base at 0): trunk + feathery fronds."""
        height, lean = rng.uniform(7.5, 10.5), -side * rng.uniform(0.6, 2.2)
        t = np.linspace(0, 1, 14)
        cx, cy = lean * t ** 2, height * t
        wd = 0.30 * (1 - t) + 0.14
        trunk = np.vstack([np.column_stack([cx - wd, cy]), np.column_stack([cx + wd, cy])[::-1]])
        parts, top = [trunk], np.array([cx[-1], cy[-1]])
        for a in np.linspace(-0.25, math.pi + 0.25, 11) + rng.uniform(-0.1, 0.1, 11):
            length = rng.uniform(2.6, 3.8) * (0.75 + 0.25 * abs(math.cos(a)))
            droop = 0.35 + 0.55 * abs(math.cos(a))           # side fronds hang lower
            s = np.linspace(0, 1, 24)
            spine = top + np.column_stack([np.cos(a) * length * s, np.sin(a) * length * s - droop * s ** 2 * length])
            d = np.gradient(spine, axis=0)
            nrm = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(d[:, 0], d[:, 1])[:, None]
            width = 0.36 * np.sin(np.pi * s ** 0.8) ** 0.7 * (1 - 0.35 * s)   # broad base, thin tip
            parts.append(np.vstack([spine + nrm * width[:, None], (spine - nrm * width[:, None])[::-1]]))
        return parts

    def glow(self, radius: float, color) -> pygame.Surface:
        key = (int(radius / 3) * 3 + 3, tuple(color))
        if key not in self.glows:
            self.glows[key] = glow_sprite(key[0], color)
        return self.glows[key]

    # ------------------------------------------------------------ camera
    def state(self, s: float) -> dict:
        bend = BEND * (math.sin(TAU * (s - 6) / 13) + 0.35 * math.sin(TAU * (s - 6) / 5.3))
        bend *= float(smoothstep(5, 8.5, s))
        roll = -ROLL * bend
        return dict(bend=bend, roll=roll, c=math.cos(roll), sn=math.sin(roll),
                    pan=bend * 80 * self.focal, dist=float(np.interp(s, self.t_tab, self.d_tab)))

    def screen(self, st, u, v):
        """Rotate camera-space pixel offsets by the roll and move them to the canvas."""
        c, sn = st["c"], st["sn"]
        return self.cx + u * c - v * sn, self.hy + u * sn + v * c

    def project(self, st, x, y, z):
        """World point (road-relative x, height y, distance z) -> canvas pixel."""
        zc = np.minimum(z, 400)
        xw = x + st["bend"] * zc * zc / (1 + zc / 80)
        return self.screen(st, xw * self.focal / z, (CAM_HEIGHT - y) * self.focal / z)

    # ------------------------------------------------------------ layers
    def sky(self, st, sun_v, glow) -> None:
        c, sn = st["c"], st["sn"]
        vr = self.sv * c - self.su * sn                   # height in the rolled frame
        t = np.clip(-vr / self.hy, 0, 1)[..., None]
        col = HAZE + (SKY_MID - HAZE) * ss(0, 0.35, t) + (SKY_TOP - SKY_MID) * ss(0.25, 1, t)
        sx, sy = st["pan"], sun_v
        r = np.hypot(self.su * c + self.sv * sn - sx, vr - sy)
        col = col + (np.exp(-np.maximum(r - self.sun_r, 0) / (0.8 * self.sun_r)) * 0.6 * glow)[..., None] \
            * np.array([255, 70, 140], np.float32)
        col = col + (np.exp(-np.abs(vr) / 22) * 0.6)[..., None] * np.array([255, 90, 180], np.float32)
        small = pygame.surfarray.make_surface(np.clip(col * glow ** 0.3, 0, 255).astype(np.uint8))
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0))

    def draw_stars(self, st, s, fade) -> None:
        u, v, b, ph = self.stars.T
        x, y = self.screen(st, u + st["pan"] * 0.6, v)
        tw = b * (0.6 + 0.4 * np.sin(s * (1.5 + 3 * b) + ph)) * fade * smoothstep(0, 120, -v)
        for xi, yi, ti in zip(x, y, tw):
            if ti > 0.08 and 0 <= xi < self.size[0]:
                spr = self.star_sprites[min(2, int(ti * 3))]
                self.canvas.blit(spr, spr.get_rect(center=(xi, yi)), special_flags=pygame.BLEND_RGB_ADD)

    def sun(self, st, sun_v, s) -> None:
        """Striped sun: AA disc with gaps that widen downwards and drift slowly."""
        R, c, sn, q = self.sun_r, st["c"], st["sn"], FLOOR_RES
        x0, y0 = self.screen(st, st["pan"], sun_v)
        b = int(R) + 3
        lx0, ly0 = int(x0) - b, int(y0) - b
        y1 = min(2 * b, int(self.hy + 0.1 * self.size[0]) - ly0)    # below that the floor covers it
        if y1 <= 0:
            return
        n = int(2 * b * q)
        X, Y = np.meshgrid((np.arange(n, dtype=np.float32) + 0.5) / q + lx0 - x0,
                           (np.arange(int(y1 * q), dtype=np.float32) + 0.5) / q + ly0 - y0, indexing="ij")
        lx, ly = X * c + Y * sn, -X * sn + Y * c          # sun-local, stripes stay level
        disc = np.clip((R - np.hypot(lx, ly)) * q + 0.5, 0, 1)
        p = (ly / R + s * 0.035) * 9
        fr, step = p % 1, R / 9 * q
        gap = 0.6 * ss(-0.6 * R, 0.7 * R, ly)
        inside = np.clip(np.minimum(fr * step, (gap - fr) * step) + 0.5, 0, 1)
        tone = ss(-R, R, ly)[..., None]
        rgb = SUN_TOP + (SUN_BOTTOM - SUN_TOP) * tone
        surf = pygame.Surface(X.shape, pygame.SRCALPHA)
        pygame.surfarray.pixels3d(surf)[:] = np.clip(rgb, 0, 255).astype(np.uint8)
        pygame.surfarray.pixels_alpha(surf)[:] = (disc * (1 - inside) * 255).astype(np.uint8)
        self.canvas.blit(pygame.transform.smoothscale(surf, (2 * b, y1)), (lx0, ly0))

    def floor(self, st, sun_v, reveal, master) -> None:
        """Every pixel below the horizon -> ground point -> AA grid, road lines, sun glare."""
        f, q = self.focal, FLOOR_RES
        u, v = self.fu, self.fv                           # column offset (n, 1), depth below horizon (1, m)
        # per row: the inversion pixel row -> distance, and everything that only depends on it
        z = (CAM_HEIGHT * f) / np.maximum(v, 0.35)
        zc = np.minimum(z, 400)
        shift = st["bend"] * zc * zc / (1 + zc * (1 / 80))  # the curve: sideways offset grows with z
        zw = z + st["dist"]
        px = (q * f) / z                                  # shaded pixels per world unit, across
        pz = px * CAM_HEIGHT / z                          # ... and along the road
        ph = (zw * (1 / DASH)) % 1
        dashes = (ss(0, 0.03, ph) - ss(0.48, 0.51, ph)) * ss(2, 9, DASH * pz)
        keep = np.exp(-z * (1 / 150))                     # fog: far ground melts into the haze
        lit = (1 - ss(reveal * 0.7, reveal, z)) * master * keep
        vp = np.maximum(v, 0)

        def line(dist_px, half):                          # AA core + soft neon falloff
            return np.clip(half - dist_px + 0.5, 0, 1) + 0.45 * np.exp(-dist_px / (2.5 * half + 2.5))

        cross = line(np.abs(zw * (1 / GRID) - np.round(zw * (1 / GRID))) * (GRID * pz), np.maximum(LINE * pz, 0.5)) \
            * ss(2.5, 12, GRID * pz)
        # per pixel: only the sideways position on the road
        xr = u * (z * (1 / f)) - shift
        ax = np.abs(xr)
        g = xr * (1 / GRID)
        grid = line(np.abs(g - np.round(g)) * (GRID * px), np.maximum(LINE * px, 0.5)) * ss(3, 14, GRID * px)
        road = np.clip((ROAD - ax) * px + 0.5, 0, 1)
        grid = np.maximum(grid, cross) * (1 - 0.75 * road)
        edge = line(np.abs(ax - ROAD) * px, np.maximum(0.09 * px, 0.6))
        dash = line(ax * px, np.maximum(0.07 * px, 0.5)) * dashes
        sun_low = float(smoothstep(0.6 * self.sun_r, -0.2 * self.sun_r, sun_v))
        glare = np.exp(-np.abs(u - st["pan"]) / (30 + 0.35 * vp)) * (np.exp(-vp * (1 / 260)) * 0.55 * sun_low * master * keep)
        # mix the four light layers with one small matrix product, then add ground + haze per row
        layers = np.stack([grid * lit, edge * lit, dash * lit, glare], axis=-1)
        colours = np.stack([MAGENTA, CYAN, GOLD, np.array([255, 110, 150], np.float32)])
        rgb = layers @ colours
        ground = ((0.05 + np.exp(-vp * (1 / 140)) * 0.35) * master * keep)[..., None] * np.array([110, 30, 120], np.float32)
        rgb += ground + (HAZE * master) * (1 - keep)[..., None]
        surf = pygame.Surface((u.shape[0], v.shape[1]), pygame.SRCALPHA)
        pygame.surfarray.pixels3d(surf)[:] = np.minimum(rgb, 255).astype(np.uint8)
        pygame.surfarray.pixels_alpha(surf)[:] = (np.clip(v * q + 0.5, 0, 1) * 255).astype(np.uint8)
        # roll it about the horizon centre and put it in place
        surf = pygame.transform.rotozoom(surf, -math.degrees(st["roll"]), 1 / q)
        self.canvas.blit(surf, surf.get_rect(center=self.screen(st, 0, v.shape[1] / q / 2)))

    def mountains(self, st, grow) -> None:
        f = self.focal
        z = self.mz[:, None]
        u, v = self.mx[None, :] * f / z + st["pan"], (CAM_HEIGHT - self.mh * grow) * f / z
        X, Y = self.screen(st, u, v)
        hmax = self.mh.max()
        for j in range(len(self.mz) - 1):                     # far rows first (painter)
            fade = 0.7 + 0.5 * j / (len(self.mz) - 2)
            for i in range(len(self.mx) - 1):
                quad = [(X[j, i], Y[j, i]), (X[j, i + 1], Y[j, i + 1]), (X[j + 1, i + 1], Y[j + 1, i + 1]), (X[j + 1, i], Y[j + 1, i])]
                pygame.draw.polygon(self.canvas, (int(36 - 18 * j / 3), 8, int(58 - 22 * j / 3)), quad)
                k = min(1.0, self.mh[j, i] / hmax * 1.6)
                col = np.minimum((CYAN + (MAGENTA - CYAN) * k) * fade, 255)
                pygame.draw.aalines(self.canvas, tuple(int(v) for v in col), True, quad)

    def city(self, st, alpha) -> None:
        for surf, (x0, z, w, h) in self.cities:
            u0, v0 = x0 * self.focal / z + st["pan"], CAM_HEIGHT * self.focal / z
            rot = pygame.transform.rotozoom(surf, -math.degrees(st["roll"]), 1.0)
            rot.set_alpha(int(255 * alpha))
            self.canvas.blit(rot, rot.get_rect(center=self.screen(st, u0 + w / 2, v0 - h / 2)))

    def draw_palms(self, st, master) -> None:
        f = self.focal
        for side, z0, off, parts in sorted(self.palms, key=lambda p: -p[1]):
            z = z0 - st["dist"]
            if not 2.0 < z < 115:
                continue
            fog = 1 - math.exp(-z / 70)
            fill = (int(6 + 40 * fog), int(2 + 10 * fog), int(16 + 44 * fog))
            rim = tuple(int(c * master) for c in (150 - 60 * fog, 30 + 10 * fog, 140 - 30 * fog))
            bx = side * off
            for poly in parts:
                X, Y = self.project(st, bx + poly[:, 0], poly[:, 1], z)
                pts = np.column_stack([X, Y])
                if pts[:, 0].max() < -50 or pts[:, 0].min() > self.size[0] + 50:
                    continue
                pygame.draw.polygon(self.canvas, fill, pts)
                pygame.draw.aalines(self.canvas, rim, True, pts)

    def light(self, x, y, r, color, streak=None) -> None:
        """Additive point light with a long reflection on the wet road; optional motion streak."""
        if streak is not None:
            pygame.draw.line(self.canvas, color, streak, (x, y), max(1, int(r * 0.35)))
        spr = self.glow(r, color)
        self.canvas.blit(spr, spr.get_rect(center=(x, y)), special_flags=pygame.BLEND_RGB_ADD)
        refl = pygame.transform.smoothscale(spr, (max(2, spr.get_width() // 2), spr.get_height() * 3))
        refl.fill((110, 110, 110), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(refl, refl.get_rect(midtop=(x, y + r * 0.6)), special_flags=pygame.BLEND_RGB_ADD)

    def traffic(self, st, s) -> None:
        f = self.focal
        for t0 in self.cars:                                # oncoming headlights in the left lane
            z = 150 - (SPEED + 22) * (s - t0)
            if 1.5 < z < 150:
                z_old = z + (SPEED + 22) * 0.07
                for dx in (-0.35, 0.35):
                    x, y = self.project(st, -ROAD / 2 + dx, 0.5, z)
                    ox, oy = self.project(st, -ROAD / 2 + dx, 0.5, z_old)
                    self.light(x, y, 0.9 * f / z, (215, 232, 255), (ox, oy))
        for k, phase in enumerate((0.0, 2.1)):              # two cars ahead, drifting in our lane
            z = 46 + 26 * k + 9 * math.sin(s * 0.23 + phase)
            for dx in (-0.4, 0.4):
                x, y = self.project(st, ROAD / 2 + dx, 0.45, z)
                self.light(x, y, 0.7 * f / z * float(smoothstep(2.5, 4.5, s)) + 1, (255, 40, 70))

    def bloom(self, strength: float = 1.0) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (w // 10, h // 10))
        a = pygame.surfarray.array3d(small).astype(np.float32)
        hot = np.clip(a - 110, 0, None) * 1.5
        out = blur(hot, 2) * 0.9 + blur(hot, 8) * 0.7
        glow = pygame.surfarray.make_surface(np.clip(out * strength, 0, 255).astype(np.uint8))
        self.canvas.blit(pygame.transform.smoothscale(glow, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def crt(self, s: float) -> None:
        """Colour fringing, scanlines, vignette, then the power-on: dot -> line -> picture."""
        px = pygame.surfarray.pixels3d(self.canvas)
        px[3:, :, 0] = px[:-3, :, 0]
        px[:-3, :, 2] = px[3:, :, 2]
        del px
        self.canvas.blit(self.crt_mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        w, h = self.size
        if s < 0.85:
            cy = h / 2
            line_w = w * float(smoothstep(0.0, 0.3, s))
            open_h = h * float(smoothstep(0.32, 0.85, s)) ** 2
            if open_h < h:
                self.canvas.fill((0, 0, 0), (0, 0, w, int(cy - open_h / 2)))
                self.canvas.fill((0, 0, 0), (0, int(cy + open_h / 2), w, h))
            flash = 1 - float(smoothstep(0.3, 0.85, s))
            if flash > 0:
                th = max(2, int(6 * self.k + open_h * 0.02))
                bar = pygame.Rect(0, 0, int(line_w), th)
                bar.center = (w / 2, cy)
                c = int(255 * flash)
                self.canvas.fill((c, c, c), bar)
                spr = pygame.transform.smoothscale(self.glow(60 * self.k, (120, 170, 255)),
                                                   (max(2, int(line_w * 1.1)), round(120 * self.k)))
                spr.fill((c, c, c), special_flags=pygame.BLEND_RGB_MULT)
                self.canvas.blit(spr, spr.get_rect(center=(w / 2, cy)), special_flags=pygame.BLEND_RGB_ADD)

    # ------------------------------------------------------------ frame
    def draw(self, seconds: float) -> pygame.Surface:
        s = seconds
        st = self.state(s)
        master = float(smoothstep(0.35, 1.8, s))
        rise = float(smoothstep(1.0, 4.5, s))
        R = self.sun_r
        sun_v = (1.15 * R) + (-0.5 * R - 1.15 * R) * rise + 0.9 * R * float(smoothstep(4.5, 25, s))
        glow = master * (0.35 + 0.65 * rise) * (1 - 0.35 * float(smoothstep(14, 25, s)))
        self.canvas.fill(self.BACKGROUND)
        self.sky(st, sun_v, glow)
        self.draw_stars(st, s, float(smoothstep(0.8, 3.0, s)) * (0.7 + 0.3 * float(smoothstep(12, 24, s))))
        self.sun(st, sun_v, s)
        self.floor(st, sun_v, 6 + 600 * float(smoothstep(0.8, 3.4, s)) ** 2, master)
        self.mountains(st, float(smoothstep(1.2, 4.0, s)))      # they rise out of the ground
        self.city(st, float(smoothstep(2.5, 4.0, s)))
        self.draw_palms(st, master)
        self.traffic(st, s)
        self.bloom(master)
        self.crt(s)
        kmh = float(np.interp(s, self.t_tab, SPEED * smoothstep(0.6, 3.8, self.t_tab))) * 7.2
        self.draw_text(seconds, hud=[f"{kmh:5.1f} km/h", f"odo {st['dist'] * 0.002:6.3f} km"])
        return self.canvas


if __name__ == "__main__":
    run(NeonDrive, "day12_neon_drive", "Neon drive: a retro night road, a striped sun and a ground plane inverted per pixel")
