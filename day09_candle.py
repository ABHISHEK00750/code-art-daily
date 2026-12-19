"""Day 09 - one candle in a dark room.

A macro photograph that moves: a match strikes, the wick catches, and a single candle burns
on a wooden table. The flame has the structure of a real one - a blue base where the wax
vapour meets the air, a dark inner cone of unburnt gas, a yellow-white body of glowing soot
fading to orange at the tip - and noise makes it breathe and dance. The wax pool glows from
inside, drips crawl down the side, dust drifts through the warm light. At 18 s a breath of
air bends the flame until it goes out, and a ribbon of smoke curls up in the dark.

How it works:
  * the room (table, wall, candle, wax pool) is ray-cast once in __init__ into three light
    layers - ambient, direct flame light, wax glow - so a frame only mixes them by intensity;
  * the flame is an implicit teardrop in the plane of the wick, its colour a function of
    height and distance from the axis, bent by value noise;
  * the smoke is curl noise: thousands of particles advected through a divergence-free field,
    integrated once in __init__ and splatted per frame;
  * everything is driven by `seconds`, so every frame renders on its own.

    python day09_candle.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day09_candle.py --landscape  # 16:9 scene only
    python day09_candle.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, glow_sprite, run, smoothstep

RES = 2 / 3                       # internal render scale (smooth-scaled to the canvas)
EYE = np.array([0.0, 5.0, -10.5])   # camera, world units (candle radius = 1)
AIM = np.array([0.0, 2.6, 0.0])
TOP, POOL = 3.0, 2.93             # candle rim height, wax pool height
LIGHT = np.array([0.0, 3.85, 0.0])  # centre of the flame, the room's only light
WICK = np.array([0.04, 3.24, 0.0])  # tip of the wick
WAX_GLOW = np.array([1.0, 0.5, 0.19])
DRIPS = ((-0.55, -10, 1.7), (0.4, -10, 1.0), (0.8, 4.5, 1.3),     # (angle, start s, final length)
         (-0.2, 9.0, 0.9), (0.1, 13.0, 0.6), (-0.95, 6.5, 0.8))
IGNITE, BREATH, OUT = 1.75, 17.8, 19.1

_LAT = np.random.default_rng(9).random((256, 256)).astype(np.float32)


def noise(x, y=0.0):
    """Smooth value noise in 0..1 (bilinear over a random lattice, smoothstep weights)."""
    x, y = np.asarray(x, np.float32), np.asarray(y, np.float32)
    xi, yi = np.floor(x), np.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    i, j = xi.astype(np.int64) & 255, yi.astype(np.int64) & 255
    i1, j1 = (i + 1) & 255, (j + 1) & 255
    a, b, c, d = _LAT[j, i], _LAT[j, i1], _LAT[j1, i], _LAT[j1, i1]
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy


def wobble(t: float, speed: float, seed: float) -> float:
    """Scalar noise in -1..1 for flicker and sway."""
    return float(noise(t * speed, seed)) * 2 - 1


def lerp(a, b, t):
    """Linear blend a -> b (numpy broadcasting, no extra axes)."""
    return a + (b - a) * t


def soften(img: np.ndarray, r: int) -> np.ndarray:
    """Two-pass box blur (close to a gaussian) on an (h, w, c) image."""
    for _ in range(2):
        pad = np.pad(img, ((r + 1, r), (0, 0), (0, 0)), mode="edge").cumsum(0)
        img = (pad[2 * r + 1:] - pad[:-2 * r - 1]) / (2 * r + 1)
        pad = np.pad(img, ((0, 0), (r + 1, r), (0, 0)), mode="edge").cumsum(1)
        img = (pad[:, 2 * r + 1:] - pad[:, :-2 * r - 1]) / (2 * r + 1)
    return img


class Candle(Scene):
    TITLE = "a candle \u00b7 flame from noise, smoke from curl"
    DAY = 9
    LINES = ("some light is meant to be small",
             "it only asks for a little air",
             "and leaves the room warmer than it found it",
             "even after it goes out")

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self.W, self.H = round(width * RES), round(height * RES)
        fwd = (AIM - EYE) / np.linalg.norm(AIM - EYE)
        right = np.cross([0.0, 1.0, 0.0], fwd)
        right /= np.linalg.norm(right)
        self.axes = fwd, right, np.cross(fwd, right)
        self.focal = self.H * (1.35 if portrait else 1.8)
        self.cx, self.cy = self.W / 2, self.H * 0.5
        self._build_room()
        self._build_smoke()
        rng = np.random.default_rng(4)
        self.motes = np.column_stack([rng.uniform(-5, 5, 90), rng.uniform(0, 7, 90), rng.uniform(-4, 4, 90),
                                      rng.uniform(0, TAU, 90), rng.uniform(0.3, 1, 90)])
        self.sprites = {r: glow_sprite(r, (255, 214, 160), 1.6) for r in range(2, 26)}

    # ------------------------------------------------------------ camera
    def project(self, p: np.ndarray):
        """World points (n, 3) -> internal pixel coordinates and depth."""
        fwd, right, up = self.axes
        d = p - EYE
        z = d @ fwd
        return self.cx + self.focal * (d @ right) / z, self.cy - self.focal * (d @ up) / z, z

    # ------------------------------------------------------------ the static room
    def _build_room(self) -> None:
        """Ray-cast table, wall and candle once into ambient / flame-light / wax-glow layers."""
        W, H = self.W, self.H
        fwd, right, up = self.axes
        py, px = np.mgrid[0:H, 0:W].astype(np.float32)
        d = fwd * self.focal + right * (px - self.cx)[..., None] + up * (self.cy - py)[..., None]
        dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
        # the plane of the wick (z = 0): where flame, match and smoke live
        tz = -EYE[2] / dz
        self.px_x, self.px_y = (EYE[0] + tz * dx).astype(np.float32), (EYE[1] + tz * dy).astype(np.float32)
        amb, lit, glow = (np.zeros((H, W, 3), np.float32) for _ in range(3))

        # wall far behind (z = 16) and the table top (y = 0)
        t_tab = np.where(dy < 0, -EYE[1] / np.minimum(dy, -1e-6), 1e4)
        X, Z = EYE[0] + t_tab * dx, EYE[2] + t_tab * dz
        on_wall = (Z > 16) | (dy >= 0)
        t_wall = (16 - EYE[2]) / dz
        wx, wy = EYE[0] + t_wall * dx, EYE[1] + t_wall * dy
        dist = np.sqrt(wx ** 2 + (wy - LIGHT[1]) ** 2 + 16 ** 2)
        wall = np.array([0.2, 0.14, 0.1]) * (0.85 + 0.3 * noise(wx * 0.6, wy * 0.6))[..., None]
        lit[on_wall] = (wall * (420 / dist ** 2.2)[..., None])[on_wall]
        moon = smoothstep(14, -4, wx - wy * 0.6)[..., None] * np.array([0.018, 0.024, 0.036])
        amb[on_wall] = (wall * 0.1 + moon)[on_wall]

        # wood: walnut planks with warped grain, glossy finish, candle shadow on the table
        grain = np.sin(Z * 11 + 7 * noise(X * 0.35, Z * 1.6) + 2 * noise(X * 3, Z * 9))
        seam = smoothstep(0.03, 0.0, np.abs(((Z + 0.7) % 3.1) - 1.55) - 1.52)
        wood = np.array([0.34, 0.18, 0.09]) * (0.75 + 0.18 * grain + 0.25 * noise(X * 0.8, Z * 4))[..., None]
        wood *= (1 - 0.6 * seam)[..., None]
        lx, ly, lz = LIGHT[0] - X, LIGHT[1], LIGHT[2] - Z
        ld = np.sqrt(lx ** 2 + ly ** 2 + lz ** 2)
        rho = np.hypot(X, Z)
        reach = 1.08 * LIGHT[1] / (LIGHT[1] - TOP)          # edge of the candle's own shadow
        shadow = lerp(0.5, 1.0, smoothstep(0.55 * reach, 1.2 * reach, rho))
        diffuse = 70 * ly / ld ** 3 * shadow
        vx, vy, vz = EYE[0] - X, EYE[1], EYE[2] - Z
        vd = np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)
        hx, hy, hz = lx / ld + vx / vd, ly / ld + vy / vd, lz / ld + vz / vd
        sheen = (hy / np.sqrt(hx ** 2 + hy ** 2 + hz ** 2)) ** 260 * 2.2 * shadow
        floor = ~on_wall
        lit[floor] = (wood * diffuse[..., None] + np.array([1.0, 0.62, 0.3]) * sheen[..., None])[floor]
        amb[floor] = (wood * 0.08 + moon * 0.5)[floor]
        amb[floor] *= smoothstep(0.9, 2.6, rho)[floor, None] * 0.6 + 0.4      # contact shade

        # shallow depth of field: blur by distance from the candle (focus plane z = 0)
        depth = np.where(floor, np.abs(Z), 16.0)
        for layer in (amb, lit):
            blurry = soften(layer, 9)
            mid = soften(layer, 3)
            layer[:] = lerp(lerp(layer, mid, smoothstep(1.5, 4, depth)[..., None]), blurry,
                           smoothstep(4, 10, depth)[..., None])

        # the candle: a cylinder of radius 1 with a sunken pool on top
        a = dx ** 2 + dz ** 2
        b = 2 * (EYE[0] * dx + EYE[2] * dz)
        disc = b * b - 4 * a * (EYE[0] ** 2 + EYE[2] ** 2 - 1)
        t_side = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        sy = EYE[1] + t_side * dy
        side = (disc > 0) & (sy > 0) & (sy < TOP)
        t_cap = (TOP - EYE[1]) / dy
        cap_r = np.hypot(EYE[0] + t_cap * dx, EYE[2] + t_cap * dz)
        cap = (cap_r < 1.0) & (dy < 0) & ~side
        sx, sz = EYE[0] + t_side * dx, EYE[2] + t_side * dz
        theta = np.arctan2(sx, -sz)                       # 0 = facing the camera
        wax = np.array([0.93, 0.84, 0.70])
        fall = np.exp(-(TOP - sy) / 0.5) + 0.25 * np.exp(-(TOP - sy) / 1.8)
        edge = np.abs(np.sin(theta)) ** 3                  # thin wax at the silhouette glows more
        texture = 0.93 + 0.1 * noise(theta * 9, sy * 1.5) + 0.04 * noise(theta * 40, sy * 0.8)
        cand_glow = WAX_GLOW * ((fall * (0.75 + 0.6 * edge)) * texture)[..., None]
        direct = (0.5 * np.exp(-(TOP - sy) / 0.35))[..., None] * wax
        cool = (0.03 + 0.03 * np.clip(-np.sin(theta), 0, 1))[..., None] * np.array([0.75, 0.77, 0.85])
        base_ao = smoothstep(0.0, 0.5, sy)[..., None]
        layers = ((glow, cand_glow * 1.1), (lit, direct * base_ao), (amb, cool * texture[..., None]))
        for layer, value in layers:
            layer[side] = value[side]
        # rim and molten pool, with the flame mirrored in the liquid
        ct = (POOL - EYE[1]) / dy
        px_, pz_ = EYE[0] + ct * dx, EYE[2] + ct * dz
        pr = np.hypot(px_, pz_)
        pool = cap & (pr < 0.86)
        rim = cap & ~pool
        glow[rim] = np.array([1.0, 0.7, 0.4]) * 1.25
        amb[rim] = np.array([0.08, 0.08, 0.1])
        # reflected ray from the pool; how close does it pass the flame's axis?
        tr = (LIGHT[1] - POOL) / np.maximum(-dy, 1e-6)
        miss = np.hypot(px_ + tr * dx, pz_ + tr * dz)
        mirror = np.exp(-(miss / 0.16) ** 2)
        hot = np.exp(-pr ** 2 / 0.12)
        pool_col = np.array([1.0, 0.55, 0.2])[None, None] * (0.45 + 1.3 * hot)[..., None]
        glow[pool] = pool_col[pool]
        lit[pool] = (np.array([1.0, 0.85, 0.55]) * (2.6 * mirror)[..., None])[pool]
        amb[pool] = np.array([0.05, 0.05, 0.06])
        # light scattered in the air around the flame, and a little anti-aliasing for the edges
        hx, hy, _ = self.project(LIGHT[None])
        r2 = ((px - hx[0]) ** 2 + (py - hy[0]) ** 2) / (0.09 * H) ** 2
        lit += (0.5 / (1 + r2) + 0.6 * np.exp(-r2 / 0.4))[..., None] * np.array([0.42, 0.2, 0.07])
        self.amb, self.lit, self.glow = (soften(x, 1).astype(np.float32) for x in (amb, lit, glow))
        self.pool, self.solid = np.nonzero(pool), np.array([0.06, 0.055, 0.05], np.float32)
        # candle side pixels, kept for the drips
        self.drip_px = []
        for theta0, _, final in DRIPS:
            band = side & (np.abs(theta - theta0) < 0.2) & (TOP - sy < final + 0.15)
            self.drip_px.append((np.nonzero(band), theta[band], TOP - sy[band]))

        # the wick: a short charred curve from the pool to WICK, precomputed as a mask
        s = np.linspace(0, 1, 24)
        pts = np.column_stack([WICK[0] * s ** 2, POOL + (WICK[1] - POOL) * s, np.zeros_like(s)])
        wx_, wy_, _ = self.project(pts)
        dmin = np.full((H, W), np.inf, np.float32)
        for x0, y0 in zip(wx_, wy_):
            dmin = np.minimum(dmin, np.hypot(px - x0, py - y0))
        thick = 0.035 * self.focal / 10.5
        tx, ty, _ = self.project(WICK[None])
        c = int(6 * thick + 10)                            # crop around the wick
        self.wick_box = (slice(int(ty[0]) - c, int(ty[0]) + 3 * c), slice(int(tx[0]) - c, int(tx[0]) + c))
        self.wick = smoothstep(thick + 1, thick - 0.5, dmin)[self.wick_box][..., None].astype(np.float32)
        r = np.hypot(px - tx[0], py - ty[0])[self.wick_box]
        self.ember = np.exp(-r ** 2 / (2.2 * thick) ** 2)[..., None].astype(np.float32)

    # ------------------------------------------------------------ curl-noise smoke
    def _build_smoke(self) -> None:
        """Advect particles from the wick through a curl-noise field; store every step."""
        rng = np.random.default_rng(21)
        n, self.dt = 3600, 1 / 30
        self.born = np.sort(OUT - 0.15 + 6.2 * rng.random(n) ** 1.5)   # thinning stream
        self.born = self.born[self.born < 25.0]
        n = len(self.born)
        steps = int((25.2 - OUT) / self.dt) + 2
        pos = np.tile(WICK, (n, 1)).astype(np.float64)
        track = np.zeros((steps, n, 3), np.float32)
        e = 1e-3
        for k in range(steps):
            t = OUT - 0.15 + k * self.dt
            alive = self.born <= t
            p = pos[alive]
            hgt = np.maximum(p[:, 1] - WICK[1], 0)

            def psi(x, y):              # stream function, stronger higher up
                return (0.7 * np.sin(0.8 * x + 1.2 * y - 0.8 * t) + 0.4 * np.sin(1.7 * x + 0.9 * y - 1.1 * t)
                        + 0.22 * np.sin(2.9 * y - 0.6 * x + 1.7 * t)
                        + 0.15 * np.sin(4.3 * x + 3.7 * y + 2.3 * t))
            vx = (psi(p[:, 0], p[:, 1] + e) - psi(p[:, 0], p[:, 1] - e)) / (2 * e)
            vy = -(psi(p[:, 0] + e, p[:, 1]) - psi(p[:, 0] - e, p[:, 1])) / (2 * e)
            swirl = smoothstep(0.15, 1.6, hgt)
            gust = -0.5 * math.exp(-(t - OUT) / 0.9)
            p[:, 0] += (vx * swirl * 1.3 + gust * smoothstep(0, 0.5, hgt)) * self.dt
            p[:, 1] += (0.5 + 0.15 * hgt + vy * swirl * 0.7) * self.dt
            p[:, 2] += vx * swirl * 0.2 * self.dt
            pos[alive] = p
            track[k] = pos
        self.track = track
        self.smoke_floor = self.project(WICK[None])[1][0] + 6
        self.jitter = rng.normal(0, 1, (n, 3)).astype(np.float32)

    # ------------------------------------------------------------ the flame
    def flame(self, base, length, width, lean, seconds, strength=1.0) -> tuple:
        """Emission of a teardrop flame standing on `base` in the wick plane: (slices, rgb)."""
        bx, by = base
        tip = [float(lean(v, seconds)) * length for v in (0.5, 1.0)]       # crop to the bent flame
        left, right = min(0.0, *tip) - 1.3 * width, max(0.0, *tip) + 1.3 * width
        x0, y0, _ = self.project(np.array([[bx + left, by + length * 1.05, 0], [bx + right, by - 0.15, 0]]))
        ys = slice(max(0, int(y0[0])), min(self.H, int(y0[1]) + 2))
        xs = slice(max(0, int(x0[0])), min(self.W, int(x0[1]) + 2))
        X, Y = self.px_x[ys, xs] - bx, self.px_y[ys, xs] - by
        v = Y / length                                     # 0 at the base, 1 at the tip
        vc = np.clip(v, 0.001, 0.999)
        t = seconds
        axis = lean(vc, t) * length                        # bent, swaying centre line
        profile = vc ** 0.38 * (1 - vc) ** 1.1 / 0.43      # blunt base, pointed tip
        jitter = 1 + 0.14 * vc * (noise(X * 7 + 3, v * 3 - t * 7) - 0.5)
        q = np.abs(X - axis) / np.maximum(width * profile * jitter, 1e-4)
        q = np.where(v < 0, np.hypot(q, v / 0.06), q)
        inside = smoothstep(1.0, 0.62, q) * smoothstep(-0.05, 0.05, v)
        knots = [0.0, 0.12, 0.3, 0.55, 0.8, 1.0]           # white-yellow body -> orange tip
        body = [np.interp(vc, knots, ch) for ch in ([0.6, 3.2, 3.6, 2.9, 1.8, 0.0],
                                                    [0.4, 2.7, 3.2, 2.2, 0.9, 0.0],
                                                    [0.2, 1.6, 2.0, 0.9, 0.25, 0.0])]
        cone = smoothstep(0.62, 0.1, q) * smoothstep(0.5, 0.06, v)      # dark inner cone
        lum = inside * smoothstep(0.03, 0.2, v) * (1 - 0.8 * cone)
        blue = np.exp(-((v - 0.05) / 0.09) ** 2) * smoothstep(1.35, 0.85, q) * smoothstep(0.1, 0.75, q)
        rgb = np.stack([lum * body[0] + blue * 0.15, lum * body[1] + blue * 0.35,
                        lum * body[2] + blue * 1.4], axis=-1)
        return (ys, xs), rgb * strength

    # ------------------------------------------------------------ one frame
    def draw(self, seconds: float) -> pygame.Surface:
        t = seconds
        grow = float(smoothstep(IGNITE, 3.4, t))
        alive = 1 - float(smoothstep(18.55, OUT, t))
        bend = float(smoothstep(BREATH, 18.9, t))
        flick = 1 + 0.07 * wobble(t, 2.3, 1) + 0.035 * wobble(t, 7.3, 2)
        candle = grow * alive * flick
        ember = float(smoothstep(18.8, 19.3, t)) * (0.85 * math.exp(-(t - 19.3) / 4) + 0.15) \
            * (1 + 0.15 * wobble(t, 3, 9))
        # the match: slides in, strikes, lights the wick, leaves
        flash = math.exp(-((t - 0.9) / 0.07) ** 2)
        burning = float(smoothstep(0.85, 1.0, t))
        go = float(smoothstep(2.0, 3.3, t))
        come = float(smoothstep(0.15, 0.8, t))
        reach = float(smoothstep(1.05, 1.6, t))
        head = np.array([lerp(2.9, 0.95, come), 3.0]) + np.array([-0.78, 0.05]) * reach
        head += np.array([2.6, 0.9]) * go ** 1.6 + np.array([-0.12, 0.12]) * flash
        match_light = (0.35 * burning + 0.45 * flash) * (1 - go)
        light = candle + match_light + 0.02 * ember

        img = self.lit * np.float32(light)                # mix the three precomputed light layers
        img += self.amb
        img += self.glow * np.float32(candle * 0.95 + 0.04 * ember)
        if grow < 0.67:                                    # wax still solid before the flame melts it
            img[self.pool] = lerp(self.solid * (light + 0.4), img[self.pool], grow * 1.5)
        self._drips(img, t, candle)
        box = img[self.wick_box]
        box *= 1 - 0.92 * self.wick
        heat = np.float32(0.3 * grow * alive + 0.9 * ember)            # the wick tip glows
        box += self.ember * np.array([2.4, 0.7, 0.12], np.float32) * heat
        if 0.15 < t < 3.4:
            self._match(img, head, burning, flash, go, t)
        if alive > 0.01 and grow > 0:
            length = 1.45 * lerp(0.25, 1.0, grow) * lerp(0.3, 1.0, alive) * (1 + 0.05 * wobble(t, 2.3, 1))

            def lean(v, s):
                sway = 0.06 * wobble(s, 1.1, 3) + 0.025 * wobble(s, 3.7, 4)
                ripple = 0.012 * np.sin(v * 11 - s * 15) * v
                gust = bend * (-0.85 * v ** 1.25 + 0.08 * np.sin(s * 37 + v * 6) * v)
                return v ** 1.7 * sway + ripple + gust
            width = 0.26 * lerp(0.45, 1, grow) * lerp(0.6, 1, alive)
            (ys, xs), rgb = self.flame((0.0, POOL + 0.12), length, width,
                                       lean, t, lerp(0.5, 1.0, alive) * min(1.0, grow * 3))
            img[ys, xs] += rgb
        if t > OUT - 0.2:
            self._smoke(img, t, ember)
        np.multiply(img, -1.2, out=img)                    # filmic shoulder: 1 - exp(-x)
        np.exp(img, out=img)
        frame = (255 - 255 * img).astype(np.uint8)
        small = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0))
        self._dust(t, light)
        self.draw_glow(int(60 + 60 * min(light, 1.2)))
        self.draw_vignette(0.6)
        temp = (1400 + 40 * wobble(t, 2.3, 1)) * grow if alive > 0.05 else 0
        hud = [f"flame {temp:4.0f} \u00b0C" if temp else f"ember {600 * ember:3.0f} \u00b0C",
               f"smoke {len(self.born[self.born <= t]):4d} pts" if t > OUT else f"wax {t * 0.04:4.2f} g"]
        self.draw_text(seconds, hud=hud)
        return self.canvas

    def _drips(self, img: np.ndarray, t: float, candle: float) -> None:
        """Wax runs over the rim and creeps down the front of the candle, then sets."""
        for k, (theta0, start, final) in enumerate(DRIPS):
            reach = final * (1 - math.exp(-max(0.0, t - start) / 3.2)) if start > 0 else final
            if reach <= 0.01:
                continue
            (iy, ix), th, s = self.drip_px[k]              # s = distance below the rim
            centre = theta0 + 0.03 * np.sin(s * 4 + k)
            half = 0.11 + 0.06 * np.exp(-((s - reach + 0.06) / 0.08) ** 2)   # bead at the tip
            u = (th - centre) / half
            body = np.clip(1 - u * u, 0, 1) * smoothstep(reach + 0.02, reach - 0.05, s)
            shine = 0.6 * np.exp(-((u + 0.45) / 0.15) ** 2) * body          # wet highlight, left side
            shade = smoothstep(0.2, 0.9, u) * body                   # the drip's own shadow, right
            warm = (candle * (0.25 + 0.75 * np.exp(-s / 0.9)))[:, None]
            part = img[iy, ix]
            part *= 1 - 0.45 * shade[:, None]
            part += body[:, None] * WAX_GLOW * 0.22 * warm
            part += shine[:, None] * np.array([0.7, 0.5, 0.32]) * warm
            img[iy, ix] = part

    def _match(self, img, head, burning, flash, go, t) -> None:
        """Wooden matchstick (capsule SDF) with a charred head and its own small flame."""
        hx, hy = head
        tail = head + np.array([2.4, -0.95])
        xs, ys, _ = self.project(np.array([[hx - 0.2, hy + 0.2, 0], [tail[0] + 0.1, tail[1] - 0.1, 0]]))
        sl = (slice(max(0, int(ys[0])), min(self.H, int(ys[1]) + 1)), slice(max(0, int(xs[0])), self.W))
        X, Y = self.px_x[sl] - hx, self.px_y[sl] - hy
        ax, ay = tail - head
        f = np.clip((X * ax + Y * ay) / (ax * ax + ay * ay), 0, 1)
        stick = smoothstep(0.035, 0.02, np.hypot(X - f * ax, Y - f * ay))
        knob = smoothstep(0.07, 0.05, np.hypot(X, Y - 0.01))
        lit = 0.12 + 0.8 * burning * np.exp(-np.hypot(X, Y) / 0.6)
        wood = np.array([0.55, 0.38, 0.2]) * lit[..., None]
        head_col = lerp(np.array([0.45, 0.06, 0.04]), np.array([0.06, 0.04, 0.03]), burning)  # red, charred
        chared = head_col * (0.3 + lit)[..., None]
        part = img[sl]
        part[:] = lerp(part, wood, stick[..., None])
        part[:] = lerp(part, chared, knob[..., None])
        if burning > 0:
            (fy, fx), rgb = self.flame((hx - 0.03, hy - 0.02), 0.5 * (1 + 0.1 * wobble(t, 6, 7)), 0.11,
                                       lambda v, s: 0.03 * wobble(s, 4, 8) * v - go * 0.4 * v ** 1.5, t,
                                       burning * (1 - go) ** 0.5)
            img[fy, fx] += rgb
        if flash > 0.01:                                   # the strike: a burst of sparks
            rng = np.random.default_rng(5)
            age = t - 0.86
            if age > 0:
                vel = rng.normal(0, 1, (40, 2)) * [1.6, 1.4] + [0.5, 0.8]
                pts = head + vel * age + [0, -2.5 * age * age]
                sx, sy, _ = self.project(np.column_stack([pts, np.zeros(40)]))
                ok = (sx >= 0) & (sx < self.W) & (sy >= 0) & (sy < self.H)
                np.add.at(img, (sy[ok].astype(int), sx[ok].astype(int)), np.array([4.0, 2.2, 0.8]) * flash)

    def _smoke(self, img: np.ndarray, t: float, ember: float) -> None:
        """Look up the precomputed smoke particles at time t and splat them as a soft ribbon."""
        k = (t - (OUT - 0.15)) / self.dt
        k0 = int(min(max(k, 0), len(self.track) - 2))
        f = min(max(k - k0, 0.0), 1.0)
        alive = self.born <= t
        p = (self.track[k0] * (1 - f) + self.track[k0 + 1] * f)[alive]
        age = (t - self.born[alive])[:, None]
        p = p + self.jitter[alive] * (0.006 + 0.028 * age ** 1.4)            # diffusion
        sx, sy, _ = self.project(p.astype(np.float64))
        weight = np.exp(-age[:, 0] / 3.5) * smoothstep(0, 0.25, age[:, 0])
        x0, x1, y1 = int(self.W * 0.15), int(self.W * 0.85), int(self.smoke_floor)   # crop above the wick
        ok = (sx >= x0) & (sx < x1 - 1) & (sy >= 0) & (sy < y1 - 1)
        h, w = y1 // 2, (x1 - x0) // 2
        ix, iy = ((sx[ok] - x0) / 2).astype(int), (sy[ok] / 2).astype(int)
        dens = np.bincount(iy * w + ix, weights=weight[ok], minlength=h * w).reshape(h, w, 1)
        dens = soften(dens.astype(np.float32), 2)
        dens = np.repeat(np.repeat(dens, 2, 0), 2, 1)
        crop = (slice(0, 2 * h), slice(x0, x0 + 2 * w))
        height = np.clip((self.px_y[crop] - WICK[1]) / 0.6, 0, 8)[..., None]
        colour = np.array([0.62, 0.66, 0.75]) + np.array([2.0, 0.7, 0.15]) * np.exp(-height) * ember
        img[crop] += ((1 - np.exp(-dens * 0.14)) * colour * 1.45).astype(np.float32)

    def _dust(self, t: float, light: float) -> None:
        """Dust motes drifting through the warm light, out-of-focus ones as soft discs."""
        if light < 0.03:
            return
        m = self.motes
        x = m[:, 0] + 0.25 * np.sin(t * 0.3 + m[:, 3])
        y = (m[:, 1] + t * 0.06 * m[:, 4]) % 7
        z = m[:, 2] + 0.2 * np.cos(t * 0.23 + m[:, 3])
        sx, sy, depth = self.project(np.column_stack([x, y, z]))
        near = 1 / (1 + ((x - LIGHT[0]) ** 2 + (y - LIGHT[1]) ** 2 + z ** 2) / 3)
        for i in range(len(m)):
            r = int(min(25, 3 + 4.5 * abs(z[i])))
            v = int(min(255, 255 * light * near[i] * m[i, 4] * 9 / r ** 1.3))
            if v < 3:
                continue
            sprite = self.sprites[r].copy()
            sprite.fill((v, v, v), special_flags=pygame.BLEND_RGB_MULT)
            pos = (sx[i] / RES - sprite.get_width() / 2, sy[i] / RES - sprite.get_height() / 2)
            self.canvas.blit(sprite, pos, special_flags=pygame.BLEND_RGB_ADD)


if __name__ == "__main__":
    run(Candle, "day09_candle", "A candle in a dark room: noise-driven flame, curl-noise smoke")
