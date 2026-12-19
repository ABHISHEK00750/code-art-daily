"""Day 26: lightning, grown the way real lightning grows.

Each bolt is a dielectric-breakdown model: the air between cloud and ground is a grid, the
electric potential is solved with Laplace's equation (cloud at 0, ground at 1, the channel
itself held at the cloud's potential), and the stepped leader advances one cell at a time,
choosing among its neighbours with probability phi^eta. The strongest fields are at the tips,
so the channel forks and wanders exactly like the photographs. When a leader touches the ground
the return stroke lights only the path back to the cloud, the sky flashes, the clouds glow from
inside, and the faint branches fade. Rain falls in front of it all, lit by every flash.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day26_lightning.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, mix, run, smoothstep, to_surface

SEED = 26
RES = 0.5                        # internal render scale for clouds and sky
GRID = (64, 112)                 # breakdown grid (columns, rows) per bolt
ETA = 2.6                        # how strongly the leader prefers high field
LEADER_TIME = 0.55               # seconds for a stepped leader to reach the ground
STRIKES = (2.4, 5.9, 8.3, 11.6, 13.0, 16.2, 19.1, 21.7, 23.6)
CLOUD_Y, GROUND_Y = 0.30, 0.80   # fraction of height: cloud base and horizon
BOLT = np.array([0.78, 0.84, 1.0])
SKY_TOP = np.array([10, 12, 22], np.float32)
SKY_LOW = np.array([26, 28, 44], np.float32)
FLASH_SKY = np.array([150, 160, 210], np.float32)


def noise(rng, shape, cell):
    """Smooth value noise, wrapping horizontally so the clouds can drift forever."""
    h, w = shape
    small = rng.random((max(2, h // cell), max(2, w // cell))).astype(np.float32)
    small = np.concatenate([small, small[:, :1]], 1)
    surf = pygame.transform.smoothscale(to_surface(np.repeat(small[..., None] * 255, 3, 2)),
                                        (w + w // small.shape[1] + 1, h))
    return pygame.surfarray.array_red(surf).T[:, :w].astype(np.float32) / 255


def breakdown(rng):
    """Grow one bolt with the dielectric breakdown model. Returns cells in growth order + parents."""
    cols, rows = GRID
    phi = np.tile(np.linspace(0, 1, rows, dtype=np.float32)[:, None], (1, cols))
    channel = np.zeros((rows, cols), bool)
    start = (0, int(rng.integers(cols // 4, 3 * cols // 4)))
    channel[start] = True
    order, parent = [start], {start: None}
    nbrs = ((1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 0), (-1, 1), (-1, -1))
    while True:
        # relax Laplace a few sweeps from the previous solution (warm start)
        for _ in range(6):
            p = phi.copy()
            p[1:-1, 1:-1] = 0.25 * (phi[:-2, 1:-1] + phi[2:, 1:-1] + phi[1:-1, :-2] + phi[1:-1, 2:])
            p[1:-1, 0], p[1:-1, -1] = p[1:-1, 1], p[1:-1, -2]
            p[0], p[-1] = 0.0, 1.0
            p[channel] = 0.0
            phi = p
        grow = np.zeros_like(channel)
        for dy, dx in nbrs:
            src = channel[max(0, -dy):rows - max(0, dy), max(0, -dx):cols - max(0, dx)]
            grow[max(0, dy):rows - max(0, -dy), max(0, dx):cols - max(0, -dx)] |= src
        ys, xs = np.nonzero(grow & ~channel)
        w = np.maximum(phi[ys, xs], 1e-6) ** ETA
        picks = rng.choice(len(ys), size=min(3, len(ys)), replace=False, p=w / w.sum())
        for i in picks:
            k = (int(ys[i]), int(xs[i]))
            par = [(k[0] - dy, k[1] - dx) for dy, dx in nbrs
                   if 0 <= k[0] - dy < rows and 0 <= k[1] - dx < cols and channel[k[0] - dy, k[1] - dx]]
            channel[k] = True
            parent[k] = par[0]
            order.append(k)
            if k[0] == rows - 1:
                return order, parent, k


class Lightning(Scene):
    TITLE = "lightning, grown by solving Laplace's equation"
    DAY = 26
    LINES = ("the leader steps down in tens of metres",
             "always toward the strongest field",
             "the first branch to touch ground wins",
             "and the whole path lights up at once")
    BACKGROUND = (8, 10, 18)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self.cloud_a = noise(rng, (self.ih, self.iw * 2), 70)
        self.cloud_b = noise(rng, (self.ih, self.iw * 2), 22)
        self.cloud_c = noise(rng, (self.ih, self.iw * 2), 7)
        y = (np.arange(self.ih, dtype=np.float32) + 0.5) / self.ih
        self.y = y[:, None]
        self.x = ((np.arange(self.iw, dtype=np.float32) + 0.5) / self.iw)[None, :]
        self.grain = (rng.random((self.ih, self.iw)).astype(np.float32) - 0.5) * 6
        # rolling hills on the horizon
        xs = np.linspace(0, 1, self.iw)
        hill = GROUND_Y - 0.025 * (np.sin(xs * 7.1 + 1.3) + 0.6 * np.sin(xs * 17.3) + 0.3 * np.sin(xs * 41.0))
        self.hill = hill.astype(np.float32)[None, :]
        self.bolts = [self._make_bolt(rng) for _ in STRIKES]
        n = 900
        self.rain = (rng.random(n), rng.random(n), rng.uniform(0.6, 1.4, n), rng.uniform(0.3, 1.0, n))

    def _make_bolt(self, rng):
        """Grow a bolt, then map it to screen space and find the return-stroke path."""
        order, parent, hit = breakdown(rng)
        w, h = self.size
        cols, rows = GRID
        cx = rng.uniform(0.22, 0.78) * w
        span = rng.uniform(0.75, 1.05) * w
        top, bottom = CLOUD_Y * h, GROUND_Y * h
        jitter = {c: rng.normal(0, 0.28, 2) for c in order}

        def pos(c):
            jx, jy = jitter[c]
            return (cx + ((c[1] + jx) / cols - 0.5) * span * 0.75, top + (c[0] + jy) / (rows - 1) * (bottom - top))

        main, c = set(), hit
        while c is not None:
            main.add(c)
            c = parent[c]
        # how much charge drains through each segment: thicker toward the trunk
        depth = {c: 0 for c in order}
        for c in reversed(order):
            if parent[c] is not None:
                depth[parent[c]] = max(depth[parent[c]], depth[c] + 1)
        segs = []
        for i, c in enumerate(order[1:], 1):
            p = parent[c]
            segs.append((i / len(order), pos(p), pos(c), c in main, min(1.0, depth[c] / 40)))
        return segs, pos(hit)[0] / w

    # ------------------------------------------------------------ timing
    def flash(self, t):
        """Brightness of the sky from all strikes at time t, with the return-stroke flicker."""
        total = 0.0
        for s in STRIKES:
            a = t - s - LEADER_TIME
            if 0 <= a < 1.2:
                total += math.exp(-a / 0.12) * (0.7 + 0.3 * math.cos(a * 70)) + 0.5 * math.exp(-((a - 0.2) / 0.05) ** 2)
            elif -LEADER_TIME <= a < 0:
                total += 0.05 * (a + LEADER_TIME) / LEADER_TIME
        return min(total, 1.6)

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        t = seconds
        w, h = self.size
        flash = self.flash(t)
        intro = float(smoothstep(0.0, 2.0, t))

        # storm clouds: three octaves drifting at different speeds, dark at the base
        off = lambda a, v: np.roll(a, -int(t * v * self.iw) % (2 * self.iw), 1)[:, :self.iw]
        dens = 0.55 * off(self.cloud_a, 0.010) + 0.3 * off(self.cloud_b, 0.022) + 0.15 * off(self.cloud_c, 0.04)
        band = smoothstep(CLOUD_Y + 0.08, 0.05, self.y) * 0.9 + 0.25
        cloud = np.clip(smoothstep(0.38, 0.72, dens * band + 0.15 * (1 - self.y)), 0, 1)
        sky = mix(SKY_TOP, SKY_LOW, self.y) * (0.4 + 0.6 * intro)
        lit = 30 + 30 * dens
        cloud_rgb = np.stack([lit * 0.75, lit * 0.8, lit * 1.0], -1) * (0.4 + 0.6 * intro)
        rgb = mix(sky, cloud_rgb, cloud)

        # the flash: whole sky lifts, clouds glow from within near the active bolt
        if flash > 0.01:
            hx = self._active_x(t)
            near = np.exp(-((self.x - hx) / 0.35) ** 2) * (0.5 + 0.5 * smoothstep(0.55, 0.2, self.y))
            glow = flash * (0.35 + 0.9 * near * (0.4 + 0.8 * dens))[..., None]
            rgb = rgb + FLASH_SKY * glow * (0.6 + 0.6 * cloud[..., None])

        # dark land below the hills, rim-lit by the flash
        land = self.y > self.hill
        rim = np.exp(-((self.y - self.hill) / 0.004) ** 2)
        ground = np.array([6, 7, 10], np.float32) + np.array([60, 64, 80], np.float32) * flash * rim[..., None]
        rgb = np.where(land[..., None], ground * (1 + 0.3 * flash), rgb)
        rgb = rgb * (1 - 0.45 * (1 - smoothstep(0.0, 0.2, self.y)))[..., None] + self.grain[..., None]
        self.canvas.blit(to_surface(rgb, self.size), (0, 0))

        # the bolts on their own layer so they can bloom
        layer = pygame.Surface(self.size)
        k = self.k
        for s, (segs, _) in zip(STRIKES, self.bolts):
            a = t - s
            if a < 0 or a > LEADER_TIME + 1.4:
                continue
            grown = a / LEADER_TIME
            after = a - LEADER_TIME
            for when, p0, p1, main, thick in segs:
                if when > grown:
                    break
                if after < 0:                      # stepped leader: faint, tips brighter
                    tip = math.exp(-(grown - when) * 12)
                    v = 0.18 + 0.6 * tip
                    width = 1
                elif main:                         # return stroke along the winning path
                    v = min(1.0, math.exp(-after / 0.16) * (0.75 + 0.25 * math.cos(after * 70))
                            + 0.6 * math.exp(-((after - 0.2) / 0.05) ** 2) + 0.1 * math.exp(-after / 0.6))
                    width = max(1, round((2 + 4 * thick) * k * 1.5))
                else:                              # side branches flare then fade
                    v = 0.55 * math.exp(-after / 0.09) * (0.3 + thick)
                    width = max(1, round((1 + 2 * thick) * k))
                if v > 0.01:
                    c = tuple(int(255 * min(1.0, v * b + 0.25 * v)) for b in BOLT)
                    pygame.draw.line(layer, c, p0, p1, width)
        self.canvas.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        for size, gain in ((10, 150), (28, 110)):
            small = pygame.transform.smoothscale(layer, (max(1, w // size), max(1, h // size)))
            small.fill((gain, gain, min(255, gain + 40)), special_flags=pygame.BLEND_RGB_MULT)
            big = pygame.transform.smoothscale(small, self.size)
            self.canvas.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
            self.canvas.blit(big, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        self.draw_rain(t, flash)
        self.draw_glow(18)
        self.draw_vignette(0.6)
        done = sum(1 for s in STRIKES if t >= s + LEADER_TIME)
        self.draw_text(seconds, hud=[f"strikes {done} / {len(STRIKES)}", f"eta {ETA}  grid {GRID[0]}x{GRID[1]}"])
        return self.canvas

    def _active_x(self, t):
        best, x = -1.0, 0.5
        for s, (_, hx) in zip(STRIKES, self.bolts):
            a = t - s
            if -LEADER_TIME < a < 2.0 and (best < 0 or abs(a - LEADER_TIME) < best):
                best, x = abs(a - LEADER_TIME), hx
        return x

    def draw_rain(self, t, flash):
        """Slanted streaks, stateless: each drop's position is a function of time alone."""
        w, h = self.size
        x0, y0, speed, bright = self.rain
        fall = 1.6 * speed
        y = (y0 + t * fall) % 1.1 - 0.05
        x = (x0 + 0.18 * y) % 1.0
        length = 0.035 * speed * h
        base = 42 + 200 * min(1.0, flash)
        for xi, yi, b, ln in zip(x * w, y * h, bright, length):
            c = int(base * b)
            pygame.draw.line(self.canvas, (c, c, min(255, c + 25)), (xi, yi), (xi - 0.18 * ln, yi - ln),
                             max(1, round(self.k)))


if __name__ == "__main__":
    run(Lightning, "day26_lightning", "Branching lightning grown with the dielectric breakdown model, with rain")
