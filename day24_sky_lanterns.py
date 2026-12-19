"""Day 24: hundreds of paper sky lanterns rising over a still lake at night.

They leave the far shore a few at a time, then all at once. Each lantern is a warm paper shell
lit from inside by a flame that never burns quite steady, drifting on its own slow breeze and
shrinking into the distance as it climbs. The lake mirrors all of it, broken into long wobbling
streaks by a gentle swell, under a deep blue sky full of faint stars.

Every lantern's path is a closed-form function of time, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day24_sky_lanterns.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, glow_sprite, mix, run, smoothstep, to_surface

SEED = 24
COUNT = 420
HORIZON = 0.64                  # where the far shore meets the water (fraction of height)
LAUNCH = (0.2, 17.0)            # launches spread over this window, crowding in the middle
SIZES = 12                      # pre-rendered lantern sizes
SKY_TOP = np.array([4, 6, 18], np.float32)
SKY_LOW = np.array([30, 22, 46], np.float32)
WATER = np.array([6, 8, 18], np.float32)


class SkyLanterns(Scene):
    TITLE = f"{COUNT} paper lanterns over a quiet lake"
    DAY = 24
    LINES = ("one by one, then all at once,",
             "small warm wishes leave the shore",
             "and the water keeps a copy of each.")
    LINE_START = 3.5

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        w, h = self.size
        self.hz = round(h * HORIZON)
        self._make_backdrop(rng)
        self._make_sprites()
        u = rng.beta(2.2, 2.0, COUNT)
        self.t0 = LAUNCH[0] + u * (LAUNCH[1] - LAUNCH[0]) - rng.uniform(0, 6, COUNT) * (rng.random(COUNT) < 0.12)
        self.depth = rng.uniform(0.0, 1.0, COUNT) ** 1.6          # 0 = near, 1 = far shore
        self.x0 = rng.uniform(-0.1, 1.1, COUNT)
        self.speed = rng.uniform(0.75, 1.25, COUNT)
        self.drift = rng.normal(0.012, 0.01, COUNT)
        self.sway = rng.uniform(0, math.tau, COUNT)
        self.flick = rng.uniform(0, 100, COUNT)
        self.hue = rng.uniform(0, 1, COUNT)
        order = np.argsort(-self.depth)                           # far ones first
        for name in ("t0", "depth", "x0", "speed", "drift", "sway", "flick", "hue"):
            setattr(self, name, getattr(self, name)[order])

    # ------------------------------------------------------------ static night
    def _make_backdrop(self, rng):
        w, h, hz = *self.size, self.hz
        y = (np.arange(h, dtype=np.float32) / hz)[:, None]
        sky = np.repeat(mix(SKY_TOP, SKY_LOW, np.clip(y, 0, 1) ** 2.2), w, 1).astype(np.float32)
        # faint stars, denser and dimmer toward the horizon haze
        n = int(1400 * w * h / (1080 * 1920))
        sx, sy = rng.integers(0, w, n), (rng.random(n) ** 1.4 * hz * 0.95).astype(int)
        sky[sy, sx] += (rng.random(n) ** 3 * 160 + 25)[:, None] * (1 - sy / hz)[:, None] ** 0.5
        # the far shore: a low soft treeline
        xs = np.arange(w)
        ridge = hz - self.k * (14 + 10 * np.sin(xs / (90 * self.k)) + 6 * np.sin(xs / (23 * self.k) + 1)
                               + 4 * rng.random(w))
        rows = np.arange(h)[:, None]
        sky[(rows >= ridge[None, :]) & (rows < hz)] = (3, 4, 9)
        lake = np.clip((rows - hz) / (h - hz), 0, 1)[..., None]
        sky = np.where(rows[..., None] >= hz, WATER * (1 + 0.6 * (1 - lake)), sky)
        self.backdrop = to_surface(sky)
        self.star_xy = list(zip(sx[:120], sy[:120]))

    def _make_sprites(self):
        """A lantern body (tapered paper shell, hot at the base) plus a soft halo, per size."""
        self.sprites = []
        for i in range(SIZES):
            s = 7 + 32 * (i / (SIZES - 1)) ** 1.5
            bw, bh = max(3, round(s * self.k)), max(4, round(s * 1.3 * self.k))
            yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
            v = (yy + 0.5) / bh
            half = 0.5 * (0.78 + 0.22 * v)                           # wider at the bottom
            u = np.abs((xx + 0.5) / bw - 0.5) / half
            inside = smoothstep(1.05, 0.85, u)
            lum = (0.35 + 0.65 * v ** 1.8) * (1 - 0.45 * u ** 2) * inside
            body = to_surface(lum[..., None] * np.array([255, 170, 70]))
            halo = glow_sprite(bw * 2.6, (120, 62, 18), 2.0)
            self.sprites.append((body, halo))

    # ------------------------------------------------------------ frame
    def positions(self, seconds):
        w, h = self.size
        age = seconds - self.t0
        alive = age > 0
        scale = 1.0 - 0.75 * self.depth
        rise = (1 - np.exp(-np.maximum(age, 0) / 9)) * 9 * 0.055 * self.speed * scale
        y = (HORIZON - 0.02 - 0.06 * (1 - self.depth)) - rise
        x = self.x0 + self.drift * np.maximum(age, 0) * scale + 0.006 * np.sin(0.5 * seconds + self.sway)
        shrink = scale * (1 - 0.35 * np.clip(rise / 0.7, 0, 1))
        fade = smoothstep(0.0, 0.8, age) * (1 - smoothstep(-0.12, 0.0, -y))
        return alive & (fade > 0.01), x * w, y * h, shrink, fade

    def draw(self, seconds):
        w, h, hz = *self.size, self.hz
        c = self.canvas
        c.blit(self.backdrop, (0, 0))
        for i, (sx, sy) in enumerate(self.star_xy):          # a few stars twinkle
            a = int(60 * max(0.0, math.sin(seconds * 2.1 + i * 1.7)) ** 6)
            if a:
                c.fill((a, a, a + 10), (sx, sy, 1, 1), special_flags=pygame.BLEND_RGB_ADD)

        alive, xs, ys, shrink, fade = self.positions(seconds)
        lit = 0
        for i in np.flatnonzero(alive):
            flame = 0.78 + 0.12 * math.sin(seconds * 9.3 + self.flick[i]) + 0.1 * math.sin(seconds * 23.7 + 2 * self.flick[i])
            b = float(fade[i]) * flame
            k = min(SIZES - 1, max(0, round(shrink[i] * (SIZES - 1))))
            body, halo = self.sprites[k]
            tint = (int(255 * b), int((215 + 40 * self.hue[i]) * b), int((175 + 60 * self.hue[i]) * b))
            for sprite in (halo, body):
                s = sprite.copy()
                s.fill(tint, special_flags=pygame.BLEND_RGB_MULT)
                c.blit(s, s.get_rect(center=(xs[i], ys[i])), special_flags=pygame.BLEND_RGB_ADD)
            lit += 1

        # the lake mirrors the sky, stretched and broken by a slow swell
        px = pygame.surfarray.pixels3d(c)
        rows = np.arange(hz, h)
        depth = (rows - hz) / max(1, h - hz)
        src_y = np.clip(2 * hz - rows - (depth * 40 * self.k).astype(int), 0, hz - 1)
        cols = np.arange(w)
        wob = (np.sin(rows[:, None] * 0.21 / self.k + seconds * 1.6 + cols[None, :] * 0.004)
               + 0.6 * np.sin(rows[:, None] * 0.53 / self.k - seconds * 2.3)) * (2 + 10 * depth[:, None]) * self.k
        src_x = np.clip((cols[None, :] + wob).astype(int), 0, w - 1)
        refl = px[src_x, src_y[:, None]].astype(np.float32)          # (rows, w, 3)
        dim = (0.55 - 0.25 * depth)[:, None, None]
        water = px[:, hz:h].swapaxes(0, 1).astype(np.float32)
        px[:, hz:h] = np.clip(water + refl * dim, 0, 255).astype(np.uint8).swapaxes(0, 1)
        del px

        self.draw_glow(95)
        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"lanterns aloft {lit:3d} / {COUNT}"])
        return self.canvas


if __name__ == "__main__":
    run(SkyLanterns, "day24_sky_lanterns", "Hundreds of glowing paper sky lanterns rising over a lake at night")
