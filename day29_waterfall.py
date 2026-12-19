"""Day 29: a waterfall of particles pouring over mossy cliffs into a plunge pool.

Thousands of water particles leave the lip of the cliff with a little forward speed, fall under
gravity, stretch into streaks, and burst into foam and spray when they hit the pool. The spray
drifts up as mist, and where the low sun shines through the mist a faint rainbow hangs at the
angle of 42 degrees from the anti-solar point. The cliffs are layered noise with moss on every
ledge facing up; the pool is a dark mirror with rings of foam.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day29_waterfall.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, glow_sprite, mix, run, smoothstep, to_surface

SEED = 29
RES = 0.5                       # internal resolution of the painted backdrop
N_WATER, N_SPRAY = 5200, 2600
GRAVITY = 1.15                  # in screen heights per second squared
LIP_Y, POOL_Y = 0.30, 0.74      # cliff lip and pool surface (fraction of height)
LIP_X0, LIP_X1 = 0.36, 0.64     # width of the falls at the lip
SUN = np.array([1.0, 0.9, 0.72])


def noise(rng, shape, cell):
    """Smooth value noise: a coarse random grid, smooth-scaled up."""
    h, w = shape
    small = rng.random((max(2, h // cell), max(2, w // cell))).astype(np.float32)
    surf = pygame.transform.smoothscale(to_surface(np.repeat(small[..., None] * 255, 3, 2)), (w, h))
    return pygame.surfarray.array_red(surf).T.astype(np.float32) / 255


def fbm(rng, shape, cells):
    return sum(noise(rng, shape, c) * 0.5 ** i for i, c in enumerate(cells)) / sum(0.5 ** i for i in range(len(cells)))


def spectrum(hue):
    """Rough rainbow colour for 0 (red, outside) .. 1 (violet, inside)."""
    return np.stack([np.clip(1.5 - np.abs(hue * 4 - 0) , 0, 1) + np.clip(hue * 4 - 3.2, 0, 0.6),
                     np.clip(1.5 - np.abs(hue * 4 - 1.6), 0, 1),
                     np.clip(1.5 - np.abs(hue * 4 - 3.0), 0, 1)], -1)


class Waterfall(Scene):
    TITLE = f"a waterfall · {N_WATER + N_SPRAY:,} drops and one rainbow"
    DAY = 29
    LINES = ("water only ever wants to go down,",
             "and still it throws a rainbow on the way.",
             "stand in the mist a while.")
    BACKGROUND = (8, 12, 14)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        self.rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self._paint_backdrop()
        self._make_particles()
        self.drop = glow_sprite(2.2 * self.k, (150, 190, 210))
        self.foam = glow_sprite(6 * self.k, (90, 105, 110), 1.6)
        self.mist_layer = pygame.Surface(self.size)
        self.last = None

    # ------------------------------------------------------------ cliffs, sky, pool
    def _paint_backdrop(self):
        rng, w, h = self.rng, self.iw, self.ih
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = x / w, y / h
        sky = mix(np.array([0.95, 0.78, 0.55]), np.array([0.22, 0.36, 0.52]), smoothstep(0.0, 0.32, v))
        rock = fbm(rng, (h, w), (90, 34, 12, 4))
        strata = 0.5 + 0.5 * np.sin(v * 90 + rock * 9)
        # the gorge: cliff faces left and right, the falls notch between them
        edge_l = 0.36 + 0.05 * (noise(rng, (h, w), 40) - 0.5) - 0.18 * smoothstep(0.75, 0.2, v)
        edge_r = 0.64 + 0.05 * (noise(rng, (h, w), 40) - 0.5) + 0.18 * smoothstep(0.75, 0.2, v)
        top = 0.18 + 0.08 * fbm(rng, (h, w), (120, 30)) + 0.06 * np.abs(u - 0.5)
        behind = (v > LIP_Y - 0.01) & (u > edge_l - 0.02) & (u < edge_r + 0.02)
        cliff = (v > top) & ((u < edge_l) | (u > edge_r) | behind)
        shade = 0.35 + 0.4 * rock + 0.15 * strata
        shade *= np.where(behind & ~((u < edge_l) | (u > edge_r)), 0.45, 1.0)
        # moss on ledges facing up: where the strata change from dark to light going down
        ledge = np.clip((np.roll(strata, -2, 0) - strata) * 3, 0, 1)
        moss = np.clip(ledge * 1.6 + smoothstep(0.55, 0.8, noise(rng, (h, w), 8)) * 0.7, 0, 1) * smoothstep(0.75, 0.3, v)
        stone = np.array([0.34, 0.31, 0.29]) * shade[..., None]
        green = np.array([0.16, 0.36, 0.12]) * (0.6 + 0.7 * rock)[..., None]
        wall = mix(stone, green, moss * 0.85)
        wall *= (0.55 + 0.6 * smoothstep(0.7, 0.15, v))[..., None]       # light from above
        img = np.where(cliff[..., None], wall, sky)
        # dark pool with a sky reflection and a few ripples
        pool = v > POOL_Y
        ripple = 0.5 + 0.5 * np.sin(v * 900 + noise(rng, (h, w), 20) * 20)
        water = np.array([0.05, 0.12, 0.13]) + 0.06 * ripple[..., None] * smoothstep(1.0, POOL_Y, v)[..., None]
        img = np.where(pool[..., None], water, img)
        # distant trees on the rim
        trees = (v < top) & (v > top - 0.03 - 0.05 * noise(rng, (h, w), 3))
        img = np.where(trees[..., None], np.array([0.06, 0.12, 0.08]), img)
        self.backdrop = to_surface(img * 255, self.size).convert()

    # ------------------------------------------------------------ particles
    def _make_particles(self):
        rng = self.rng
        # each drop loops forever: an offset in time and its own horizontal start and drift
        self.w_phase = rng.random(N_WATER)
        self.w_x = rng.uniform(LIP_X0, LIP_X1, N_WATER) + rng.normal(0, 0.008, N_WATER)
        self.w_vx = rng.normal(0, 0.012, N_WATER) + (self.w_x - 0.5) * 0.08
        self.w_vy = rng.uniform(0.04, 0.16, N_WATER)
        self.fall_time = (-self.w_vy + np.sqrt(self.w_vy ** 2 + 2 * GRAVITY * (POOL_Y - LIP_Y))) / GRAVITY
        self.w_tone = rng.uniform(0.55, 1.0, N_WATER)
        # spray: born at the pool where the falls land, flung up and out, then fading as mist
        self.s_phase = rng.random(N_SPRAY)
        self.s_life = rng.uniform(1.0, 3.2, N_SPRAY)
        self.s_x = rng.uniform(LIP_X0 - 0.02, LIP_X1 + 0.02, N_SPRAY)
        ang = rng.uniform(-math.pi * 0.95, -math.pi * 0.05, N_SPRAY)
        speed = rng.gamma(2.0, 0.09, N_SPRAY)
        self.s_vx, self.s_vy = np.cos(ang) * speed * 1.4, np.sin(ang) * speed

    def water(self, t, flow):
        cycle = self.fall_time * 1.05
        age = ((t / cycle + self.w_phase) % 1.0) * cycle
        x = self.w_x + self.w_vx * age + 0.004 * np.sin(t * 3 + self.w_phase * 40)
        y = LIP_Y + self.w_vy * age + 0.5 * GRAVITY * age ** 2
        vy = self.w_vy + GRAVITY * age
        alive = (y < POOL_Y) & (self.w_phase < flow)
        return x[alive], y[alive], vy[alive], self.w_tone[alive]

    def spray(self, t, flow):
        age = ((t / self.s_life + self.s_phase) % 1.0) * self.s_life
        drag = np.exp(-age * 1.2)
        x = self.s_x + self.s_vx * (1 - drag) / 1.2
        y = POOL_Y + self.s_vy * (1 - drag) / 1.2 + 0.03 * age ** 2 - 0.018 * age
        fade = (1 - age / self.s_life) * (self.s_phase < flow)
        return x, y, fade

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        phase, intro = self.timing(seconds)
        t = seconds
        w, h = self.size
        flow = float(smoothstep(0.2, 3.5, t))           # the river arrives during the intro
        c = self.canvas
        c.blit(self.backdrop, (0, 0))

        # falling sheet: short streaks stretched along the velocity, brighter as they speed up
        x, y, vy, tone = self.water(t, flow)
        sx, sy = x * w, y * h
        streak = np.clip(vy * 0.018 * h, 2, 40 * self.k)
        for i in range(len(sx)):
            b = int(110 + 120 * tone[i])
            col = (int(b * 0.82), int(b * 0.92), b)
            pygame.draw.line(c, col, (sx[i], sy[i] - streak[i]), (sx[i], sy[i]), max(1, round(1.6 * self.k)))
        add = pygame.BLEND_RGB_ADD
        for i in range(0, len(sx), 3):
            c.blit(self.drop, (sx[i] - self.drop.get_width() / 2, sy[i] - self.drop.get_height() / 2), special_flags=add)

        # plunge-pool foam: churning white blobs along the impact line, rings spreading out
        rng = np.random.default_rng(int(t * 30))
        span = (LIP_X1 - LIP_X0) * w
        for j in range(int(140 * flow)):
            fx = LIP_X0 * w - 0.08 * w + rng.random() * (span + 0.16 * w)
            fy = POOL_Y * h + abs(rng.normal(0, 0.012)) * h
            c.blit(self.foam, (fx - self.foam.get_width() / 2, fy - self.foam.get_height() / 2), special_flags=add)
        for r in range(5):
            k = (t * 0.35 + r / 5) % 1.0
            rw, rh = (span * 0.6 + k * 0.7 * w), (0.01 + 0.05 * k) * h
            col = (int(90 * (1 - k) * flow),) * 3
            rect = pygame.Rect(0, 0, rw, rh)
            rect.center = (w / 2, POOL_Y * h + 0.015 * h + k * 0.06 * h)
            pygame.draw.ellipse(c, col, rect, max(1, round(2 * self.k)))

        # spray and mist: points flung up, plus a soft cloud drawn small and blurred by scaling
        sx2, sy2, fade = self.spray(t, flow)
        mist = pygame.Surface((w // 8, h // 8))
        mist.fill((0, 0, 0))
        for i in range(len(sx2)):
            if fade[i] <= 0.02:
                continue
            g = int(120 * fade[i])
            pygame.draw.circle(mist, (g, g, g), (sx2[i] * w / 8, sy2[i] * h / 8), 2.5 + 2 * (1 - fade[i]))
            if i % 2 == 0:
                c.set_at((int(sx2[i] * w), int(sy2[i] * h)), (210, 225, 230))
        mist = pygame.transform.smoothscale(pygame.transform.smoothscale(mist, (w // 24, h // 24)), self.size)
        breathe = 0.85 + 0.15 * math.sin(t * 0.7)
        mist.fill((int(235 * breathe),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        mist_arr = pygame.surfarray.array_red(mist).T.astype(np.float32) / 255
        c.blit(mist, (0, 0), special_flags=add)

        # rainbow: sun behind the viewer, so the bow centres on the anti-solar point below the pool
        if self._bow is None:
            yy, xx = np.mgrid[0:h // 4, 0:w // 4].astype(np.float32) * 4
            d = np.hypot(xx - w / 2, yy - 1.25 * h) / h
            hue = np.clip((d - 0.66) / 0.07, -1, 2)
            band = np.clip(1 - np.abs(hue - 0.5) * 2, 0, 1) ** 0.7
            self._bow = (spectrum(np.clip(hue, 0, 1)) * band[..., None]).astype(np.float32)
        mist_small = mist_arr[::4, ::4][:self._bow.shape[0], :self._bow.shape[1]]
        bow = self._bow * (np.clip(mist_small * 6, 0, 1) * 230 * flow * (0.8 + 0.2 * math.sin(t * 0.4)))[..., None]
        c.blit(to_surface(bow, self.size), (0, 0), special_flags=add)

        # warm light from the low sun, glow, vignette
        c.fill(tuple(int(255 * min(1, s)) for s in SUN), special_flags=pygame.BLEND_RGB_MULT)
        self.draw_glow(70)
        self.draw_vignette(0.55)
        self.draw_text(seconds, hud=[f"drops {len(sx):5d}", f"spray {int((fade > 0.02).sum()):5d}"])
        return c

    _bow = None


if __name__ == "__main__":
    run(Waterfall, "day29_waterfall", "A particle waterfall over mossy cliffs with mist, foam and a rainbow")
