"""Day 25: a snowflake grows on Christmas morning, one frozen hexagon at a time.

Reiter's model of a snow crystal: a hexagonal grid of water vapour. A cell freezes once its
water passes 1; frozen cells and their neighbours are "receptive" and keep collecting vapour,
every other cell just diffuses with its six neighbours. Nothing in the rule says "six arms" or
"draw a fern", yet the hexagon grid and slow diffusion grow exactly that. The whole crystal is
simulated once at start-up and every cell remembers the step it froze, so any frame can be drawn
on its own: growth rings shimmer, the ice catches light, and glints run along the branches.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day25_snowflake.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, glow_sprite, mix, run, smoothstep, to_surface

SEED = 25
RES = 0.5                       # internal render scale
N = 241                         # hex grid is N x N in axial coordinates
ALPHA, BETA, GAMMA = 1.0, 0.4, 0.0035   # diffusion, background vapour, vapour added to receptive cells
MAX_STEPS = 6000
GROW = (0.6, 18.5)              # seconds over which the simulated steps play out
ICE = np.array([196, 228, 255], np.float32)
DEEP = np.array([70, 130, 210], np.float32)
SKY_TOP = np.array([6, 10, 26], np.float32)
SKY_LOW = np.array([18, 34, 70], np.float32)


def simulate():
    """Run Reiter's automaton until the crystal nearly touches the edge; return freeze step and final water."""
    c = N // 2
    q, r = np.mgrid[0:N, 0:N] - c
    inside = np.maximum.reduce([abs(q), abs(r), abs(q + r)]) < c - 2
    s = np.full((N, N), BETA)
    s[c, c] = 1.0
    frozen_at = np.full((N, N), np.inf)
    frozen_at[c, c] = 0
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))

    def neighbours(a):
        return [np.roll(a, sh, (0, 1)) for sh in shifts]

    rim = np.maximum.reduce([abs(q), abs(r), abs(q + r)])
    steps = 0
    for steps in range(1, MAX_STEPS + 1):
        ice = s >= 1
        receptive = ice | np.logical_or.reduce(neighbours(ice))
        u = np.where(receptive, 0.0, s)
        v = np.where(receptive, s + GAMMA, 0.0)
        u = u + ALPHA / 2 * (sum(neighbours(u)) / 6 - u)
        s = np.where(inside, u + v, BETA)
        new = (s >= 1) & np.isinf(frozen_at)
        frozen_at[new] = steps
        if rim[new].max(initial=0) > 0.75 * c:
            break
    return frozen_at, s, steps


class Snowflake(Scene):
    TITLE = "one snowflake, grown from a single frozen cell"
    DAY = 25
    TAG = "christmas day"
    LINES = ("no two are alike,",
             "but every one agrees on six.",
             "merry christmas.")
    LINE_START = 4.0
    LINE_SECONDS = 6.0
    BACKGROUND = SKY_TOP

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.frozen_at, self.water, self.steps = simulate()
        self.iw, self.ih = round(width * RES), round(height * RES)
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        self.cx, self.cy = self.iw / 2, self.ih * (0.47 if portrait else 0.5)
        self.px, self.py = px - self.cx, py - self.cy
        sky = np.asarray(smoothstep(0.0, 1.0, py / self.ih), np.float32)[..., None]
        self.sky = SKY_TOP + (SKY_LOW - SKY_TOP) * sky +  26 * np.exp(-(self.px ** 2 + self.py ** 2) / (0.18 * self.iw ** 2))[..., None] * np.array([0.5, 0.7, 1.0])
        self.radius = 0.28 * min(self.iw, self.ih)
        # sparkle field: fixed per-cell glint phase and speed, sampled through the same hex lookup
        self.glint_phase = rng.uniform(0, TAU, (N, N))
        self.glint_rate = rng.uniform(0.6, 2.2, (N, N))
        self.glint_mask = rng.random((N, N)) < 0.035
        self.snow = np.column_stack([rng.uniform(0, 1, 140), rng.uniform(0, 1, 140),
                                     rng.uniform(0.3, 1.0, 140), rng.uniform(0, TAU, 140)])
        self.flakes = [glow_sprite(r * self.k * 3, (210, 225, 255), 2.4) for r in (1.2, 2.0, 3.0)]
        self.star = glow_sprite(14 * self.k, (255, 255, 255), 3.0)

    # ------------------------------------------------------------ growth clock
    def step_at(self, t):
        g = float(smoothstep(*GROW, t)) if t < GROW[1] else 1.0
        # ease-out in area, so the arms do not rush at the start and crawl at the end
        return self.steps * (1 - (1 - g) ** 1.6)

    def hex_lookup(self, angle, zoom):
        """For every internal pixel, the axial cell under it (pointy hexes) for this rotation."""
        ca, sa = math.cos(angle), math.sin(angle)
        x = (ca * self.px + sa * self.py) / (self.radius * zoom) * (N * 0.5)
        y = (-sa * self.px + ca * self.py) / (self.radius * zoom) * (N * 0.5)
        qf = (math.sqrt(3) / 3 * x - y / 3)
        rf = 2 / 3 * y
        sf = -qf - rf
        q, r, s = np.round(qf), np.round(rf), np.round(sf)
        dq, dr, ds = abs(q - qf), abs(r - rf), abs(s - sf)
        fix_q = (dq > dr) & (dq > ds)
        fix_r = ~fix_q & (dr > ds)
        q = np.where(fix_q, -r - s, q)
        r = np.where(fix_r, -q - s, r)
        qi = np.clip(q.astype(np.int32) + N // 2, 0, N - 1)
        ri = np.clip(r.astype(np.int32) + N // 2, 0, N - 1)
        return qi, ri

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        t = seconds
        step = self.step_at(t)
        angle = 0.05 * t + 0.03 * math.sin(t * 0.4)
        zoom = 1.12 - 0.12 * float(smoothstep(0, 20, t)) + 0.01 * math.sin(t * 0.5)
        qi, ri = self.hex_lookup(angle, zoom)
        f = self.frozen_at[qi, ri]
        grown = np.clip((step - f) / 40, 0, 1).astype(np.float32)
        fresh = np.exp(-np.maximum(step - f, 0) / 120)          # newly frozen edges glow
        water = np.clip(self.water[qi, ri] - 1, 0, 1)
        fz = np.where(np.isfinite(f), f, 0) / max(1, self.steps)
        rings = 0.5 + 0.5 * np.sin(fz * 90)                     # growth bands, like real plates
        # facets: brightness changes with the cell's direction around the centre, turning with the light
        facet = 0.5 + 0.5 * np.cos(6 * np.arctan2(self.py, self.px) - 6 * angle + t * 0.6)
        tone = 0.55 + 0.25 * rings + 0.2 * facet - 0.25 * water
        ice = mix(DEEP, ICE, tone) + 120 * fresh[..., None]
        # vapour halo: a faint breath of the diffusing field around the crystal
        rgb = self.sky + 18 * float(smoothstep(0, 3, t)) * np.exp(-(self.px ** 2 + self.py ** 2) / (self.radius ** 2 * 0.6))[..., None]
        rgb = rgb + (ice - rgb) * (grown[..., None] * 0.95)
        # edges of the ice light up: a cheap outline from the blurred mask
        soft = box_blur(box_blur(grown, 2, 0), 2, 1)
        rim = np.clip(np.abs(grown - soft) * 3, 0, 1)
        rgb += rim[..., None] * np.array([160, 200, 255])
        rgb += np.random.default_rng(int(t * 60)).normal(0, 2.0, (self.ih, self.iw, 1))
        intro = float(smoothstep(0.0, 1.2, t))
        self.canvas.fill(self.BACKGROUND)
        self.canvas.blit(to_surface(rgb * intro, self.size), (0, 0))

        # glints: random cells on the grown crystal flare briefly, a cross of light each
        w, h = self.size
        on = self.glint_mask & (self.frozen_at <= step)
        qs, rs = np.nonzero(on)
        if len(qs):
            lum = np.sin(self.glint_phase[qs, rs] + t * self.glint_rate[qs, rs]) ** 24
            ca, sa = math.cos(angle), math.sin(angle)
            for q, r, a in zip(qs - N // 2, rs - N // 2, lum):
                if a < 0.08:
                    continue
                x = math.sqrt(3) * (q + r / 2) / (N * 0.5) * self.radius * zoom
                y = 1.5 * r / (N * 0.5) * self.radius * zoom
                sx, sy = ca * x - sa * y, sa * x + ca * y
                X, Y = (self.cx + sx) / RES, (self.cy + sy) / RES
                spr = self.star.copy()
                spr.set_alpha(int(255 * a * intro))
                self.canvas.blit(spr, spr.get_rect(center=(X, Y)), special_flags=pygame.BLEND_RGB_ADD)
                L = 30 * self.k * a
                col = (int(200 * a), int(220 * a), int(255 * a))
                pygame.draw.line(self.canvas, col, (X - L, Y), (X + L, Y), max(1, round(self.k)))
                pygame.draw.line(self.canvas, col, (X, Y - L), (X, Y + L), max(1, round(self.k)))

        # slow snowfall in front, loops every 25 s
        for x0, y0, depth, ph in self.snow:
            y = (y0 + t * 0.025 * depth) % 1.0
            x = (x0 + 0.015 * math.sin(t * 0.7 * depth + ph)) % 1.0
            spr = self.flakes[min(2, int(depth * 3))]
            spr.set_alpha(int(150 * depth * intro))
            self.canvas.blit(spr, spr.get_rect(center=(x * w, y * h)), special_flags=pygame.BLEND_RGB_ADD)

        self.draw_glow(70)
        self.draw_vignette(0.55)
        cells = int(np.count_nonzero(self.frozen_at <= step))
        self.draw_text(seconds, hud=[f"step {int(step):4d} / {self.steps}", f"ice cells {cells:,}"])
        return self.canvas


if __name__ == "__main__":
    run(Snowflake, "day25_snowflake", "A six-fold snowflake growing on a hexagonal grid, Reiter's cellular automaton")
