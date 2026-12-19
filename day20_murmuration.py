"""Day 20: a murmuration, thousands of starlings turning as one against a sunset.

Every bird follows three local rules (boids): keep a little space, match your neighbours'
heading, drift towards where the others are. Neighbours are found through fields instead of
pairs: birds are binned on a grid, the grid is blurred, and each bird reads back the crowd
density and mean velocity around it, so the whole flock costs a few array operations per step.
A slow wandering lure and a hawk that dives through now and then give the flock its folds,
the dark ribbons where the sheet of birds turns edge-on and thickens.

The flight is simulated once up front at a fixed step, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day20_murmuration.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, box_blur, mix, run, smoothstep, to_surface

SEED = 20
BIRDS = 6000
DT = 1 / 30                     # simulation step (frames are interpolated between steps)
DURATION = 25.5
GRID = 96                       # field cells across the width
SPEED = (0.11, 0.24)            # min / max speed, in screen widths per second
HAWK_TIMES = (7.5, 13.8, 19.6)
SKY_TOP = np.array([28, 30, 72], np.float32)
SKY_MID = np.array([196, 92, 92], np.float32)
SKY_LOW = np.array([255, 178, 96], np.float32)
BIRD = np.array([22, 14, 22], np.float32)


def lure(t, aspect):
    """The point the flock loosely follows: a slow Lissajous wander over the upper sky."""
    return np.array([0.5 + 0.28 * math.sin(0.23 * t + 0.4) + 0.08 * math.sin(0.61 * t),
                     aspect * (0.40 + 0.12 * math.sin(0.17 * t + 1.3) + 0.04 * math.cos(0.53 * t))])


def hawk(t, aspect):
    """Position of the diving hawk and how strongly it scares the flock (0 when absent)."""
    for k, h in enumerate(HAWK_TIMES):
        f = (t - h) / 2.2
        if 0 <= f <= 1:
            side = -1 if k % 2 else 1
            pos = np.array([0.5 - side * (0.7 - 1.4 * f), aspect * (0.18 + 0.4 * f - 0.15 * f * f)])
            return pos, math.sin(math.pi * f)
    return np.zeros(2), 0.0


class Murmuration(Scene):
    TITLE = f"a murmuration · {BIRDS:,} starlings"
    DAY = 20
    LINES = ("no bird leads.",
             "each one watches only its seven nearest,",
             "and the sky learns to breathe.")
    BACKGROUND = (40, 26, 48)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        self.aspect = height / width
        self._simulate()
        self._make_sky()
        self.iw, self.ih = width // 2, height // 2

    # ------------------------------------------------------------ the flight
    def _fields(self, pos, vel, gw, gh):
        """Cloud-in-cell grids of crowd and velocity, blurred near and wide, read back bilinearly.

        Returns the mean neighbour velocity, the pull towards the crowd and the push away from
        crowding, one row per bird."""
        fx = np.clip(pos[:, 0] * GRID - 0.5, 0, gw - 1.001)
        fy = np.clip(pos[:, 1] * GRID - 0.5, 0, gh - 1.001)
        x0, y0 = fx.astype(np.int32), fy.astype(np.int32)
        ax, ay = fx - x0, fy - y0
        corners = [(0, 0, (1 - ax) * (1 - ay)), (1, 0, ax * (1 - ay)), (0, 1, (1 - ax) * ay), (1, 1, ax * ay)]

        def deposit(values):
            g = np.zeros(gw * gh)
            for dx, dy, wgt in corners:
                g += np.bincount((y0 + dy) * gw + x0 + dx, wgt * values, gw * gh)
            return g.reshape(gh, gw)

        def sample(g):
            flat = g.ravel()
            return sum(flat[(y0 + dy) * gw + x0 + dx] * wgt for dx, dy, wgt in corners)

        n, vx, vy = deposit(np.ones(len(pos))), deposit(vel[:, 0]), deposit(vel[:, 1])
        blur = lambda a, r: box_blur(box_blur(a, r, 0), r, 1)  # noqa: E731
        near = [blur(a, 2) for a in (n, vx, vy)]
        crowd = blur(n, 1)
        wide = np.log1p(blur(n, 7))
        cnt = np.maximum(sample(near[0]), 1e-3)
        mean = np.stack([sample(near[1]), sample(near[2])], 1) / cnt[:, None]
        pull = np.stack([sample(np.gradient(wide, axis=1)), sample(np.gradient(wide, axis=0))], 1)
        press = np.log1p(crowd)
        push = -np.stack([sample(np.gradient(press, axis=1)), sample(np.gradient(press, axis=0))], 1)
        return mean, pull, push

    def _simulate(self):
        rng = np.random.default_rng(SEED)
        aspect = self.aspect
        gw, gh = GRID, int(math.ceil(GRID * aspect))
        start = lure(-2.0, aspect)
        ang = rng.uniform(0, 2 * math.pi, BIRDS)
        rad = 0.12 * np.sqrt(rng.random(BIRDS))
        pos = start + np.stack([np.cos(ang) * rad, np.sin(ang) * rad * 0.5], 1)
        vel = np.stack([np.full(BIRDS, 0.15), np.zeros(BIRDS)], 1) + rng.normal(0, 0.03, (BIRDS, 2))
        quirk = rng.uniform(0.8, 1.2, BIRDS)[:, None]
        steps = int(DURATION / DT) + 2
        self.track = np.empty((steps, BIRDS, 2), np.float32)
        warm = int(2.0 / DT)
        for i in range(-warm, steps):
            t = i * DT
            mean, pull, push = self._fields(pos, vel, gw, gh)
            align = (mean - vel) * 2.2
            cohere = pull * 0.6
            separate = push * 1.6
            to_lure = lure(t, aspect) - pos
            d = np.linalg.norm(to_lure, axis=1, keepdims=True)
            seek = to_lure / np.maximum(d, 1e-4) * np.clip(d - 0.08, 0, None) * 2.4
            # soft walls keep the flock in the sky above the trees
            lo, hi = np.array([0.1, 0.12 * aspect]), np.array([0.9, 0.72 * aspect])
            wall = (np.clip(lo - pos, 0, None) - np.clip(pos - hi, 0, None)) * 6.0
            # a slowly rotating wind so the sheet folds and stretches
            swirl = 0.25 * np.stack([np.sin(pos[:, 1] * 9 + t * 0.7), np.cos(pos[:, 0] * 7 - t * 0.5)], 1)
            acc = align + cohere + separate + seek + wall + swirl
            hp, hs = hawk(t, aspect)
            if hs > 0:
                away = pos - hp
                hd = np.linalg.norm(away, axis=1, keepdims=True)
                acc += away / np.maximum(hd, 1e-3) ** 2 * 0.06 * hs * (hd < 0.3)
            vel = vel + acc * quirk * DT
            sp = np.linalg.norm(vel, axis=1, keepdims=True)
            vel = vel / np.maximum(sp, 1e-6) * np.clip(sp, *SPEED)
            pos = pos + vel * DT
            if i >= 0:
                self.track[i] = pos

    # ------------------------------------------------------------ the sky
    def _make_sky(self):
        w, h = self.size
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None] + np.zeros((1, w), np.float32)
        x = np.linspace(0, 1, w, dtype=np.float32)[None, :] + np.zeros((h, 1), np.float32)
        sky = mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.62, y))
        sky = mix(sky, SKY_LOW, smoothstep(0.55, 0.86, y))
        sun_x, sun_y = 0.62, 0.84
        d = np.sqrt((x - sun_x) ** 2 + ((y - sun_y) * h / w) ** 2)
        sky = sky + np.array([255, 190, 120]) * (0.55 * np.exp(-(d / 0.18) ** 2)
                                                 + 0.9 * np.exp(-(d / 0.05) ** 2))[..., None]
        # thin streaks of cloud lit from below
        rng = np.random.default_rng(SEED + 1)
        band = np.zeros((h, w), np.float32)
        for _ in range(7):
            c, s = rng.uniform(0.5, 0.8), rng.uniform(0.004, 0.012)
            band += rng.uniform(0.15, 0.35) * np.exp(-((y - c) / s) ** 2)
        wob = 0.6 + 0.4 * np.sin(x * 11 + 2) * np.sin(x * 5.3)
        sky = mix(sky, np.array([255, 140, 120]), np.clip(band * wob, 0, 0.6))
        # the land: a dark line of trees on the horizon
        ridge = 0.885 + 0.012 * np.sin(x * 17) + 0.008 * np.sin(x * 43 + 1) + 0.006 * np.abs(np.sin(x * 130))
        land = smoothstep(ridge - 0.0015, ridge + 0.0015, y)
        sky = mix(sky, np.array([24, 14, 22]), land)
        self.sky = to_surface(sky)

    # ------------------------------------------------------------ frame
    def birds_at(self, seconds):
        f = min(max(seconds / DT, 0.0), len(self.track) - 2.001)
        i = int(f)
        return mix(self.track[i], self.track[i + 1], f - i), self.track[i + 1] - self.track[i]

    def draw(self, seconds):
        w, h = self.size
        pos, step = self.birds_at(seconds)
        iw, ih = self.iw, self.ih
        ink = np.zeros(ih * iw, np.float32)
        # each bird is a short dark dash along its heading, wings beating in and out of view
        beat = 0.55 + 0.45 * np.abs(np.sin(seconds * 18 + np.arange(BIRDS) * 0.7))
        for s in (-0.6, 0.0, 0.6):
            p = pos + step * s
            px = (p[:, 0] * iw).astype(np.int32)
            py = (p[:, 1] / self.aspect * ih).astype(np.int32)
            ok = (px >= 0) & (px < iw) & (py >= 0) & (py < ih)
            np.add.at(ink, py[ok] * iw + px[ok], beat[ok] * 0.55)
        ink = ink.reshape(ih, iw)
        ink = 0.6 * ink + 0.4 * box_blur(box_blur(ink, 1, 0), 1, 1)
        alpha = (1 - np.exp(-1.6 * ink))[..., None]
        appear = float(smoothstep(0.0, 2.0, seconds))
        layer = to_surface(255 * (1 - alpha * appear * (1 - BIRD / 255)), self.size)
        self.canvas.blit(self.sky, (0, 0))
        self.canvas.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self.draw_glow(22)
        self.draw_vignette(0.5)
        spread = np.ptp(pos, axis=0)
        self.draw_text(seconds, hud=[f"birds {BIRDS}", f"flock {spread[0] * 100:4.0f}% wide"])
        return self.canvas


if __name__ == "__main__":
    run(Murmuration, "day20_murmuration", "Thousands of starlings in a boids murmuration against a sunset sky")
