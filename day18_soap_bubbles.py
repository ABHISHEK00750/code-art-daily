"""Day 18: soap bubbles drifting through a dark room, each one a film a few hundred nanometres thick.

The colours are not painted on. For every pixel of every bubble the film thickness is worked out
(thin at the top where the soap drains away, thick at the bottom, swirled by slow currents), and
the light reflected off its two faces interferes: 2·n·d·cosθ against the wavelength of red, green
and blue decides which colours survive. Fresnel makes the rims bright and the middles clear. When
two bubbles touch they merge into one with the same total area and wobble while they settle;
when a film drains too thin it pops into a ring of droplets.

The motion is simulated once at start-up at the frame rate, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day18_soap_bubbles.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, glow_sprite, run, smoothstep, to_surface

SEED = 18
RES = 0.5                        # internal render scale for the films
STEP = 1 / 60                    # simulation step, matches the reel frame rate
SECONDS = 25.0
FILM_N = 1.33                    # refractive index of soapy water
WAVES = np.array([650.0, 532.0, 450.0], np.float32)     # nm for red, green, blue
LIGHT = np.array([0.55, -0.6, 0.58])
SPAWN = 40                       # bubbles blown over the reel


class Bubble:
    __slots__ = ("id", "x", "y", "vx", "vy", "r", "born", "life", "wob", "seed", "alive")

    def __init__(self, i, x, y, vx, vy, r, born, life, seed):
        self.id, self.x, self.y, self.vx, self.vy, self.r = i, x, y, vx, vy, r
        self.born, self.life, self.wob, self.seed, self.alive = born, life, 0.0, seed, True


class SoapBubbles(Scene):
    TITLE = "soap bubbles · colours made by a film thinner than light"
    DAY = 18
    LINES = ("every colour here is two reflections arguing",
             "thin film, thick film: red, gold, blue, gone",
             "touch, merge, settle, and then nothing at all")
    BACKGROUND = (8, 9, 16)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        self.iw, self.ih = round(width * RES), round(height * RES)
        rng = np.random.default_rng(SEED)
        yy, xx = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32)
        # a dim room: cool gradient, a warm window glow up and to the left
        fy = yy / self.ih
        glow = np.exp(-(((xx / self.iw - 0.22) * 1.4) ** 2 + ((fy - 0.28) * 1.1) ** 2) / 0.08)
        self.back = (np.array([8, 9, 18], np.float32) * (1 - 0.5 * fy[..., None])
                     + np.array([60, 46, 36], np.float32) * glow[..., None])
        self.grain = (rng.random((self.ih, self.iw)).astype(np.float32) - 0.5) * 6
        self._simulate(rng)
        self.drop = glow_sprite(4 * self.k, (190, 210, 235), 1.6)

    # ------------------------------------------------------------ physics
    def _simulate(self, rng):
        """Rise, drift on a slow breeze, merge on contact, pop when drained. One record per frame."""
        w, h = self.iw, self.ih
        sc = w / 540                                         # speeds are tuned for a 540 px wide film
        births = np.sort(rng.uniform(-3.0, SECONDS - 6.0, SPAWN))
        births[:6] = rng.uniform(-6.0, -0.5, 6)              # a few already in the air at t = 0
        pending = [Bubble(i, rng.uniform(0.15, 0.85) * w, h * rng.uniform(0.75, 1.05),
                          rng.normal(0, 8) * sc, -rng.uniform(18, 40) * sc, rng.uniform(0.045, 0.11) * w,
                          b, rng.uniform(3, 8), rng.uniform(0, 100)) for i, b in enumerate(births)]
        pending.sort(key=lambda b: b.born)
        live, self.frames, self.pops, self.merges = [], [], [], []
        t, n = -6.0, round(SECONDS / STEP) + 1
        while t < SECONDS + STEP:
            while pending and pending[0].born <= t:
                live.append(pending.pop(0))
            for b in live:
                breeze = sc * 14 * math.sin(0.23 * t + b.y * 0.004) + sc * 6 * math.sin(0.61 * t + b.seed)
                b.vx += ((breeze - b.vx) * 0.6) * STEP
                b.vy += ((-sc * (8 + 10 * 0.08 * w / b.r) - b.vy) * 0.25 + 4 * sc * math.sin(1.3 * t + b.seed)) * STEP
                b.x += b.vx * STEP
                b.y += b.vy * STEP
                b.wob *= math.exp(-STEP / 0.5)
                # soft walls so bubbles stay in frame
                b.vx += (max(0, b.r - b.x) - max(0, b.x + b.r - w)) * 2 * STEP
            for i, a in enumerate(live):
                for b in live[i + 1:]:
                    if a.alive and b.alive and math.hypot(a.x - b.x, a.y - b.y) < 0.85 * (a.r + b.r):
                        big, small = (a, b) if a.r >= b.r else (b, a)
                        if math.hypot(big.r, small.r) > 0.15 * w:     # too big to hold together: the small one bursts
                            small.alive = False
                            if t >= -STEP:
                                self.pops.append((t, small.x, small.y, small.r, small.seed))
                            continue
                        m1, m2 = big.r ** 2, small.r ** 2
                        big.x, big.y = (big.x * m1 + small.x * m2) / (m1 + m2), (big.y * m1 + small.y * m2) / (m1 + m2)
                        big.vx, big.vy = (big.vx * m1 + small.vx * m2) / (m1 + m2), (big.vy * m1 + small.vy * m2) / (m1 + m2)
                        big.r = math.sqrt(m1 + m2)
                        big.wob = 0.12
                        big.life = max(big.life, t - big.born + 3.0)
                        small.alive = False
                        if t >= -STEP:
                            self.merges.append((t, big.x, big.y, big.r))
            for b in live:
                if b.alive and (t - b.born > b.life or b.y + b.r < -0.05 * h):
                    b.alive = False
                    if t >= -STEP and b.y + b.r > 0:
                        self.pops.append((t, b.x, b.y, b.r, b.seed))
            live = [b for b in live if b.alive]
            if t >= -STEP / 2:
                self.frames.append([(b.x, b.y, b.r, b.seed, b.wob, t - b.born) for b in live])
            t += STEP
        self.frames = self.frames[:n]

    # ------------------------------------------------------------ one film
    def _film(self, img, x, y, r, seed, wob, age, t):
        """Thin-film interference on a sphere, added onto img."""
        pad = 2
        x0, x1 = max(0, int(x - r - pad)), min(self.iw, int(x + r + pad) + 1)
        y0, y1 = max(0, int(y - r * (1 + wob) - pad)), min(self.ih, int(y + r * (1 + wob) + pad) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u, v = (xx + 0.5 - x) / r, (yy + 0.5 - y) / r
        ang = np.arctan2(v, u)
        # merge wobble: the outline rings for a moment
        rr = np.hypot(u, v) / (1 + wob * np.cos(2 * ang + 14 * t) + 0.012 * np.sin(3 * ang + 2 * t + seed))
        inside = rr < 1.0
        if not inside.any():
            return
        rr = np.minimum(rr, 0.9999)
        nz = np.sqrt(1 - rr ** 2)
        cos_i = nz
        cos_t = np.sqrt(1 - (1 - cos_i ** 2) / FILM_N ** 2)
        # film thickness (nm): drains toward the top over the bubble's life, swirled by currents
        drain = 1 - 0.55 * min(1.0, age / 10)
        swirl = (np.sin(5 * u + 3 * np.sin(4 * v + 0.7 * t + seed) + 0.5 * t)
                 + 0.6 * np.sin(7 * v - 2 * np.cos(5 * u - 0.4 * t) + seed * 1.7))
        thick = drain * (520 + 380 * v + 90 * swirl) + 60
        thick = np.maximum(thick, 15)
        delta = 4 * math.pi * FILM_N * thick[..., None] * cos_t[..., None] / WAVES
        film = np.sin(delta / 2) ** 2                       # 0 dark, 1 constructive
        # Fresnel: rims reflect far more than the face-on middle
        fres = 0.04 + 0.96 * (1 - cos_i) ** 4
        edge = smoothstep(1.0, 0.94, rr)
        a = (0.16 + 0.95 * fres) * edge
        # what the film reflects: the room, brighter toward the window
        env = 0.55 + 0.45 * np.clip(-v * 0.6 - u * 0.4, -1, 1)
        col = film * (a * env * 260)[..., None]
        # a window highlight and a fainter one through the back of the bubble
        nx, ny = u, v
        spec = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1) ** 60
        back = np.exp(-(((u - 0.42) / 0.16) ** 2 + ((v - 0.5) / 0.1) ** 2))
        col += ((spec * 300 + back * 40) * edge)[..., None] * np.array([1.0, 0.97, 0.92])
        col *= inside[..., None]
        img[y0:y1, x0:x1] += col

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        t = seconds
        f = min(len(self.frames) - 1, max(0, round(t / STEP)))
        intro = float(smoothstep(0.0, 1.6, t))
        img = self.back.copy()
        for x, y, r, seed, wob, age in self.frames[f]:
            grow = float(smoothstep(0.0, 0.6, age))
            self._film(img, x, y, r * (0.4 + 0.6 * grow), seed, wob, age, t)
        img *= intro
        img = 255 * np.clip(img / 255 / (1 + 0.25 * img / 255), 0, 1) + self.grain[..., None]
        self.canvas.blit(to_surface(img, self.size), (0, 0))

        # pops: a ring of droplets flung outward, falling and fading
        s, sc = 1 / RES, self.iw / 540
        for when, x, y, r, seed in self.pops:
            age = t - when
            if 0 <= age < 1.2:
                n = 26
                fade = 1 - age / 1.2
                ring = (r * (1 + 1.8 * (1 - math.exp(-age * 6))))
                if age < 0.12:
                    pygame.draw.circle(self.canvas, (200, 215, 235), (x * s, y * s), r * s,
                                       max(1, round(3 * self.k)))
                drop = self.drop.copy()
                drop.fill((int(255 * fade),) * 3, special_flags=pygame.BLEND_RGB_MULT)
                for i in range(n):
                    a = TAU * i / n + seed
                    jitter = 0.8 + 0.4 * math.sin(seed * 7 + i * 3.1)
                    px = x + math.cos(a) * ring * jitter
                    py = y + math.sin(a) * ring * jitter + 120 * sc * age * age
                    self.canvas.blit(drop, drop.get_rect(center=(px * s, py * s)),
                                     special_flags=pygame.BLEND_RGB_ADD)
        self.draw_glow(70)
        self.draw_vignette(0.55)
        pops = sum(1 for p in self.pops if p[0] <= t)
        merges = sum(1 for m in self.merges if m[0] <= t)
        self.draw_text(seconds, hud=[f"bubbles {len(self.frames[f]):2d}", f"merged {merges}  popped {pops}"])
        return self.canvas


if __name__ == "__main__":
    run(SoapBubbles, "day18_soap_bubbles", "Iridescent soap bubbles: thin-film interference, merging and popping")
