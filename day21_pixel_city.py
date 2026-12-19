"""Day 21: a pixel-art city skyline, from dusk to night.

Everything is drawn on a tiny canvas and scaled up with hard nearest-neighbour edges. The sky
slides from an orange dusk into deep indigo, stars come out, and window by window the city
switches on: every window has its own moment to light up (and a few go dark again later).
Three layers of buildings drift past at different speeds for parallax, the far ones hazy
and blue, the near ones crisp, with blinking red beacons on the tallest roofs. At street level
headlights and tail lights stream both ways along the road.

Everything is a function of `seconds`, so any frame can be rendered on its own.

Keys: Space pause Â· R restart Â· F fullscreen Â· S record (Shift+S social mp4) Â· Esc quit
CLI:  py day21_pixel_city.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import numpy as np
import pygame

from daily_common import Scene, mix, run, smoothstep, to_surface

SEED = 21
PIXEL = 6                        # screen pixels per art pixel
DUSK_END = 16.0                  # seconds until full night
SKY_DUSK = (np.array([58, 52, 112]), np.array([236, 120, 92]), np.array([255, 196, 120]))
SKY_NIGHT = (np.array([6, 6, 22]), np.array([18, 20, 52]), np.array([44, 36, 78]))
WINDOW_COLORS = np.array([[255, 214, 130], [255, 236, 180], [180, 220, 255], [255, 170, 110]], np.float32)
# per layer: scroll speed (art px/s), height range (fraction of view), body colour dusk / night, haze
LAYERS = ((2.0, (0.25, 0.48), (96, 74, 120), (22, 22, 48), 0.55),
          (5.0, (0.18, 0.40), (66, 48, 86), (14, 14, 32), 0.3),
          (11.0, (0.12, 0.32), (36, 26, 48), (6, 6, 14), 0.0))


class Layer:
    """A wrapping strip of buildings: body mask, window light-up times, window colours, beacons."""

    def __init__(self, rng, w, h, ground, spec, index):
        self.speed, (lo, hi), self.dusk, self.night, self.haze = spec
        self.sw = w * 3
        self.body = np.zeros((h, self.sw), bool)
        self.on = np.full((h, self.sw), np.inf, np.float32)
        self.off = np.full((h, self.sw), np.inf, np.float32)
        self.tint = np.zeros((h, self.sw, 3), np.float32)
        self.beacons = []
        x = 0
        while x < self.sw:
            bw = int(rng.integers(8, 20)) + 2 * index
            bh = int(h * rng.uniform(lo, hi) * (1 + 0.25 * index))
            bw = min(bw, self.sw - x)
            top = ground - bh
            self.body[top:ground, x:x + bw] = True
            if rng.random() < 0.35 and bw > 6:                 # a stepped roof
                self.body[top - 3:top, x + 2:x + bw - 2] = True
            if rng.random() < 0.25:                            # an antenna
                ax = x + bw // 2
                self.body[top - 7:top, ax] = True
                self.beacons.append((ax, top - 8, rng.uniform(0, 2)))
            step = 2 if index < 2 else 3
            color = WINDOW_COLORS[rng.integers(len(WINDOW_COLORS))]
            for wy in range(top + 2, ground - 2, step):
                for wx in range(x + 1, x + bw - 1, 2):
                    if rng.random() < 0.75:
                        self.on[wy, wx] = rng.uniform(1.0, DUSK_END + 3) ** rng.uniform(0.9, 1.0)
                        if rng.random() < 0.12:
                            self.off[wy, wx] = self.on[wy, wx] + rng.uniform(3, 10)
                        self.tint[wy, wx] = color * rng.uniform(0.75, 1.0)
            x += bw + int(rng.integers(0, 3))

    def draw(self, img, seconds, night):
        cols = (np.arange(img.shape[1]) + int(seconds * self.speed)) % self.sw
        body, on, off, tint = self.body[:, cols], self.on[:, cols], self.off[:, cols], self.tint[:, cols]
        base = mix(np.array(self.dusk, np.float32), np.array(self.night, np.float32), night)
        img[body] = mix(img[body], base, 1 - self.haze * 0.4)
        lit = (on <= seconds) & (off > seconds)
        fade = 1 - self.haze * 0.5
        img[lit] = tint[lit] * fade + img[lit] * (1 - fade)
        for bx, by, ph in self.beacons:
            sx = (bx - int(seconds * self.speed)) % self.sw
            if sx < img.shape[1] and ((seconds + ph) % 1.6) < 0.5 and night > 0.2:
                img[max(by, 0), sx] = (255, 40, 40)
        return int(lit.sum())


class PixelCity(Scene):
    TITLE = "a pixel city switching on, one window at a time"
    DAY = 21
    LINES = ("the sun leaves the way it came",
             "and the city answers, window by window",
             "everyone going somewhere, all at once")
    BACKGROUND = (6, 6, 22)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.aw, self.ah = width // PIXEL, height // PIXEL
        self.ground = int(self.ah * 0.78)
        self.road = self.ground + 2
        self.layers = [Layer(rng, self.aw, self.ah, self.ground - 2 * (2 - i), spec, i)
                       for i, spec in enumerate(LAYERS)]
        self.stars = np.stack([rng.integers(0, self.aw, 160), rng.integers(0, int(self.ah * 0.6), 160),
                               rng.uniform(0, 1, 160)], 1)
        self.y = (np.arange(self.ah) / self.ah).astype(np.float32)
        n = 26
        self.cars = np.stack([rng.uniform(0, 1, n), rng.uniform(12, 26, n), rng.integers(0, 2, n)], 1)

    def sky(self, night):
        top = mix(SKY_DUSK[0], SKY_NIGHT[0], night)
        mid = mix(SKY_DUSK[1], SKY_NIGHT[1], night)
        low = mix(SKY_DUSK[2], SKY_NIGHT[2], night)
        g = np.clip(self.y / 0.75, 0, 1)
        col = np.where(g[:, None] < 0.6, mix(top, mid, g / 0.6), mix(mid, low, (g - 0.6) / 0.4))
        col = np.floor(col / 8) * 8                        # banded, like a limited palette
        return np.repeat(col[:, None, :], self.aw, 1).astype(np.float32)

    def draw(self, seconds):
        night = float(smoothstep(0.0, DUSK_END, seconds))
        img = self.sky(night)
        # the sun sinking behind the skyline, the moon rising
        sy = int(self.ah * (0.55 + 0.3 * night))
        sx = int(self.aw * 0.3)
        yy, xx = np.ogrid[0:self.ah, 0:self.aw]
        sun = (xx - sx) ** 2 + (yy - sy) ** 2 < 49
        img[sun] = mix(np.array([255, 150, 80]), img[sun], night)
        my = int(self.ah * (0.45 - 0.29 * float(smoothstep(4, 22, seconds))))
        moon = ((xx - self.aw * 0.75) ** 2 + (yy - my) ** 2 < 16) & ((xx - self.aw * 0.75 - 2) ** 2 + (yy - my + 1) ** 2 >= 12)
        img[moon] = mix(img[moon], np.array([240, 236, 210]), smoothstep(3, 9, seconds))
        for x, y, ph in self.stars:
            b = night * (0.6 + 0.4 * np.sin(seconds * 3 + ph * 40))
            if b > 0.25 and ph < night:
                img[int(y), int(x)] = mix(img[int(y), int(x)], np.array([230, 230, 255]), b)
        lit = sum(layer.draw(img, seconds, night) for layer in self.layers)
        # street, road and traffic
        img[self.ground:] = mix(np.array([40, 34, 50]), np.array([10, 10, 16]), night)
        img[self.road + 2, ::4] = mix(np.array([90, 80, 80]), np.array([60, 56, 40]), night)
        for x, speed, d in self.cars:
            lane = self.road + (1 if d else 3)
            pos = (x * self.aw * 1.5 + (speed if d else -speed) * seconds) % (self.aw * 1.5) - self.aw * 0.25
            cx = int(pos)
            for i in range(4):
                px = cx + i
                if 0 <= px < self.aw:
                    img[lane, px] = (30, 30, 40)
            front, back = (cx + 4, cx - 1) if d else (cx - 1, cx + 4)
            if 0 <= front < self.aw:
                img[lane, front] = (255, 246, 200)
            if 0 <= back < self.aw:
                img[lane, back] = (255, 40, 30)
        for i, lamp in enumerate(range(3, self.aw, 14)):
            img[self.ground - 4:self.ground, lamp] = (50, 50, 60)
            if night > 0.3 + 0.02 * (i % 5):
                img[self.ground - 5, lamp] = (255, 210, 140)
        # river reflection below the street
        water = img[self.road + 5:]
        n = water.shape[0]
        if n > 0:
            src = img[self.ground - 1:self.ground - 1 - n:-1] if self.ground - 1 - n >= 0 else img[:n][::-1]
            shift = (np.sin(np.arange(n) * 1.3 + seconds * 4) * 1.5).astype(int)
            ref = np.stack([np.roll(src[i], shift[i], 0) for i in range(len(src))])
            water[:len(ref)] = ref * 0.45 + np.array([4, 6, 18])
        self.canvas.blit(pygame.transform.scale(to_surface(img), self.size), (0, 0))
        self.draw_glow(60)
        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"windows lit {lit:5d}", f"dusk -> night {night * 100:3.0f} %"])
        return self.canvas


if __name__ == "__main__":
    run(PixelCity, "day21_pixel_city", "A procedural pixel-art city skyline lighting up from dusk to night")
