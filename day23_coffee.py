"""Day 23 - a cup of coffee, seen from above.

A thin stream of steamed milk falls into dark espresso. The pitcher wiggles as it draws back,
each wiggle pushing the earlier milk outwards into nested leaves; then one quick pass through
the middle pulls the white into a rosetta-heart. Steam curls up off the cup the whole time.

How it works:
  * the milk is a dye field on a 160x160 grid inside the cup, moved by semi-Lagrangian
    advection (trace each cell back along the velocity, sample bilinearly);
  * the velocity is analytic: a source flow from where the stream lands, a narrow jet along
    the pull-through line, a slow swirl of the cup, and a wall that cancels outward flow;
  * the whole pour is simulated once in __init__ and stored as snapshots, so any frame can be
    rendered on its own (each frame only blends two snapshots);
  * the surface is crema + milk, lit by a soft specular ring; the steam is wisps of glow
    sprites riding a few sine "winds".

    python day23_coffee.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day23_coffee.py --landscape  # 16:9 scene only
    python day23_coffee.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, glow_sprite, run, smoothstep

N = 160                     # grid cells across the cup
DT = 1 / 30                 # simulation step (s) = snapshot spacing
SIM_SECONDS = 25.0
POUR = (1.5, 9.5)           # rosetta: the stream lands and wiggles back
PULL = (9.5, 10.6)          # the quick pass through the middle
COFFEE = np.array((58, 32, 18), np.float32)
CREMA = np.array((150, 92, 48), np.float32)
MILK = np.array((246, 236, 220), np.float32)


def lerp(a, b, t):
    return a + (b - a) * t


def bilinear(field: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, N - 1.001)
    y = np.clip(y, 0, N - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    a = field[y0, x0] * (1 - fx) + field[y0, x0 + 1] * fx
    b = field[y0 + 1, x0] * (1 - fx) + field[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def stream(t: float) -> tuple[float, float, float]:
    """Where the milk lands (x, y in cup radii, +y towards the viewer) and how much flows."""
    if POUR[0] <= t < POUR[1]:
        p = (t - POUR[0]) / (POUR[1] - POUR[0])
        y = lerp(-0.30, 0.32, p)
        x = 0.24 * math.sin(TAU * 2.6 * (t - POUR[0])) * float(smoothstep(0.08, 0.3, p))
        q = 0.55 * float(smoothstep(0.0, 0.04, p)) * (1.25 - 0.5 * p)
        return x, y, q
    if PULL[0] <= t < PULL[1]:
        p = (t - PULL[0]) / (PULL[1] - PULL[0])
        return 0.0, lerp(0.40, -0.78, p), 0.12
    return 0.0, 0.0, 0.0


class Coffee(Scene):
    TITLE, DAY = "latte art, poured by a fluid solver", 23
    LINES = ("milk into espresso, one wiggle at a time",
             "every leaf pushes the last one outwards",
             "one quick pass through the middle",
             "and the steam keeps rising")
    BACKGROUND = (22, 16, 12)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        g = (np.arange(N, dtype=np.float32) + 0.5) / N * 2 - 1
        self.gx, self.gy = np.meshgrid(g, g)
        self.r = np.hypot(self.gx, self.gy)
        self.frames = self.simulate()
        rng = np.random.default_rng(23)
        crema = box_blur(box_blur(rng.random((N, N)), 2, 0), 2, 1).astype(np.float32)
        self.crema = (crema - crema.mean()) / (crema.std() + 1e-6)
        self.cup_px = int(min(width, height * 0.62) * 0.27)
        self.wisp = glow_sprite(26 * self.k, (34, 32, 30), 1.6)

    # ------------------------------------------------------------ the pour
    def velocity(self, t: float, x: np.ndarray, y: np.ndarray):
        sx, sy, q = stream(t)
        dx, dy = x - sx, y - sy
        d2 = dx * dx + dy * dy + 0.004
        reach = 0.08 * np.exp(-d2 / 0.08)
        u, v = q * dx / d2 * reach, q * dy / d2 * reach
        if PULL[0] <= t < PULL[1]:
            # a narrow jet along the line the pitcher sweeps through, strongest just behind it
            behind = np.clip(y - sy + 0.04, 0, None)
            jet = np.exp(-(x / 0.07) ** 2) * np.exp(-behind / 0.18) * (y > sy - 0.04) * 1.6
            v = v - jet
        swirl = 0.05 * float(smoothstep(PULL[1], PULL[1] + 3, t))
        u, v = u - swirl * y, v + swirl * x
        r = np.hypot(x, y) + 1e-6
        radial = (u * x + v * y) / r
        wall = smoothstep(0.82, 0.98, r) * np.maximum(radial, 0)
        return u - wall * x / r, v - wall * y / r

    def simulate(self) -> np.ndarray:
        steps = int(SIM_SECONDS / DT) + 2
        milk = np.zeros((N, N), np.float32)
        frames = np.zeros((steps, N, N), np.float16)
        ix, iy = np.meshgrid(np.arange(N, dtype=np.float32), np.arange(N, dtype=np.float32))
        h = 2 / N
        for i in range(steps):
            t = i * DT
            frames[i] = milk
            sx, sy, q = stream(t)
            if q <= 0 and t > PULL[1] + 4:
                frames[i + 1:] = milk
                break
            u, v = self.velocity(t, self.gx, self.gy)
            # RK2 back-trace
            mx, my = self.gx - 0.5 * DT * u, self.gy - 0.5 * DT * v
            u2, v2 = self.velocity(t, mx, my)
            milk = bilinear(milk, ix - DT * u2 / h, iy - DT * v2 / h)
            if q > 0 and t < POUR[1]:
                milk += 7 * q * DT * np.exp(-((self.gx - sx) ** 2 + (self.gy - sy) ** 2) / 0.0035)
            milk = np.clip(milk, 0, 1) * (self.r < 0.99)
        return frames

    # ------------------------------------------------------------ drawing
    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.size
        f = min(seconds / DT, len(self.frames) - 1.001)
        i = int(f)
        milk = lerp(self.frames[i].astype(np.float32), self.frames[i + 1].astype(np.float32), f - i)
        milk = smoothstep(0.18, 0.55, milk)

        r = self.r
        base = lerp(COFFEE, CREMA, np.clip(0.75 - 0.6 * r + 0.08 * self.crema, 0, 1)[..., None])
        img = lerp(base, MILK, milk[..., None]) * (1 - 0.06 * self.crema[..., None] * (1 - milk[..., None]))
        # meniscus darkening at the wall, and a soft window highlight
        img *= (1 - 0.45 * smoothstep(0.8, 0.98, r))[..., None]
        spec = np.exp(-((self.gx + 0.35) ** 2 + (self.gy + 0.45) ** 2) / 0.02) * 0.35
        img += spec[..., None] * 255
        alpha = 1 - smoothstep(0.975, 0.995, r)

        cx, cy = w / 2, h * 0.47
        R = self.cup_px
        self.canvas.fill(self.BACKGROUND)
        # saucer, shadow, cup rim and handle
        pygame.draw.circle(self.canvas, (14, 10, 8), (cx + 0.07 * R, cy + 0.09 * R), R * 1.62)
        pygame.draw.circle(self.canvas, (214, 208, 200), (cx, cy), R * 1.55)
        pygame.draw.circle(self.canvas, (196, 190, 182), (cx, cy), R * 1.30)
        pygame.draw.circle(self.canvas, (10, 8, 6), (cx + 0.05 * R, cy + 0.06 * R), R * 1.16)
        hx = cx + R * 1.22
        pygame.draw.rect(self.canvas, (232, 228, 222), (hx - 0.12 * R, cy - 0.13 * R, 0.48 * R, 0.26 * R),
                         border_radius=int(0.13 * R))
        pygame.draw.circle(self.canvas, (240, 236, 230), (cx, cy), R * 1.13)
        pygame.draw.circle(self.canvas, (255, 252, 248), (cx - 0.03 * R, cy - 0.03 * R), R * 1.11, max(1, int(3 * self.k)))

        rgba = np.dstack((np.clip(img, 0, 255), alpha * 255)).astype(np.uint8)
        surf = pygame.image.frombuffer(np.ascontiguousarray(rgba).tobytes(), (N, N), "RGBA")
        surf = pygame.transform.smoothscale(surf, (2 * R, 2 * R))
        self.canvas.blit(surf, (cx - R, cy - R))

        # the falling stream, seen end-on
        sx, sy, q = stream(seconds)
        if q > 0:
            px, py = cx + sx * R, cy + sy * R
            pygame.draw.circle(self.canvas, (250, 244, 232), (px, py), max(2, 0.035 * R))
            self.canvas.blit(glow_sprite(0.08 * R, (60, 56, 50)), (px - 0.08 * R, py - 0.08 * R),
                             special_flags=pygame.BLEND_RGB_ADD)

        self.draw_steam(seconds, cx, cy, R)
        self.draw_glow(16)
        self.draw_vignette(0.55)
        poured = float(self.frames[i].astype(np.float32).mean() * 100)
        self.draw_text(seconds, hud=[f"grid {N}x{N}", f"milk {poured:4.1f} %"])
        return self.canvas

    def draw_steam(self, seconds: float, cx: float, cy: float, R: float) -> None:
        intensity = float(smoothstep(0.0, 3.0, seconds))
        sw, sh = self.wisp.get_size()
        for k in range(7):
            age0 = k / 7
            for j in range(26):
                a = (age0 + j / 26 * 0.9 + seconds * 0.11) % 1.0
                base = TAU * k / 7 + 0.7
                x0 = math.cos(base) * R * 0.55
                y0 = math.sin(base) * R * 0.45
                drift = a * R * 1.4
                x = cx + x0 + math.sin(seconds * 0.8 + a * 6 + k) * R * 0.25 * a + 0.3 * drift
                y = cy + y0 - drift + math.sin(seconds * 0.5 + a * 4 + 2 * k) * R * 0.1
                fade = intensity * math.sin(math.pi * a) ** 2
                if fade < 0.03:
                    continue
                self.wisp.set_alpha(int(255 * fade))
                self.canvas.blit(self.wisp, (x - sw / 2, y - sh / 2), special_flags=pygame.BLEND_RGB_ADD)


if __name__ == "__main__":
    run(Coffee, "day23_coffee", "Top-down latte art: milk advected into a rosetta heart, with rising steam")
