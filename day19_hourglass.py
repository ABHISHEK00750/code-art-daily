"""Day 19: an hourglass, two thousand grains of sand, and one flip.

The sand is a real granular simulation on a grid inside the glass: every grain falls straight
down if it can, otherwise slides diagonally, so the stream through the neck piles up into a cone
at the natural angle of repose while a crater sinks into the sand above. Grains keep their own
colour as they move, so the layers mix the way real sand does. Halfway through, the glass is
turned over and it all starts again.

The simulation is replayed from a fixed seed, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day19_hourglass.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, run, smoothstep, to_surface

GW, GH = 81, 151                 # sand grid, cells
NECK = GH // 2
FPS = 60
SUBSTEPS = 2                     # grid steps per frame
SAND_START = 1.0                 # seconds
FLIP_START, FLIP_SECONDS = 13.2, 1.4
FILL = 0.62                      # share of a bulb filled with sand
PALETTE = np.array([(226, 184, 128), (212, 164, 106), (238, 202, 150), (196, 146, 92), (230, 176, 112)], float)


def half_width(d: np.ndarray) -> np.ndarray:
    """Glass half-width in cells, d = 0 at the neck .. 1 at the cap."""
    d = np.clip(d, 0, 1)
    return 1.6 + 37.5 * np.sin(np.pi / 2 * np.clip(d * 1.15, 0, 1)) ** 1.4 * (1 - 0.12 * smoothstep(0.85, 1.0, d))


class Hourglass(Scene):
    TITLE, DAY = "an hourglass of falling sand", 19
    LINES = ("every grain falls, or slides",
             "and the pile finds its own angle",
             "turn it over",
             "and time starts again")
    LINE_START = 4.0
    LINE_SECONDS = 5.0

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        y, x = np.mgrid[0:GH, 0:GW]
        d = np.abs(y - NECK) / (GH / 2 - 1)
        self.free = (np.abs(x - GW // 2) <= half_width(d)) & (y > 0) & (y < GH - 1)
        rng = np.random.default_rng(19)
        self.grain = rng.integers(0, len(PALETTE), (GH, GW)).astype(np.int8)
        self.shade = (0.82 + 0.3 * rng.random((GH, GW))).astype(np.float32)
        top = self.free & (y < NECK)
        rows = top.sum(1)
        cum = np.cumsum(rows[::-1])[::-1]               # cells from row y down to the neck
        self.start = top & (cum[:, None] <= FILL * rows.sum())
        self.grains = int(self.start.sum())
        self.reset()

        # the glass, drawn once at the grid's scale
        self.cell = max(2, int(min(width * 0.62 / GW, height * 0.66 / GH)))
        self.glass = self.make_glass()
        self.background = self.make_background()

    def reset(self) -> None:
        self.sand = self.start.copy()
        self.color = np.where(self.sand, self.grain, -1).astype(np.int8)
        self.steps = 0
        self.flipped = False
        self.rng = np.random.default_rng(7)

    # ------------------------------------------------------------ simulation
    def move(self, src: np.ndarray, dy: int, dx: int) -> None:
        """Move every grain in src by (dy, dx); targets are unique per pass."""
        ys, xs = np.nonzero(src)
        self.sand[ys, xs] = False
        self.sand[ys + dy, xs + dx] = True
        self.color[ys + dy, xs + dx] = self.color[ys, xs]
        self.color[ys, xs] = -1

    def step(self) -> None:
        s, f = self.sand, self.free
        empty = f & ~s
        down = np.zeros_like(s)
        down[:-1] = s[:-1] & empty[1:]
        self.move(down, 1, 0)
        sides = (1, -1) if self.rng.random() < 0.5 else (-1, 1)
        for dx in sides:
            s = self.sand
            empty = f & ~s
            below_full = np.ones_like(s)
            below_full[:-1] = ~(f[1:] & ~s[1:])
            # a few grains hesitate, so the slope is rough instead of a ruler line
            go = np.zeros_like(s)
            if dx > 0:
                go[:-1, :-1] = s[:-1, :-1] & below_full[:-1, :-1] & empty[1:, 1:]
            else:
                go[:-1, 1:] = s[:-1, 1:] & below_full[:-1, 1:] & empty[1:, :-1]
            go &= self.rng.random(go.shape) < 0.85
            self.move(go, 1, dx)

    def advance(self, seconds: float) -> None:
        target = max(0, int((seconds - SAND_START) * FPS))
        if target < self.steps:
            self.reset()
        while self.steps < target:
            t = SAND_START + self.steps / FPS
            if t < FLIP_START:
                for _ in range(SUBSTEPS):
                    self.step()
            elif t >= FLIP_START + FLIP_SECONDS:
                if not self.flipped:
                    self.sand, self.color = self.sand[::-1, ::-1].copy(), self.color[::-1, ::-1].copy()
                    self.flipped = True
                for _ in range(SUBSTEPS):
                    self.step()
            self.steps += 1

    # ------------------------------------------------------------ drawing
    def outline(self) -> list[tuple[float, float]]:
        c = self.cell
        ys = np.linspace(0, GH - 1, 120)
        r = (half_width(np.abs(ys - NECK) / (GH / 2 - 1)) + 1.4) * c
        right = [(GW / 2 * c + w, y * c + c / 2) for y, w in zip(ys, r)]
        left = [(GW / 2 * c - w, y * c + c / 2) for y, w in zip(ys, r)]
        return right + left[::-1]

    def make_glass(self) -> pygame.Surface:
        c = self.cell
        w, h = GW * c, GH * c
        pad = 8 * c
        surf = pygame.Surface((w + 2 * pad, h + 2 * pad), pygame.SRCALPHA)
        pts = [(x + pad, y + pad) for x, y in self.outline()]
        body = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        pygame.draw.polygon(body, (170, 200, 230, 26), pts)
        surf.blit(body, (0, 0))
        n = len(pts) // 2
        for side in (pts[:n], pts[n:]):
            pygame.draw.lines(surf, (200, 225, 250, 120), False, side, max(2, c))
            pygame.draw.lines(surf, (255, 255, 255, 60), False, [(x + (c if x > surf.get_width() / 2 else -c), y)
                                                                 for x, y in side], 1)
        # a long specular streak on each bulb
        for sign in (-1, 1):
            cy = pad + (NECK + sign * GH * 0.25) * c
            streak = pygame.Rect(0, 0, int(2.2 * c), int(GH * 0.26 * c))
            streak.center = (int(pad + (GW / 2 - 25) * c), int(cy))
            pygame.draw.ellipse(surf, (255, 255, 255, 46), streak)
        # wooden caps and posts
        wood, dark = (118, 76, 44), (70, 42, 24)
        cap_w, cap_h = int((GW + 14) * c), int(4.5 * c)
        for y in (pad - cap_h + c, pad + h - c):
            rect = pygame.Rect(0, 0, cap_w, cap_h)
            rect.midtop = (surf.get_width() // 2, int(y))
            pygame.draw.rect(surf, dark, rect, border_radius=c * 2)
            pygame.draw.rect(surf, wood, rect.inflate(-c, -c), border_radius=c * 2)
            pygame.draw.line(surf, (160, 112, 70), (rect.left + 2 * c, rect.top + c), (rect.right - 2 * c, rect.top + c), max(1, c // 2))
        for sx in (-1, 1):
            x = surf.get_width() // 2 + sx * int((GW / 2 + 4.5) * c)
            pygame.draw.line(surf, dark, (x, pad), (x, pad + h), int(2.2 * c))
            pygame.draw.line(surf, wood, (x - c // 3, pad), (x - c // 3, pad + h), max(1, int(1.1 * c)))
        return surf

    def make_background(self) -> pygame.Surface:
        w, h = self.size
        y = np.linspace(0, 1, h // 4)[:, None, None]
        x = np.linspace(-1, 1, w // 4)[None, :, None]
        warm = np.array((40, 28, 22), float)
        cool = np.array((8, 8, 14), float)
        lamp = np.exp(-((x * 1.2) ** 2 + ((y - 0.42) * 2.4) ** 2))
        rgb = cool + (warm - cool) * lamp
        floor = np.clip((y - 0.78) / 0.02, 0, 1)
        rgb = rgb + (rgb * 0.6 + np.array((18, 12, 8)) - rgb) * floor
        return to_surface(np.ascontiguousarray(np.broadcast_to(rgb, (h // 4, w // 4, 3))), self.size)

    def sand_surface(self) -> pygame.Surface:
        rgb = PALETTE[np.clip(self.color, 0, None)] * self.shade[..., None]
        alpha = self.sand.astype(np.uint8) * 255
        small = pygame.Surface((GW, GH), pygame.SRCALPHA)
        pygame.surfarray.pixels3d(small)[:] = np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1)
        pygame.surfarray.pixels_alpha(small)[:] = alpha.T
        return pygame.transform.scale(small, (GW * self.cell, GH * self.cell))

    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.size
        self.advance(seconds)
        appear = float(smoothstep(0.0, 1.5, seconds))
        self.canvas.blit(self.background, (0, 0))

        glass = self.glass.copy()
        pad = 8 * self.cell
        glass.blit(self.sand_surface(), (pad, pad))
        glass.blit(self.glass, (0, 0))              # glass edges over the sand
        f = float(smoothstep(FLIP_START, FLIP_START + FLIP_SECONDS, seconds))
        lift = math.sin(math.pi * f) * 0.06 * h
        angle = 180 * f
        cx, cy = w / 2, h * 0.47 - lift + (1 - appear) * 0.03 * h

        shadow = pygame.Surface((int(GW * self.cell * 1.3), int(6 * self.cell)), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, int(140 * appear * (1 - 0.5 * math.sin(math.pi * f)))), shadow.get_rect())
        base = h * 0.47 + (GH / 2 + 4) * self.cell
        self.canvas.blit(shadow, shadow.get_rect(center=(cx, base)))

        rotated = pygame.transform.rotozoom(glass, angle, 1.0) if angle else glass
        rotated.set_alpha(int(255 * appear))
        self.canvas.blit(rotated, rotated.get_rect(center=(cx, cy)))

        self.draw_glow(40)
        self.draw_vignette(0.6)
        upper, lower = int(self.sand[:NECK].sum()), int(self.sand[NECK:].sum())
        self.draw_text(seconds, hud=[f"grains {self.grains}", f"above {upper:5d} · below {lower:5d}",
                                     f"flips {int(self.flipped)}"])
        return self.canvas


if __name__ == "__main__":
    run(Hourglass, "day19_hourglass", "An hourglass of simulated falling sand that piles into a cone and is flipped")
