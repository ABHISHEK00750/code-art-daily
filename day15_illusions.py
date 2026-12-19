"""Day 15 - don't trust your eyes: four classic optical illusions, each one followed by the truth.

A small gallery of four framed prints, shown one after another. Each print opens with an iris
wipe, plays its trick on you for a few seconds, and then quietly shows what is really there:

  1. the rolling circle  - eight balls seem to roll around a ring; each one only slides on a line
  2. peripheral drift    - rings of shaded wedges seem to turn, although not one pixel moves
  3. checker shadow      - tile A looks dark and tile B light; a bar of one grey joins them
  4. cafe wall           - the mortar lines look wedged and tilted; the tiles fade, they are straight

How it is drawn: the static prints (drift and checker shadow) are computed once per pixel with
numpy at twice the final resolution and smooth-scaled down, so every edge is anti-aliased. The
moving prints are drawn with pygame at 2x every frame and scaled down the same way.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day15_illusions.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import colorsys
import math

import numpy as np
import pygame
import pygame.gfxdraw

from daily_common import Scene, TAU, run, smoothstep, to_surface

STARTS = (0.0, 6.5, 12.75, 19.0)        # when each illusion begins (the reel is 25 s)
REVEALS = (4.2, 3.8, 3.8, 3.6)          # seconds into each illusion when the truth is shown
WIPE = 1.0                              # length of the iris wipe between two prints
SS = 2                                  # supersampling factor for every print

INK = (14, 14, 17)                      # gallery wall
PAPER = (229, 226, 219)                 # warm off-white paper
NIGHT = (24, 24, 29)                    # dark paper of the first print
ACCENT = (214, 84, 62)                  # the "truth" colour: rulers on the cafe wall
CAPTION, CAPTION_DIM, TRUTH = (236, 232, 226), (150, 146, 158), (236, 192, 142)

NAMES = ("the rolling circle", "peripheral drift", "checker shadow", "café wall")
LOOK = ("a small circle rolls around the ring", "keep your eyes moving: the rings turn",
        "tile A is dark, tile B is light", "the grey lines tilt and wedge")
TRUTH_TEXT = ("truth: eight balls, each on one straight line", "truth: not one pixel is moving",
              "truth: A and B are the exact same grey", "truth: every line is straight and parallel")


def ss(lo: float, hi: float, x: float) -> float:
    return float(smoothstep(lo, hi, x))


def tint(a, b, f: float) -> tuple[int, int, int]:
    """Blend two RGB colours, as integers pygame accepts."""
    return tuple(int(round(x + (y - x) * f)) for x, y in zip(a, b))


def grid(n: int):
    """Pixel centres of an n x n print in 0..1 coordinates (y, x)."""
    return (np.mgrid[0:n, 0:n] + 0.5) / n


# ------------------------------------------------------------------ static prints (numpy)
def drift_print(n: int, static: bool) -> np.ndarray:
    """Kitaoka-style peripheral drift: wedges shaded black -> navy -> white -> ochre.
    The asymmetric order of shades is what makes the rings seem to turn. With static=True the
    two in-between shades are removed, and the motion is gone."""
    y, x = grid(n)
    img = np.empty((n, n, 3)) + PAPER
    shades = np.array([(18, 18, 22), (46, 70, 140), (246, 243, 236), (226, 186, 84)], float)
    if static:
        shades[1], shades[3] = shades[0], shades[2]
    discs = [(0.27, 0.27, 0.215, 1), (0.73, 0.27, 0.215, -1), (0.27, 0.73, 0.215, -1),
             (0.73, 0.73, 0.215, 1), (0.5, 0.5, 0.098, 1)]
    edges = np.array([0.2, 0.36, 0.52, 0.68, 0.84, 1.0])
    for cx, cy, radius, turn in discs:
        r = np.hypot(x - cx, y - cy) / radius
        ang = np.arctan2(y - cy, x - cx) / TAU
        ring = np.searchsorted(edges, r) - 1              # -1 inside the core
        for j in range(len(edges) - 1):
            inside = (ring == j) & (r > edges[j] + 0.012) & (r < edges[j + 1] - 0.012)
            count = 2 * round(5 + 11 * edges[j + 1])      # more wedges on the outer rings
            sign = turn * (1 if j % 2 == 0 else -1)       # neighbouring rings counter-turn
            f = (ang * count * sign + 0.37 * j) % 1.0
            band = np.select([f < 0.4, f < 0.5, f < 0.9], [0, 1, 2], 3)
            img[inside] = shades[band[inside]]
        img[r < edges[0] - 0.02] = shades[0]              # a dark eye in each disc
        img[r < 0.06] = PAPER
    return img


class CheckerShadow:
    """Adelson's checker shadow, as an oblique board with a cylinder casting a soft shadow."""

    TILES = 7
    A, B = (2, 2), (4, 3)                                 # A: dark tile in light, B: light tile in shadow

    def __init__(self, n: int):
        self.n = n
        self.a, self.b = 0.06 * n, 0.0336 * n             # half tile, screen x / y
        self.cx, self.top = 0.5 * n, 0.28 * n

    def screen(self, u: float, v: float) -> tuple[float, float]:
        """Board coordinates (tiles) -> print pixels."""
        return self.cx + (u - v) * self.a, self.top + (u + v) * self.b

    def board(self, x, y):
        """Print pixels -> board coordinates (the inverse of screen)."""
        p, q = (x - self.cx) / self.a, (y - self.top) / self.b
        return (p + q) / 2, (q - p) / 2

    def render(self):
        n, T = self.n, self.TILES
        y, x = np.mgrid[0:n, 0:n] + 0.5
        u, v = self.board(x, y)
        on = (u >= 0) & (v >= 0) & (u < T) & (v < T)
        img = np.empty((n, n)) + 0.0

        # reflectance of the checkers: light tiles share parity with B
        parity = (np.floor(u) + np.floor(v)) % 2 == (sum(self.B) % 2)
        albedo = np.where(parity, 0.86, 0.50)

        # soft shadow cast from the cylinder base, falling along d (board space)
        base = np.array([5.5, 1.5])
        d = np.array([-1.0, 2.0]) / math.sqrt(5)
        pu, pv = u - base[0], v - base[1]
        along, perp = pu * d[0] + pv * d[1], np.abs(pu * d[1] - pv * d[0])
        width = 0.8 + 0.12 * along
        shadow = (smoothstep(-0.4, 0.3, along) * (1 - smoothstep(width - 0.35, width + 0.35, perp))
                  * (1 - smoothstep(4.0, 6.5, along)))
        light = (1 - 0.43 * shadow) * (1 - 0.08 * (u + v) / (2 * T))
        img = np.where(on, albedo * light, 0)

        # the trick: force A and B to exactly the same value
        grey = 0.50 * (1 - 0.08 * (sum(self.A) + 1) / (2 * T))
        self.mask = np.zeros((n, n), bool)
        for tile in (self.A, self.B):
            hit = (np.floor(u) == tile[0]) & (np.floor(v) == tile[1])
            img[hit] = grey
            self.mask |= hit
        self.grey = round(grey * 240)

        # the two visible sides of the board, as a thick slab
        u2, v2 = self.board(x, y - 0.035 * n)
        side = ~on & (u2 >= 0) & (v2 >= 0) & (u2 < T) & (v2 < T) & (u + v > T)
        img = np.where(side, np.where(u >= T, 0.30, 0.44), img)

        rgb = img[..., None] * 240 * np.ones(3)
        paper = np.asarray(PAPER, float) * (1 - 0.10 * ((y / n - 0.5) ** 2 + (x / n - 0.5) ** 2))[..., None]
        rgb = np.where((on | side)[..., None], rgb, paper)
        self.paper = paper
        return self.cylinder(rgb, x, y, base)

    def cylinder(self, rgb, x, y, base):
        """A sage-green cylinder standing on the board, lit from the right."""
        cx, cyb = self.screen(*base)
        rx, h = 0.055 * self.n, 0.24 * self.n
        ry, cyt = rx * 0.56, cyb - h
        q = (x - cx) / rx
        rim = ry * np.sqrt(np.clip(1 - q * q, 0, 1))
        body = (np.abs(q) <= 1) & (y <= cyb + rim) & (y >= cyt)
        nz = np.sqrt(np.clip(1 - q * q, 0, 1))
        lambert = np.clip(0.8 * q + 0.6 * nz, 0, 1)
        sage = np.array([118, 150, 126], float)
        rgb[body] = sage * (0.32 + 0.78 * lambert[body])[:, None]
        cap = ((x - cx) / rx) ** 2 + ((y - cyt) / ry) ** 2 <= 1
        rgb[cap] = sage * 1.12
        return rgb

    def isolated(self, rgb):
        """Everything except A and B faded to plain paper."""
        return np.where(self.mask[..., None], rgb, self.paper)


# ------------------------------------------------------------------ the scene
class Illusions(Scene):
    TITLE = "don't trust your eyes · four illusions in numpy"
    DAY = 15
    LINES = ("your eyes guess, they don't measure",
             "the brain paints what it expects",
             "seeing is a story you tell yourself",
             "look again, then look once more")
    BACKGROUND = INK

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self.p = int(min(width * 0.75, height * 0.6)) // 2 * 2         # print size on screen
        self.n = self.p * SS                                            # supersampled size
        self.pos = ((width - self.p) // 2, round(height * (0.494 if portrait else 0.53) - self.p / 2))
        self.work = pygame.Surface((self.n, self.n))                    # 2x drawing board

        # static prints, rendered once
        self.drift = [self.shrink(to_surface(drift_print(self.n, s))) for s in (False, True)]
        board = CheckerShadow(self.n)
        rgb = board.render()
        self.checker = [self.shrink(to_surface(rgb)), self.shrink(to_surface(board.isolated(rgb)))]
        self.board = board
        f = 1 / SS
        self.ab = [np.array(board.screen(t[0] + 0.5, t[1] + 0.5)) * f for t in (board.A, board.B)]
        label = self.text.latin(round(30 * self.k), "seguisb.ttf")
        for img in self.checker:
            for name, (lx, ly) in zip("AB", self.ab):
                s = label.render(name, True, (236, 234, 228))
                img.blit(s, s.get_rect(center=(lx, ly - 0.022 * self.p)))

        # eight soft colours for the rolling balls
        self.colors = [tuple(int(255 * c) for c in colorsys.hls_to_rgb(0.02 + 0.1 * k, 0.70, 0.55)) for k in range(8)]

        # captions: a letter-spaced name, a "look" line and a "truth" line per illusion
        name_font = self.text.latin(round(24 * self.k), "segoeuisl.ttf")
        sub_font = self.text.latin(round(24 * self.k), "segoeuil.ttf")
        self.names = [self.spaced(name_font, f"{i + 1:02d} / 04   {s.upper()}", CAPTION) for i, s in enumerate(NAMES)]
        self.looks = [sub_font.render(s, True, CAPTION_DIM).convert_alpha() for s in LOOK]
        self.truths = [sub_font.render(s, True, TRUTH).convert_alpha() for s in TRUTH_TEXT]

        # soft-edged iris mask, drawn small and scaled up
        self.mask_small = pygame.Surface((self.p // 4, self.p // 4))

    def shrink(self, surf: pygame.Surface) -> pygame.Surface:
        return pygame.transform.smoothscale(surf, (self.p, self.p))

    @staticmethod
    def spaced(font, text: str, color) -> pygame.Surface:
        """Render text with wide letter spacing, gallery-label style."""
        glyphs = [font.render(c, True, color) for c in text]
        gap = font.get_height() * 0.14
        out = pygame.Surface((int(sum(g.get_width() + gap for g in glyphs)) + 1, font.get_height()), pygame.SRCALPHA)
        x = 0.0
        for g in glyphs:
            out.blit(g, (round(x), 0))
            x += g.get_width() + gap
        return out

    # -------------------------------------------------------------- the four prints
    def rolling_circle(self, t: float, reveal: float) -> pygame.Surface:
        """Ball k slides on the line at angle k*pi/8: x = R cos(wt - k*pi/8). Together they
        trace a circle of radius R/2 rolling inside the ring (a Tusi couple)."""
        s, n = self.work, self.n
        c = n / 2
        R, ball = 0.36 * n, 0.03 * n
        s.fill(NIGHT)
        grow = ss(0.2, 1.6, t)                                         # the ring draws itself
        rect = pygame.Rect(0, 0, 2 * (R + 1.6 * ball), 2 * (R + 1.6 * ball))
        rect.center = (c, c)
        if grow > 0.001:
            pygame.draw.arc(s, (78, 78, 90), rect, math.pi / 2, math.pi / 2 + TAU * grow, 3 * SS)
        w = TAU / 3.2
        for k in range(8):
            th = k * math.pi / 8
            dx, dy = math.cos(th), math.sin(th)
            if reveal > 0:                                             # the hidden straight tracks
                L = R * ss(0.08 * k, 0.08 * k + 0.5, reveal)
                col = tint(NIGHT, self.colors[k], 0.45)
                pygame.draw.line(s, col, (c - dx * L, c - dy * L), (c + dx * L, c + dy * L), 3 * SS)
            pop = ss(0.9 + 0.22 * k, 1.5 + 0.22 * k, t)                # balls appear one by one
            if pop <= 0:
                continue
            d = R * math.cos(w * t - th)
            pygame.draw.circle(s, self.colors[k], (c + dx * d, c + dy * d), ball * pop)
        if reveal > 0:                                                 # the circle that isn't there
            a = w * t
            col = tint(NIGHT, CAPTION, 0.25 * ss(0.4, 1.0, reveal))
            pygame.draw.circle(s, col, (c + R / 2 * math.cos(a), c + R / 2 * math.sin(a)), R / 2, SS)
        return self.shrink(s)

    def drifting(self, t: float, reveal: float) -> pygame.Surface:
        img = self.drift[0].copy()
        if reveal > 0:
            still = self.drift[1].copy()
            still.set_alpha(int(255 * ss(0, 0.8, reveal)))
            img.blit(still, (0, 0))
        return img

    def checker_shadow(self, t: float, reveal: float) -> pygame.Surface:
        img = self.checker[0].copy()
        fade = ss(0.9, 1.6, reveal)
        if fade > 0:                                                   # the context melts away
            iso = self.checker[1].copy()
            iso.set_alpha(int(255 * fade))
            img.blit(iso, (0, 0))
        grow = ss(0.0, 0.8, reveal)
        if grow > 0:                                                   # a bar of one grey joins A and B
            a, b = self.ab
            end = a + (b - a) * grow
            side = np.array([-(b - a)[1], (b - a)[0]])
            side *= 0.018 * self.p / np.linalg.norm(side)
            g = (self.board.grey,) * 3
            pts = [tuple(a + side), tuple(end + side), tuple(end - side), tuple(a - side)]
            pygame.gfxdraw.aapolygon(img, pts, g)
            pygame.gfxdraw.filled_polygon(img, pts, g)
        return img

    def cafe_wall(self, t: float, reveal: float) -> pygame.Surface:
        s, n = self.work, self.n
        s.fill(PAPER)
        rows, cols = 9, 9
        tile = 0.88 * n / cols
        x0, y0 = (n - cols * tile) / 2, (n - rows * tile) / 2
        mortar = 0.065 * tile
        wall = pygame.Rect(round(x0), round(y0), round(cols * tile), round(rows * tile))
        s.fill((128, 128, 128), wall)
        shift = ss(0.4, 2.0, t)                                        # rows slide out of line
        drift = 0.25 * tile * t                                        # the whole wall glides slowly
        fade = ss(0.7, 1.6, reveal)
        dark = tint((20, 20, 23), PAPER, fade)
        light = tint((244, 242, 236), PAPER, fade)
        if fade > 0:
            s.fill(tint((128, 128, 128), PAPER, fade), wall)
        s.set_clip(wall)
        for r in range(rows):
            off = (0, 1 / 3, 2 / 3, 1 / 3)[r % 4] * tile * shift - drift % (2 * tile)
            top = y0 + r * tile + mortar / 2
            for k in range(-2, cols + 2):
                rect = pygame.Rect(round(x0 + off + k * tile), round(top), math.ceil(tile), round(tile - mortar))
                s.fill(dark if k % 2 == 0 else light, rect)
        s.set_clip(None)
        for r in range(1, rows):                                       # mortar lines, always straight
            y = round(y0 + r * tile)
            s.fill((128, 128, 128), (wall.left, y - mortar / 2, wall.width, mortar))
            ruler = ss(0.05 * r, 0.05 * r + 0.6, reveal)
            if ruler > 0:
                s.fill(ACCENT, (wall.left, y - mortar / 5, wall.width * ruler, 2 * mortar / 5))
        return self.shrink(s)

    def render(self, i: int, t: float) -> pygame.Surface:
        reveal = max(0.0, t - REVEALS[i])
        return (self.rolling_circle, self.drifting, self.checker_shadow, self.cafe_wall)[i](t, reveal)

    # -------------------------------------------------------------- composition
    def iris(self, old: pygame.Surface, new: pygame.Surface, f: float) -> pygame.Surface:
        """Morph between two prints with a soft circular wipe opening from the centre."""
        m, q = self.mask_small, self.p // 4
        m.fill((0, 0, 0))
        radius = 0.72 * q * f
        if radius > 0.5:
            pygame.draw.circle(m, (255, 255, 255), (q / 2, q / 2), radius)
        mask = pygame.transform.smoothscale(m, (self.p, self.p))
        out = new.copy()
        out.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_MULT)    # new print inside the circle
        inv = pygame.Surface((self.p, self.p))
        inv.fill((255, 255, 255))
        inv.blit(mask, (0, 0), special_flags=pygame.BLEND_RGB_SUB)     # 1 - mask
        rest = old.copy()                                              # old print outside it
        rest.blit(inv, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        out.blit(rest, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        ring = 0.72 * self.p * f
        if 2 < ring < self.p:                                          # a fine line rides the edge
            shade = int(255 * (1 - f))
            pygame.gfxdraw.aacircle(out, self.p // 2, self.p // 2, int(ring), (shade, shade, shade))
        return out

    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.size
        i = max(k for k, s in enumerate(STARTS) if seconds >= s)
        t = seconds - STARTS[i]
        art = self.render(i, t)
        wipe = ss(0, WIPE * (1.6 if i == 0 else 1), t)
        if wipe < 1:
            if i == 0:
                old = pygame.Surface((self.p, self.p))
                old.fill(INK)
            else:
                old = self.render(i - 1, seconds - STARTS[i - 1])
            art = self.iris(old, art, wipe)

        self.canvas.fill(INK)
        x, y = self.pos
        frame = ss(0, 1.2, seconds)
        pad = round(14 * self.k)                                       # a thin mat line around the print
        pygame.draw.rect(self.canvas, tint(INK, (92, 90, 98), frame),
                         (x - pad, y - pad, self.p + 2 * pad, self.p + 2 * pad), 1)
        self.canvas.blit(art, (x, y))
        self.draw_vignette(0.45)
        self.draw_captions(i, t, seconds)

        hud = [f"illusion {i + 1}/4"]
        reveal = t - REVEALS[i]
        hud.append(("truth" if reveal > 0 else "illusion") + f" {abs(reveal):4.1f}s")
        self.draw_text(seconds, hud=hud)
        return self.canvas

    def draw_captions(self, i: int, t: float, seconds: float) -> None:
        w, h = self.size
        y_name, y_sub = h * (0.128 if self.portrait else 0.11), h * (0.157 if self.portrait else 0.145)
        enter = ss(0.3, 1.0, t) * ss(0.8, 1.8, seconds)
        end = (STARTS[i + 1] - STARTS[i]) if i < 3 else 99
        leave = 1 - ss(end - 0.5, end - 0.05, t)                       # fade before the next wipe
        a = enter * leave
        name = self.names[i]
        name.set_alpha(int(255 * a))
        self.canvas.blit(name, name.get_rect(center=(w / 2, y_name)))
        truth = ss(REVEALS[i], REVEALS[i] + 0.5, t)
        for surf, alpha in ((self.looks[i], 1 - truth), (self.truths[i], truth)):
            if alpha * a > 0.01:
                surf.set_alpha(int(255 * alpha * a))
                self.canvas.blit(surf, surf.get_rect(center=(w / 2, y_sub + (1 - alpha) * 6 * self.k)))


if __name__ == "__main__":
    run(Illusions, "day15_illusions", "Don't trust your eyes: four optical illusions, each followed by the truth")
