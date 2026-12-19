"""Shared base for the daily reel series: one scene a day, every one a different idea.

Same reel format as the love scenes (9:16, code scrolling in the bottom 30 %, 25 s), but no
language list: each scene brings its own title and a few short lines that fade in and out.

    class Galaxy(Scene):
        TITLE, DAY = "a galaxy in 60,000 lines of light", 1
        LINES = ("first line", "second line", "third line")
        def draw(self, seconds): ...; self.draw_text(seconds); return self.canvas

    if __name__ == "__main__":
        run(Galaxy, "day01_galaxy", "...")
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from love_common import (TAU, USERNAME, Camera, TextMaker, bokeh_layer, box_blur, mix, normalize,  # noqa: F401
                         run, shade, smoothstep)

TITLE_COLOR = (226, 222, 232)
LINE_COLOR = (255, 244, 232)
HUD_COLOR, HUD_DIM = (232, 226, 236), (150, 144, 160)


class Scene:
    """Canvas, timing, title, fading lines of text, HUD, glow and vignette."""

    INTRO_SECONDS = 4.0          # the build-up at the start
    LOOP_SECONDS = 21.0          # 4 + 21 = 25 s reel
    TITLE = ""
    DAY = 0
    TAG = ""                     # shown instead of "day NN" when set, e.g. "christmas eve"
    LINES: tuple[str, ...] = ()
    LINE_START = 3.0             # when the first line appears
    LINE_SECONDS = 5.5           # how long each line stays
    TEXT_Y = 0.86                # where the lines sit (fraction of height)
    BACKGROUND = (0, 0, 0)
    SHOW_CAPTION = False         # the title and the fading lines of text (the HUD stays)

    def __init__(self, width: int, height: int, portrait: bool = False):
        self.size = (width, height)
        self.portrait = portrait
        self.k = min(width, height) / 1080
        self.canvas = pygame.Surface(self.size, 0, 32)
        self.text = TextMaker()
        self.hud_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                         max(11, round(21 * self.k)))
        size = round((40 if portrait else 26) * self.k)
        self.title = self.text.latin(size, "segoeuil.ttf").render(self.TITLE, True, TITLE_COLOR).convert_alpha()
        line_font = self.text.latin(round((50 if portrait else 40) * self.k), "segoeuisl.ttf")
        self.lines = [line_font.render(s, True, LINE_COLOR).convert_alpha() for s in self.LINES]
        self._vignette = None

    def timing(self, seconds: float) -> tuple[float, float]:
        """phase: 0..TAU over the loop (negative during the intro); t: 0..1 over the intro."""
        phase = TAU * (seconds - self.INTRO_SECONDS) / self.LOOP_SECONDS
        t = min(1.0, seconds / self.INTRO_SECONDS) if self.INTRO_SECONDS > 0 else 1.0
        return phase, t

    def draw(self, seconds: float) -> pygame.Surface:
        raise NotImplementedError

    # ------------------------------------------------------------ overlays
    def draw_text(self, seconds: float, hud: list[str] | None = None) -> None:
        w, h = self.size
        if not self.SHOW_CAPTION:
            self.draw_hud(hud or [])
            return
        a = float(smoothstep(0.3, 1.6, seconds))
        self.title.set_alpha(int(255 * a))
        self.canvas.blit(self.title, self.title.get_rect(center=(w / 2, h * (0.085 if self.portrait else 0.06))))
        if self.lines:
            slot = (seconds - self.LINE_START) / self.LINE_SECONDS
            if slot >= 0:
                i = min(int(slot), len(self.lines) - 1)
                f = slot - i
                last = i == len(self.lines) - 1
                alpha = float(smoothstep(0.0, 0.15, f) * (1.0 if last else 1 - smoothstep(0.85, 1.0, f)))
                if alpha > 0.01:
                    line = self.lines[i]
                    line.set_alpha(int(255 * alpha))
                    lift = (1 - alpha) * 10 * self.k
                    self.canvas.blit(line, line.get_rect(center=(w / 2, h * self.TEXT_Y + lift)))
        self.draw_hud(hud or [])

    def draw_hud(self, lines: list[str]) -> None:
        font, margin = self.hud_font, round(40 * self.k)
        step = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, HUD_COLOR), (self.TAG or f"day {self.DAY:02d}", HUD_DIM)] + [(s, HUD_DIM) for s in lines]
        top = round(38 * self.k)
        for i, (s, color) in enumerate(rows):
            surf = font.render(s, True, color)
            self.canvas.blit(surf, (self.size[0] - margin - surf.get_width(), top + i * step + round(60 * self.k)))

    def draw_glow(self, strength: int = 100) -> None:
        w, h = self.size
        small = pygame.transform.smoothscale(self.canvas, (max(1, w // 6), max(1, h // 6)))
        small = pygame.transform.smoothscale(small, (max(1, w // 14), max(1, h // 14)))
        small.fill((strength, strength, strength), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(pygame.transform.smoothscale(small, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

    def draw_vignette(self, strength: float = 0.55) -> None:
        if self._vignette is None:
            w, h = self.size
            y, x = np.mgrid[0:h // 4, 0:w // 4]
            d = np.hypot((x / (w / 4) - 0.5) * 1.6, (y / (h / 4) - 0.5) * 1.2)
            v = (1 - strength * smoothstep(0.35, 1.0, d)) * 255
            small = pygame.surfarray.make_surface(np.repeat(v.T[..., None], 3, 2).astype(np.uint8))
            self._vignette = pygame.transform.smoothscale(small, self.size)
        self.canvas.blit(self._vignette, (0, 0), special_flags=pygame.BLEND_RGB_MULT)


def to_surface(rgb: np.ndarray, size: tuple[int, int] | None = None) -> pygame.Surface:
    """(h, w, 3) float 0..255 image -> Surface, optionally smooth-scaled to size."""
    surf = pygame.surfarray.make_surface(np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
    return pygame.transform.smoothscale(surf, size) if size and size != surf.get_size() else surf


def glow_sprite(radius: float, color, falloff: float = 2.2) -> pygame.Surface:
    """Soft round light for additive blending."""
    r = max(1, int(math.ceil(radius)))
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    f = np.clip(1 - np.hypot(x, y) / (radius + 0.5), 0, 1) ** falloff
    return to_surface(f[..., None] * np.asarray(color, float))
