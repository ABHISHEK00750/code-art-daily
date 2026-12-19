"""Day 28: the inside of a mechanical watch, ticking at 21,600 beats an hour.

A gear train on a rhodium bridge plate with perlage graining. The balance wheel swings at 3 Hz;
every half swing the pallet fork flicks and the escape wheel jumps one tooth, and that tiny jump
is passed back through the train: fourth wheel, third wheel, centre wheel and the barrel, each
turning slower than the last by the real ratio of its teeth. Every gear is a brushed brass sprite
shaded once (sunburst grain, bevelled edges, a ruby jewel at its pivot) and rotated per frame;
the light is fixed, so a soft sheen layer sits on top while the metal turns under it.

Every angle is a pure function of time, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day28_watch_movement.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, glow_sprite, mix, run, smoothstep, to_surface

SEED = 28
BEAT_HZ = 6.0                   # 3 Hz balance = 6 beats a second
AMPLITUDE = math.radians(250)   # balance swing either side
BRASS = np.array([212, 172, 98], np.float32)
STEEL = np.array([188, 196, 210], np.float32)
BLUED = np.array([70, 96, 190], np.float32)
RUBY = (200, 24, 60)
MODULE = 0.0048                 # tooth size as a fraction of the min side: radius = MODULE * teeth / 2
ESCAPE_AT = (0.24, -0.16)       # escape wheel centre, as a fraction of the min side from the scene centre
# name, teeth, pinion teeth (decoration), direction to it from the previous wheel (degrees), metal
TRAIN = (("escape", 20, 0, None, STEEL),
         ("fourth", 36, 8, 200, BRASS),
         ("third", 48, 8, 145, BRASS),
         ("centre", 60, 10, 95, BRASS),
         ("barrel", 70, 0, 15, BRASS))

def gear_sprite(rng, radius, teeth, metal, spokes, pinion):
    """A gear as an RGBA surface: tooth outline, crossings, sunburst grain, bevel, jewel."""
    r = int(radius) + 3
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    d, a = np.hypot(x, y), np.arctan2(y, x)
    depth = max(3.0, radius * 2.2 / teeth)
    wave = np.clip(1.6 * np.cos(a * teeth), -1, 1) * 0.5 + 0.5
    edge = radius - depth * (1 - wave)
    alpha = np.clip(edge - d + 0.5, 0, 1)
    if spokes:
        rim, hub = radius - depth - radius * 0.12, radius * 0.24
        arm = np.abs(((a * spokes / TAU) % 1) - 0.5) * TAU / spokes * d   # distance to the spoke centre line
        window = (d > hub) & (d < rim) & (arm > radius * 0.06)
        soft = np.clip(np.minimum.reduce([d - hub, rim - d, arm - radius * 0.06]), 0, 1.5) / 1.5
        alpha *= 1 - np.where(window, soft, 0)
    # sunburst brushing: fine radial streaks; bevel: brighter near every edge facing the lamp
    grain = rng.random(4096).astype(np.float32)
    streak = grain[((a / TAU + 0.5) * 4096).astype(int) % 4096]
    a_blur = box_blur(box_blur(alpha, 3, 0), 3, 1)
    gx, gy = np.gradient(a_blur)
    bevel = np.clip(-(gx + gy) * 2.2, -0.6, 0.9)
    shade = 0.78 + 0.16 * streak + 0.1 * np.cos(2 * a) + bevel
    rgb = metal * shade[..., None]
    if pinion:                                          # a small steel pinion on the same arbor
        pr = radius * 0.16
        pe = pr - 3 * (1 - (np.clip(1.6 * np.cos(a * pinion), -1, 1) * 0.5 + 0.5))
        pm = np.clip(pe - d + 0.5, 0, 1)
        rgb = mix(rgb, STEEL * (0.85 + 0.25 * np.cos(a - 0.8))[..., None], pm)
        alpha = np.maximum(alpha, pm)
    jewel = np.clip(radius * 0.06 - d + 0.5, 0, 1)
    rgb = mix(rgb, np.array(RUBY, np.float32) * (0.7 + 0.6 * np.clip(1 - d / (radius * 0.06), 0, 1))[..., None], jewel)
    surf = to_surface(rgb).convert_alpha()
    pygame.surfarray.pixels_alpha(surf)[:] = (alpha.T * 255).astype(np.uint8)
    return surf


class WatchMovement(Scene):
    TITLE = "a mechanical watch, ticking"
    DAY = 28
    LINES = ("a spring lets go, one tooth at a time",
             "the balance decides when",
             "six ticks to every second",
             "time, made by hand")
    BACKGROUND = (14, 14, 18)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        w, h = self.size
        self.unit = min(w, h)
        self.center = (w / 2, h * (0.47 if portrait else 0.5))
        self._make_plate(rng)
        self.gears = []
        # each wheel meshes with the last: centres one pitch radius apart, speeds in the ratio of teeth,
        # and turned so that a tooth of one sits in a gap of the other on the line between them
        pos = (self.center[0] + ESCAPE_AT[0] * self.unit, self.center[1] + ESCAPE_AT[1] * self.unit)
        ratio, off, prev = 1.0, rng.uniform(0, TAU), None
        for name, teeth, pinion, heading, metal in TRAIN:
            radius = MODULE * teeth / 2 * self.unit
            if prev:
                p_teeth, p_radius, p_pos, p_ratio, p_off = prev
                a = math.radians(heading)
                gap = p_radius + radius - 0.9 * max(3.0, radius * 2.2 / teeth)
                pos = (p_pos[0] + gap * math.cos(a), p_pos[1] + gap * math.sin(a))
                ratio = -p_ratio * p_teeth / teeth
                off = a + math.pi - math.pi / teeth - p_teeth / teeth * (p_off - a)
            spr = gear_sprite(rng, radius, teeth, metal, 0 if name == "escape" else 5, pinion)
            self.gears.append((name, spr, pos, ratio, off))
            prev = (teeth, radius, pos, ratio, off)
        self.balance = self._make_balance(rng)
        self.balance_pos = (self.center[0] + 0.3 * self.unit, self.center[1] - 0.34 * self.unit)
        self.escape_pos = self.gears[0][2]
        self.spark = glow_sprite(18 * self.k, (255, 230, 190))
        self.ruby_glow = glow_sprite(10 * self.k, (190, 30, 60))

    # ------------------------------------------------------------ the plate
    def _make_plate(self, rng):
        """Rhodium plate with perlage: overlapping circular grain spots, baked once."""
        w, h = self.size
        plate = pygame.Surface((w, h))
        plate.fill(self.BACKGROUND)
        cx, cy = self.center
        rad = 0.5 * self.unit
        spot = round(26 * self.k)
        tile = pygame.Surface((2 * spot, 2 * spot), pygame.SRCALPHA)
        y, x = np.mgrid[-spot:spot, -spot:spot].astype(np.float32) + 0.5
        d, a = np.hypot(x, y), np.arctan2(y, x)
        ring = 0.5 + 0.5 * np.sin(d * 0.9 + rng.random() * 6) * np.cos(a)
        rgb = np.repeat((70 + 45 * ring)[..., None], 3, 2) * np.array([0.96, 0.98, 1.04])
        tile = to_surface(rgb).convert_alpha()
        pygame.surfarray.pixels_alpha(tile)[:] = (np.clip(spot - d, 0, 1).T * 255).astype(np.uint8)
        pygame.draw.circle(plate, (90, 92, 100), (round(cx), round(cy)), round(rad + 6 * self.k))
        step = spot * 1.3
        for j in range(int(-rad / step) - 1, int(rad / step) + 2):
            for i in range(int(-rad / step) - 1, int(rad / step) + 2):
                px, py = i * step + (j % 2) * step / 2, j * step
                if math.hypot(px, py) < rad - spot:
                    plate.blit(tile, (cx + px - spot, cy + py - spot))
        pygame.draw.circle(plate, (60, 60, 68), (round(cx), round(cy)), round(rad + 6 * self.k), max(2, round(5 * self.k)))
        # brushed bridges with Côtes de Genève stripes, under the gears
        bridge = pygame.Surface((w, h), pygame.SRCALPHA)
        for (x0, y0, x1, y1) in ((-0.3, -0.2, 0.2, -0.06), (-0.3, 0.06, 0.1, 0.36)):
            rect = pygame.Rect(cx + x0 * self.unit, cy + y0 * self.unit, (x1 - x0) * self.unit, (y1 - y0) * self.unit)
            for k in range(rect.width):
                v = 95 + 40 * math.sin(k / (22 * self.k) * math.pi) ** 2
                pygame.draw.line(bridge, (int(v), int(v), int(v * 1.04), 255), (rect.x + k, rect.y), (rect.x + k, rect.bottom))
            pygame.draw.rect(bridge, (60, 60, 66, 255), rect, max(2, round(3 * self.k)), border_radius=round(14 * self.k))
        plate.blit(bridge, (0, 0))
        self.plate = plate

    def _make_balance(self, rng):
        r = 0.11 * self.unit
        spr = gear_sprite(rng, r, 180, BRASS * 1.05, 3, 0)
        size = spr.get_width()
        c = size // 2
        pygame.draw.circle(spr, (230, 200, 140, 255), (c, c), round(r * 0.98), max(2, round(4 * self.k)))
        for i in range(8):                               # timing screws on the rim
            a = i * TAU / 8
            pygame.draw.circle(spr, tuple(int(v) for v in STEEL), (c + r * 0.9 * math.cos(a), c + r * 0.9 * math.sin(a)),
                               max(2, round(5 * self.k)))
        return spr

    # ------------------------------------------------------------ the beat
    @staticmethod
    def beats(seconds):
        """Escape wheel position in teeth: one jump per beat, a quick snap with a small recoil."""
        n = seconds * BEAT_HZ
        f = n - math.floor(n)
        snap = float(smoothstep(0.0, 0.12, f)) + 0.06 * math.sin(min(f / 0.3, 1) * math.pi) * (f > 0.12)
        return math.floor(n) + snap, f

    def draw(self, seconds):
        phase, intro = self.timing(seconds)
        self.canvas.blit(self.plate, (0, 0))
        teeth, f = self.beats(seconds)
        esc_angle = teeth * TAU / TRAIN[0][1]
        # gears, biggest (barrel) first so the escape wheel sits on top
        for name, spr, pos, ratio, off in reversed(self.gears):
            ang = esc_angle * ratio + off
            rot = pygame.transform.rotozoom(spr, -math.degrees(ang), 1.0)
            self.canvas.blit(rot, rot.get_rect(center=pos))
        # balance wheel: a steady 3 Hz swing, with its hairspring breathing
        theta = AMPLITUDE * math.sin(TAU * BEAT_HZ / 2 * seconds) * (0.6 + 0.4 * intro)
        bx, by = self.balance_pos
        hair = []
        for i in range(220):
            s = i / 219
            a = s * 13 * math.pi + theta * s
            rr = (0.012 + 0.07 * s) * self.unit
            hair.append((bx + rr * math.cos(a), by + rr * math.sin(a)))
        pygame.draw.aalines(self.canvas, tuple(int(v) for v in BLUED * 1.2), False, hair)
        rot = pygame.transform.rotozoom(self.balance, -math.degrees(theta), 1.0)
        self.canvas.blit(rot, rot.get_rect(center=self.balance_pos))
        # pallet fork: snaps between its two banking pins at every beat
        ex, ey = self.escape_pos
        side = 1 if math.floor(seconds * BEAT_HZ) % 2 else -1
        tilt = side * 0.22 * (2 * float(smoothstep(0.0, 0.1, f)) - 1)
        mx, my = (ex + bx) / 2, (ey + by) / 2
        ax = math.atan2(by - ey, bx - ex)
        length = math.hypot(bx - ex, by - ey) * 0.5
        pts = []
        for s, wv in ((-0.55, 0.2), (0.0, 0.05), (0.7, 0.03)):
            a = ax + tilt
            pts.append((mx + math.cos(a) * s * length, my + math.sin(a) * s * length, wv))
        steel = tuple(int(v) for v in STEEL)
        width = max(3, round(9 * self.k))
        for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
            pygame.draw.line(self.canvas, steel, (x0, y0), (x1, y1), width)
        perp = ax + tilt + math.pi / 2
        hx, hy = pts[0][0], pts[0][1]
        for sgn in (-1, 1):                              # the two ruby pallet stones
            sx = hx + sgn * math.cos(perp) * 0.09 * self.unit
            sy = hy + sgn * math.sin(perp) * 0.09 * self.unit
            pygame.draw.line(self.canvas, steel, (hx, hy), (sx, sy), width)
            pygame.draw.circle(self.canvas, RUBY, (sx, sy), max(3, round(7 * self.k)))
        pygame.draw.circle(self.canvas, (40, 40, 46), (mx, my), max(3, round(8 * self.k)))
        pygame.draw.circle(self.canvas, RUBY, (mx, my), max(2, round(4 * self.k)))
        # the tick: a brief glint where pallet stone meets the escape wheel tooth
        if f < 0.15:
            g = 1 - f / 0.15
            spark = self.spark.copy()
            spark.fill((int(255 * g),) * 3, special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(spark, spark.get_rect(center=(ex + 0.75 * (hx - ex), ey + 0.75 * (hy - ey))),
                             special_flags=pygame.BLEND_RGB_ADD)
        for _, _, pos, _, _ in self.gears:
            self.canvas.blit(self.ruby_glow, self.ruby_glow.get_rect(center=pos), special_flags=pygame.BLEND_RGB_ADD)
        self._sheen(seconds)
        if intro < 1:
            self.canvas.fill((int(255 * intro),) * 3, special_flags=pygame.BLEND_RGB_MULT)
        self.draw_glow(40)
        self.draw_vignette(0.6)
        beats = int(seconds * BEAT_HZ)
        self.draw_text(seconds, hud=[f"beats {beats:4d}", "3 Hz · 21,600 vph", f"balance {math.degrees(theta):+5.0f}°"])
        return self.canvas

    def _sheen(self, seconds):
        """A fixed lamp: a soft diagonal band of light drifting slowly across the metal."""
        if not hasattr(self, "_band"):
            w, h = self.size
            y, x = np.mgrid[0:h // 8, 0:w // 8].astype(np.float32)
            u = (x / (w / 8) + y / (h / 8))
            self._band_u = u
            self._band = True
        pos = 0.6 + 0.25 * math.sin(seconds * 0.3)
        band = np.exp(-((self._band_u - pos) / 0.18) ** 2) * 38
        layer = to_surface(np.repeat(band[..., None], 3, 2), self.size)
        self.canvas.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


if __name__ == "__main__":
    run(WatchMovement, "day28_watch_movement", "A mechanical watch movement: gear train, balance wheel and escapement")
