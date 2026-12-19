"""Christmas - a fir tree coded out of one person's name.

Comment a name and this file grows a tree from it: about 90,000 needles, every one a letter of
that name, swirl in like gold dust and settle tier by tier, bottom to top, on layered, drooping
fir branches. Then a string of fairy lights runs up the spiral, the star catches fire, and the
tree turns once in a dark room with a snowy window behind it. Glass baubles reflect the room.
The snow at its feet is written in "merry christmas".

How it works:
  * the tree is a point cloud built once in __init__: tiers of branches, each a flat, drooping
    spray of needles; every point keeps a colour, a normal and the time it lands;
  * each frame the cloud turns, is lit (window, fireplace, fairy lights) and projected; every
    screen cell keeps its nearest point and draws one letter of the name there (LetterGrid);
  * contact_shade darkens creases and outlines nearer branches from the depth grid;
  * the lights sit on a spiral resampled by arc length; each needle remembers its nearest bulb,
    so a twinkle also warms the needles around it;
  * baubles are glass spheres shaded with a small hand-made environment map of the room.

    python xmas_name_tree.py --name Priya                  # 9:16 reel with the code panel
    python xmas_name_tree.py --name Priya --export social  # video/xmas_tree_priya.mp4
"""
from __future__ import annotations

import math
import re
import sys

import numpy as np
import pygame

from daily_common import Scene, glow_sprite, to_surface
from love_common import (TAU, Camera, LetterGrid, bokeh_layer, contact_shade, mix, normalize, run, shade,
                         smoothstep)

NAME = "you"                     # set by --name (tests may set it too)
SEED = 1225
GOLDEN = math.pi * (3 - math.sqrt(5))
GROUND_Y, Y_BASE, Y_TOP = -2.30, -1.95, 2.25     # snow, lowest tier, tip of the tree
SPREAD = 1.70                    # radius of the lowest tier
TIERS = 12
BULBS, SPIRAL_TURNS = 170, 6.5
TURN_SECONDS = 25.0              # one full turn per reel, so the loop closes
LIGHTS_ON, STAR_ON = 3.5, 4.6    # fuse runs up the spiral, then the star ignites
NAME_TIME = 19.6                 # "for <name>" is written under the tree
EGG_TIME = 17.4                  # pause here: one bauble reflects something else for a moment
# twinkle phase per bulb; read them as character codes
TWINKLE_SEEDS = (109, 97, 100, 101, 32, 102, 111, 114, 32, 121, 111, 117)

NEEDLE_DEEP, NEEDLE_MID = (5, 24, 15), (18, 70, 38)
NEEDLE_TIP, NEEDLE_BLUE = (58, 124, 64), (30, 92, 80)
FROST, BARK = (150, 168, 182), (64, 40, 26)
SNOW, GOLD_DUST = (214, 224, 244), (255, 196, 110)
BULB, FIRE_TINT = np.array([255, 178, 96.0]), np.array([255, 130, 60.0])
BAUBLES = ((150, 14, 26), (196, 146, 52), (96, 14, 44), (120, 146, 186), (24, 90, 60))
KEY = normalize([-0.45, 0.55, -0.70])      # cool window light from the front left
FIRE_DIR = normalize([0.95, 0.05, -0.30])  # fireplace, off screen to the right


def envelope(y):
    """Outer radius of the tree at height y (a cone with slightly swollen shoulders)."""
    h = np.clip((Y_TOP - np.asarray(y, float)) / (Y_TOP - Y_BASE), 0, 1.15)
    return SPREAD * h ** 0.92


def ease_out(p):
    return 1 - (1 - p) ** 3


def take_name(argv: list[str]) -> str | None:
    """Pull `--name X` (or --name=X) out of argv, so run()'s own parser never sees it."""
    for i, arg in enumerate(argv):
        if arg == "--name" and i + 1 < len(argv):
            name = argv[i + 1]
            del argv[i:i + 2]
            return name
        if arg.startswith("--name="):
            del argv[i]
            return arg.split("=", 1)[1]
    return None


class NameTree(Scene):
    TITLE = "a tree of your name \u00b7 90k letters"
    DAY, TAG = 0, "christmas \u00b7 made for you"
    LINES = ("every needle is one letter of you",
             "the lights climb one spiral, bulb by bulb",
             "may your december glow like this",
             "")                                 # empty slot: the last line fades out for the name
    LINE_START, LINE_SECONDS = 3.0, 5.5
    BACKGROUND = (12, 9, 9)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        self.name = (NAME or "you").strip() or "you"
        letters = re.sub(r"\s+", "", self.name)
        rng = np.random.default_rng(SEED)
        self.focal = height * 0.62 * 11.0 / 4.9
        self.camera = Camera((width / 2, height * 0.47), self.focal, 11.0, (0.0, 0.0, 0.0))
        self.camera.set(0.0, 0.11)
        self.grid = LetterGrid(width, height, self.k, {"tree": letters, "snow": "merry christmas "},
                               fill=0.40, char_size=7)
        self._build_tree(rng)
        self._build_snow(rng)
        self._build_flight(rng)
        self._build_lights(rng)
        self._build_baubles(rng)
        self._build_room(rng)
        self._build_name()
        self.bulb_cache: dict = {}

    # ------------------------------------------------------------------ the tree
    def _build_tree(self, rng):
        pos, nrm, col = [], [], []
        up = np.array([0.0, 1.0, 0.0])
        for k in range(TIERS):
            h = k / (TIERS - 1)                             # 0 lowest tier .. 1 top tier
            y0 = Y_BASE + 0.30 + h * (Y_TOP - Y_BASE - 0.55)
            reach = SPREAD * (1 - h) ** 0.92 * 1.02 + 0.16
            count = int(7 + 12 * (1 - h))
            for j in range(count):
                a = TAU * j / count + k * GOLDEN + rng.normal(0, 0.10)
                length = reach * rng.uniform(0.86, 1.08)
                out = np.array([math.cos(a), 0.0, math.sin(a)])
                side = np.array([-math.sin(a), 0.0, math.cos(a)])
                nu, fan = int(22 + 40 * length), 7
                u = np.repeat(np.linspace(0.04, 1.0, nu), fan)
                v = rng.uniform(-1, 1, nu * fan)
                width = 0.30 * length * np.sin(np.pi * u ** 0.62) + 0.03
                droop = length * (0.16 * u - 0.52 * u ** 2 + 0.12 * u ** 3)   # rise, sag, lifted tip
                sag = -0.28 * width * v ** 2                                   # the spray bows down
                fluff = rng.normal(0, 0.028, (nu * fan, 3))
                p = (y0 * up + (u * length)[:, None] * out + (v * width)[:, None] * side
                     + (droop + sag)[:, None] * up + fluff)
                n = normalize(up + 0.45 * out + (0.6 * v)[:, None] * side + rng.normal(0, 0.35, p.shape))
                c = mix(NEEDLE_DEEP, NEEDLE_MID, smoothstep(0.0, 0.45, u))
                c = mix(c, NEEDLE_TIP, smoothstep(0.55, 1.0, u) * rng.uniform(0.3, 1.0, u.size))
                c = mix(c, NEEDLE_BLUE, 0.35 * rng.random())                    # some branches bluer
                frost = (u > 0.7) & (v ** 2 < 0.3) & (rng.random(u.size) < 0.035)
                c[frost] = FROST
                c *= (0.40 + 0.60 * smoothstep(0.05, 0.85, u) * rng.uniform(0.8, 1.15, u.size))[:, None]
                pos.append(p), nrm.append(n), col.append(c)
        # the leader: a slim spire of needles up to the tip
        n_tip = 2500
        y = Y_TOP - 0.65 * rng.random(n_tip) ** 0.7
        a = rng.uniform(0, TAU, n_tip)
        r = 0.16 * (Y_TOP - y) / 0.65 * np.sqrt(rng.random(n_tip))
        radial = np.stack([np.cos(a), np.full(n_tip, 0.6), np.sin(a)], 1)
        pos.append(np.stack([r * np.cos(a), y, r * np.sin(a)], 1)), nrm.append(normalize(radial))
        col.append(mix(NEEDLE_MID, NEEDLE_TIP, rng.random(n_tip)))
        # dark inner fill so the tree never looks see-through, and a short trunk
        n_fill = 9000
        y = rng.uniform(Y_BASE + 0.1, Y_TOP - 0.3, n_fill)
        a = rng.uniform(0, TAU, n_fill)
        r = envelope(y) * rng.uniform(0.25, 0.6, n_fill)
        radial = np.stack([np.cos(a), np.zeros(n_fill), np.sin(a)], 1)
        pos.append(np.stack([r * np.cos(a), y, r * np.sin(a)], 1)), nrm.append(radial)
        col.append(np.tile(np.asarray(NEEDLE_DEEP, float) * 0.8, (n_fill, 1)))
        a, y = rng.uniform(0, TAU, 2500), rng.uniform(GROUND_Y, Y_BASE + 0.35, 2500)
        ring = np.stack([np.cos(a), np.zeros_like(a), np.sin(a)], 1)
        pos.append(ring * 0.10 + y[:, None] * up), nrm.append(ring), col.append(np.tile(BARK, (2500, 1)))
        self.tree_n = sum(len(p) for p in pos)
        self.pos, self.nrm = np.concatenate(pos), np.concatenate(nrm)
        self.col = np.concatenate(col).astype(np.float64)

    def _build_snow(self, rng):
        """A soft mound of snow under the tree, thinning out into the dark floor."""
        n = 24000
        r = 2.25 * np.sqrt(rng.random(n))
        keep = rng.random(n) < 1 - smoothstep(1.7, 2.25, r) * 0.6
        r, a = r[keep], rng.uniform(0, TAU, keep.sum())
        mound = 0.16 * np.exp(-r ** 2 / 1.4) + rng.normal(0, 0.008, r.size)
        p = np.stack([r * np.cos(a), GROUND_Y + mound, r * np.sin(a)], 1)
        slope = 0.32 * r / 1.4 * np.exp(-r ** 2 / 1.4)
        n_ = normalize(np.stack([slope * np.cos(a), np.ones_like(r), slope * np.sin(a)], 1)
                       + rng.normal(0, 0.15, p.shape))
        c = np.asarray(SNOW, float) * (1 - 0.6 * smoothstep(1.3, 2.25, r))[:, None]
        c += np.exp(-r ** 2 / 1.2)[:, None] * np.array([70, 34, 0])            # warm under the lights
        self.snow_n = len(p)
        self.glint = rng.uniform(0, TAU, len(p)) * (rng.random(len(p)) < 0.04)   # a few crystals sparkle
        self.pos = np.concatenate([self.pos, p])
        self.nrm = np.concatenate([self.nrm, n_])
        self.col = np.concatenate([self.col, c])
        self.piece = np.r_[np.zeros(self.tree_n, int), np.full(self.snow_n, 2)]

    def _build_flight(self, rng):
        """Where each letter starts and when it lands: snow falls first, then the tree, bottom up."""
        n, tree = len(self.pos), self.tree_n
        hn = (self.pos[:, 1] - GROUND_Y) / (Y_TOP - GROUND_Y)
        self.land = np.where(np.arange(n) < tree, 0.95 + 2.6 * hn + rng.uniform(0, 0.35, n),
                             rng.uniform(0.3, 1.3, n))
        self.fly = np.where(np.arange(n) < tree, rng.uniform(0.9, 1.3, n), 1.0)
        self.swirl = np.where(np.arange(n) < tree, rng.uniform(2.0, 4.5, n), 0.0)
        self.spread = np.where(np.arange(n) < tree, rng.uniform(1.0, 2.6, n), 0.0)
        self.lift = np.where(np.arange(n) < tree, rng.uniform(-0.6, 2.6, n), rng.uniform(1.5, 4.0, n))
        self.polar_r = np.hypot(self.pos[:, 0], self.pos[:, 2])
        self.polar_a = np.arctan2(self.pos[:, 2], self.pos[:, 0])
        self.build_end = float((self.land).max())

    # ------------------------------------------------------------------ lights and baubles
    def _build_lights(self, rng):
        s = np.linspace(0, 1, 6000)
        y = Y_BASE + 0.05 + s * (Y_TOP - Y_BASE - 0.30)
        a = TAU * SPIRAL_TURNS * s
        curve = np.stack([envelope(y) * 0.93 * np.cos(a), y, envelope(y) * 0.93 * np.sin(a)], 1)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        at = np.interp(np.linspace(0, arc[-1], BULBS), arc, np.arange(len(curve)))
        self.bulbs = curve[np.round(at).astype(int)]
        self.bulb_s = at / (len(curve) - 1)                  # 0 at the bottom .. 1 at the top
        seeds = np.array(TWINKLE_SEEDS, float)
        self.bulb_phase = seeds[np.arange(BULBS) % len(seeds)] * 0.37 + np.arange(BULBS) * 1.9
        self.bulb_speed = rng.uniform(1.4, 3.2, BULBS)
        # each needle remembers its nearest bulb, so a twinkle warms the needles around it
        tree = self.pos[:self.tree_n]
        self.near_bulb = np.zeros(self.tree_n, int)
        self.near_w = np.zeros(self.tree_n)
        for i in range(0, self.tree_n, 8192):
            d2 = ((tree[i:i + 8192, None, :] - self.bulbs[None]) ** 2).sum(-1)
            self.near_bulb[i:i + 8192] = d2.argmin(1)
            self.near_w[i:i + 8192] = np.exp(-d2.min(1) / 0.035)

    def _build_baubles(self, rng):
        self.baubles = []
        hero_a = -math.pi / 2 - TAU * EGG_TIME / TURN_SECONDS     # faces the camera at EGG_TIME
        for i in range(26):
            y = Y_BASE + 0.25 + (Y_TOP - Y_BASE - 0.9) * ((i * 0.618) % 1.0)
            a = i * GOLDEN * 2.3 + rng.normal(0, 0.2)
            size = rng.uniform(0.085, 0.13) * (1.15 - 0.35 * (y - Y_BASE) / (Y_TOP - Y_BASE))
            self.baubles.append([a, y, size, BAUBLES[i % len(BAUBLES)]])
        self.baubles.append([hero_a, -0.95, 0.20, BAUBLES[0]])
        self.sprites = {}
        for c in BAUBLES:
            self.sprites[c] = self._bauble_sprite(c, 120)
        self.egg = self._bauble_sprite(BAUBLES[0], 120, message=("merry", "christmas"))

    def _bauble_sprite(self, color, r, message=None):
        """A glass ball: coloured body, mirror reflection of the room (a window, warm lights)."""
        y, x = np.mgrid[-r:r + 1, -r:r + 1] / r
        rr = np.hypot(x, y)
        nz = np.sqrt(np.clip(1 - rr ** 2, 0, 1))
        rx, ry = 2 * nz * x, -2 * nz * y                         # reflected view ray (camera on +z)
        body = np.asarray(color, float) * (0.18 + 0.75 * np.clip(-0.5 * x - 0.4 * y + 0.6 * nz, 0, 1))[..., None]
        win = (np.abs(rx + 0.55) < 0.26) & (np.abs(ry - 0.62) < 0.30)
        bars = (np.abs(rx + 0.55) < 0.025) | (np.abs(ry - 0.62) < 0.025)
        env = np.where((win & ~bars)[..., None], [150, 170, 210], [26, 18, 14]).astype(float)
        env += np.clip(-ry, 0, 1)[..., None] ** 2 * np.array([120, 70, 30])       # warm room below
        if message:                                     # a mirrored sign behind the camera
            font = self.text.latin(round(r * 0.36), "segoeuisl.ttf")
            sign = pygame.Surface((round(r * 1.7), round(r * 0.95)))
            for k, word in enumerate(message):
                g = font.render(word, True, (255, 255, 255))
                sign.blit(g, g.get_rect(center=(sign.get_width() / 2, sign.get_height() * (0.28 + 0.46 * k))))
            ink = pygame.surfarray.array3d(pygame.transform.flip(sign, True, False))[..., 0].T / 255.0
            u = np.clip(((rx * 0.62 + 0.5) * ink.shape[1]).astype(int), 0, ink.shape[1] - 1)
            v = np.clip(((0.5 - ry * 0.75 + 0.1) * ink.shape[0]).astype(int), 0, ink.shape[0] - 1)
            env += ink[v, u][..., None] * np.array([255, 220, 160]) * (rr < 0.92)[..., None]
        fresnel = 0.30 + 0.70 * (1 - nz) ** 2.5
        rgb = body * (1 - 0.5 * fresnel)[..., None] + env * fresnel[..., None] * 0.9
        rgb += np.asarray(color, float) * 0.8 * smoothstep(0.80, 1.0, rr)[..., None]        # glowing rim
        spec = np.exp(-((x + 0.36) ** 2 + (y + 0.40) ** 2) / 0.006)
        rgb += spec[..., None] * 255
        rgb *= 1 - 0.55 * smoothstep(0.93, 1.0, rr)[..., None]
        surf = to_surface(rgb).convert_alpha()
        alpha = np.clip((1.0 - rr) * r, 0, 1) * 255
        pygame.surfarray.pixels_alpha(surf)[:] = alpha.T.astype(np.uint8)
        return surf

    # ------------------------------------------------------------------ the room
    def _build_room(self, rng):
        w, h = self.size
        gw, gh = w // 4, h // 4
        yy, xx = np.mgrid[0:gh, 0:gw] / np.array([gh, gw])[:, None, None]
        rgb = mix((24, 16, 13), (11, 8, 8), smoothstep(0.0, 0.75, yy))
        floor = smoothstep(0.76, 0.80, yy)
        rgb = mix(rgb, mix((20, 13, 10), (7, 5, 5), smoothstep(0.8, 1.0, yy)), floor)
        self.window = (0.05, 0.14, 0.38, 0.52)                     # x0, y0, x1, y1 (fractions)
        x0, y0, x1, y1 = self.window
        pane = (xx > x0) & (xx < x1) & (yy > y0) & (yy < y1)
        bar = (np.abs(xx - (x0 + x1) / 2) < 0.008) | (np.abs(yy - (y0 + y1) / 2) < 0.006)
        night = mix((18, 30, 60), (58, 70, 104), smoothstep(y0, y1, yy))
        rgb = np.where((pane & ~bar)[..., None], night, rgb)
        glow = np.exp(-((xx - 0.5) ** 2 * 3 + (yy - 0.80) ** 2 * 30))[..., None]    # light pool on the floor
        rgb += glow * np.array([60, 34, 12])
        layer = to_surface(rgb, (w, h))
        layer = pygame.transform.smoothscale(pygame.transform.smoothscale(layer, (w // 12, h // 12)), (w, h))
        outside = bokeh_layer((w, h), rng, 40, [(255, 196, 120), (150, 180, 255), (255, 240, 220)],
                              area=(x0, y0, x1, y1), radius=(6, 22), k=self.k, blur=6)
        room = bokeh_layer((w, h), rng, 34, [(255, 170, 90), (255, 120, 70), (255, 214, 150)],
                           area=(0.62, 0.08, 1.0, 0.70), radius=(14, 46), k=self.k, blur=8)
        layer.blit(outside, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        layer.blit(room, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.room = layer.convert()
        fire = np.exp(-((xx - 1.05) ** 2 * 4 + (yy - 0.65) ** 2 * 5))[..., None] * np.array([90, 44, 16])
        layer.blit(to_surface(fire, (w, h)), (0, 0), special_flags=pygame.BLEND_RGB_ADD)   # fireplace glow
        x = np.linspace(-1, 1, round(260 * self.k))[None, :]
        y = np.linspace(-1, 1, max(3, round(7 * self.k)))[:, None]
        streak = (1 - np.abs(x)) ** 2.5 * np.exp(-(y * 2.2) ** 2)
        self.ray = to_surface(streak[..., None] * np.array([255, 226, 170]))     # one ray of the star
        self.snowfall = rng.random((70, 4))                         # x, y, speed, size
        self.flake = glow_sprite(4 * self.k, (90, 96, 110))

    def _build_name(self):
        """'for <name>' in a script face, shrunk to fit long names."""
        size = round(120 * self.k)
        while True:
            font = self.text.latin(size, "Gabriola.ttf")
            surf = font.render(f"for {self.name}", True, (255, 232, 196))
            if surf.get_width() < self.size[0] * 0.82 or size < 30:
                break
            size = round(size * 0.9)
        box = surf.get_bounding_rect()
        self.name_surf = surf.subsurface(box).copy()
        flat = font.render(f"for {self.name}", True, (150, 100, 50), (0, 0, 0)).convert().subsurface(box)
        small = pygame.transform.smoothscale(flat, (max(1, box.w // 8), max(1, box.h // 8)))
        self.name_glow = pygame.transform.smoothscale(small, box.size)            # soft warm halo

    # ------------------------------------------------------------------ per frame
    def draw(self, seconds):
        g, cam, w, h = self.grid, self.camera, *self.size
        self.canvas.blit(self.room, (0, 0))
        flicker = 0.75 + 0.15 * math.sin(seconds * 7.1) + 0.10 * math.sin(seconds * 13.3 + 1.0)
        self._draw_snowfall(seconds)

        # letters: in flight they swirl in along a spiral, then sit still on the turning tree
        yaw = TAU * seconds / TURN_SECONDS
        c, s = math.cos(yaw), math.sin(yaw)
        turn = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        p = np.clip((seconds - (self.land - self.fly)) / self.fly, 0, 1)
        shown = p > 0
        idx = np.flatnonzero(shown)
        pos, nrm, col = self.pos[idx] @ turn.T, self.nrm[idx] @ turn.T, self.col[idx]
        flying = p[idx] < 1
        if flying.any():                                   # swirl the letters still in the air
            f = idx[flying]
            left = 1 - ease_out(p[f])
            a = self.polar_a[f] + self.swirl[f] * left + yaw
            r = self.polar_r[f] * (1 + self.spread[f] * left) + 0.8 * left * (self.swirl[f] > 0)
            pos[flying] = np.stack([r * np.cos(a), self.pos[f, 1] + self.lift[f] * left ** 2, r * np.sin(a)], 1)

        lit = shade(pos, nrm, col, cam.eye, KEY, ambient=0.30, shine=0.05, power=14)
        lit += col * (1.4 * flicker * np.maximum(nrm @ FIRE_DIR, 0))[:, None] * FIRE_TINT / 255
        levels = self._bulb_levels(seconds)
        tree = idx < self.tree_n
        warm = np.zeros(len(idx))
        warm[tree] = self.near_w[idx[tree]] * levels[self.near_bulb[idx[tree]]]
        lit += warm[:, None] * (col * 4.0 + BULB * 0.45)
        glint = self.glint[idx[~tree] - self.tree_n]
        lit[~tree] *= (1 + 2.5 * np.maximum(np.sin(seconds * 3 + glint), 0) ** 30 * (glint > 0))[:, None]
        if flying.any():                                   # gold dust turns into needles as it lands
            q = p[idx[flying]]
            lit[flying] = mix(np.asarray(GOLD_DUST) * 0.75, lit[flying], smoothstep(0.55, 1.0, q)) \
                * (0.25 + 0.75 * smoothstep(0, 0.25, q))[:, None]

        sx, sy, depth = cam.project(pos)
        front = g.nearest(sx, sy, depth)
        solid = front >= 0
        cell = np.maximum(front, 0)
        near = np.where(solid, depth[cell], np.inf)
        color = np.where(solid[..., None], lit[cell], 0.0)
        own = np.where(solid, self.piece[idx][cell], -1)
        crease = contact_shade(near, max(2, g.cols // 70), occlusion=0.55, outline=0.45, edge=(0.03, 0.2))
        color *= np.where(own == 2, 1.0, crease)[..., None]          # flat snow needs no creases
        chars = np.where(solid, np.where(own == 2, g.patterns["snow"], g.patterns["tree"]), g.blank)
        g.paint(self.canvas, chars, color, hole=solid)

        self._draw_baubles(seconds, turn, near)
        lit_bulbs = self._draw_bulbs(levels, turn, near)
        self._draw_star(seconds)
        self.draw_glow(105)
        self.draw_vignette(0.6)
        self._draw_name(seconds)
        landed = int((p >= 1).sum())
        self.draw_text(seconds, hud=[f"{landed:,} letters of \u201c{self.name}\u201d",
                                     f"lights {lit_bulbs}/{BULBS}"])
        return self.canvas

    def _bulb_levels(self, seconds):
        """Brightness of every bulb: switched on bottom to top, then twinkling with a slow chase."""
        on = smoothstep(0.0, 0.12, seconds - (LIGHTS_ON + 1.0 * self.bulb_s))
        twinkle = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(seconds * self.bulb_speed + self.bulb_phase)) ** 3
        chase = 0.35 * np.exp(-(((self.bulb_s - seconds * 0.12) % 1.0 - 0.5) * 9) ** 2)
        return on * (twinkle + chase)

    def _draw_bulbs(self, levels, turn, near):
        g, k = self.grid, self.k
        pos = self.bulbs @ turn.T
        sx, sy, depth = self.camera.project(pos)
        col = np.clip((sx // g.cell_w).astype(int), 0, g.cols - 1)
        row = np.clip((sy // g.cell_h).astype(int), 0, g.rows - 1)
        hidden = depth > near[row, col] + 0.10                 # behind the needles: only a faint glow
        count = 0
        for i in np.argsort(-depth):
            level = levels[i] * (0.15 if hidden[i] else 1.0)
            if level < 0.03:
                continue
            count += 1
            radius = max(3, round(17 * k * 11.0 / depth[i]))
            sprite = self._bulb_sprite(radius, min(12, round(level * 10)))
            self.canvas.blit(sprite, sprite.get_rect(center=(sx[i], sy[i])), special_flags=pygame.BLEND_RGB_ADD)
        return count

    def _bulb_sprite(self, r, level):
        key = (r, level)
        if key not in self.bulb_cache:
            y, x = np.mgrid[-r:r + 1, -r:r + 1] / r
            d = np.hypot(x, y)
            core = np.exp(-(d * 4.5) ** 2)
            halo = 0.45 * np.exp(-d * 4) * (1 - smoothstep(0.8, 1.0, d))
            rgb = (core[..., None] * np.array([255, 236, 200]) + halo[..., None] * BULB) * level / 10
            self.bulb_cache[key] = to_surface(rgb)
        return self.bulb_cache[key]

    def _draw_baubles(self, seconds, turn, near):
        g = self.grid
        appear = smoothstep(self.build_end - 0.4, self.build_end + 0.4, seconds)
        if appear <= 0:
            return
        items = []
        for i, (a, y, size, color) in enumerate(self.baubles):
            r = float(envelope(y)) * 1.0 + size * 0.5
            p = np.array([r * math.cos(a), y - size, r * math.sin(a)]) @ turn.T
            sx, sy, depth = self.camera.project(p)
            items.append((depth, sx, sy, size, color, i == len(self.baubles) - 1))
        for depth, sx, sy, size, color, hero in sorted(items, reverse=True):
            col = int(np.clip(sx // g.cell_w, 0, g.cols - 1))
            row = int(np.clip(sy // g.cell_h, 0, g.rows - 1))
            if depth > near[row, col] + size * 1.2:            # behind the tree
                continue
            px = max(4, round(2 * size * self.focal / depth))
            pygame.draw.line(self.canvas, (120, 96, 50), (sx, sy - px * 0.5), (sx, sy - px * 0.85), max(1, px // 40))
            sprite = pygame.transform.smoothscale(self.sprites[color], (px, px))
            sprite.set_alpha(int(255 * appear))
            self.canvas.blit(sprite, sprite.get_rect(center=(sx, sy)))
            pygame.draw.rect(self.canvas, (170, 150, 110), (sx - px * 0.12, sy - px * 0.56, px * 0.24, px * 0.1))
            egg = smoothstep(EGG_TIME - 0.22, EGG_TIME - 0.14, seconds) * (1 - smoothstep(EGG_TIME + 0.16, EGG_TIME + 0.24, seconds))
            if hero and egg > 0:
                sprite = pygame.transform.smoothscale(self.egg, (px, px))
                sprite.set_alpha(int(255 * egg))
                self.canvas.blit(sprite, sprite.get_rect(center=(sx, sy)))

    def _draw_star(self, seconds):
        on = smoothstep(STAR_ON, STAR_ON + 0.25, seconds)
        if on <= 0:
            return
        flash = 1 + 1.2 * math.exp(-max(0.0, seconds - STAR_ON) * 3)
        sx, sy, depth = self.camera.project(np.array([0.0, Y_TOP + 0.06, 0.0]))
        k = self.k * (0.9 + 0.1 * math.sin(seconds * 2.3)) * on * flash
        halo = glow_sprite(70 * k, (120, 92, 50), 1.6)
        self.canvas.blit(halo, halo.get_rect(center=(sx, sy)), special_flags=pygame.BLEND_RGB_ADD)
        for j in range(4):                                    # long cross, short diagonals, slowly turning
            ray = pygame.transform.rotozoom(self.ray, math.degrees(seconds * 0.25) + 45 * j,
                                            k * (1.0 if j % 2 == 0 else 0.55))
            self.canvas.blit(ray, ray.get_rect(center=(sx, sy)), special_flags=pygame.BLEND_RGB_ADD)
        pts = []
        for j in range(10):                                   # five-point star, slowly turning
            ang = -math.pi / 2 + j * math.pi / 5
            rad = (30 if j % 2 == 0 else 12) * self.k * min(1.0, on)
            pts.append((sx + rad * math.cos(ang) * math.cos(seconds * 0.8), sy + rad * math.sin(ang)))
        pygame.draw.polygon(self.canvas, (255, 226, 150), pts)
        core = glow_sprite(22 * k, (255, 250, 230), 2.0)
        self.canvas.blit(core, core.get_rect(center=(sx, sy)), special_flags=pygame.BLEND_RGB_ADD)

    def _draw_snowfall(self, seconds):
        """Out-of-focus snow drifting past the window."""
        w, h = self.size
        x0, y0, x1, y1 = self.window
        self.canvas.set_clip((x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h))
        for fx, fy, speed, size in self.snowfall:
            y = ((fy + seconds * (0.03 + 0.05 * speed)) % 1.0) * (y1 - y0 + 0.04) + y0 - 0.02
            x = x0 + (fx + 0.02 * math.sin(seconds * (0.5 + speed) + fy * 9)) * (x1 - x0)
            self.canvas.blit(self.flake, self.flake.get_rect(center=(x * w, y * h)),
                             special_flags=pygame.BLEND_RGB_ADD)
        self.canvas.set_clip(None)

    def _draw_name(self, seconds):
        a = float(smoothstep(NAME_TIME, NAME_TIME + 1.2, seconds))
        if a <= 0:
            return
        w, h = self.size
        surf = self.name_surf
        rect = surf.get_rect(center=(w / 2, h * 0.865 + (1 - a) * 14 * self.k))
        reveal = round(surf.get_width() * float(smoothstep(NAME_TIME, NAME_TIME + 1.6, seconds)))
        self.canvas.set_clip((rect.x, rect.y - 40, reveal, rect.height + 80))
        self.canvas.blit(self.name_glow, rect.move(0, 4), special_flags=pygame.BLEND_RGB_ADD)
        surf.set_alpha(int(255 * a))
        self.canvas.blit(surf, rect)
        self.canvas.set_clip(None)


if __name__ == "__main__":
    NAME = take_name(sys.argv) or NAME
    slug = re.sub(r"[^a-z0-9]+", "_", NAME.lower()).strip("_") or "you"
    run(NameTree, f"xmas_tree_{slug}", f"A Christmas tree made of the name {NAME!r}")
