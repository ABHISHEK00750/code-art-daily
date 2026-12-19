"""Day 31: watch 30 lines of code become a flower.

The art area is split in two. Below, a small editor: a made-up, Python-like drawing script is
typed live, key by key, with a blinking caret, syntax colours, line numbers and the current
line lit. Above, its output canvas. Every time a line is finished it is "run" (the run button
flashes and a scan line sweeps the canvas) and the output switches on exactly that stage of
the renderer: a dot, a circle, one bezier petal, a loop that stamps it 12 times, a gradient,
a second layer, phyllotaxis seeds, noise and veins, a glow, falling pollen, and finally
animate(), which makes the finished flower breathe and turn.

The flower itself is a per-pixel field: polar coordinates, the nearest three petals of each
layer, painter's order, soft shadows where petals overlap. Typing times come from a fixed
seed, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day31_live_coding.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math
import re

import numpy as np
import pygame

from daily_common import TAU, Scene, glow_sprite, run, to_surface

SEED = 31

# The script that gets typed. Each line that "does" something switches on one renderer stage.
SCRIPT = (
    "# bloom.py: one flower, one line at a time",
    "from canvas import *",
    "",
    "size(1024, 1024)",
    "c = center()",
    "dot(c, r=6)",
    "circle(c, r=64)",
    "",
    "petal = bezier(c, length=320, width=0.34)",
    "draw(petal)",
    "",
    "for i in range(12):",
    "    draw(petal.rotate(i * 30))",
    "",
    'fill(petal, gradient("#ff5d8f", "#ffd6a5"))',
    "",
    "# a second, smaller layer",
    "inner = petal.scale(0.62).rotate(15).hue(-12)",
    "for i in range(12):",
    "    draw(inner.rotate(i * 30))",
    "",
    "seeds(c, n=233, angle=137.5)",
    "texture(noise(octaves=4), veins=True)",
    "glow(radius=48, strength=0.9)",
    "",
    "pollen = particles(n=300, gravity=0.3)",
    "pollen.fall()",
    "",
    "# let it breathe",
    "animate(breathe=0.03, spin=5)",
)
# line prefix -> (renderer stage, seconds to pause after running it so the effect can be seen)
STAGES = {"size(": ("canvas", .3), "c = center": ("center", .2), "dot(": ("dot", .45),
          "circle(": ("circle", .5), "petal = ": ("bezier", .7), "draw(petal)": ("petal", .6),
          "    draw(petal": ("loop1", 1.6), "fill(": ("fill", 1.1), "inner = ": ("inner", .3),
          "    draw(inner": ("loop2", 1.6), "seeds(": ("seeds", 1.3), "texture(": ("noise", 1.0),
          "glow(": ("glow", 1.0), "pollen = ": ("spawn", .6), "pollen.fall": ("fall", .8),
          "animate(": ("animate", 0.0)}
TYPE_START, TYPE_END = 0.5, 19.4

# layout, in design pixels of the 1440 x 1792 art area
PANEL = (90, 300, 1260, 712)              # output canvas
EDITOR = (90, 1040, 1260, 440)            # editor window
CX, CY = 720, 656                         # flower centre
BOX, RES, REACH = 800, 0.6, 372           # flower render square, its internal scale, max radius
PETAL_LEN, PETAL_W = 320, 0.36
INNER_SCALE, INNER_W, INNER_TURN = 0.62, 0.40, math.radians(15)
CORE_R, N_SEEDS, GOLDEN = 64, 233, math.radians(137.5)
N_POLLEN, LOOP_STEP = 300, 0.1            # seconds per loop iteration
PROF_A, PROF_B = 0.8, 0.5                 # petal half-width ~ s^A (1-s)^B
PROF_NORM = 1 / ((PROF_A / (PROF_A + PROF_B)) ** PROF_A * (PROF_B / (PROF_A + PROF_B)) ** PROF_B)

# palette: a dark editor theme, petals in the two gradients named by the script
BG_TOP, BG_BOTTOM = np.array([12, 14, 24.]), np.array([5, 6, 11.])
STROKE = np.array([0.45, 0.86, 1.0], np.float32)
OUTER = [np.array(c, np.float32) for c in ((0.80, 0.16, 0.38), (1.0, 0.36, 0.56), (1.0, 0.80, 0.62))]
INNER = [np.array(c, np.float32) for c in ((0.55, 0.05, 0.24), (0.92, 0.20, 0.44), (1.0, 0.66, 0.72))]
SYNTAX = {"comment": (86, 95, 137), "string": (158, 206, 106), "number": (255, 158, 100),
          "keyword": (187, 154, 247), "builtin": (42, 195, 222), "func": (122, 162, 247),
          "kwarg": (224, 175, 104), "name": (192, 202, 245), "punct": (137, 221, 255)}
TOKEN = re.compile(r'(?P<comment>#.*$)|(?P<string>"[^"]*")|(?P<number>\b\d+(?:\.\d+)?\b)'
                   r'|(?P<keyword>\b(?:for|in|from|import)\b)|(?P<builtin>\b(?:range|True)\b)'
                   r'|(?P<func>[A-Za-z_]\w*(?=\())|(?P<kwarg>[A-Za-z_]\w*(?==))'
                   r'|(?P<name>[A-Za-z_]\w*)|(?P<punct>[()\[\].,*=+\-:])')
RUN_GREEN = (80, 230, 140)


def ss(a, b, x):
    """float32 smoothstep (works on scalars and arrays)."""
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def colours(line):
    """Syntax colour of every character of a line."""
    out = [SYNTAX["name"]] * len(line)
    for m in TOKEN.finditer(line):
        for i in range(m.start(), m.end()):
            out[i] = SYNTAX[m.lastgroup]
    return out


def fbm(rng, size, cells):
    """Smooth value noise: random grids of several sizes, smooth-scaled up and summed."""
    total = np.zeros((size, size), np.float32)
    for amp, cell in zip((0.5, 0.25, 0.15, 0.1), cells):
        small = rng.random((size // cell, size // cell)) * 255
        surf = pygame.transform.smoothscale(to_surface(np.repeat(small[..., None], 3, 2)), (size, size))
        total += amp * pygame.surfarray.array_red(surf).T.astype(np.float32) / 255
    return total


class LiveCoding(Scene):
    TITLE, DAY = "30 lines \u2192 one flower \u00b7 typed and run live", 31
    LINES = ("every line does one small thing",
             "small things, run in order, add up",
             "until the code learns to breathe")
    BACKGROUND = (8, 9, 16)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        self.u = min(width / 1440, height / 1792)
        self.ox = (width - 1440 * self.u) / 2
        rng = np.random.default_rng(SEED)
        self.schedule(rng)
        # ---- flower field: a pixel grid around the centre, in design pixels
        self.n = int(BOX * RES)
        g = (np.arange(self.n, dtype=np.float32) + 0.5) / RES - BOX / 2
        gx, gy = np.meshgrid(g, g)
        r0 = np.hypot(gx, gy).ravel()
        self.active = np.nonzero(r0 < REACH)[0]              # pixels the flower can ever cover
        self.fx, self.fy = gx.ravel()[self.active], gy.ravel()[self.active]
        self.inner = np.nonzero(r0[self.active] < PETAL_LEN * INNER_SCALE * 1.15)[0]
        self.noise = fbm(rng, 640, (40, 20, 10, 5))          # 2 design px per texel
        self.grain = rng.normal(0, 0.012, (len(self.active), 1)).astype(np.float32)
        self.jitter = [rng.normal(0, 0.03, 12).astype(np.float32) for _ in range(2)]
        self.lengths = [1 + rng.normal(0, 0.025, 12).astype(np.float32) for _ in range(2)]
        # ---- pollen: fixed spawn points, sizes and fall speeds
        px, py, pw, ph = PANEL
        self.pollen = dict(x=rng.uniform(px + 20, px + pw - 20, N_POLLEN), y=rng.uniform(py, py + ph, N_POLLEN),
                           v=rng.uniform(25, 90, N_POLLEN), sway=rng.uniform(4, 18, N_POLLEN),
                           f=rng.uniform(0.3, 1.0, N_POLLEN), ph=rng.uniform(0, TAU, N_POLLEN),
                           pop=rng.uniform(0, 0.9, N_POLLEN), kind=rng.integers(0, 6, N_POLLEN))
        self.pollen_sprites = [glow_sprite(r * self.u, c) for r, c in
                               ((2.5, (255, 214, 150)), (3.5, (255, 190, 170)), (5, (255, 220, 160)),
                                (7, (200, 120, 150)), (4, (255, 240, 210)), (9, (140, 80, 120)))]
        # ---- seeds: one glossy sprite per seed, darker towards the middle
        self.seed_sprites = []
        for k in range(N_SEEDS):
            t = math.sqrt(k / N_SEEDS)
            r = (2.6 + 1.6 * t) * self.u
            base = np.array([90, 40, 12]) + t * np.array([150, 120, 30])
            self.seed_sprites.append(self.bead(r, base))
        self.halo = glow_sprite(430 * self.u, (120, 40, 80), 1.6)
        ramp = np.linspace(0, 1, 80)[:, None, None] ** 3 * np.array(RUN_GREEN, float)
        self.scan = to_surface(np.repeat(ramp, 8, 1), (round((PANEL[2] - 4) * self.u), round(80 * self.u)))
        self.static = self.build_static()
        # ---- editor fonts and a glyph cache
        mono = pygame.font.match_font("consolas,couriernew,monospace")
        self.code_font = pygame.font.Font(mono, round(30 * self.u))
        self.small_font = pygame.font.Font(mono, round(24 * self.u))
        self.cw = self.code_font.size("M")[0]
        self.glyphs: dict = {}
        self.line_colours = [colours(line) for line in SCRIPT]

    # ------------------------------------------------------------ setup helpers
    def P(self, x, y):
        """Design pixels -> canvas pixels."""
        return self.ox + x * self.u, y * self.u

    def R(self, rect):
        x, y = self.P(rect[0], rect[1])
        return pygame.Rect(round(x), round(y), round(rect[2] * self.u), round(rect[3] * self.u))

    def schedule(self, rng):
        """When every key is pressed: a natural rhythm, a pause after every line that runs."""
        t, times, ends, self.stage_at = 0.0, [], [], {}
        runs = []
        for i, line in enumerate(SCRIPT):
            speed = 0.6 if line.startswith("#") else 1.0
            keys = []
            for j, ch in enumerate(line):
                if line[:j + 1].strip():                    # auto-indent: leading spaces are free
                    t += 0.03 * speed * rng.uniform(0.55, 1.6) + (0.04 if ch in " ,(" else 0)
                keys.append(t)
            times.append(keys)
            ends.append(t)
            t += 0.14
            stage = next((v for k, v in STAGES.items() if line.startswith(k)), None)
            if stage:
                runs.append((i, stage[0]))
                t += stage[1]
        scale = (TYPE_END - TYPE_START) / ends[-1]
        self.key_times = [[TYPE_START + k * scale for k in keys] for keys in times]
        self.line_start = [TYPE_START + (keys[0] if keys else e) * scale for e, keys in zip(ends, times)]
        self.line_end = [TYPE_START + e * scale for e in ends]
        self.runs = [(i, name, self.line_end[i] + 0.08) for i, name in runs]
        self.stage_at = {name: t for _, name, t in self.runs}
        self.all_keys = np.array(sorted(k for keys in self.key_times for k in keys))

    def bead(self, r, base):
        """A small lit sphere (a seed)."""
        n = max(2, int(math.ceil(r)) + 1)
        y, x = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32)
        d = np.hypot(x, y) / r
        a = np.clip((1 - d) * r, 0, 1)
        light = np.clip(1 - np.hypot(x + 0.35 * r, y + 0.4 * r) / (1.3 * r), 0, 1)
        rgb = base[None, None] * (0.45 + 0.9 * light[..., None]) + 120 * light[..., None] ** 6
        surf = pygame.Surface((2 * n + 1, 2 * n + 1), pygame.SRCALPHA, 32)
        pygame.surfarray.blit_array(surf, np.clip(rgb, 0, 255).astype(np.uint8).swapaxes(0, 1))
        pygame.surfarray.pixels_alpha(surf)[:] = (a * 255).astype(np.uint8).T
        return surf

    def build_static(self):
        """Background, the output panel and the editor window chrome."""
        w, h = self.size
        y = np.linspace(0, 1, 64)[:, None, None]
        surf = pygame.transform.smoothscale(to_surface(np.repeat(BG_TOP + (BG_BOTTOM - BG_TOP) * y, 4, 1)), (w, h))
        rad = round(18 * self.u)
        for rect, fill in ((PANEL, (11, 13, 23)), (EDITOR, (15, 17, 27))):
            r = self.R(rect)
            shadow = pygame.Surface((w // 8, h // 8), pygame.SRCALPHA)
            pygame.draw.rect(shadow, (0, 0, 0, 150), pygame.Rect(r.x // 8, r.y // 8 + 2, r.w // 8, r.h // 8),
                             border_radius=3)
            surf.blit(pygame.transform.smoothscale(shadow, (w, h)), (0, 0))
            pygame.draw.rect(surf, fill, r, border_radius=rad)
            pygame.draw.rect(surf, (34, 39, 58), r, 1, border_radius=rad)
        e = self.R(EDITOR)
        bar = round(44 * self.u)
        pygame.draw.rect(surf, (10, 11, 19), (e.x + 1, e.y + 1, e.w - 2, bar), border_top_left_radius=rad,
                         border_top_right_radius=rad)
        pygame.draw.rect(surf, (10, 11, 19), (e.x + 1, e.bottom - round(34 * self.u), e.w - 2, round(33 * self.u)),
                         border_bottom_left_radius=rad, border_bottom_right_radius=rad)
        for i, c in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
            pygame.draw.circle(surf, c, (e.x + round((28 + 24 * i) * self.u), e.y + bar // 2), round(7 * self.u))
        tab_font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"), round(22 * self.u))
        tab = pygame.Rect(e.x + round(110 * self.u), e.y + round(6 * self.u), round(150 * self.u), bar - round(6 * self.u))
        pygame.draw.rect(surf, (15, 17, 27), tab, border_top_left_radius=8, border_top_right_radius=8)
        label = tab_font.render("bloom.py", True, (192, 202, 245))
        surf.blit(label, label.get_rect(center=tab.center))
        gx = e.x + round(78 * self.u)
        pygame.draw.line(surf, (28, 31, 46), (gx, e.y + bar), (gx, e.bottom - round(34 * self.u)))
        return surf

    # ------------------------------------------------------------ timing helpers
    def amt(self, name, s, dur=0.6):
        """0..1: how far a stage has switched on."""
        t = self.stage_at.get(name)
        return 0.0 if t is None else float(ss(t, t + dur, s))

    def since(self, name, s):
        t = self.stage_at.get(name)
        return -1.0 if t is None else s - t

    def grow(self, loop, s, n=12):
        """Per-petal 0..1 as the loop stamps one petal per iteration."""
        g = np.clip((self.since(loop, s) - np.arange(n) * LOOP_STEP) / 0.35, 0, 1).astype(np.float32)
        return g * g * (3 - 2 * g)

    # ------------------------------------------------------------ the flower field
    def layer(self, r, th, phi0, length, width, grow, jitter, lengths):
        """Nearest five petals of a 12-petal layer, bottom to top. Each petal overlaps the one
        before it, all the way round, like a real pinwheel of petals."""
        step = TAU / 12
        k0 = np.round((th - phi0) / step).astype(np.int32)
        fields = []
        for dk in (-2, -1, 0, 1, 2):
            idx = (k0 + dk) % 12
            g = grow[idx]
            L = length * lengths[idx] * (0.4 + 0.6 * g)
            d = th - (phi0 + (k0 + dk) * step + jitter[idx])
            u, v = r * np.cos(d), r * np.sin(d)
            sc = np.clip(u / L, 0, 1)
            w = width * L * PROF_NORM * sc ** PROF_A * (1 - sc) ** PROF_B
            dist = np.maximum(np.abs(v) - w, np.maximum(u - L, -u))   # < 0 inside the petal
            fields.append((dist, u / L, v / (w + 0.5), ss(0.0, 0.35, g)))
        return fields

    def petal_colour(self, pal, s, q, dist, nz, noise_amt, glow_amt):
        s = np.clip(s, 0, 1)
        col = pal[0] + (pal[1] - pal[0]) * ss(0.0, 0.45, s)[:, None]
        col = col + (pal[2] - col) * ss(0.5, 1.15, s)[:, None]
        q2 = np.minimum(q * q, 1)
        shade = (0.68 + 0.32 * np.sqrt(1 - q2)) * (0.72 + 0.28 * ss(0.0, 0.3, s))
        rib = 0.09 * np.exp(-q2 / 0.005) * (1 - ss(0.55, 0.95, s))
        if noise_amt > 0:                                    # texture(noise(...), veins=True)
            vein = np.exp(-(np.abs(np.sin(np.pi * (q * 4 + 0.7 * nz))) / 0.16) ** 2)
            vein *= ss(0.08, 0.35, s) * (1 - ss(0.7, 0.98, s))
            shade = shade * (1 - noise_amt * (0.17 * vein - 0.22 * (nz - 0.5)))
        col = col * shade[:, None] + rib[:, None]
        if glow_amt > 0:                                     # glow(): light through thin edges and tips
            rim = np.exp(np.maximum(dist, -80) / 7) + 0.6 * ss(0.75, 1.0, s)
            col = col + (glow_amt * 0.2 * rim)[:, None] * pal[2]
        return col

    def paint_layer(self, C, A, f, pal, fill, stroke, nz, noise_amt, glow_amt, shadow=None):
        """Composite the candidate petals bottom to top: fill, stroke, overlap shadows.
        Colour is only worked out for the pixels a petal actually covers."""
        for j in range(len(f)):
            dist, s, q, vis = f[j]
            inside = np.clip(0.5 - dist / 1.4, 0, 1) * vis
            ff = np.clip((fill * 1.6 - 0.3 - s) / 0.3, 0, 1) if fill < 1 else 1.0
            a = inside * ff
            m = np.nonzero(a > 0.003)[0] if fill > 0 else []
            if len(m):
                above = [np.exp(-np.maximum(f[h][0][m], 0) / 20) * f[h][3][m] for h in range(j + 1, len(f))]
                occl = 1 - 0.45 * (np.maximum.reduce(above) if above else 0 * m)
                if shadow is not None:
                    occl = occl * shadow[m]
                col = self.petal_colour(pal, s[m], q[m], dist[m], nz[m], noise_amt, glow_amt) * occl[:, None]
                am = a[m]
                C[m] = C[m] * (1 - am)[:, None] + col * am[:, None]
                A[m] = A[m] * (1 - am) + am
            if stroke > 0 and fill < 1:
                sa = np.clip(1.3 - np.abs(dist) / 2.2, 0, 1) * vis * stroke * (1 - 0.92 * ff)
                C *= (1 - sa)[:, None]
                C += STROKE * sa[:, None]
                A += sa * (1 - A)

    def flower(self, s, rot, scale):
        """Render the flower: only the pixels inside the disc it can reach, as flat arrays."""
        gx, gy = self.fx, self.fy
        X = (gx * math.cos(rot) + gy * math.sin(rot)) / scale
        Y = (-gx * math.sin(rot) + gy * math.cos(rot)) / scale
        r, th = np.hypot(X, Y), np.arctan2(Y, X)
        C = np.zeros((len(r), 3), np.float32)
        A = np.zeros(len(r), np.float32)
        fill, noise_amt, glow_amt = self.amt("fill", s, 0.9), self.amt("noise", s, 0.9), self.amt("glow", s, 0.9)
        nz = self.noise[np.clip((Y / 2 + 320).astype(np.int32), 0, 639), np.clip((X / 2 + 320).astype(np.int32), 0, 639)]
        t = max(0.0, self.since("animate", s))
        live = self.amt("animate", s, 1.0)
        flutter = [(1 + 0.03 * live * np.sin(1.8 * t + np.arange(12) * 1.3 + k)).astype(np.float32) for k in (0, 2)]
        # outer layer: one petal from draw(petal), the other eleven stamped by the loop
        g1 = self.grow("loop1", s)
        g1[0] = max(g1[0], self.amt("petal", s, 0.5))
        g2 = self.grow("loop2", s)
        shadow, f2, inner = None, None, self.inner
        if g2.max() > 0:                                     # the inner layer only reaches this far
            f2 = self.layer(r[inner], th[inner], -np.pi / 2 + INNER_TURN, PETAL_LEN * INNER_SCALE, INNER_W, g2,
                            self.jitter[1], self.lengths[1] * flutter[1])
            near = np.maximum.reduce([np.exp(-np.maximum(f[0], 0) / 22) * f[3] for f in f2])
            shadow = np.ones(len(r), np.float32)
            shadow[inner] = 1 - 0.45 * near
        if g1.max() > 0:
            f1 = self.layer(r, th, -np.pi / 2, PETAL_LEN, PETAL_W, g1, self.jitter[0], self.lengths[0] * flutter[0])
            self.paint_layer(C, A, f1, OUTER, fill, 1.0, nz, noise_amt, glow_amt, shadow)
        if f2 is not None:
            Ci, Ai = C[inner], A[inner]
            self.paint_layer(Ci, Ai, f2, INNER, 1.0, 0.0, nz[inner], noise_amt, glow_amt)
            C[inner], A[inner] = Ci, Ai
        # the core: dot, then circle, then a seed disc that shades the petals around it
        seeds = self.amt("seeds", s, 0.5)
        if seeds > 0:
            C *= (1 - 0.55 * seeds * np.exp(-np.maximum(r - CORE_R, 0) / 14))[:, None]
            k = np.clip(r / CORE_R, 0, 1)[:, None]
            disc = np.array([0.14, 0.06, 0.03], np.float32) + np.array([0.42, 0.24, 0.05], np.float32) * k ** 1.5
            a = np.clip(CORE_R * (0.3 + 0.7 * seeds) - r + 0.5, 0, 1) * seeds
            C *= (1 - a)[:, None]
            C += disc * a[:, None]
            A += a * (1 - A)
        lines = self.amt("circle", s, 0.35) * (1 - seeds)
        dot = self.amt("dot", s, 0.25) * (1 - seeds)
        for a, col in ((np.clip(1 - np.abs(r - CORE_R) / 1.7, 0, 1) * lines, STROKE),
                       (np.clip(6.5 - r, 0, 1) * dot, np.array([1, 1, 1], np.float32))):
            if a.max() > 0:
                C *= (1 - a)[:, None]
                C += col * a[:, None]
                A += a * (1 - A)
        # scatter the disc of pixels back into the square image
        rgba = np.zeros((self.n * self.n, 4), np.uint8)
        rgb = (C / np.maximum(A, 1e-4)[:, None] + self.grain) * 255
        rgba[self.active, :3] = np.clip(rgb, 0, 255)
        rgba[self.active, 3] = A * 255
        surf = pygame.image.frombuffer(rgba.tobytes(), (self.n, self.n), "RGBA")
        return pygame.transform.smoothscale(surf, (round(BOX * self.u),) * 2)

    # ------------------------------------------------------------ overlays in the output panel
    def draw_aids(self, s):
        """Crosshair from center(), the bezier's control handles, seeds, chips."""
        cv, u = self.canvas, self.u
        cx, cy = self.P(CX, CY)
        a = self.amt("center", s, 0.3) * (1 - self.amt("fill", s, 0.8))
        if a > 0:
            p = self.R(PANEL)
            col = (int(70 * a), int(110 * a), int(140 * a))
            for x in range(p.x + 10, p.right - 10, round(18 * u)):
                pygame.draw.line(cv, col, (x, cy), (x + round(8 * u), cy))
            for y in range(p.y + 10, p.bottom - 10, round(18 * u)):
                pygame.draw.line(cv, col, (cx, y), (cx, y + round(8 * u)))
        a = self.amt("bezier", s, 0.4) * (1 - self.amt("loop1", s, 0.8))
        if a > 0:                                            # the petal's outline and its handles
            L, W = PETAL_LEN * u, PETAL_W * PETAL_LEN * u
            col = (int(255 * a), int(190 * a), int(110 * a))
            for side in (-1, 1):
                pts = [(cx + side * W * PROF_NORM * t ** PROF_A * (1 - t) ** PROF_B, cy - t * L)
                       for t in np.linspace(0, 1, 40)]
                for i in range(0, 39, 2):
                    pygame.draw.aaline(cv, col, pts[i], pts[i + 1])
                h1, h2 = (cx + side * W * 1.25, cy - 0.28 * L), (cx + side * W * 0.95, cy - 0.86 * L)
                pygame.draw.line(cv, col, (cx, cy), h1)
                pygame.draw.line(cv, col, h2, (cx, cy - L))
                for h in (h1, h2):
                    pygame.draw.rect(cv, col, (h[0] - 5 * u, h[1] - 5 * u, 10 * u, 10 * u), 2)
            for h in ((cx, cy), (cx, cy - L)):
                pygame.draw.circle(cv, col, h, 6 * u, 2)

    def draw_seeds(self, s, rot, scale):
        t = self.since("seeds", s)
        if t < 0:
            return 0
        shown = int(min(N_SEEDS, N_SEEDS * min(1.0, t / 1.2) ** 1.4))
        cx, cy = self.P(CX, CY)
        for k in range(shown):
            ang, rad = k * GOLDEN + rot, 3.85 * math.sqrt(k + 0.5) * scale * self.u
            spr = self.seed_sprites[k]
            self.canvas.blit(spr, spr.get_rect(center=(cx + rad * math.cos(ang), cy + rad * math.sin(ang))))
        return shown

    def draw_pollen(self, s):
        spawn, fall = self.since("spawn", s), self.since("fall", s)
        if spawn < 0:
            return 0
        p, panel = self.pollen, self.R(PANEL)
        top, h = PANEL[1], PANEL[3]
        dt = np.maximum(fall, 0)
        drop = p["v"] * (dt - 0.6 * (1 - np.exp(-dt / 0.6)))     # eases into its fall
        y = top + (p["y"] - top + drop) % h
        x = p["x"] + p["sway"] * np.sin(0.9 * s * p["f"] + p["ph"]) * min(1, dt)
        a = np.clip((spawn - p["pop"]) / 0.3, 0, 1) * ss(0, 40, y - top) * ss(0, 40, top + h - y)
        self.canvas.set_clip(panel)
        for i in np.nonzero(a > 0.02)[0]:
            spr = self.pollen_sprites[p["kind"][i]]
            spr.set_alpha(int(255 * a[i] * p["f"][i]))
            X, Y = self.P(x[i], y[i])
            self.canvas.blit(spr, spr.get_rect(center=(X, Y)), special_flags=pygame.BLEND_ADD)
        self.canvas.set_clip(None)
        return int((a > 0.02).sum())

    def chip(self, s, seeds, pollen):
        """What the last run line is doing right now, with a live counter."""
        done = [(i, n, t) for i, n, t in self.runs if t <= s]
        if not done:
            return
        line, name, t0 = done[-1]
        dt = s - t0
        text = {"canvas": "canvas 1024 x 1024", "center": "c = (512, 512)", "dot": "dot  (512, 512)  r=6",
                "circle": "circle  r=64", "bezier": "bezier  4 control points", "petal": "draw  1 petal",
                "fill": "fill  #ff5d8f -> #ffd6a5", "inner": "inner  x0.62  +15\u00b0",
                "seeds": f"seeds  n = {seeds:3d} / 233  @ 137.5\u00b0", "noise": "noise  4 octaves + veins",
                "glow": "glow  r=48  bloom 0.9", "spawn": f"particles  {pollen} alive",
                "fall": f"gravity 0.3  {pollen} falling",
                "animate": f"animate  frame {int(dt * 60):04d}"}.get(name, "")
        if name in ("loop1", "loop2"):
            i = min(11, int(dt / LOOP_STEP))
            text = f"for i in range(12)   i = {i:2d}   rotate {i * 30:3d}\u00b0"
        a = float(ss(0, 0.2, dt))
        x, y = self.P(PANEL[0] + 26, PANEL[1] + 22)
        pygame.draw.polygon(self.canvas, RUN_GREEN, [(x, y + 5 * self.u), (x, y + 21 * self.u), (x + 13 * self.u, y + 13 * self.u)])
        surf = self.small_font.render(text, True, (200, 210, 235))
        surf.set_alpha(int(255 * a))
        self.canvas.blit(surf, (x + 24 * self.u, y))
        if name in ("loop1", "loop2"):                       # the loop as 12 cells filling up
            for k in range(12):
                on = float(np.clip((dt - k * LOOP_STEP) / 0.1, 0, 1))
                col = [int(40 + (c - 40) * on) for c in RUN_GREEN]
                pygame.draw.rect(self.canvas, col, (x + (24 + 26 * k) * self.u, y + 36 * self.u, 20 * self.u, 8 * self.u),
                                 border_radius=3)
        if name == "fill":
            for k, c in enumerate(((255, 93, 143), (255, 214, 165))):
                pygame.draw.rect(self.canvas, c, (x + (24 + 30 * k) * self.u, y + 38 * self.u, 22 * self.u, 22 * self.u),
                                 border_radius=4)
        label = self.small_font.render("out  1024\u00d71024", True, (70, 78, 104))
        self.canvas.blit(label, label.get_rect(topright=self.P(PANEL[0] + PANEL[2] - 26, PANEL[1] + 22)))
        # toast: the run itself
        if dt < 1.6:
            ms = 1.2 + (line * 7919 % 23) / 10
            toast = self.small_font.render(f"ran ln {line + 1}  {ms:.1f} ms", True, RUN_GREEN)
            toast.set_alpha(int(255 * float(ss(0, 0.1, dt) * (1 - ss(1.1, 1.6, dt)))))
            self.canvas.blit(toast, toast.get_rect(bottomright=self.P(PANEL[0] + PANEL[2] - 26, PANEL[1] + PANEL[3] - 20)))

    def run_flash(self, s):
        """A scan line sweeps the canvas and its border flashes green after every run."""
        done = [t for _, _, t in self.runs if t <= s]
        if not done:
            return 0.0
        dt = s - done[-1]
        p = self.R(PANEL)
        if dt < 0.45:                                        # a soft band with a bright leading edge
            k = 1 - dt / 0.45
            band = self.scan.copy()
            band.fill((int(255 * k * 0.45),) * 3, special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.set_clip(p)
            self.canvas.blit(band, (p.x + 2, p.y + dt / 0.45 * (p.h + band.get_height()) - band.get_height()),
                             special_flags=pygame.BLEND_ADD)
            self.canvas.set_clip(None)
        f = math.exp(-dt * 4)
        if f > 0.02:
            col = [int(34 + (c - 34) * f) for c in RUN_GREEN]
            pygame.draw.rect(self.canvas, col, p, 2, border_radius=round(18 * self.u))
        return f

    # ------------------------------------------------------------ the editor
    def glyph(self, ch, col):
        key = (ch, col)
        if key not in self.glyphs:
            self.glyphs[key] = self.code_font.render(ch, True, col)
        return self.glyphs[key]

    def draw_editor(self, s, flash):
        cv, u = self.canvas, self.u
        e = self.R(EDITOR)
        top, lh, vis = e.y + round(54 * u), round(40 * u), 9
        x0 = e.x + round(96 * u)
        cur = max([i for i, t in enumerate(self.line_start) if t <= s], default=0)
        typed = [int(np.searchsorted(k, s, "right")) for k in self.key_times]
        # scroll so the current line stays in view, easing one line at a time
        target = lambda i: min(max(0, i - (vis - 3)), len(SCRIPT) - vis)  # noqa: E731
        scroll = target(cur - 1) + (target(cur) - target(cur - 1)) * float(ss(0, 0.25, s - self.line_start[cur]))
        # run button: lit right after a run
        bx, by = e.right - round(110 * u), e.y + round(9 * u)
        btn = pygame.Rect(bx, by, round(92 * u), round(28 * u))
        pygame.draw.rect(cv, [int(26 + (c - 26) * flash * 0.8) for c in RUN_GREEN], btn, border_radius=round(8 * u))
        tri = [(bx + 14 * u, by + 7 * u), (bx + 14 * u, by + 21 * u), (bx + 26 * u, by + 14 * u)]
        pygame.draw.polygon(cv, (230, 255, 235) if flash > 0.3 else RUN_GREEN, tri)
        lbl = self.small_font.render("run", True, (230, 255, 235) if flash > 0.3 else (150, 200, 170))
        cv.blit(lbl, (bx + 34 * u, by + 1 * u))
        clip = pygame.Rect(e.x + 1, top - round(8 * u), e.w - 2, vis * lh + round(8 * u))
        cv.set_clip(clip)
        ran = {i: t for i, _, t in self.runs}
        for i in range(int(scroll), min(len(SCRIPT), int(scroll) + vis + 1)):
            if self.line_start[i] > s:
                break
            y = top + (i - scroll) * lh
            if i == cur:
                band = pygame.Surface((e.w - 2, lh), pygame.SRCALPHA)
                band.fill((40, 46, 72, 150))
                cv.blit(band, (e.x + 1, y - round(4 * u)))
            if i in ran and ran[i] <= s:                      # green tint right after it runs, then a dot
                f = math.exp(-(s - ran[i]) * 3)
                if f > 0.02:
                    band = pygame.Surface((e.w - 2, lh), pygame.SRCALPHA)
                    band.fill((*RUN_GREEN, int(60 * f)))
                    cv.blit(band, (e.x + 1, y - round(4 * u)))
                pygame.draw.circle(cv, RUN_GREEN, (e.x + round(16 * u), y + lh // 2 - round(4 * u)), round(4 * u))
            num = self.code_font.render(str(i + 1), True, (192, 202, 245) if i == cur else (62, 70, 100))
            cv.blit(num, num.get_rect(topright=(e.x + round(66 * u), y)))
            line, cols = SCRIPT[i], self.line_colours[i]
            for j in range(typed[i]):
                if line[j] != " ":
                    cv.blit(self.glyph(line[j], cols[j]), (x0 + j * self.cw, y))
            if i in ran and line.startswith("    draw") and ran[i] <= s:   # loop badge with a live counter
                k = min(12, int((s - ran[i]) / LOOP_STEP) + 1)
                badge = self.small_font.render(f"\u00d7{k}", True, RUN_GREEN)
                cv.blit(badge, (x0 + (len(line) + 2) * self.cw, y + round(4 * u)))
        # the caret: solid while typing, blinking when idle
        last = self.all_keys[np.searchsorted(self.all_keys, s, "right") - 1] if s >= self.all_keys[0] else 0
        idle = s - last
        if idle < 0.45 or (idle - 0.45) % 1.0 < 0.5:
            cx = x0 + typed[cur] * self.cw
            cy = top + (cur - scroll) * lh
            glow = pygame.Surface((round(14 * u), lh), pygame.SRCALPHA)
            glow.fill((120, 200, 255, 40))
            cv.blit(glow, (cx - round(5 * u), cy - round(4 * u)))
            pygame.draw.rect(cv, (220, 240, 255), (cx, cy - round(2 * u), max(2, round(3 * u)), lh - round(4 * u)))
        cv.set_clip(None)
        status = self.small_font.render(f"Ln {cur + 1}, Col {typed[cur] + 1}    python    UTF-8", True, (90, 98, 130))
        cv.blit(status, (e.x + round(24 * u), e.bottom - round(30 * u)))
        n_runs = sum(1 for _, _, t in self.runs if t <= s)
        right = self.small_font.render(f"{n_runs} runs", True, RUN_GREEN if n_runs else (90, 98, 130))
        cv.blit(right, right.get_rect(bottomright=(e.right - round(24 * u), e.bottom - round(6 * u))))
        return cur, typed[cur]

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        s = seconds
        self.canvas.blit(self.static, (0, 0))
        # animate(breathe=0.03, spin=5): turn and breathe once that line has run
        live, t = self.amt("animate", s, 1.5), max(0.0, self.since("animate", s))
        rot = math.radians(5) * live * t
        scale = 1 + 0.03 * live * math.sin(TAU * t / 3.4)
        # canvas grid from size(), and a warm halo from glow()
        p = self.R(PANEL)
        grid = self.amt("canvas", s, 0.5) * (1 - 0.6 * self.amt("glow", s))
        if grid > 0:
            step = round(40 * self.u)
            c = int(60 * grid)
            for gx in range(p.x + step, p.right - 4, step):
                for gy in range(p.y + step, p.bottom - 4, step):
                    self.canvas.set_at((gx, gy), (c, c + 6, c + 18))
        glow = self.amt("glow", s, 0.9)
        if glow > 0:
            self.halo.set_alpha(int(255 * glow * (0.8 + 0.2 * scale)))
            self.canvas.set_clip(p)
            self.canvas.blit(self.halo, self.halo.get_rect(center=self.P(CX, CY)), special_flags=pygame.BLEND_ADD)
            self.canvas.set_clip(None)
        self.draw_aids(s)
        flower = self.flower(s, rot, scale)
        self.canvas.blit(flower, flower.get_rect(center=self.P(CX, CY)))
        seeds = self.draw_seeds(s, rot, scale)
        pollen = self.draw_pollen(s)
        if glow > 0:
            self.draw_glow(int(75 * glow))
        self.draw_vignette(0.35)
        flash = self.run_flash(s)
        self.chip(s, seeds, pollen)
        cur, col = self.draw_editor(s, flash)
        petals = int((self.grow("loop1", s) > 0.5).sum() + (self.grow("loop2", s) > 0.5).sum())
        petals = max(petals, int(self.amt("petal", s) > 0.5))
        self.draw_text(s, hud=[f"ln {cur + 1:02d}/30  col {col + 1:02d}", f"{petals} petals  {seeds} seeds"])
        return self.canvas


if __name__ == "__main__":
    run(LiveCoding, "day31_live_coding", "A 30-line drawing script typed live; each finished line runs and grows a flower")
