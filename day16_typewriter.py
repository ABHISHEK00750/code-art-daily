"""Day 16: a short poem, typed on cream paper by a typewriter you never see.

A macro shot, close and a little angled. Every key leaves its own imperfect print: a slight
offset and twist, more or less ink, a ghost of a double strike now and then, the ribbon's weave
showing through, and wet ink that creeps into the paper fibres over the next second. The paper
is noise and fibres under a warm desk lamp; the camera rides along with the typing point and
the depth of field is computed per pixel from the real distance to the page. When the last
key lands, the sheet is released and the camera pulls back to read the whole poem.

Every pixel is a ray hitting the plane of the paper, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day16_typewriter.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, box_blur, mix, normalize, run, smoothstep, to_surface

POEM = ("some mornings ask for nothing",
        "but a window and a cup of tea,",
        "the slow arithmetic of light",
        "adding gold to the floor.",
        "i keep forgetting this is enough:",
        "the kettle, a coat on the hook,",
        "the day unwritten, and all mine.")
KEYS = sum(len(line) for line in POEM)

SEED = 16
RES = 0.5                       # internal render scale
CELL, LINE_H = 64, 140          # typewriter pitch and double line spacing, in paper pixels
PAPER_W, PAPER_H = 3000, 3880   # a letter-size sheet
TOP = 560                       # top of the first line of type
LEFT = (PAPER_W - CELL * max(map(len, POEM))) // 2
PAD = 48                        # ink can spill this far outside its cell
TYPE_START, TYPE_END = 0.9, 19.4
RETURN = 0.62                   # carriage return pause between lines
BLEED_TIME = 0.9                # wet ink keeps creeping into the fibres this long
RELEASE, PULL = (19.7, 20.7), (19.9, 24.9)
PAPER = np.array([238, 228, 206], np.float32) / 255
INK_DRY = np.array([34, 30, 36], np.float32) / 255
INK_WET = np.array([18, 20, 40], np.float32) / 255
LAMP = np.array([1.08, 0.94, 0.76], np.float32)


def noise(rng, shape, cell):
    """Smooth value noise: a coarse random grid, smooth-scaled up."""
    h, w = shape
    small = rng.random((max(2, h // cell), max(2, w // cell))).astype(np.float32)
    surf = pygame.transform.smoothscale(to_surface(np.repeat(small[..., None] * 255, 3, 2)), (w, h))
    return pygame.surfarray.array_red(surf).T.astype(np.float32) / 255


def bilinear(img, x, y):
    """Sample a 2-D array at float pixel coordinates, clamped at the edges."""
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    fx, fy = x - x0, y - y0
    flat, i = img.ravel(), y0 * w + x0
    top = flat[i] * (1 - fx) + flat[i + 1] * fx
    bottom = flat[i + w] * (1 - fx) + flat[i + w + 1] * fx
    return top * (1 - fy) + bottom * fy


def pyramid(img, levels):
    """Mip levels (each half the size) so the pull-back does not shimmer."""
    out = [img]
    for _ in range(levels):
        a = out[-1][:out[-1].shape[0] // 2 * 2, :out[-1].shape[1] // 2 * 2]
        out.append(0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]))
    return out


def trilinear(levels, x, y, level):
    """Sample a pyramid at a fractional level (x, y in level-0 pixels)."""
    level = min(max(level, 0.0), len(levels) - 1.0)
    lo = int(level)
    a = bilinear(levels[lo], x / 2 ** lo, y / 2 ** lo)
    if lo == len(levels) - 1 or level == lo:
        return a
    return mix(a, bilinear(levels[lo + 1], x / 2 ** (lo + 1), y / 2 ** (lo + 1)), level - lo)


class Typewriter(Scene):
    TITLE = f"a typewriter poem · {KEYS} keystrokes, none of them perfect"
    DAY = 16
    LINES = ()                  # the poem is the text today
    BACKGROUND = (20, 14, 10)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self.focal = 1.2 * self.iw
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        self.px, self.py = px - self.iw / 2, py - self.ih / 2
        self.screen_y = py / self.ih
        self.grain = (rng.random((self.ih, self.iw)).astype(np.float32) - 0.5) * 7
        self._make_paper(rng)
        self._schedule(rng)
        self._type_all(rng)

    # ------------------------------------------------------------ the page
    def _make_paper(self, rng):
        """Paper at half resolution: cloudy pulp, a soft tooth, light and dark fibres."""
        h, w = PAPER_H // 2, PAPER_W // 2
        pulp = 0.6 * noise(rng, (h, w), 90) + 0.4 * noise(rng, (h, w), 14)
        tooth = noise(rng, (h, w), 3)
        fibres = pygame.Surface((w, h))
        fibres.fill((128, 128, 128))
        for _ in range(9000):
            x, y, a = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, math.pi)
            n, tone = rng.uniform(6, 26), int(rng.choice((112, 150)))
            pts = [(x + math.cos(a + 0.4 * math.sin(s)) * s, y + math.sin(a + 0.4 * math.sin(s)) * s)
                   for s in np.linspace(0, n, 5)]
            pygame.draw.aalines(fibres, (tone,) * 3, False, pts)
        fib = pygame.surfarray.array_red(fibres).T.astype(np.float32) / 255 - 0.5
        # bump shading: the tooth's slope facing the lamp (upper left) is a touch brighter
        relief = (np.roll(tooth, 1, 1) - tooth) + (np.roll(tooth, 1, 0) - tooth)
        lum = 0.93 + 0.05 * pulp + 0.35 * relief + 0.16 * fib
        self.paper = pyramid(lum.astype(np.float32), 3)
        self.fibre = fib                       # reused for ink bleeding along the fibres
        wood = noise(rng, (512, 512), 6)
        streak = noise(rng, (512, 512), 2)
        self.wood = (0.55 + 0.3 * np.sin(wood * 40) * 0.5 + 0.25 * streak).astype(np.float32)

    # ------------------------------------------------------------ the typist
    def _schedule(self, rng):
        """Strike times: a human rhythm (gamma intervals), slower after spaces and punctuation."""
        self.cells, gaps = [], []
        prev = " "
        for line, text in enumerate(POEM):
            for col, ch in enumerate(text):
                gap = rng.gamma(5, 0.2) * (1.5 if ch == " " else 1.0) * (2.4 if prev in ",.:" else 1.0)
                self.cells.append((line, col, ch))
                gaps.append(gap)
                prev = ch
        gaps = np.array(gaps)
        scale = (TYPE_END - TYPE_START - RETURN * (len(POEM) - 1)) / gaps.sum()
        times, t, i = [], TYPE_START, 0
        for line, text in enumerate(POEM):
            for _ in text:
                t += gaps[i] * scale
                times.append(t)
                i += 1
            t += RETURN
        self.times = np.array(times)
        self.line_end = {sum(map(len, POEM[:k + 1])) - 1 for k in range(len(POEM) - 1)}

    def cursor(self, t):
        """Typing point (paper pixels) at time t: carriage steps and returns included."""
        n = int(np.searchsorted(self.times, t, "right"))
        if n == 0:
            return LEFT, TOP + 0.62 * LINE_H
        line, col, _ = self.cells[n - 1]
        age = t - self.times[n - 1]
        x, y = col + float(smoothstep(0, 0.035, age)), float(line)
        if n - 1 in self.line_end:            # ding: carriage back, paper up one line
            x = mix(col + 1.0, 0.0, float(smoothstep(0.08, 0.5, age)))
            y += float(smoothstep(0.08, 0.32, age))
        return LEFT + x * CELL, TOP + (y + 0.62) * LINE_H

    # ------------------------------------------------------------ the keystrokes
    def _type_all(self, rng):
        """Stamp every glyph once, each a little wrong, and remember which key owns each pixel."""
        rh, rw = len(POEM) * LINE_H + 2 * PAD, CELL * max(map(len, POEM)) + 2 * PAD
        self.ox, self.oy = LEFT - PAD, TOP - PAD
        core = np.zeros((rh, rw), np.float32)
        claim = np.zeros((rh, rw), np.float32)
        owner = np.full((rh, rw), len(self.cells), np.int32)
        font = pygame.font.Font(pygame.font.match_font("couriernew", bold=True)
                                or pygame.font.match_font("consolas,monospace", bold=True), 106)
        yy, xx = np.mgrid[0:rh, 0:rw]
        weave = 0.8 + 0.1 * np.sin((xx + yy) * 1.3) * np.sin((xx - yy) * 1.3) + 0.1 * rng.random((rh, rw))
        for i, (line, col, ch) in enumerate(self.cells):
            if ch == " ":
                continue
            glyph = pygame.transform.rotozoom(font.render(ch, True, (255, 255, 255)), rng.normal(0, 1.1), 1.0)
            a = pygame.surfarray.array_alpha(glyph).T.astype(np.float32) / 255
            gh, gw = a.shape
            # uneven typebar hit: one edge of the letter takes more ink than the other
            a *= 1 + rng.normal(0, 0.28) * np.linspace(-1, 1, gh)[:, None]
            a *= rng.uniform(0.62, 1.0)
            if rng.random() < 0.07:            # the key bounced: a faint second strike
                a = np.maximum(a, 0.35 * np.roll(a, int(rng.integers(2, 5)), 1))
            x = PAD + col * CELL + (CELL - glyph.get_width()) // 2 + int(rng.normal(0, 1.4))
            y = PAD + line * LINE_H + (LINE_H - gh) // 2 + int(rng.normal(0, 2.0))
            box = (slice(y, y + gh), slice(x, x + gw))
            core[box] = np.maximum(core[box], np.clip(a, 0, 1))
            reach = box_blur(box_blur(a, 6, 0), 6, 1) + 0.01 * (a > 0)
            win = reach > claim[box]
            claim[box][win], owner[box][win] = reach[win], i
        # rough edges: the ribbon's weave and paper fibres eat into every stroke
        grit = noise(rng, (rh, rw), 2)
        core = smoothstep(0.18 + 0.3 * grit, 0.62 + 0.3 * grit, core * weave) * (0.82 + 0.18 * weave)
        fib = self.fibre[self.oy // 2:(self.oy + rh) // 2 + 1, self.ox // 2:(self.ox + rw) // 2 + 1]
        fib = np.repeat(np.repeat(fib, 2, 0), 2, 1)[:rh, :rw]
        bleed = box_blur(box_blur(core, 3, 0), 3, 1) * np.clip(0.45 + 2.2 * fib, 0, 1) * 0.5
        self.core, self.bleed, self.owner = core, bleed.astype(np.float32), owner
        self.ink = pyramid(np.clip(core + bleed * (1 - core), 0, 1).astype(np.float32), 3)
        self.dry_at = self.times[-1] + BLEED_TIME

    # ------------------------------------------------------------ camera
    def camera(self, t):
        """Lens position: macro on the typing point, then a slow pull-back to the whole page."""
        lag = np.arange(48) * 0.015
        w = np.exp(-lag / 0.2)
        pts = np.array([self.cursor(t - d) for d in lag])
        cu, cv = (pts * w[:, None]).sum(0) / w.sum()
        p = float(smoothstep(*PULL, t))
        intro = float(smoothstep(0.0, 1.4, t))
        target = np.array([float(mix(cu + 0.6 * CELL, LEFT + CELL * 16.5, p)),
                           float(mix(cv - 0.9 * LINE_H, TOP + 3.6 * LINE_H, p)), 0.0])
        near = self.focal * 1.05 * (1.35 - 0.35 * intro)
        dist = near * (self.focal * 4.7 / near) ** p * (1 + 0.04 * float(smoothstep(23.5, 25.0, t)))
        tilt = math.radians(mix(32, 16, p) + 2 * math.sin(t * 0.3))
        yaw, roll = math.radians(mix(-12, -4, p)), math.radians(mix(5, 1.5, p))
        back = np.array([math.sin(tilt) * math.sin(yaw), math.sin(tilt) * math.cos(yaw), math.cos(tilt)])
        fwd = -back
        right = normalize(np.cross(np.array([0.0, -1.0, 0.0]), fwd))
        up = np.cross(fwd, right)
        right, up = right * math.cos(roll) + up * math.sin(roll), up * math.cos(roll) - right * math.sin(roll)
        # tiny jolt as each key lands
        n = int(np.searchsorted(self.times, t, "right"))
        if n and t < self.dry_at:
            k = math.exp(-(t - self.times[n - 1]) / 0.035)
            target[1] += 1.6 * k
        return target + back * dist, fwd, right, up, dist, p, intro

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        t = seconds
        eye, fwd, right, up, dist, p, intro = self.camera(t)
        # one ray per pixel, intersected with the paper plane z = 0
        d = [fwd[i] * self.focal + right[i] * self.px - up[i] * self.py for i in range(3)]
        s = -eye[2] / d[2]
        u, v = eye[0] + s * d[0], eye[1] + s * d[1]
        depth = s * self.focal                       # distance along the view axis
        level = math.log2(max(1e-3, dist / self.focal / RES * 0.5))

        lum = trilinear(self.paper, u / 2, v / 2, level - 1)
        ix, iy = u - self.ox, v - self.oy
        if t < self.dry_at:
            # still typing: show only keys already struck, bleed grows as the ink soaks in
            gx = np.clip(ix.astype(np.int32), 0, self.owner.shape[1] - 1)
            gy = np.clip(iy.astype(np.int32), 0, self.owner.shape[0] - 1)
            when = np.append(self.times, np.inf)[self.owner[gy, gx]]
            age = (t - when).astype(np.float32)
            core = bilinear(self.core, ix, iy) * (age >= 0)
            bleed = bilinear(self.bleed, ix, iy) * smoothstep(0, BLEED_TIME, age)
            ink = np.clip(core + bleed * (1 - core), 0, 1)
            wet = 1 - smoothstep(0.0, 1.6, age)
            ink_rgb = mix(INK_DRY, INK_WET, wet)
        else:
            ink = trilinear(self.ink, ix, iy, level)
            ink_rgb = INK_DRY
        inside_text = (ix > -2) & (iy > -2) & (ix < self.core.shape[1] + 2) & (iy < self.core.shape[0] + 2)
        ink = np.where(inside_text, ink, 0)

        # the page curls away over the platen below the typing line, until the sheet is released
        release = float(smoothstep(*RELEASE, t))
        line_v = self.cursor(t)[1] + 0.45 * LINE_H
        curl = smoothstep(line_v + 0.2 * LINE_H, line_v + 1.9 * LINE_H, v) * (1 - release)
        bail = np.exp(-((v - line_v - 1.45 * LINE_H) / 9) ** 2) * (0.6 + 0.4 * np.sin(u * 0.004)) * (1 - release)

        # warm desk lamp up and to the left, falling off across the desk
        lamp = 0.34 + 0.9 * np.exp(-((u - 900) ** 2 + (v - 500) ** 2) / (2 * 2300.0 ** 2))
        page = PAPER * lum[..., None] * (1 - ink[..., None]) + ink_rgb * ink[..., None]
        page = page * (1 - 0.82 * curl[..., None]) + bail[..., None] * np.array([0.9, 0.8, 0.65])

        # the desk around the sheet: dark walnut with the paper's soft shadow on it
        edge = np.minimum(np.minimum(u, PAPER_W - u), np.minimum(v, PAPER_H - v))
        on_paper = np.clip(edge / np.maximum(depth / self.focal / RES, 1), 0, 1)
        if on_paper.min() < 1:
            grain = bilinear(self.wood, (v * 0.05) % 511, (u * 0.35 + v * 0.02) % 511)
            se = np.minimum(np.minimum(u - 50, PAPER_W + 40 - u), np.minimum(v - 70, PAPER_H + 60 - v))
            shadow = 1 - 0.7 * smoothstep(-160, 10, se)
            desk = np.array([0.30, 0.17, 0.10]) * (grain * shadow)[..., None]
            page = mix(desk, page, on_paper)
        rgb = page * lamp[..., None] * LAMP

        # darken the very top so the title reads, then a gentle film curve
        rgb *= (1 - 0.5 * (1 - smoothstep(0.0, 0.22, self.screen_y)))[..., None]
        rgb = 255 * np.clip(1.05 * rgb / (1 + 0.12 * rgb), 0, 1) + self.grain[..., None] * 0.6

        # depth of field from the circle of confusion: |z - focus| / z, wide open in macro
        focus = dist * (1 + 0.25 * (1 - intro))
        coc = np.abs(depth - focus) / depth * mix(5.5, 0.9, p)
        sharp = to_surface(rgb)
        blurred = []
        for div in (3, 9):
            small = pygame.transform.smoothscale(sharp, (self.iw // div, self.ih // div))
            blurred.append(pygame.surfarray.pixels3d(pygame.transform.smoothscale(small, (self.iw, self.ih)))
                           .swapaxes(0, 1).astype(np.float32))
        a1 = np.clip(coc, 0, 1)
        a2 = np.clip(coc - 1, 0, 1)
        img = mix(mix(np.clip(rgb, 0, 255), blurred[0], a1), blurred[1], a2)

        self.canvas.blit(to_surface(img, self.size), (0, 0))
        self.draw_glow(14)
        self.draw_vignette(0.6)
        n = int(np.searchsorted(self.times, t, "right"))
        line = self.cells[n - 1][0] + 1 if n else 1
        self.draw_text(seconds, hud=[f"keys {n:3d} / {KEYS}", f"line {line} of {len(POEM)}"])
        return self.canvas


if __name__ == "__main__":
    run(Typewriter, "day16_typewriter", "A short poem typed on cream paper by an unseen typewriter, in macro")
