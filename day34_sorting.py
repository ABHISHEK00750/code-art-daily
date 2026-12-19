"""Day 34: four sorting algorithms race to put a shuffled sunset back together.

A procedural painting (a mountain lake at sunset, a sailboat, reeds) is cut into 160 vertical
strips. Each strip remembers its index, and the strips are shuffled. The picture is then split
into four horizontal bands, and each band is fixed by a different algorithm: quicksort, merge
sort, heapsort and bubble sort, all starting from the same shuffle and played at the same
number of operations per second.

Every algorithm really runs, once, in __init__: it records each comparison and each swap (or
write) into a list, and that list is replayed by time. So any frame can be drawn on its own:
the band state is just "the array after k operations". The two strips being compared glow
cyan, swaps glow amber, and the counters under each name are the real counts. Bubble sort is
far too slow for a 25 s reel, so its playback speeds up and the multiplier is shown honestly.
When every band is sorted, the gaps close and the painting comes alive: the water shimmers,
the sun glitters on it and the layers drift past each other in slow parallax.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day34_sorting.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, mix, run, smoothstep, to_surface

SEED = 34
N, COL = 160, 8                     # strips, strip width in pixels
PW, PH = N * COL, 880               # the painting: 1280 x 880
BAND_H = PH // 4                    # four bands of 220 rows
HORIZON, MARGIN = 452, 72           # waterline; extra layer width for parallax
REVEAL, SHUFFLE, SPLIT = (0.15, 1.35), (1.45, 2.95), (2.6, 3.4)
RACE, BUBBLE_END, CLOSE = 3.6, 21.4, (21.7, 22.7)
CMP, SWAP, WRITE = 0, 1, 2
BANDS = (2, 3, 0, 1)                # which band of the picture each algorithm fixes
CYAN, AMBER, MINT = (90, 200, 255), (255, 170, 70), (120, 240, 190)


# ------------------------------------------------------------ the algorithms, recorded
def bubble_sort(a, ev):
    for end in range(len(a) - 1, 0, -1):
        swapped = False
        for i in range(end):
            ev.append((CMP, i, i + 1))
            if a[i] > a[i + 1]:
                a[i], a[i + 1] = a[i + 1], a[i]
                ev.append((SWAP, i, i + 1))
                swapped = True
        if not swapped:
            return


def quick_sort(a, ev, lo=0, hi=None):
    hi = len(a) - 1 if hi is None else hi
    if lo >= hi:
        return
    mid = (lo + hi) // 2                       # middle pivot, moved to the end (Lomuto)
    a[mid], a[hi] = a[hi], a[mid]
    ev.append((SWAP, mid, hi))
    store = lo
    for i in range(lo, hi):
        ev.append((CMP, i, hi))
        if a[i] < a[hi]:
            a[i], a[store] = a[store], a[i]
            ev.append((SWAP, i, store))
            store += 1
    a[store], a[hi] = a[hi], a[store]
    ev.append((SWAP, store, hi))
    quick_sort(a, ev, lo, store - 1)
    quick_sort(a, ev, store + 1, hi)


def merge_sort(a, ev, lo=0, hi=None):
    hi = len(a) if hi is None else hi
    if hi - lo < 2:
        return
    mid = (lo + hi) // 2
    merge_sort(a, ev, lo, mid)
    merge_sort(a, ev, mid, hi)
    left, right = a[lo:mid], a[mid:hi]         # the auxiliary copies
    i = j = 0
    for k in range(lo, hi):
        if i < len(left) and j < len(right):
            ev.append((CMP, lo + i, mid + j))
        if j >= len(right) or (i < len(left) and left[i] <= right[j]):
            a[k] = left[i]
            i += 1
        else:
            a[k] = right[j]
            j += 1
        ev.append((WRITE, k, a[k]))


def heap_sort(a, ev):
    def sift(root, end):
        while (child := 2 * root + 1) < end:
            if child + 1 < end:
                ev.append((CMP, child, child + 1))
                child += a[child + 1] > a[child]
            ev.append((CMP, root, child))
            if a[root] >= a[child]:
                return
            a[root], a[child] = a[child], a[root]
            ev.append((SWAP, root, child))
            root = child

    for start in range(len(a) // 2 - 1, -1, -1):
        sift(start, len(a))
    for end in range(len(a) - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        ev.append((SWAP, 0, end))
        sift(0, end)


class Recording:
    """One algorithm's run: the array after every operation, plus running counters."""

    def __init__(self, name, big_o, sorter, start):
        self.name, self.big_o = name, big_o
        ev = []
        sorter(list(start), ev)
        self.ops = np.array(ev, np.int32).reshape(-1, 3)
        self.states = np.empty((len(ev) + 1, N), np.int16)
        cur = np.array(start, np.int16)
        self.states[0] = cur
        for k, (kind, i, j) in enumerate(ev):
            if kind == SWAP:
                cur[i], cur[j] = cur[j], cur[i]
            elif kind == WRITE:
                cur[i] = j
            self.states[k + 1] = cur
        self.cmps = np.concatenate(([0], np.cumsum(self.ops[:, 0] == CMP)))
        self.moves = np.concatenate(([0], np.cumsum(self.ops[:, 0] != CMP)))
        self.moved_word = "writes" if sorter is merge_sort else "swaps"
        self.n = len(ev)


# ------------------------------------------------------------ the painting
def fbm1(rng, n, cell, octaves=5):
    """1-D fractal noise in 0..1 with smooth (cubic) interpolation."""
    x, total, amp, out = np.arange(n, dtype=np.float32), 0.0, 1.0, 0.0
    for _ in range(octaves):
        g = rng.random(int(n / cell) + 3).astype(np.float32)
        f, i = np.modf(x / cell)
        i = i.astype(int)
        f = f * f * (3 - 2 * f)
        out = out + amp * (g[i] * (1 - f) + g[i + 1] * f)
        total, amp, cell = total + amp, amp * 0.5, max(1.0, cell / 2)
    return out / total


def fbm2(rng, h, w, cx, cy, octaves=4):
    """2-D value noise in 0..1: coarse random grids, smooth-scaled up and summed."""
    out, total, amp = np.zeros((h, w), np.float32), 0.0, 1.0
    for _ in range(octaves):
        small = rng.random((max(2, int(h / cy)), max(2, int(w / cx)))).astype(np.float32)
        surf = pygame.transform.smoothscale(to_surface(np.repeat(small[..., None] * 255, 3, 2)), (w, h))
        out += amp * pygame.surfarray.array_red(surf).T / 255
        total, amp, cx, cy = total + amp, amp * 0.5, cx / 2, cy / 2
    return out / total


def gradient(v, stops):
    """Piecewise-linear colour ramp: v (any shape) -> (..., 3)."""
    keys = [s[0] for s in stops]
    return np.stack([np.interp(v, keys, [s[1][c] for s in stops]) for c in range(3)], -1).astype(np.float32)


class Painting:
    """A mountain lake at sunset, kept as layers so it can drift in parallax at the end."""

    def __init__(self, rng):
        ww = PW + 2 * MARGIN
        self.sun = np.array([PW * 0.62, HORIZON - 118.0])
        y, x = np.mgrid[0:HORIZON, 0:ww].astype(np.float32)
        x -= MARGIN
        v = y / HORIZON
        sky = gradient(v, [(0, (16, 20, 54)), (0.4, (62, 44, 104)), (0.72, (196, 92, 98)),
                           (0.9, (248, 156, 92)), (1, (255, 204, 140))])
        d = np.hypot(x - self.sun[0], (y - self.sun[1]) * 1.25)
        sky += (np.exp(-d / 70) * 0.9 + np.exp(-d / 320) * 0.45)[..., None] * np.float32((255, 170, 96))
        sky = mix(sky, np.float32((255, 244, 214)), smoothstep(34, 30, d))
        # streaky clouds, wider than the view so they can drift
        cw = ww + 600
        n = fbm2(rng, HORIZON, cw, 260, 22, 5)
        cv = (np.arange(HORIZON, dtype=np.float32) / HORIZON)[:, None]
        cov = smoothstep(0.5, 0.7, n) * smoothstep(0.04, 0.2, cv) * smoothstep(0.82, 0.55, cv)
        lit = gradient(np.broadcast_to(cv, n.shape), [(0, (70, 52, 100)), (0.35, (170, 86, 120)),
                                                      (0.7, (255, 140, 110)), (1, (255, 196, 140))])
        lit *= (0.7 + 0.5 * (1 - fbm2(rng, HORIZON, cw, 60, 10, 3)))[..., None]
        self.clouds = np.dstack([lit, (cov * 0.85)[..., None]]).astype(np.float32)
        self.sky = sky
        # far range: hazy, low in the valley where the sun sets
        xs = np.arange(ww, dtype=np.float32) - MARGIN
        valley = 1 - 0.75 * np.exp(-((xs - self.sun[0]) / 230) ** 2)
        far_top = HORIZON - 30 - 190 * fbm1(rng, ww, 300) ** 1.4 * valley
        far = mix(sky, np.float32((112, 66, 116)), 0.72)
        far *= (0.85 + 0.2 * fbm2(rng, HORIZON, ww, 40, 12, 3))[..., None]
        self.far = np.dstack([far, np.clip(y - far_top, 0, 1)[..., None]])
        # near ridge with a pine tree line and a warm rim of light along its edge
        near_top = HORIZON - 12 - 60 * fbm1(rng, ww, 420, 4)
        tx, th = rng.uniform(-MARGIN, PW + MARGIN, 420), rng.uniform(8, 34, 420)
        trees = np.max(th[:, None] * (1 - np.abs(xs - tx[:, None]) / (th[:, None] * 0.22)), 0)
        near_top -= np.clip(trees, 0, None)
        depth = y - near_top
        near = gradient(np.clip(depth / 60, 0, 1), [(0, (52, 30, 50)), (1, (22, 16, 30))])
        rim = smoothstep(4, 0, depth) * np.exp(-np.abs(xs - self.sun[0]) / 360)
        near += (rim * 150)[..., None] * np.float32((1, 0.55, 0.3))
        self.near = np.dstack([near, np.clip(depth, 0, 1)[..., None]])
        # water: perspective coordinates for the ripples
        yw, xw = np.mgrid[HORIZON:PH, 0:PW].astype(np.float32)
        self.dn = (yw - HORIZON) / (PH - HORIZON)
        self.z = 1 / (self.dn + 0.035)
        self.xw = (xw - PW / 2) / PW * self.z
        self.xpix, self.mirror = xw, 2 * HORIZON - 1 - yw
        self.deep = gradient(self.dn, [(0, (110, 66, 92)), (0.25, (44, 34, 70)), (1, (12, 14, 34))])
        self.path = np.exp(-((xw - self.sun[0]) / (14 + 230 * self.dn)) ** 2)
        # glitter: a perspective grid of cells, each holding one short dash with its own rhythm
        scale = 0.25 + 1.6 * self.dn                                     # pixels per grid unit
        gx, gy = (xw - self.sun[0]) / scale / 7, (yw - HORIZON) / scale / 2.2
        gx += np.modf(np.abs(np.sin(np.floor(gy) * 91.7) * 4375.85))[0]   # stagger the rows
        cell = np.floor(gx) * 12.9898 + np.floor(gy) * 78.233
        rand = np.modf(np.abs(np.sin(cell) * 43758.5453))[0]             # a hash per cell
        fx = np.modf(gx)[0] % 1 - 0.5 - (rand * 13.7 % 1 - 0.5) * 0.4               # jitter each dash
        fy = np.modf(gy)[0] % 1 - 0.5 - (rand * 5.3 % 1 - 0.5) * 0.5
        self.dash = np.exp(-(fx / 0.3) ** 2 - (fy / 0.11) ** 2) * self.path * (0.4 + rand)
        self.phase, self.speed = rand * 97 % TAU, 1.5 + 3 * (rand * 7.3 % 1)
        self.amp_y, self.amp_x = 1.5 + 16 * self.dn, 1 + 5 * self.dn
        self.fres = (0.78 - 0.42 * self.dn)[..., None]                    # more mirror near the horizon
        self.deep_mix = self.deep * (1 - self.fres)
        self.path_glow = (self.path * 40 * (1 - self.dn))[..., None]
        # the land pre-blended for the still camera, and the first row each layer touches
        a = self.near[..., 3:]
        land_a = a + self.far[..., 3:] * (1 - a)
        land = (self.near[..., :3] * a + self.far[..., :3] * self.far[..., 3:] * (1 - a)) / np.maximum(land_a, 1e-4)
        self.land = np.dstack([land, land_a])[:, MARGIN:MARGIN + PW]
        for name in ("sky", "clouds", "far", "near", "land", "z", "xw", "xpix", "mirror", "deep_mix", "fres",
                     "path", "dash", "phase", "speed", "amp_y", "amp_x", "path_glow", "dn"):
            setattr(self, name, np.ascontiguousarray(getattr(self, name), np.float32))
        self.rows = {name: int(np.argmax(getattr(self, name)[..., 3].max(1) > 0)) for name in ("clouds", "far", "near", "land")}
        self.boat = self._boat()
        self.reeds = self._reeds(rng)

    @staticmethod
    def _boat():
        s, w, h = 3, 120, 170
        surf = pygame.Surface((w * s, h * s), pygame.SRCALPHA)
        pts = lambda p: [(x * s, y * s) for x, y in p]                      # noqa: E731
        pygame.draw.polygon(surf, (232, 160, 124), pts([(58, 8), (58, 146), (14, 146)]))   # mainsail
        pygame.draw.polygon(surf, (250, 190, 140), pts([(62, 14), (62, 140), (104, 140)]))  # jib
        pygame.draw.line(surf, (30, 20, 28), (60 * s, 4 * s), (60 * s, 150 * s), 2 * s)    # mast
        pygame.draw.polygon(surf, (26, 18, 26), pts([(0, 150), (118, 150), (104, 166), (12, 166)]))
        return pygame.transform.smoothscale(surf, (w, h))

    @staticmethod
    def _reeds(rng):
        s, w, h = 2, 420, 300
        surf = pygame.Surface((w * s, h * s), pygame.SRCALPHA)
        for _ in range(46):
            x0, top, lean = rng.uniform(0, 300), rng.uniform(40, 240), rng.uniform(-50, 70)
            pts = [(x0 + lean * f * f, h - (h - top) * f) for f in np.linspace(0, 1, 12)]
            thick = rng.uniform(1.5, 3.5)
            poly = [(px * s - thick * s * (1 - i / 12), py * s) for i, (px, py) in enumerate(pts)]
            poly += [(px * s + thick * s * (1 - i / 12), py * s) for i, (px, py) in reversed(list(enumerate(pts)))]
            pygame.draw.polygon(surf, (8, 7, 13), poly)
        return pygame.transform.smoothscale(surf, (w, h))

    def render(self, seconds, drift, life):
        """The painting at this time. drift: parallax offset in px; life: 0..1 how alive it is."""
        def layer(img, shift):
            x0 = int(round(MARGIN + shift))
            return img[:, x0:x0 + PW]

        x0 = int(seconds * 6) % 600
        top = layer(self.sky, drift * 0.05).copy()
        clouds = self.clouds[:, x0 + MARGIN:x0 + MARGIN + PW]
        if drift == 0:                       # still camera: one pre-blended land layer
            stack = [("clouds", clouds), ("land", self.land)]
        else:
            stack = [("clouds", clouds), ("far", layer(self.far, drift * 0.3)), ("near", layer(self.near, drift * 0.6))]
        for name, img in stack:
            r0 = self.rows[name]                 # skip the rows this layer never covers
            a = img[r0:, :, 3:]
            top[r0:] += (img[r0:, :, :3] - top[r0:]) * a
        # water: reflect the scene above through moving ripples
        t, z, xw, f32 = seconds, self.z, self.xw, np.float32
        slope = (np.cos(z * f32(2.1) + xw * f32(0.7) + f32(t * 1.3)) * f32(0.5)
                 + np.cos(z * f32(3.7) - xw * f32(1.9) - f32(t * 1.9)) * f32(0.3)
                 + np.cos(z * f32(6.3) + xw * f32(4.1) + f32(t * 2.6)) * f32(0.2)) * f32(0.6 + 0.6 * life)
        sy = np.clip(self.mirror + slope * self.amp_y, 0, HORIZON - 1).astype(np.int32)
        sx = np.clip(self.xpix + slope * self.amp_x, 0, PW - 1).astype(np.int32)
        water = np.take(top.reshape(-1, 3), sy * PW + sx, axis=0) * self.fres + self.deep_mix
        # glitter: each dash flashes when its own clock peaks
        lo = 0.55 - 0.25 * life
        twinkle = np.clip((np.sin(self.phase + self.speed * f32(t)) - f32(lo)) / f32(1 - lo), 0, 1)
        glint = twinkle * twinkle * self.dash * f32(1.1 + 0.9 * life)
        water += glint[..., None] * f32((255, 214, 160)) + self.path_glow
        surf = to_surface(np.concatenate([top, water], 0))
        # boat (bobbing) and its wobbly reflection, then the reeds in front
        bob = math.sin(seconds * 1.3) * 2.5
        boat = pygame.transform.rotate(self.boat, math.sin(seconds * 1.1) * 1.6)
        bx = PW * 0.3 - drift * 0.9 + life * (seconds - CLOSE[0]) * 6
        rect = boat.get_rect(midbottom=(bx, HORIZON + 92 + bob))
        refl = pygame.transform.flip(pygame.transform.smoothscale(boat, (rect.w, int(rect.h * 0.8))), False, True)
        refl.fill((70, 60, 80, 110), special_flags=pygame.BLEND_RGBA_MULT)
        for row in range(0, refl.get_height(), 3):
            wob = math.sin(row * 0.3 + seconds * 3.0) * (1 + row * 0.04)
            surf.blit(refl, (rect.x + wob, rect.bottom - 4 + row), (0, row, rect.w, 3))
        surf.blit(boat, rect)
        surf.blit(self.reeds, (-60 - drift * 1.8, PH - 290))
        surf.blit(pygame.transform.flip(self.reeds, True, False), (PW - 300 - drift * 1.8, PH - 230))
        return surf


# ------------------------------------------------------------ the race
class Sorting(Scene):
    TITLE = "4 sorting algorithms race to fix one photo"
    DAY = 34
    LINES = ("every strip knows where it belongs",
             "some get there by thinking ahead",
             "some by trying every neighbour",
             "but they all get home")
    LINE_START = 4.0

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.shuffle = rng.permutation(N)                     # shuffle[pos] = strip id
        self.home = np.argsort(self.shuffle)                  # where each strip sits after shuffling
        self.algos = [Recording("quicksort", "O(n log n)", quick_sort, self.shuffle),
                      Recording("merge sort", "O(n log n)", merge_sort, self.shuffle),
                      Recording("heapsort", "O(n log n)", heap_sort, self.shuffle),
                      Recording("bubble sort", "O(n²)", bubble_sort, self.shuffle)]
        # one shared speed: the slowest fast algorithm finishes about 9 s into the race
        self.rate = max(a.n for a in self.algos[:3]) / 9.0
        self.ends = [RACE + a.n / self.rate for a in self.algos[:3]]
        # bubble sort plays at the same speed, then accelerates exponentially after t1
        self.t1, need = RACE + 3.0, self.algos[3].n / self.rate - 3.0
        span, lo, hi = BUBBLE_END - self.t1, 1e-4, 5.0
        for _ in range(60):                                   # solve (e^(a*span) - 1) / a = need
            self.accel = (lo + hi) / 2
            lo, hi = (self.accel, hi) if math.expm1(self.accel * span) / self.accel < need else (lo, self.accel)
        self.ends.append(BUBBLE_END)
        self.painting = Painting(rng)
        k = self.k
        self.x0 = (width - PW) // 2
        self.name_font = self.text.latin(round(24 * k), "seguisb.ttf")
        self.mono = pygame.font.Font(pygame.font.match_font("consolas"), round(16 * k))
        self.glows = {c: self._glow_bar(c) for c in (CYAN, AMBER)}
        self.bg = self._background()

    def _glow_bar(self, color):
        """A soft vertical light, a little wider than one strip, for additive blending."""
        x = np.abs(np.arange(COL + 24) - (COL + 23) / 2) / ((COL + 24) / 2)
        f = np.clip(1 - x, 0, 1) ** 2.6 * 0.6 + (x < COL / (COL + 24)) * 0.3
        return to_surface(np.repeat(f[None, :, None] * np.float32(color), BAND_H, 0))

    def _background(self):
        w, h = self.size
        y = np.linspace(0, 1, h // 8)[:, None]
        img = mix(np.float32((14, 15, 24)), np.float32((6, 7, 12)), y) * np.ones((1, w // 8, 1))
        bg = to_surface(img, self.size)
        for gx in range(0, w, 48):                            # faint editor grid
            for gy in range(0, h, 48):
                bg.fill((24, 26, 38), (gx, gy, 2, 2))
        return bg

    def progress(self, i, seconds):
        """How many recorded operations of algorithm i have played, and the speed multiplier."""
        t = seconds - RACE
        if i < 3 or seconds < self.t1:
            return min(self.algos[i].n, int(max(0.0, t) * self.rate)), 1.0
        u = min(seconds, BUBBLE_END) - self.t1
        played = (self.t1 - RACE + math.expm1(self.accel * u) / self.accel) * self.rate
        return min(self.algos[i].n, int(played)), math.exp(self.accel * u)

    def band_top(self, b, split):
        assembled = (self.size[1] - PH) // 2 - 14 + b * BAND_H
        return assembled + (316 + b * 296 - assembled) * split

    def draw(self, seconds):
        c = self.canvas
        c.blit(self.bg, (0, 0))
        close = float(smoothstep(*CLOSE, seconds))
        split = float(smoothstep(*SPLIT, seconds)) * (1 - close)
        life = float(smoothstep(CLOSE[0], 24.0, seconds))
        drift = 70 * life * math.sin((seconds - CLOSE[0]) * 0.5)
        pic = self.painting.render(seconds, drift, life)
        if close >= 1:                                        # restored: slow push-in
            zoom = 1 + 0.1 * float(smoothstep(CLOSE[1], 25, seconds))
            big = pygame.transform.smoothscale(pic, (round(PW * zoom), round(PH * zoom)))
            c.blit(big, big.get_rect(center=(self.size[0] / 2, self.band_top(0, 0) + PH / 2)))
        else:
            self.draw_bands(seconds, pic, split)
        played_total = sum(self.progress(i, seconds)[0] for i in range(4))
        self.draw_glow(70)
        self.draw_vignette(0.5)
        done = sum(seconds >= e for e in self.ends)
        self.draw_text(seconds, hud=[f"{done}/4 sorted · {played_total:,} ops"])
        return c

    def draw_bands(self, seconds, pic, split):
        c, reveal = self.canvas, float(smoothstep(*REVEAL, seconds))
        for i, algo in enumerate(self.algos):
            b = BANDS[i]
            top = self.band_top(b, split)
            played, speed = self.progress(i, seconds)
            state = algo.states[played] if seconds >= RACE else self.shuffle
            # where each strip is drawn: shuffling flight, then the recorded state
            u = np.clip((seconds - SHUFFLE[0] - np.arange(N) / N * 0.5) / 0.9, 0, 1)   # staggered
            u = u * u * (3 - 2 * u)
            if seconds < SHUFFLE[1]:
                ids = np.arange(N)
                xs = (ids + (self.home - ids) * u) * COL
                lift = np.sin(u * math.pi) * 26 * (1 - 2 * (b % 2))
            else:
                ids, xs, lift = state, np.arange(N) * COL, np.zeros(N)
            rv = smoothstep(0, 1, reveal * 1.6 - ids / N * 0.6)          # strips drop in, left to right
            ys = top - (1 - rv) * 40 + lift
            for pos in np.nonzero(rv > 0)[0]:
                c.blit(pic, (self.x0 + xs[pos], ys[pos]), (ids[pos] * COL, b * BAND_H, COL, BAND_H))
            if RACE <= seconds and played < algo.n:
                self.draw_glows(algo, played, top)
            if seconds > self.ends[i]:
                self.draw_lock(seconds - self.ends[i], top)
            if split > 0.01:
                self.draw_label(i, algo, played, speed, state, top, split, seconds)

    def draw_glows(self, algo, played, top):
        """The last few operations light up: cyan for a comparison, amber for a move."""
        for age in range(min(6, played)):
            kind, i, j = algo.ops[played - 1 - age]
            glow = self.glows[CYAN if kind == CMP else AMBER].copy()
            glow.fill([int(255 * (1 - age / 6))] * 3, special_flags=pygame.BLEND_RGB_MULT)
            for p in ((i,) if kind == WRITE else (i, j)):
                self.canvas.blit(glow, (self.x0 + p * COL - 12, top), special_flags=pygame.BLEND_RGB_ADD)

    def draw_lock(self, age, top):
        """A diagonal shine sweeps across the band once it is sorted, then a thin mint frame stays."""
        if age < 0.9:
            sweep = pygame.Surface((PW, BAND_H))
            x = -200 + age / 0.9 * (PW + 400)
            for s in range(-60, 61, 4):
                a = int(90 * (1 - abs(s) / 60))
                pygame.draw.line(sweep, (a, a, a), (x + s, 0), (x + s - 90, BAND_H), 4)
            self.canvas.blit(sweep, (self.x0, top), special_flags=pygame.BLEND_RGB_ADD)
        f = float(smoothstep(0, 0.4, age))
        color = [int(v * (0.35 + 0.65 * max(0.0, 1 - age / 1.5)) * f) for v in MINT]
        pygame.draw.rect(self.canvas, color, (self.x0 - 3, top - 3, PW + 6, BAND_H + 6), 2, border_radius=4)

    def draw_label(self, i, algo, played, speed, state, top, alpha, seconds):
        """Name, live counters and a tiny bar chart of the array under each band."""
        c, a = self.canvas, int(255 * alpha)
        done = seconds > self.ends[i]
        name = self.name_font.render(algo.name, True, MINT if done else (236, 232, 244))
        stats = self.mono.render(f"cmp {algo.cmps[played]:>6,}   {algo.moved_word} {algo.moves[played]:>6,}",
                                 True, (150, 156, 178))
        right = f"sorted in {self.ends[i] - RACE:.2f} s" if done else (
            f"{algo.big_o}   ×{speed:.1f}" if speed < 9.95 else f"{algo.big_o}   ×{speed:.0f}")
        tag = self.mono.render(right, True, MINT if done else (AMBER if speed > 1.05 else (120, 126, 150)))
        for s in (name, stats, tag):
            s.set_alpha(a)
        y = top - 46 * alpha
        c.blit(name, (self.x0, y))
        c.blit(stats, (self.x0 + name.get_width() + 26, y + 9))
        c.blit(tag, (self.x0 + PW - tag.get_width(), y + 9))
        # the array itself: one bar per strip, height = the strip's index
        by = top + BAND_H + 8
        heights = (state + 1) / N * 22
        for pos in range(0, N):
            v = state[pos] / N
            col = (int(70 + 170 * v), int(120 + 60 * math.sin(v * 3)), int(240 - 160 * v))
            if done:
                col = MINT
            h = int(heights[pos] * alpha)
            if h > 0:
                c.fill([int(x * (0.6 + 0.4 * (state[pos] == pos))) for x in col],
                       (self.x0 + pos * COL + 1, by + 22 - h, COL - 2, h))


if __name__ == "__main__":
    run(Sorting, "day34_sorting", "Four sorting algorithms race to un-shuffle a sunset painting cut into 160 strips")
