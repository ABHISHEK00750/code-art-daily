"""Day 32 - a tiny neural network learns to paint.

A sunset over a mountain lake is drawn by a procedural function. Then a small neural network,
written from scratch in numpy, is asked to learn it: it gets only (x, y) and must answer with
a colour. Nobody tells it what a sun or a mountain is - it just nudges its 33,000 weights a
little after every guess. The reel plays the 2,000 training steps: grey fog, soft blobs of
colour, then the horizon, the ridges, the trees and the ripples on the water.

How it works:
  * the network: (x, y) -> 64 random Fourier features (sin and cos) -> 128 relu -> 128 relu
    -> rgb. The Fourier features let a plain MLP learn sharp edges;
  * it is trained with hand-written backprop and Adam on a 128 x 128 copy of the painting,
    in random mini-batches; snapshots of the weights are cached in a .npz next to this file;
  * every frame blends the two nearest snapshots and evaluates the network on a 256 x 256 grid
    - twice the resolution it was trained on, because a network is a function, not pixels;
  * the diagram follows one probe pixel through the layers: each node glows with its
    activation, each edge with its weight (amber positive, cyan negative).

    python day32_neural_paint.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day32_neural_paint.py --landscape  # 16:9 scene only
    python day32_neural_paint.py --export ... # record the video and exit
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pygame

from daily_common import Scene, TAU, glow_sprite, run, smoothstep, to_surface

# ---------------------------------------------------------------- the network and its training
RES = 128                 # training image is RES x RES
FREQS, SIGMA = 64, 7.0    # Fourier features: 64 random frequencies, ~7 cycles across the image
HIDDEN = 96
STEPS, BATCH = 2000, 2048
LR = 2e-3
GRID = 256                # resolution the network is evaluated at for display
CACHE = Path(__file__).with_suffix(".npz")

# ---------------------------------------------------------------- timeline (seconds)
TRAIN_FROM, TRAIN_TO = 2.0, 20.0   # training is played back between these
SPLIT_AT = 20.6                    # then target and network are compared side by side
CURVE = 5.5                        # exponential time -> step map: early steps get more time


def step_at(u):
    """0..1 of the playback -> training step (float). Slow at first, fast later."""
    return STEPS * (np.expm1(CURVE * np.clip(u, 0, 1))) / math.expm1(CURVE)


def u_at(step):
    return np.log1p(np.asarray(step, float) * math.expm1(CURVE) / STEPS) / CURVE


# ---------------------------------------------------------------- the target painting
def fbm(u, seed, octaves=6):
    """1-D fractal noise from a sum of sines: a jagged ridge line."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(u)
    for k in range(octaves):
        f = 1.7 * 2.1 ** k
        out += np.sin(TAU * f * u + rng.uniform(0, TAU)) / 1.9 ** k
    return out


def ramp(t, stops):
    """Piecewise-linear colour gradient. stops: [(t, (r, g, b)), ...]."""
    ts = [s[0] for s in stops]
    return np.stack([np.interp(t, ts, [s[1][c] for s in stops]) for c in range(3)], -1)


HORIZON = 0.66
SUN = (0.5, 0.50, 0.072)                      # x, y, radius
STARS = np.random.default_rng(3).uniform((0, 0), (1, 0.30), (26, 2))
TREES = [(0.06, 0.60, 0.12), (0.11, 0.62, 0.09), (0.16, 0.63, 0.07), (0.87, 0.61, 0.10),
         (0.92, 0.59, 0.13), (0.97, 0.60, 0.11), (0.80, 0.635, 0.06)]   # x, foot y, height


def land(u, v):
    """Everything above the waterline: sky, sun, clouds, stars, two ridges and pine trees."""
    col = ramp(v / HORIZON, [(0, (0.07, 0.05, 0.20)), (0.40, (0.36, 0.13, 0.40)),
                             (0.72, (0.92, 0.36, 0.33)), (1.0, (1.0, 0.72, 0.38))])
    d = np.hypot(u - SUN[0], v - SUN[1])
    col += (np.exp(-d / 0.09) * 0.45 + np.exp(-d / 0.32) * 0.18)[..., None] * (1.0, 0.55, 0.30)
    for x, y in STARS:
        col += (np.exp(-((u - x) ** 2 + (v - y) ** 2) / 4e-5) * 0.9 * (1 - v / 0.35))[..., None]
    # thin violet cloud streaks, lit from below on the side facing the sun
    streak = np.clip(np.sin(v * 70 + 2.5 * np.sin(u * 6.0)) - 0.55, 0, 1) / 0.45
    streak *= smoothstep(0.18, 0.30, v) * smoothstep(0.50, 0.40, v) * smoothstep(0.05, 0.35, np.abs(u - 0.45))
    col = col * (1 - 0.6 * streak[..., None]) + streak[..., None] * 0.6 * np.array((0.55, 0.22, 0.42))
    disc = smoothstep(SUN[2] + 0.003, SUN[2] - 0.003, d)
    col = col * (1 - disc[..., None]) + disc[..., None] * (1.0, 0.94, 0.72)
    # far ridge (hazy violet, rim-lit by the sun) and near hills (almost black), framing a valley
    far = 0.56 - 0.055 * (fbm(u, 11) * 0.5 + 0.6) * (0.6 + 0.8 * np.abs(u - 0.5))
    near = HORIZON - 0.13 * np.abs(2 * u - 1) ** 1.6 * (1 + 0.18 * fbm(u, 5, 5))
    rim = np.exp(-(v - far) / 0.006) * np.exp(-np.abs(u - SUN[0]) / 0.15)
    far_col = np.array((0.30, 0.12, 0.30)) + rim[..., None] * (0.9, 0.45, 0.2)
    col = np.where((v > far)[..., None], far_col * (0.75 + 0.5 * (HORIZON - v)[..., None]), col)
    col = np.where((v > near)[..., None], np.array((0.08, 0.04, 0.10)), col)
    for x, foot, h in TREES:                  # stacked triangles: a pine silhouette
        y = (v - (foot - h)) / h              # 0 at the tip, 1 at the foot
        jag = 0.45 + 0.55 * ((y * 4.0) % 1.0) ** 0.7     # four tiers of branches
        inside = (y > 0) & (y < 1) & (np.abs(u - x) < 0.22 * h * y * jag)
        col = np.where(inside[..., None], np.array((0.05, 0.025, 0.07)), col)
    return col


def painting(u, v):
    """The whole picture: land above the horizon, its rippled reflection below, a dark shore."""
    below = v > HORIZON
    depth = np.maximum(v - HORIZON, 0)
    wobble = 0.006 * np.sin(depth ** 0.5 * 260) * np.sin(u * 40 + depth * 90)
    mirror = land(u + wobble, np.where(below, np.maximum(2 * HORIZON - v - depth * 0.2, 0), v))
    water = mirror * np.array((0.62, 0.58, 0.78)) * ((0.92 + 0.12 * np.sin(depth ** 0.5 * 300)) * (1 - 1.6 * depth))[..., None]
    path = np.exp(-((u - SUN[0]) / (0.035 + 0.5 * depth)) ** 2)
    glitter = np.clip(np.sin(depth ** 0.5 * 420 + np.sin(u * 60) * 2), 0, 1) ** 4
    water += (path * glitter * smoothstep(0.34, 0.0, depth))[..., None] * (0.9, 0.6, 0.3)
    col = np.where(below[..., None], water, land(u, v))
    shore = v > 0.93 + 0.025 * np.sin(u * 7.0) + 0.012 * np.sin(u * 23)
    col = np.where(shore[..., None], np.array((0.03, 0.02, 0.05)), col)
    return np.clip(col, 0, 1)


def coords(n):
    c = (np.arange(n) + 0.5) / n
    v, u = np.meshgrid(c, c, indexing="ij")
    return u, v


def target_image(n, ss=1):
    """n x n render of the painting, averaged over ss x ss samples per pixel."""
    u, v = coords(n * ss)
    img = painting(u, v)
    return img.reshape(n, ss, n, ss, 3).mean((1, 3))


# ---------------------------------------------------------------- a coordinate MLP from scratch
def features(u, v, B):
    p = TAU * (np.stack([u.ravel(), v.ravel()], 1) @ B)
    return np.concatenate([np.sin(p), np.cos(p)], 1).astype(np.float32)


def forward(P, F):
    """Returns the output and every layer's activations (needed for backprop and the diagram)."""
    W1, b1, W2, b2, W3, b3 = P
    z1 = F @ W1 + b1
    a1 = np.maximum(z1, 0)
    z2 = a1 @ W2 + b2
    a2 = np.maximum(z2, 0)
    return a2 @ W3 + b3, (a1, a2)


def train():
    rng = np.random.default_rng(32)
    B = (rng.normal(0, SIGMA, (2, FREQS))).astype(np.float32)
    he = lambda n, m: (rng.normal(0, math.sqrt(2 / n), (n, m))).astype(np.float32)
    P = [he(2 * FREQS, HIDDEN), np.zeros(HIDDEN, np.float32), he(HIDDEN, HIDDEN),
         np.zeros(HIDDEN, np.float32), he(HIDDEN, 3) * 0.05, np.full(3, 0.5, np.float32)]
    F = features(*coords(RES), B)
    Y = target_image(RES, ss=3).reshape(-1, 3).astype(np.float32)
    m = [np.zeros_like(p) for p in P]
    s = [np.zeros_like(p) for p in P]
    keep = set(np.unique(np.round(step_at(np.linspace(0, 1, 140)))).astype(int)) | set(range(12))
    snaps, losses = [], np.zeros(STEPS + 1, np.float32)
    for step in range(STEPS + 1):
        if step % 250 == 0 and step:
            print(f"training step {step}  loss {losses[step - 1]:.5f}", flush=True)
        if step in keep:
            snaps.append((step, [p.astype(np.float16) for p in P]))
        idx = rng.integers(0, RES * RES, BATCH)
        f, y = F[idx], Y[idx]
        out, (a1, a2) = forward(P, f)
        err = out - y
        losses[step] = float((err ** 2).mean())
        if step == STEPS:
            break
        d3 = err * (2 / err.size)                        # d loss / d out
        d2 = (d3 @ P[4].T) * (a2 > 0)
        d1 = (d2 @ P[2].T) * (a1 > 0)
        grads = [f.T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ d3, d3.sum(0)]
        lr = LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / STEPS)))   # cosine decay
        for p, g, mi, si in zip(P, grads, m, s):        # Adam
            mi *= 0.9; mi += 0.1 * g
            si *= 0.999; si += 0.001 * g * g
            p -= lr * (mi / (1 - 0.9 ** (step + 1))) / (np.sqrt(si / (1 - 0.999 ** (step + 1))) + 1e-8)
    steps = np.array([k for k, _ in snaps])
    weights = {f"w{i}": np.stack([w[i] for _, w in snaps]) for i in range(6)}
    np.savez(CACHE, B=B, steps=steps, losses=losses, **weights)


# ---------------------------------------------------------------- the reel
INK = np.array((228, 230, 240))
WARM, COOL = np.array((255, 170, 80)), np.array((90, 200, 255))


class NeuralPaint(Scene):
    TITLE = "a neural net learns to paint \u00b7 2,000 steps of adam"
    DAY = 32
    LINES = ("it has never seen a sunset",
             "only (x, y) in, a colour out",
             "first the light, then the edges",
             "a picture, remembered as a function")
    BACKGROUND = (9, 10, 15)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        if not CACHE.exists():
            train()
        data = np.load(CACHE)
        self.B, self.steps, self.losses = data["B"], data["steps"], data["losses"]
        self.W = [data[f"w{i}"].astype(np.float32) for i in range(6)]
        self.F = features(*coords(GRID), self.B)
        k, w, h = self.k, width, height
        # layout: the painting on top, network diagram and loss curve underneath
        side = round(min(w * 0.66, h * 0.53))
        self.art = pygame.Rect((w - side) // 2, round(h * 0.17), side, side)
        y0 = self.art.bottom + round(28 * k)
        y1 = round(h * 0.825)
        self.net_box = pygame.Rect(self.art.left - round(40 * k), y0, round(self.art.width * 0.58), y1 - y0)
        self.loss_box = pygame.Rect(self.net_box.right + round(24 * k), y0, 0, y1 - y0)
        self.loss_box.width = self.art.right + round(40 * k) - self.loss_box.left
        self.small = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"), max(10, round(15 * k)))
        self.target = to_surface(target_image(side // 2, ss=2) * 255, (side, side))
        self.backdrop = self.make_backdrop()
        # the diagram shows 10 of the 128 neurons per layer: the busiest ones on the full image
        out, (a1, a2) = forward([wi[-1] for wi in self.W], self.F)
        pick = lambda a: np.sort(np.argsort(a.std(0))[-10:])
        self.show = [np.array([0, 1]), np.linspace(0, 2 * FREQS - 1, 10).astype(int), pick(a1), pick(a2), np.arange(3)]
        self.scale = [np.ones(2), np.ones(10), np.percentile(a1, 97, 0)[self.show[2]] + 1e-3,
                      np.percentile(a2, 97, 0)[self.show[3]] + 1e-3, np.ones(3)]
        self.dot = glow_sprite(9 * k, (255, 255, 255))
        self.pulse = glow_sprite(5 * k, (255, 220, 170))
        self.loss_log = np.log10(np.convolve(self.losses, np.ones(15) / 15, "same")[: STEPS - 6])

    # ------------------------------------------------------------ static parts
    def make_backdrop(self):
        w, h = self.size
        y = np.linspace(0, 1, h)[:, None, None]
        img = np.broadcast_to((14, 16, 24) * (1 - y) + np.array((7, 8, 12)) * y, (h, w, 3)).copy()
        img[::round(32 * self.k), :] += 3                # a faint editor grid
        img[:, ::round(32 * self.k)] += 3
        surf = to_surface(img)
        shadow = pygame.Surface(self.size, pygame.SRCALPHA)
        for i in range(14):                              # soft drop shadow under the painting
            r = self.art.inflate(i * 6 * self.k, i * 6 * self.k).move(0, 14 * self.k)
            pygame.draw.rect(shadow, (0, 0, 0, 18), r, border_radius=round(i * 3 * self.k))
        surf.blit(shadow, (0, 0))
        for box, label in ((self.net_box, "f(x, y)  2 \u2192 128 \u2192 128 \u2192 128 \u2192 3"),
                           (self.loss_box, "loss  (mse, log)")):
            pygame.draw.rect(surf, (17, 20, 30), box, border_radius=round(12 * self.k))
            pygame.draw.rect(surf, (40, 44, 60), box, 1, border_radius=round(12 * self.k))
            surf.blit(self.small.render(label, True, (120, 126, 150)), box.move(14 * self.k, 10 * self.k))
        return surf

    # ------------------------------------------------------------ the network at a given step
    def weights_at(self, step):
        i = int(np.clip(np.searchsorted(self.steps, step, "right") - 1, 0, len(self.steps) - 2))
        f = float(np.clip((step - self.steps[i]) / (self.steps[i + 1] - self.steps[i]), 0, 1))
        return [w[i] * (1 - f) + w[i + 1] * f for w in self.W]

    def draw(self, seconds):
        w, h = self.size
        k = self.k
        u = (seconds - TRAIN_FROM) / (TRAIN_TO - TRAIN_FROM)
        step = float(step_at(u))
        P = self.weights_at(step)
        self.canvas.blit(self.backdrop, (0, 0))

        # the painting: the network evaluated on a 256 x 256 grid, then scaled to the frame
        out, _ = forward(P, self.F)
        img = np.clip(out.reshape(GRID, GRID, 3), 0, 1) * 255
        appear = float(smoothstep(0.2, 1.6, seconds))
        pic = to_surface(img * appear + 12 * (1 - appear), self.art.size)
        split = smoothstep(SPLIT_AT, SPLIT_AT + 1.4, seconds)
        cut = self.art.right
        if split > 0:          # target on the left of a sliding divider, the network on the right
            cut = self.art.left + round(self.art.width * (1 - split * (0.5 + 0.22 * math.sin(1.6 * (seconds - SPLIT_AT - 1.4) * split))))
            pic.blit(self.target, (0, 0), (0, 0, cut - self.art.left, self.art.height))
        self.canvas.blit(pic, self.art)
        pygame.draw.rect(self.canvas, (70, 74, 92), self.art.inflate(2, 2), 1)
        if split > 0:
            pygame.draw.line(self.canvas, (255, 250, 240), (cut, self.art.top), (cut, self.art.bottom - 1), max(2, round(2 * k)))
            for text, x, right in (("target", self.art.left + 16 * k, False), (f"network \u00b7 {GRID}px", self.art.right - 16 * k, True)):
                s = self.small.render(text, True, (240, 240, 245))
                s.set_alpha(int(255 * split))
                self.canvas.blit(s, s.get_rect(**{"topright" if right else "topleft": (x, self.art.top + 14 * k)}))

        # a probe pixel wanders over the picture; the diagram shows what the network does with it
        t = seconds * 0.23
        pu, pv = 0.5 + 0.36 * math.sin(t * 2.1 + 0.4), 0.52 + 0.36 * math.sin(t * 3.0)
        pf = features(np.array([pu]), np.array([pv]), self.B)
        rgb, (a1, a2) = forward(P, pf)
        acts = [np.array([pu, pv]), (pf[0] + 1) / 2, a1[0], a2[0], np.clip(rgb[0], 0, 1)]
        acts = [a[sel] for a, sel in zip(acts, self.show)]      # only the neurons on screen
        live = float(smoothstep(1.0, 3.0, seconds))
        px, py = self.art.left + pu * self.art.width, self.art.top + pv * self.art.height
        ring = tuple(int(c) for c in np.clip(rgb[0], 0, 1) * 255)
        pygame.draw.circle(self.canvas, (255, 255, 255), (px, py), 13 * k, max(1, round(2 * k)))
        pygame.draw.circle(self.canvas, ring, (px, py), 8 * k)
        label = self.small.render(f"({pu:.2f}, {pv:.2f})", True, (245, 245, 250))
        self.canvas.blit(label, (px + 20 * k, py - 9 * k))
        self.draw_network(P, acts, live, seconds)
        self.draw_loss(u, step)

        self.draw_glow(70)
        self.draw_vignette(0.45)
        loss = self.losses[min(int(step), STEPS)]
        hud = [f"step {int(step):,} / {STEPS:,}", f"loss {loss:.5f}"] if u > 0 else ["loading weights"]
        self.draw_text(seconds, hud=hud)
        return self.canvas

    # ------------------------------------------------------------ diagram and loss curve
    def draw_network(self, P, acts, live, seconds):
        k, box = self.k, self.net_box
        layer = pygame.Surface(box.size)                 # drawn on black, then added (light only)
        xs = np.linspace(0.08, 0.92, 5) * box.width
        top, bottom = 48 * k, box.height - 22 * k
        nodes = [[(x, top + (bottom - top) * (j + 0.5) / len(sel)) for j in range(len(sel))]
                 for x, sel in zip(xs, self.show)]
        mats = [None, P[0], P[2], P[4]]                  # Fourier->h1, h1->h2, h2->out
        for li in range(4):
            a = acts[li] / self.scale[li]
            if li == 0:                                  # x, y feed every Fourier feature
                W = np.concatenate([self.B, self.B], 1)[:, self.show[1]]
            else:
                W = mats[li][np.ix_(self.show[li], self.show[li + 1])]
            W = W / (np.abs(W).max() + 1e-6)
            for i, p0 in enumerate(nodes[li]):
                for j, p1 in enumerate(nodes[li + 1]):
                    s = abs(W[i, j]) * (0.25 + 0.75 * min(1, a[i])) * live
                    if s < 0.05:
                        continue
                    col = (WARM if W[i, j] > 0 else COOL) * s * 0.55
                    pygame.draw.aaline(layer, col.astype(int), p0, p1)
                    if s > 0.35:                         # a signal travelling along the edge
                        f = (seconds * 0.9 + 0.37 * i + 0.61 * j) % 1.0
                        q = (p0[0] + (p1[0] - p0[0]) * f, p0[1] + (p1[1] - p0[1]) * f)
                        layer.blit(self.pulse, self.pulse.get_rect(center=q), special_flags=pygame.BLEND_RGB_ADD)
        for li, pts in enumerate(nodes):
            a = np.clip(acts[li] / self.scale[li], 0, 1)
            appear = smoothstep(0.4 + 0.35 * li, 1.2 + 0.35 * li, seconds)
            for j, (x, y) in enumerate(pts):
                if li == 4:
                    col = np.eye(3)[j] * 200 + 55
                    col = col * (0.25 + 0.75 * a[j])
                else:
                    col = np.array((70, 76, 100)) + a[j] * np.array((185, 175, 140))
                pygame.draw.circle(layer, (col * appear).astype(int), (x, y), 6 * k)
                if a[j] > 0.5 and li < 4:
                    layer.blit(self.dot, self.dot.get_rect(center=(x, y)), special_flags=pygame.BLEND_RGB_ADD)
        # the colour the network answers for the probe pixel
        x, y = nodes[4][1][0] + 34 * k, nodes[4][1][1]
        pygame.draw.rect(layer, tuple(int(c * 255 * live) for c in acts[4]), (x, y - 14 * k, 28 * k, 28 * k), border_radius=round(5 * k))
        self.canvas.blit(layer, box.inflate(-4, -4), (2, 2, box.width - 4, box.height - 4), special_flags=pygame.BLEND_RGB_ADD)

    def draw_loss(self, u, step):
        k, box = self.k, self.loss_box
        left, right = box.left + 22 * k, box.right - 22 * k
        top, bottom = box.top + 46 * k, box.bottom - 40 * k
        lo, hi = self.loss_log.min() - 0.1, self.loss_log.max() + 0.1
        def xy(st, lg):
            return (left + (right - left) * float(u_at(st)), bottom - (bottom - top) * (lg - lo) / (hi - lo))
        for st in (1, 10, 100, 1000):                    # log-ish step ticks
            x = xy(st, lo)[0]
            pygame.draw.line(self.canvas, (36, 40, 54), (x, top), (x, bottom))
            s = self.small.render(f"{st:,}", True, (100, 106, 128))
            self.canvas.blit(s, s.get_rect(midtop=(x, bottom + 8 * k)))
        n = int(min(step, len(self.loss_log) - 1))
        if n < 2:
            return
        idx = np.unique(np.round(step_at(np.linspace(0, float(u_at(n)), 160))).astype(int))
        pts = [xy(i, self.loss_log[i]) for i in idx]
        pygame.draw.aalines(self.canvas, (255, 190, 110), False, pts)
        pygame.draw.aalines(self.canvas, (255, 190, 110), False, [(x, y + 1) for x, y in pts])
        self.canvas.blit(self.dot, self.dot.get_rect(center=pts[-1]), special_flags=pygame.BLEND_RGB_ADD)
        psnr = -10 * self.loss_log[n]
        s = self.small.render(f"{psnr:.1f} dB", True, (255, 214, 160))
        self.canvas.blit(s, s.get_rect(topright=(box.right - 16 * k, box.top + 10 * k)))


if __name__ == "__main__":
    run(NeuralPaint, "day32_neural_paint", "A tiny numpy neural network learns to paint a sunset")
