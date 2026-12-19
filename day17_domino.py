"""Day 17: one push, and a long winding chain of dominoes falls all the way into a heart.

Every domino is a real little box in 3-D: it tips about its front bottom edge, speeds up as it
falls and comes to rest leaning on the next one. The chain is laid along a smooth path, a wavy
lead-in that turns into the outline of a heart, and the wave of falling runs along it at a
steady pace. The camera rides low beside the falling front, banking with the curves, and when
the last tile lands it rises straight up to show what the chain was drawing all along.

Every frame is computed from `seconds` alone, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day17_domino.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import colorsys
import math

import numpy as np
import pygame

from daily_common import Scene, glow_sprite, mix, normalize, run, smoothstep

H, W, D = 1.0, 0.5, 0.16       # domino height, width, thickness
GAP = 0.62                     # spacing between dominoes along the path
HEART = 1.55                   # heart scale (the classic 16 sin^3 curve)
LEAD = 46.0                    # length of the wavy lead-in
PUSH, LAST = 1.2, 18.6         # first domino tips at PUSH, the wave reaches the end at LAST
FALL = 0.32                    # seconds for one domino to fall
REST = math.asin((GAP - D) / H)  # resting lean, on the next domino's shoulder
REVEAL = (18.4, 22.6)          # camera rises to look down on the heart
LIGHT = normalize(np.array([-0.45, -0.35, 1.0]))


def build_path():
    """Points along the lead-in and the heart, resampled at the domino spacing."""
    u = np.linspace(0, 1, 900)
    lead = np.stack([3.2 * np.sin(u * 3 * math.pi) * (1 - u), -17 * HEART - LEAD * (1 - u)], 1)
    t = math.pi + np.linspace(0, 2 * math.pi * 0.965, 3000)
    heart = np.stack([16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)], 1)
    pts = np.concatenate([lead, heart[1:] * HEART])
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    at = np.arange(0, s[-1], GAP)
    xy = np.stack([np.interp(at, s, pts[:, 0]), np.interp(at, s, pts[:, 1])], 1)
    tan = np.gradient(xy, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    return xy, tan, len(xy) - len(at[at < s[len(lead) - 1]])


class Domino(Scene):
    DAY = 17
    LINES = ("one push", "every tile hands it on", "and the chain was drawing something")
    LINE_START = 2.5
    BACKGROUND = (10, 9, 14)

    def __init__(self, width, height, portrait=False):
        self.xy, self.tan, heart_count = build_path()
        self.n = len(self.xy)
        self.TITLE = f"{self.n} dominoes, one push"
        super().__init__(width, height, portrait)
        self.start = PUSH + (LAST - PUSH) * np.arange(self.n) / (self.n - 1)
        self.side = np.stack([-self.tan[:, 1], self.tan[:, 0]], 1)
        lead = self.n - heart_count
        colors = []
        for i in range(self.n):
            if i < lead:
                h, s = 0.58 + 0.24 * i / lead, 0.55
            else:
                h, s = (0.93 + 0.1 * (i - lead) / heart_count) % 1.0, 0.75
            colors.append(colorsys.hsv_to_rgb(h, s, 1.0))
        self.color = np.array(colors) * 255
        self.center = np.array([0.0, -3.0 * HEART])
        # local box corners: a along the path (pivot at the front face), b sideways, c up
        a, b, c = np.meshgrid([-D, 0.0], [-W / 2, W / 2], [0.0, H], indexing="ij")
        self.local = np.stack([a.ravel(), b.ravel(), c.ravel()], 1)          # 8 corners
        self.faces = [((0, 1, 3, 2), (-1, 0, 0)), ((4, 6, 7, 5), (1, 0, 0)), ((0, 4, 5, 1), (0, -1, 0)),
                      ((2, 3, 7, 6), (0, 1, 0)), ((1, 5, 7, 3), (0, 0, 1)), ((0, 2, 6, 4), (0, 0, -1))]
        self.spark = glow_sprite(60 * self.k, (255, 200, 150))
        self.floor = self._floor(height)

    def _floor(self, height):
        surf = pygame.Surface(self.size)
        for y in range(height):
            f = y / height
            surf.fill(tuple(int(v) for v in mix(np.array([8, 7, 14]), np.array([26, 20, 30]), f)), (0, y, self.size[0], 1))
        return surf

    # ------------------------------------------------------------ physics
    def angles(self, t):
        """Tilt of every domino: accelerating fall, then resting on its neighbour (the last lies flat)."""
        f = np.clip((t - self.start) / FALL, 0, 1)
        rest = np.full(self.n, REST)
        rest[-1] = math.pi / 2 - 0.02
        return rest * f ** 1.8

    def front(self, t):
        """Fractional index of the falling front."""
        return float(np.clip((t - PUSH) / (LAST - PUSH) * (self.n - 1), 0, self.n - 1))

    # ------------------------------------------------------------ camera
    def camera(self, t):
        i = self.front(t)
        idx = np.clip(np.arange(-10, 11) + i, 0, self.n - 1).astype(int)
        target = np.append(self.xy[idx].mean(0), 0.3)
        head = self.tan[np.clip(np.arange(-25, 26) + int(i), 0, self.n - 1)].mean(0)
        head = head / max(1e-6, np.linalg.norm(head))
        side = np.array([-head[1], head[0]])
        intro = float(smoothstep(0.0, 2.0, t))
        back = 3.0 + 3.5 * intro
        eye = np.append(target[:2] - head * back - side * 4.0, 1.4 + 2.0 * intro)
        r = float(smoothstep(*REVEAL, t))
        rise = 1 + 0.03 * float(smoothstep(22.6, 25.0, t))
        top_target = np.append(self.center, 0.0)
        top_eye = np.append(self.center + np.array([0.0, -6.0]), 62.0 * rise)
        return mix(eye, top_eye, r), mix(target, top_target, r)

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        t = seconds
        w, h = self.size
        eye, target = self.camera(t)
        fwd = normalize(target - eye)
        right = normalize(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
        up = np.cross(right, fwd)
        focal = 1.15 * w

        def project(p):
            q = p - eye
            z = q @ fwd
            zz = np.maximum(z, 1e-3)
            return np.stack([w / 2 + focal * (q @ right) / zz, h * 0.52 - focal * (q @ up) / zz], -1), z

        # world corners of every domino after it tips forward about its front bottom edge
        th = self.angles(t)
        cos, sin = np.cos(th)[:, None], np.sin(th)[:, None]
        la, lb, lc = self.local[:, 0][None], self.local[:, 1][None], self.local[:, 2][None]
        a = la * cos + lc * sin
        c = -la * sin + lc * cos
        x = self.xy[:, None, 0] + a * self.tan[:, None, 0] + lb * self.side[:, None, 0]
        y = self.xy[:, None, 1] + a * self.tan[:, None, 1] + lb * self.side[:, None, 1]
        world = np.stack([x, y, c], -1)                                   # (n, 8, 3)
        screen, depth = project(world)

        # rotated face normals, for culling and shading
        normals = []
        for _, (na, nb, nc) in self.faces:
            a_ = na * cos + nc * sin
            c_ = -na * sin + nc * cos
            normals.append(np.concatenate([a_ * self.tan + nb * self.side, c_], 1))
        normals = np.stack(normals, 1)                                    # (n, 6, 3)

        self.canvas.blit(self.floor, (0, 0))
        # warm pool of light under the falling front, then the shadows
        fx = self.xy[int(self.front(t))]
        glow_xy, glow_z = project(np.append(fx, 0.0))
        shade_layer = pygame.Surface(self.size)
        shade_layer.fill((255, 255, 255))
        shadow = world - world[..., 2:3] / LIGHT[2] * LIGHT
        sxy, sz = project(shadow)
        visible = (depth.min(1) > 0.3) & (screen[..., 0].max(1) > -200) & (screen[..., 0].min(1) < w + 200) \
            & (screen[..., 1].max(1) > -200) & (screen[..., 1].min(1) < h + 200)
        for i in np.nonzero(visible & (sz.min(1) > 0.3))[0]:
            pygame.draw.polygon(shade_layer, (120, 116, 132), hull(sxy[i]))
        self.canvas.blit(shade_layer, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        if glow_z > 0.5 and t < LAST + 0.6:
            s = self.spark
            self.canvas.blit(s, s.get_rect(center=tuple(glow_xy)), special_flags=pygame.BLEND_RGB_ADD)

        # painter's order: far to near
        order = np.argsort(-np.linalg.norm(world.mean(1) - eye, axis=1))
        view = world.mean(1)[:, None, :] - eye
        facing = (normals * view).sum(-1) < 0
        light = np.clip(normals @ LIGHT, 0, 1)
        for i in order:
            if not visible[i]:
                continue
            base = self.color[i]
            # a soft flash on landing
            age = t - self.start[i] - FALL
            flash = 0.5 * math.exp(-age / 0.25) if age > 0 else 0.0
            for j, (idx, _) in enumerate(self.faces):
                if not facing[i, j]:
                    continue
                k = 0.28 + 0.72 * light[i, j] + flash
                col = tuple(int(v) for v in np.clip(base * k, 0, 255))
                pts = [tuple(screen[i, v]) for v in idx]
                pygame.draw.polygon(self.canvas, col, pts)
                pygame.draw.aalines(self.canvas, tuple(int(v) for v in np.clip(base * k * 1.15 + 12, 0, 255)), True, pts)
            # two pips on the top face
            if facing[i, 4] and depth[i].mean() < 40:
                top = world[i, [1, 5, 7, 3]].mean(0)
                for off in (-0.13, 0.13):
                    p, z = project(top + off * np.append(self.side[i], 0.0))
                    r = max(1, int(0.045 * focal / max(z, 0.1)))
                    pygame.draw.circle(self.canvas, (30, 24, 34), (int(p[0]), int(p[1])), r)

        self.draw_glow(70)
        self.draw_vignette(0.6)
        fallen = int(np.sum(t >= self.start + FALL))
        rate = (self.n - 1) / (LAST - PUSH)
        self.draw_text(seconds, hud=[f"fallen {fallen:3d} / {self.n}", f"wave {rate:.1f} tiles/s"])
        return self.canvas


def hull(points):
    """Convex hull of 2-D points (monotone chain)."""
    pts = sorted(map(tuple, points))
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _cross(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


if __name__ == "__main__":
    run(Domino, "day17_domino", "A long winding domino chain topples into a heart, camera following")
