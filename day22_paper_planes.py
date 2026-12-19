"""Day 22: folded paper planes gliding and looping through a soft morning sky.

Each plane is a real little 3-D model: a keel and two wings folded from one sheet, with a crease
down the middle. Every frame the triangles are rotated along each plane's flight path (banking
into the turns, pitching through the loops), projected with a pinhole camera, sorted back to
front and lit by the sun, so the folds catch the light as they turn. The clouds are soft layers
at different depths that drift past with parallax. Everything is periodic over the loop.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day22_paper_planes.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, mix, normalize, run, smoothstep, to_surface

SEED = 22
PLANES = 7
CLOUDS = 26
SUN = normalize(np.array([-0.45, -0.7, -0.55]))        # direction the light travels from
SKY_TOP = np.array([118, 160, 214], np.float32)
SKY_MID = np.array([196, 214, 236], np.float32)
SKY_LOW = np.array([255, 222, 204], np.float32)
PAPERS = ((250, 248, 242), (255, 236, 222), (236, 244, 255), (255, 246, 214), (240, 236, 250))

# a folded dart: nose at +z, wings spread in x, keel hanging below (y down is +y)
VERTS = np.array([
    (0.0, 0.0, 1.6),      # 0 nose
    (0.0, 0.0, -1.0),     # 1 tail crease
    (-1.05, -0.12, -1.0),  # 2 left wing tip
    (1.05, -0.12, -1.0),  # 3 right wing tip
    (0.0, 0.42, -1.0),    # 4 keel bottom
    (-0.16, 0.0, -1.0),   # 5 left fold root
    (0.16, 0.0, -1.0),    # 6 right fold root
], np.float32)
FACES = ((0, 5, 2), (0, 6, 3), (0, 1, 5), (0, 1, 6), (0, 1, 4))   # wings, inner flaps, keel
FACE_SHADE = (1.0, 1.0, 0.9, 0.9, 0.82)


def frame(fwd, up_hint, bank):
    """Orthonormal basis (right, up, fwd) for a plane heading fwd, rolled by bank."""
    f = normalize(fwd)
    r = normalize(np.cross(up_hint, f))
    u = np.cross(f, r)
    c, s = math.cos(bank), math.sin(bank)
    return np.stack([r * c + u * s, u * c - r * s, f])


class PaperPlanes(Scene):
    TITLE = f"{PLANES} paper planes, folded in code"
    DAY = 22
    LINES = ("fold the sheet in half,",
             "make a wish along the crease,",
             "and let the sky decide.")
    BACKGROUND = (196, 214, 236)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        w, h = self.size
        self.focal = 0.9 * max(w, h) if portrait else 1.1 * w
        y = np.linspace(0, 1, h)[:, None]
        sky = mix(mix(SKY_TOP, SKY_MID, smoothstep(0.0, 0.55, y)), SKY_LOW, smoothstep(0.5, 1.0, y))
        sx, sy = 0.78 * w, 0.2 * h                       # sun glow
        yy, xx = np.mgrid[0:h // 4, 0:w // 4] * 4
        d = np.hypot(xx - sx, yy - sy) / max(w, h)
        glow = to_surface((np.exp(-d * 6)[..., None] * np.array([255, 232, 190]) * 0.35), (w, h))
        self.sky = to_surface(np.repeat(sky, w, 1))
        self.sky.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.cloud_sprites = [self._cloud(rng) for _ in range(6)]
        self.clouds = [(rng.uniform(-1.4, 1.4), rng.uniform(-0.9, 1.0), rng.uniform(4, 22),
                        int(rng.integers(6)), rng.uniform(0.6, 1.2)) for _ in range(CLOUDS)]
        self.clouds = [(x0, y0, depth, self._place(k, scale * self.focal * 1.8 / depth, depth))
                       for x0, y0, depth, k, scale in sorted(self.clouds, key=lambda cl: -cl[2])]
        self.planes = [dict(r=rng.uniform(1.2, 2.6), z=rng.uniform(6, 11), y=rng.uniform(-1.2, 1.2),
                            speed=int(rng.choice((1, 1, 2))) * (1 if i % 2 else -1), off=rng.uniform(0, TAU),
                            loop=i % 3 == 0, wob=rng.uniform(0.3, 0.8), size=rng.uniform(0.26, 0.36),
                            paper=np.array(PAPERS[i % len(PAPERS)], np.float32)) for i in range(PLANES)]

    def _cloud(self, rng):
        """A soft cumulus: overlapping puffs, flat-ish bottom, blurred, shaded from above."""
        cw, ch = 360, 180
        a = np.zeros((ch, cw), np.float32)
        yy, xx = np.mgrid[0:ch, 0:cw]
        for _ in range(14):
            cx, r = rng.uniform(70, cw - 70), rng.uniform(28, 62)
            cy = ch * 0.68 - rng.uniform(0, 1) * r * 0.9
            a = np.maximum(a, np.clip(1 - np.hypot(xx - cx, (yy - cy) * 1.15) / r, 0, 1) ** 0.5)
        a *= smoothstep(ch * 0.82, ch * 0.66, yy)
        a = box_blur(box_blur(a, 7, 0), 7, 1)
        lit = mix(np.array([214, 220, 238]), np.array([255, 253, 250]), smoothstep(0.35, 0.05, yy / ch))
        surf = pygame.Surface((cw, ch), pygame.SRCALPHA, 32)
        pygame.surfarray.blit_array(surf, lit.swapaxes(0, 1).astype(np.uint8))
        pygame.surfarray.pixels_alpha(surf)[:] = (np.clip(a, 0, 1) * 235).T.astype(np.uint8)
        return surf

    def _place(self, k, size, depth):
        """Cloud sprite scaled for its depth; far ones are fainter."""
        spr = pygame.transform.smoothscale(self.cloud_sprites[k], (max(2, int(size * 2)), max(1, int(size))))
        spr.set_alpha(int(255 * min(0.95, 2.4 / depth + 0.5)))
        return spr

    def project(self, p):
        w, h = self.size
        z = np.maximum(p[..., 2], 0.2)
        return np.stack([w / 2 + self.focal * p[..., 0] / z, h * 0.47 + self.focal * p[..., 1] / z], -1), z

    def flight(self, pl, a):
        """Position on a wide ellipse around the camera's view, plus an optional vertical loop."""
        s = pl["speed"] * a + pl["off"]
        pos = np.array([pl["r"] * math.sin(s), pl["y"] + 0.35 * math.sin(2 * s + pl["wob"]),
                        pl["z"] + 2.6 * math.cos(s)])
        if pl["loop"]:
            q = (0.5 - 0.5 * math.cos(s)) ** 6                 # loop once per lap, near the front
            ang = TAU * smoothstep(0.15, 0.85, (s / TAU) % 1.0) if q > 0 else 0.0
            pos[1] -= 0.9 * q * (1 - math.cos(ang))
            pos[2] -= 0.9 * q * math.sin(ang)
        return pos

    def draw(self, seconds):
        phase, t = self.timing(seconds)
        c = self.canvas
        w, h = self.size
        c.blit(self.sky, (0, 0))
        a = phase if phase > 0 else phase * 0.6        # the planes ease in during the intro

        # clouds far to near, drifting right to left with parallax, wrapping seamlessly
        for x0, y0, depth, spr in self.clouds:
            x = ((x0 - phase * 3.2 / depth + 1.6) % 3.2) - 1.6
            c.blit(spr, spr.get_rect(center=(w / 2 + x * w * 0.75, h * 0.47 + self.focal * y0 / depth * 2.2)))

        # every triangle of every plane, sorted back to front
        tris = []
        for pl in self.planes:
            p0, p1 = self.flight(pl, a), self.flight(pl, a + 0.01)
            fwd = p1 - p0
            if np.linalg.norm(fwd) < 1e-6:
                continue
            turn = np.cross(normalize(fwd), normalize(self.flight(pl, a + 0.02) - p1))[1]
            bank = float(np.clip(-turn * 60, -1.1, 1.1)) + 0.12 * math.sin(seconds * 2.3 + pl["off"])
            up_hint = np.array([0.0, -1.0, 0.0])
            if pl["loop"] and abs(normalize(fwd)[1]) > 0.97:
                up_hint = np.array([0.0, 0.0, -1.0])
            basis = frame(fwd, up_hint, bank)
            verts = (VERTS * pl["size"]) @ np.array([basis[0], -basis[1], basis[2]]) + p0
            for face, shade in zip(FACES, FACE_SHADE):
                tri = verts[list(face)]
                n = normalize(np.cross(tri[1] - tri[0], tri[2] - tri[0]))
                light = 0.55 + 0.45 * abs(float(n @ SUN))
                tris.append((float(tri[:, 2].mean()), tri, light * shade, pl["paper"]))
        tris.sort(key=lambda tr: -tr[0])
        for z, tri, light, paper in tris:
            pts, zs = self.project(tri)
            if zs.min() <= 0.25:
                continue
            haze = float(smoothstep(6, 16, z)) * 0.45       # aerial perspective: far planes fade into sky
            col = mix(paper * light, SKY_MID, haze)
            pts = [tuple(p) for p in pts]
            pygame.draw.polygon(c, np.clip(col, 0, 255).astype(int).tolist(), pts)
            pygame.draw.aalines(c, np.clip(col * 0.86, 0, 255).astype(int).tolist(), True, pts)

        self.draw_glow(16)
        self.draw_vignette(0.35)
        self.draw_text(seconds, hud=[f"planes {PLANES}", f"lap {max(0.0, phase) / TAU * 100:5.1f} %"])
        return c


if __name__ == "__main__":
    run(PaperPlanes, "day22_paper_planes", "Folded paper planes gliding and looping through a soft sky")
