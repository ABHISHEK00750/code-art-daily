"""Day 10 - the pendulum wave.

Twenty chrome balls hang from a brass bar. Ball i is given exactly 16 + i full swings in
the same 21 seconds, so its string length follows from the pendulum law L = g / (2 pi f)^2.
Released together, they slip out of step into travelling waves, a snake, two groups, three
groups, something that looks like pure chaos - and then, 21 s later, all twenty arrive back
in a straight line at the same instant.

How it works:
  * no simulation needed: each ball is a damped cosine with its own frequency, so any frame
    can be drawn directly from the time;
  * the studio (dark walnut table, brass frame, soft shadows) is ray-traced per pixel at reduced
    resolution with numpy, with a depth buffer and a little depth of field;
  * every chrome ball is ray-traced at full resolution: the reflected ray looks up a fake
    studio environment - softbox rectangles, a strip light, a warm rim and the table;
  * the table is satin: the softboxes show up in its sheen.

    python day10_pendulum_wave.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day10_pendulum_wave.py --landscape  # 16:9 scene only
    python day10_pendulum_wave.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Camera, Scene, box_blur, normalize, run, smoothstep, to_surface

# ---------------------------------------------------------------- the machine (cm, seconds)
COUNT = 20               # balls
FIRST = 16               # the longest pendulum swings 16 times per cycle, the next 17, ...
RELEASE = 3.0            # the holding board lets go here
CYCLE = 21.0             # ... and they all line up again RELEASE + CYCLE = 24 s later
G = 981.0                # gravity, cm/s^2
PULL = 6.0               # how far the board pulls every ball back (cm)
DAMPING = 70.0           # amplitude decay time (s): a little air drag
RADIUS = 2.0             # ball radius
SPACING = 5.0            # distance between balls along the bar
BAR_Y, BAR_R = 50.0, 1.1  # height and radius of the brass bar
POST_X, POST_R = 53.0, 1.5
LOW = 3                  # the studio is ray-traced at 1/LOW resolution
V_HALF = 1.7             # each ball hangs from two strings in a V, so it swings in one plane

FREQ = (FIRST + np.arange(COUNT)) / CYCLE            # swings per second
LENGTH = G / (2 * math.pi * FREQ) ** 2                 # L = g / (2 pi f)^2
BALL_X = (np.arange(COUNT) - (COUNT - 1) / 2) * SPACING

# ---------------------------------------------------------------- studio lights
KEY = normalize(np.array([0.2, 1.0, -0.22]))           # also casts the table shadows
SOFTBOXES = (   # direction, half width, half height (in tangent units), HDR colour
    (KEY, 0.80, 0.55, (520, 510, 495)),
    (normalize(np.array([-1.0, 0.3, -0.25])), 0.16, 0.80, (330, 340, 370)),
    (normalize(np.array([0.9, 0.35, 1.0])), 0.30, 0.60, (380, 250, 150)),
    (normalize(np.array([0.1, 0.10, -1.0])), 1.20, 0.10, (150, 152, 165)),
)
WOOD = np.array([52.0, 33.0, 22.0])
BRASS = np.array([1.0, 0.78, 0.45])
CHROME = np.array([0.93, 0.94, 0.97])


def softbox_axes(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = normalize(np.cross([0.0, 1.0, 0.0], c) if abs(c[1]) < 0.9 else np.cross([0.0, 0.0, 1.0], c))
    return u, np.cross(c, u)


LIGHTS = [(c, *softbox_axes(c), hw, hh, np.array(col, float)) for c, hw, hh, col in SOFTBOXES]


def environment(d: np.ndarray, soft: float = 0.2) -> np.ndarray:
    """HDR colour seen along unit directions d (n, 3): a dark studio with four softboxes.
    `soft` widens the softbox edges, as a brushed (rougher) metal blurs its reflections."""
    y = d[:, 1]
    wall = 16 + 46 * smoothstep(-0.05, 0.9, y)                        # dark backdrop
    floor = smoothstep(0.02, -0.08, y)[:, None] * (WOOD * 1.3 - wall[:, None])
    rgb = np.repeat(wall[:, None], 3, 1) + floor
    for c, u, v, hw, hh, col in LIGHTS:
        facing = d @ c
        front = facing > 0.05
        a = np.abs(d @ u) / np.maximum(facing, 0.05)
        b = np.abs(d @ v) / np.maximum(facing, 0.05)
        mask = front * (1 - smoothstep(hw * (1 - soft), hw * (1 + soft), a)) * \
            (1 - smoothstep(hh * (1 - soft), hh * (1 + soft), b))
        rgb += mask[:, None] * col * (0.8 + 0.2 * np.clip(1 - b / hh, 0, 1))[:, None]   # brighter at the top
    return rgb


def tonemap(x: np.ndarray) -> np.ndarray:
    """Soft shoulder so bright reflections stay white instead of clipping hard."""
    return 255.0 * (1.0 - np.exp(-np.asarray(x) / 215.0))


def ball_positions(seconds: float) -> np.ndarray:
    """World centres of all balls at this time: (COUNT, 3)."""
    if seconds < RELEASE:                                   # the board pulls them back
        swing = np.full(COUNT, PULL * float(smoothstep(0.7, 2.5, seconds)))
    else:
        t = seconds - RELEASE
        swing = PULL * math.exp(-t / DAMPING) * np.cos(2 * math.pi * FREQ * t)
    drop = np.sqrt(LENGTH ** 2 - swing ** 2)               # the string stays taut
    return np.stack([BALL_X, BAR_Y - drop, swing], axis=1)


class PendulumWave(Scene):
    TITLE, DAY = "pendulum wave  ·  L = g / (2πf)², twenty times", 10
    LINES = ("twenty clocks, each keeping its own time",
             "they drift apart, and it looks like chaos",
             "but every rhythm was picked to meet again",
             "and right on cue, they fall back in line")
    BACKGROUND = (8, 8, 10)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        w, h = self.size
        self.low = (w // LOW, h // LOW)                      # studio render resolution
        self.camera = Camera((w / 2, h * (0.50 if portrait else 0.52)),
                             (2250 if portrait else 1450) * self.k, 230.0, (0.0, 22.0, 0.0))
        self.grain = self._wood_texture()
        self.static_shadow = self._frame_shadow()

    # ------------------------------------------------------------ precompute
    def _wood_texture(self) -> np.ndarray:
        """Walnut grain as a brightness map over the table, 0.5 cm per texel."""
        rng = np.random.default_rng(10)
        z, x = np.mgrid[0:480, 0:640] * 0.5
        noise = rng.normal(size=(480, 640))
        for r in (6, 2):
            noise = box_blur(box_blur(noise, r, 0), r * 10, 1)    # long fibres along x
        noise /= noise.std()
        rings = np.sin((z + 1.8 * noise + 2 * np.sin(x * 0.02)) * 2.2)
        return 0.82 + 0.12 * rings + 0.06 * noise

    def _shadow_grid(self):
        """World x, z of every texel of the shadow map (x -90..90, z -60..60, 0.5 cm)."""
        z, x = np.mgrid[0:240, 0:360] * 0.5
        return x - 90.0, z - 60.0

    def _frame_shadow(self) -> np.ndarray:
        """Soft shadow of the bar and the two posts, cast by the key light: never changes."""
        x, z = self._shadow_grid()
        shift = -KEY[[0, 2]] / KEY[1]                       # ground offset per cm of height
        bar = np.array([0.0, BAR_Y * shift[1]]) + np.array([BAR_Y * shift[0], 0.0])
        lit = np.ones_like(x)
        inside = np.abs(x - bar[0]) < POST_X
        lit -= 0.35 * inside * np.exp(-((z - bar[1]) / 3.5) ** 2)
        for px in (-POST_X, POST_X):                        # posts: shadow from foot to top
            s = np.clip(((x - px) * shift[0] + z * shift[1]) / (BAR_Y * (shift @ shift)), 0, 1)
            d = np.hypot(x - px - s * BAR_Y * shift[0], z - s * BAR_Y * shift[1])
            lit -= 0.35 * np.exp(-(d / (1.2 + 2.5 * s)) ** 2)
        return np.clip(lit, 0.2, 1.0)

    # ------------------------------------------------------------ shadows
    def _shadow_map(self, balls: np.ndarray) -> np.ndarray:
        """Frame shadow times a soft blob for every ball: wider and lighter when higher."""
        lit = self.static_shadow.copy()
        shift = -KEY[[0, 2]] / KEY[1]
        for bx, by, bz in balls:
            sigma = 0.75 * RADIUS + 0.10 * by
            strength = min(0.8, 2.2 * RADIUS ** 2 / sigma ** 2)
            for (cx, cz), s, k in (((bx + by * shift[0], bz + by * shift[1]), sigma, strength),
                                   ((bx, bz), RADIUS * 0.9, 0.3 * math.exp(-by / 6))):  # contact
                i0, j0 = int((cz - 3 * s + 60) * 2), int((cx - 3 * s + 90) * 2)
                i1, j1 = i0 + int(12 * s) + 2, j0 + int(12 * s) + 2
                i0, j0 = max(i0, 0), max(j0, 0)
                zz, xx = np.mgrid[i0:i1, j0:j1] * 0.5
                lit[i0:i1, j0:j1] *= 1 - k * np.exp(-((xx - 90 - cx) ** 2 + (zz - 60 - cz) ** 2) / (2 * s * s))
        return lit

    @staticmethod
    def _bilinear(grid: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Sample a 2D grid at fractional texel coordinates (u along columns)."""
        h, w = grid.shape
        u, v = np.clip(u, 0, w - 1.001), np.clip(v, 0, h - 1.001)
        i, j = v.astype(int), u.astype(int)
        fu, fv = u - j, v - i
        top = grid[i, j] * (1 - fu) + grid[i, j + 1] * fu
        bottom = grid[i + 1, j] * (1 - fu) + grid[i + 1, j + 1] * fu
        return top * (1 - fv) + bottom * fv

    # ------------------------------------------------------------ the studio
    def _studio(self, balls: np.ndarray, glow: float):
        """Table, brass frame and backdrop at 1/LOW resolution: (surface, depth buffer)."""
        w, h = self.low
        cam, eye = self.camera, self.camera.eye
        sy, sx = (np.mgrid[0:h, 0:w] * float(LOW) + LOW / 2).reshape(2, -1)
        d = cam.rays(sx, sy)
        rgb = np.empty((len(d), 3))
        depth = np.full(len(d), np.inf)

        # table: the plane y = 0; everything else sees the dark studio
        t = np.where(d[:, 1] < -1e-4, -eye[1] / np.minimum(d[:, 1], -1e-4), np.inf)
        hit = np.isfinite(t)
        rgb[~hit] = tonemap(environment(d[~hit]) * glow)
        p = eye + d[hit] * t[hit, None]
        x, z = p[:, 0], p[:, 2]
        gi = np.clip(((z + 120) * 2).astype(int), 0, self.grain.shape[0] - 1)
        gj = np.clip(((x + 160) * 2).astype(int), 0, self.grain.shape[1] - 1)
        pool = 0.12 + 0.88 * np.exp(-(x / 95) ** 2 - ((z - 5) / 60) ** 2)    # the key light's pool
        shadow = self._bilinear(self._shadow_map(balls), (x + 90) * 2, (z + 60) * 2)
        lit = WOOD * (self.grain[gi, gj] * pool * shadow * 1.9 * glow)[:, None]
        # satin finish: the softboxes mirrored in the table, blurry enough for a 1/4 sample
        coarse = d.reshape(h, w, 3)[::2, ::2].reshape(-1, 3) * np.array([1.0, -1.0, 1.0])
        sheen = environment(coarse).reshape((h + 1) // 2, (w + 1) // 2, 3)
        sheen = sheen.repeat(2, 0).repeat(2, 1)[:h, :w].reshape(-1, 3)[hit] * (0.07 * glow)
        rgb[hit] = tonemap(lit + sheen * (0.4 + 0.6 * pool)[:, None])
        depth[hit] = t[hit]

        # brass: the bar (along x) and two posts (along y), as ray-cylinder tests
        def cylinder(axis: int, centre, radius, lo, hi):
            a, b = [k for k in range(3) if k != axis]
            ends = np.zeros((2, 3))
            ends[:, axis], ends[:, a], ends[:, b] = (lo, hi), centre[0], centre[1]
            (ax, bx), (ay, by), dist = cam.project(ends)
            # only test pixels near the cylinder's projected axis: first its box, then a band
            pad = cam.focal * radius / dist.min() + 2 * LOW
            c0, c1 = (np.clip([min(ax, bx) - pad, max(ax, bx) + pad], 0, LOW * w) // LOW).astype(int)
            r0, r1 = (np.clip([min(ay, by) - pad, max(ay, by) + pad], 0, LOW * h) // LOW).astype(int)
            idx = (np.arange(r0, r1 + 1)[:, None] * w + np.arange(c0, min(c1 + 1, w))).ravel()
            idx = idx[idx < len(d)]
            px, py, ux, uy = sx[idx] - ax, sy[idx] - ay, bx - ax, by - ay
            f = np.clip((px * ux + py * uy) / (ux * ux + uy * uy + 1e-9), 0, 1)
            idx = idx[np.hypot(px - f * ux, py - f * uy) < pad]
            di = d[idx]
            oa, ob = eye[a] - centre[0], eye[b] - centre[1]
            qa = di[:, a] ** 2 + di[:, b] ** 2
            qb = oa * di[:, a] + ob * di[:, b]
            qa = np.maximum(qa, 1e-9)
            miss = np.sqrt(np.maximum(oa * oa + ob * ob - qb * qb / qa, 0))   # ray to axis
            s = (-qb - np.sqrt(np.maximum(radius ** 2 - miss ** 2, 0) * qa)) / qa
            # anti-aliased edge: how much of this (LOW x LOW) pixel the cylinder covers
            cover = np.clip((radius - miss) * cam.focal / (LOW * s * np.sqrt(qa) + 1e-9) + 0.5, 0, 1)
            along = eye[axis] + s * di[:, axis]
            ok = (cover > 0) & (s > 0) & (along > lo) & (along < hi) & (s < depth[idx])
            idx, di, s, cover = idx[ok], di[ok], s[ok], cover[ok]
            q = eye + di * s[:, None]
            nrm = np.zeros_like(q)
            nrm[:, a], nrm[:, b] = q[:, a] - centre[0], q[:, b] - centre[1]
            nrm = normalize(nrm)
            r = di - 2 * np.einsum("ij,ij->i", di, nrm)[:, None] * nrm
            shade = BRASS * (environment(r, 0.9) * 0.6 + 40 * (nrm @ KEY).clip(0)[:, None])   # brushed
            rgb[idx] += (tonemap(shade * glow) - rgb[idx]) * cover[:, None]
            depth[idx] = np.where(cover > 0.5, s, depth[idx])

        cylinder(0, (BAR_Y, 0.0), BAR_R, -POST_X - 1.5, POST_X + 1.5)
        for px in (-POST_X, POST_X):
            cylinder(1, (px, 0.0), POST_R, 0.0, BAR_Y + 1.2)
            cylinder(1, (px, 0.0), 3.2, 0.0, 0.7)           # round foot

        depth = depth.reshape(h, w)
        sharp = to_surface(rgb.reshape(h, w, 3))
        # depth of field: whatever is far from the balls' plane gets softer
        soft = pygame.transform.smoothscale(pygame.transform.smoothscale(sharp, (w // 5, h // 5)), (w, h))
        blur = smoothstep(25, 140, np.abs(np.where(np.isfinite(depth), depth, 600) - cam.distance))
        a, b = pygame.surfarray.pixels3d(sharp), pygame.surfarray.pixels3d(soft)
        a[:] = a + (b - a.astype(np.int16)) * blur.T[..., None]
        del a, b
        return pygame.transform.smoothscale(sharp, self.size), depth

    # ------------------------------------------------------------ chrome balls
    def _ball(self, pix: np.ndarray, centre: np.ndarray, depth_buf: np.ndarray) -> None:
        """Ray-trace one chrome sphere into the canvas pixels around its projection."""
        cam, eye = self.camera, self.camera.eye
        sx, sy, dist = cam.project(centre)
        r_px = cam.focal * RADIUS / dist + 2
        w, h = self.size
        x0, x1 = max(0, int(sx - r_px)), min(w, int(sx + r_px) + 1)
        y0, y1 = max(0, int(sy - r_px)), min(h, int(sy + r_px) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        gy, gx = np.mgrid[y0:y1, x0:x1] + 0.5
        d = cam.rays(gx.ravel(), gy.ravel())
        oc = eye - centre
        b = d @ oc
        miss = np.sqrt(np.maximum(oc @ oc - b * b, 0))               # ray to centre distance
        cover = np.clip((RADIUS - miss) / (dist / cam.focal) + 0.5, 0, 1)   # anti-aliased edge
        t = -b - np.sqrt(np.maximum(RADIUS ** 2 - miss ** 2, 0))
        nrm = normalize(eye + d * t[:, None] - centre)
        cos = -np.einsum("ij,ij->i", d, nrm)
        r = d + 2 * cos[:, None] * nrm                                 # mirror reflection
        fresnel = 0.80 + 0.20 * (1 - cos) ** 4
        # the ball sits in its own shadow: the lower half sees less of the lit table
        under = 1 - 0.45 * smoothstep(0.0, -0.9, r[:, 1]) * smoothstep(-0.2, -0.9, nrm[:, 1])
        col = tonemap(environment(r) * CHROME * (fresnel * under)[:, None] * self.glow)
        # hide the parts behind the brass frame (the depth buffer is 1/LOW resolution)
        dy = np.minimum((gy.ravel() // LOW).astype(int), depth_buf.shape[0] - 1)
        dx = np.minimum((gx.ravel() // LOW).astype(int), depth_buf.shape[1] - 1)
        cover = cover * (t < depth_buf[dy, dx])
        a = cover.reshape(y1 - y0, x1 - x0, 1).swapaxes(0, 1)
        dst = pix[x0:x1, y0:y1].astype(np.float32)
        dst += (col.reshape(y1 - y0, x1 - x0, 3).swapaxes(0, 1) - dst) * a
        pix[x0:x1, y0:y1] = dst.astype(np.uint8)

    # ------------------------------------------------------------ the frame
    def draw(self, seconds: float) -> pygame.Surface:
        cam = self.camera
        drift = seconds / 25.0
        cam.distance = 255.0 - 22.0 * float(smoothstep(0.0, 6.0, seconds)) - 6.0 * drift
        cam.set(0.95 - 0.16 * drift + 0.03 * math.sin(seconds * 0.4), 0.42 - 0.04 * drift)  # sets eye
        self.glow = 0.25 + 0.75 * float(smoothstep(0.0, 1.6, seconds))     # lights come up
        balls = ball_positions(seconds)

        studio, depth = self._studio(balls, self.glow)
        self.canvas.blit(studio, (0, 0))
        self._board(seconds)
        order = np.argsort(-np.linalg.norm(balls - cam.eye, axis=1))       # far to near
        for i in order:
            self._strings(balls[i])
        pix = pygame.surfarray.pixels3d(self.canvas)
        for i in order:
            self._ball(pix, balls[i], depth)
        del pix                                                            # unlock the surface

        self._trace(balls, seconds)
        self.draw_glow(34)
        self.draw_vignette(0.55)
        until = RELEASE + CYCLE - seconds
        hud = [f"t {seconds:5.2f} s",
               f"realign in {until:5.2f} s" if until > 0.02 else "realigned  20 / 20"]
        self.draw_text(seconds, hud=hud)
        return self.canvas

    def _strings(self, ball: np.ndarray) -> None:
        """Two thin strings from the bar to the top of the ball (the V keeps it in one plane)."""
        cam = self.camera
        up = normalize(np.array([0.0, BAR_Y - ball[1], -ball[2]]))       # towards the bar
        top = ball + up * RADIUS
        b = cam.project(top)
        for side in (-V_HALF, V_HALF):
            a = cam.project(np.array([ball[0] + side, BAR_Y - BAR_R, 0.0]))
            pygame.draw.aaline(self.canvas, (150, 146, 140), a[:2], b[:2])

    def _board(self, seconds: float) -> None:
        """A smoked acrylic board holds the balls back, then drops away at RELEASE."""
        away = max(0.0, seconds - RELEASE)
        fade = 1 - smoothstep(0.0, 0.45, away)
        if fade <= 0:
            return
        pull = PULL * float(smoothstep(0.7, 2.5, seconds))
        z, y = pull + RADIUS + 0.2 + 60 * away ** 2, -40 * away ** 2
        corners = [(-49, 5 + y, z), (49, 5 + y, z), (49, 44 + y, z), (-49, 44 + y, z)]
        pts = [self.camera.project(np.array(c, float))[:2] for c in corners]
        layer = pygame.Surface(self.size, pygame.SRCALPHA)
        a = float(fade * smoothstep(0.2, 1.0, seconds))
        pygame.draw.polygon(layer, (40, 44, 52, int(120 * a)), pts)
        pygame.draw.aalines(layer, (210, 215, 225, int(160 * a)), True, pts)
        self.canvas.blit(layer, (0, 0))

    def _trace(self, balls: np.ndarray, seconds: float) -> None:
        """Faint glowing line through the ball centres: the shape of the wave."""
        a = float(smoothstep(4.0, 6.5, seconds))
        flash = math.exp(-((seconds - RELEASE - CYCLE) / 0.35) ** 2)       # the realignment
        if a <= 0:
            return
        sx, sy, _ = self.camera.project(balls)
        k = np.linspace(0, COUNT - 1, COUNT * 6)                           # smooth it
        px, py = np.interp(k, np.arange(COUNT), sx), np.interp(k, np.arange(COUNT), sy)
        layer = pygame.Surface(self.size)
        col = np.array([70, 170, 255]) * (0.45 * a + 1.2 * flash)
        col = [int(min(255, c)) for c in col]
        pts = list(zip(px, py))
        pygame.draw.lines(layer, col, False, pts, max(2, round(3 * self.k)))
        w, h = self.size
        halo = pygame.transform.smoothscale(pygame.transform.smoothscale(layer, (w // 8, h // 8)), self.size)
        self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.canvas.blit(halo, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        pygame.draw.aalines(self.canvas, col, False, pts)


if __name__ == "__main__":
    run(PendulumWave, "day10_pendulum_wave", "Pendulum wave: twenty chrome balls drifting apart and realigning")
