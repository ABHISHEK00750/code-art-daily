"""Day 11: a shallow reef seen from below, where the light comes down in pieces.

The camera dives in through the surface and levels out a few metres down. Every pixel of
the water is ray traced: rays that go up meet a moving wave surface and either refract out
to the sky (inside Snell's window, with the sun burning in it) or are mirrored back by total
internal reflection; rays that go down meet a rippled sand floor lit by moving caustics.
Red light dies first in water, so everything fades towards blue with distance.

A school of 240 silver fish is a boids flock (separation, alignment, cohesion) simulated
once in __init__ at a fixed step and interpolated, so every frame stands alone. A fish
flashes when its banked flank mirrors the bright surface into the camera. Halfway through a
barracuda cuts through the school and it bursts open. Marine snow and bubbles drift by.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day11_reef.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Camera, Scene, TAU, glow_sprite, run, smoothstep, to_surface

F32 = np.float32
SEED = 11
RES = 1 / 3                  # internal render scale for the water, smooth-scaled up
FOCAL = 0.78                 # focal length in canvas widths
ETA = 1.33                   # refractive index of water
FLOOR_Y = -9.0               # mean depth of the sand (metres)
SIGMA = np.array([0.20, 0.075, 0.05], F32)   # absorption per metre: red goes first
FISH, FISH_LEN = 240, 0.46
DT, SIM_SECONDS = 1 / 30, 25.5
PREDATOR = (11.0, 17.0)      # when the barracuda crosses the school (seconds)
WAVES = [(0.3, 3.4, 0.04), (1.5, 2.1, 0.025), (2.7, 1.3, 0.014), (4.2, 0.8, 0.009),
         (5.4, 0.47, 0.005), (0.9, 0.29, 0.003)]  # angle, length, amp
TEX = 384                    # caustic texture size (one tile)


def lin(rgb):
    return (np.asarray(rgb, F32) / 255) ** 2.2


def unit(v):
    v = np.asarray(v, F32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), F32(1e-6))


SKY_ZENITH, SKY_HORIZON = lin((120, 185, 255)), lin((235, 245, 255))
WATER_UP, WATER_DOWN = lin((40, 160, 190)), lin((2, 30, 62))
SAND = lin((240, 220, 180))
SILVER, BACK = np.array([2.4, 2.5, 2.6], F32), lin((34, 52, 70))
SUN_AIR = unit([0.42, 1.0, 0.62])
_h = SUN_AIR[[0, 2]] / ETA                          # Snell's law: the sun is steeper underwater
SUN_UP = np.array([_h[0], math.sqrt(1 - _h @ _h), _h[1]], F32)


def aces(x):
    """Filmic tone curve, then back to sRGB 0..255."""
    x = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return x ** (1 / 2.2) * 255


def floor_height(x, z):
    """Gentle sand dunes."""
    return FLOOR_Y + 0.6 * np.sin(0.35 * x + 0.2 * z) + 0.35 * np.sin(0.8 * z - 0.3 * x + 1.0)


def caustic(x, z, t):
    """Tileable water caustic (iterated warping): thin bright lines where light focuses."""
    px, pz = np.mod(x, TAU) - 250.0, np.mod(z, TAU) - 250.0
    ix, iz, c = px.copy(), pz.copy(), np.ones_like(px)
    with np.errstate(divide="ignore", invalid="ignore"):
        for n in range(5):
            tt = t * (1 - 3.5 / (n + 1))
            ix, iz = px + np.cos(tt - ix) + np.sin(tt + iz), pz + np.sin(tt - iz) + np.cos(tt + ix)
            c += 1 / np.hypot(px * 0.005 / np.sin(ix + tt), pz * 0.005 / np.cos(iz + tt))
    c = 1.17 - np.clip(c / 5, 0, 2) ** 1.4
    return np.nan_to_num(np.abs(c) ** 8).astype(F32)


def simulate_school(rng):
    """Boids, integrated once. Returns positions, velocities and bank angles per step."""
    steps = int(SIM_SECONDS / DT) + 2
    pos = np.column_stack([rng.uniform(9, 13, FISH), rng.normal(-4.0, 0.6, FISH), rng.uniform(9, 14, FISH)])
    vel = np.tile([-3.2, 0.0, -0.4], (FISH, 1)) + rng.normal(0, 0.3, (FISH, 3))
    out_p, out_v = np.empty((steps, FISH, 3), F32), np.empty((steps, FISH, 3), F32)
    for s in range(steps):
        t = s * DT
        out_p[s], out_v[s] = pos, vel
        diff = pos[None, :, :] - pos[:, None, :]                  # [i, j] = j - i
        d2 = np.einsum("ijk,ijk->ij", diff, diff) + np.eye(FISH) * 1e9
        near, close = (d2 < 1.6 ** 2).astype(float), d2 < 0.55 ** 2
        cnt = np.maximum(near.sum(1, keepdims=True), 1)
        align = near @ vel / cnt - vel
        cohere = near @ pos / cnt - pos
        separate = -np.einsum("ij,ijk->ik", close / d2, diff)
        w = 0.33 * t + 1.6                                         # a slow loop in front of the camera
        goal = np.array([2.6 * math.sin(w), -4.0 + 0.7 * math.sin(0.5 * t), 10.5 + 2.2 * math.cos(w)])
        acc = 1.1 * align + 0.7 * cohere + 1.6 * separate + 0.5 * (goal - pos)
        pred = predator_at(t)
        if pred is not None:                                      # flee the barracuda
            away = pos - pred[0]
            d = np.linalg.norm(away, axis=1, keepdims=True)
            acc += 25 * away / d ** 3 * (d < 3.5)
        acc[:, 1] += 3 * np.clip(-1.5 - pos[:, 1], -2, 0) + 3 * np.clip(-7.0 - pos[:, 1], 0, 2)
        vel = vel + acc * DT
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vel *= np.clip(speed, 1.6, 4.4 if pred is not None else 3.2) / speed
        pos = pos + vel * DT
    # bank into turns: yaw rate from the change in heading over two steps
    v0, v1 = out_v[:-2], out_v[2:]
    turn = (v0[..., 2] * v1[..., 0] - v0[..., 0] * v1[..., 2]) / np.maximum((v0 ** 2).sum(-1), 1e-6)
    bank = np.clip(turn / (2 * DT) * 0.35, -1.1, 1.1)
    return out_p, out_v, np.concatenate([bank[:1], bank, bank[-1:]]).astype(F32)


def predator_at(t):
    """(position, velocity) of the barracuda, or None when it is off stage."""
    t0, t1 = PREDATOR
    if not t0 <= t <= t1:
        return None
    u = (t - t0) / (t1 - t0)
    a, b = np.array([-14.0, -4.6, 14.0]), np.array([13.0, -3.4, 7.0])
    return a + (b - a) * u + np.array([0, 0.4 * math.sin(u * 5), 0]), (b - a) / (t1 - t0)


def smooth_noise(rng, w, h, cells):
    """Soft value noise 0..1 at (h, w): random cells, smooth-scaled up."""
    small = to_surface(rng.random((cells, max(1, cells * w // h)))[..., None].repeat(3, 2) * 255)
    return pygame.surfarray.array_red(pygame.transform.smoothscale(small, (w, h))).T / 255.0


def make_rock(rng, w, h, coral=None):
    """Sprite of a rock (lumpy, lit from above, crusted with coral) or a sea fan."""
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    if coral is not None:
        def branch(x, y, ang, length, width):
            if length < 10:
                return
            x2, y2 = x + math.cos(ang) * length, y - math.sin(ang) * length
            pygame.draw.line(surf, (*coral, 255), (x, y), (x2, y2), max(2, int(width)))
            for da in (-0.38, 0.32):
                branch(x2, y2, ang + da + rng.normal(0, 0.12), length * rng.uniform(0.7, 0.82), width * 0.75)
        for a in (1.35, 1.8):
            branch(w / 2, h, a, h * 0.2, w * 0.035)
        return surf
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    height = np.full((h, w), -1.0)
    for _ in range(4):                                            # a few overlapping domes
        cx, rx, ry = rng.uniform(0.3, 0.7), rng.uniform(0.2, 0.35), rng.uniform(0.5, 0.95)
        height = np.maximum(height, 1 - ((x - cx) / rx) ** 2 - ((y - 1) / ry) ** 2)
    height += 0.25 * (smooth_noise(rng, w, h, 14) - 0.5)
    alpha = np.clip(height * 25, 0, 1) * np.clip((1 - y) * 6, 0, 1)   # soft where it meets the sand
    gy, gx = np.gradient(height * 40)
    shade = np.clip(0.45 + 0.55 * (-gy * 0.8 + gx * 0.3) / np.sqrt(1 + gx ** 2 + gy ** 2), 0.15, 1)
    patches = smooth_noise(rng, w, h, 10)
    base = np.array([120, 112, 96.0]) + (patches > 0.6)[..., None] * np.array([90, 10, 30.0]) \
        + (patches < 0.3)[..., None] * np.array([40, 60, -20.0])
    grain = 0.75 + 0.25 * smooth_noise(rng, w, h, 60)
    rgb = base * (shade * grain * (0.5 + 0.5 * (1 - y)))[..., None]
    pygame.surfarray.pixels3d(surf)[...] = np.clip(rgb, 0, 255).swapaxes(0, 1).astype(np.uint8)
    pygame.surfarray.pixels_alpha(surf)[...] = (alpha.T * 255).astype(np.uint8)
    return surf


class Reef(Scene):
    TITLE, DAY = "reef  ·  240 boids under a refracted sun", 11
    LINES = ("the sea keeps its light in pieces",
             "every turn is a flash of silver",
             "two hundred minds, one shape",
             "down here even the sun swims")
    BACKGROUND = (4, 30, 52)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        lw, lh = self.low = (round(width * RES), round(height * RES))
        sx, sy = np.meshgrid((np.arange(lw) + 0.5) / RES, (np.arange(lh) + 0.5) / RES)
        f = FOCAL * width                                         # camera-space ray per pixel
        self.dcam = unit(np.stack([(sx - width / 2) / f, -(sy - height / 2) / f, np.ones_like(sx)], -1))
        grid = np.arange(TEX, dtype=F32) * (TAU / TEX)
        self.ctex = caustic(*np.meshgrid(grid, grid), 7.3)    # one tile, animated by sliding it
        self.fish_p, self.fish_v, self.fish_bank = simulate_school(rng)
        self.fish_phase = rng.uniform(0, TAU, FISH).astype(F32)
        self.fish_size = rng.uniform(0.85, 1.15, FISH).astype(F32)
        # rocks and corals on the sand: (base position, width m, height m, sprite)
        self.rocks = []
        fan, orange = (150, 70, 135), (230, 120, 70)
        for x, z, rw, rh, coral in ((-4.8, 8.5, 4.6, 2.2, None), (-2.6, 9.5, 1.6, 2.0, orange),
                                    (5.2, 10.5, 3.2, 3.4, fan), (3.8, 9.0, 3.0, 1.4, None),
                                    (-8.5, 18.0, 6.0, 3.0, None), (9.5, 22.0, 7.0, 3.4, None),
                                    (-1.5, 26.0, 3.0, 3.0, fan), (2.5, 30.0, 8.0, 2.6, None)):
            sprite = make_rock(rng, 360, round(360 * rh / rw), coral)
            self.rocks.append((np.array([x, floor_height(x, z) + 0.15, z]), rw, rh, sprite))
        # marine snow and rising bubbles
        self.snow = rng.uniform([-10, -9, 0.5], [10, 0, 26], (450, 3))
        self.snow_drift = rng.normal([0.12, -0.05, 0.0], 0.04, (450, 3))
        self.dots = [glow_sprite(r, (255, 255, 255), 1.6) for r in (1.2, 2, 3, 5, 8)]
        self.bubble = self._bubble_sprite(48)
        burst = rng.uniform([-1.5, -1.2, 1.2], [1.5, 0.6, 4.0], (70, 3))
        self.bubbles = [(p, None, rng.uniform(1.6, 2.8), rng.uniform(0.05, 0.13)) for p in burst]
        for src, off in ((np.array([-4.4, FLOOR_Y + 1.8, 8.5]), 0.0), (np.array([4.6, FLOOR_Y + 1.6, 9.5]), 0.4)):
            for k in range(40):
                self.bubbles.append((src + rng.normal(0, 0.1, 3), off + k * 0.55, rng.uniform(0.8, 1.1),
                                     rng.uniform(0.03, 0.07)))

    @staticmethod
    def _bubble_sprite(r):
        """A thin bright rim with a small highlight: what a bubble looks like underwater."""
        y, x = np.mgrid[-r:r + 1, -r:r + 1] / r
        d = np.hypot(x, y)
        rim = np.exp(-((d - 0.88) / 0.08) ** 2) + 0.12 * (d < 0.9)
        spot = np.exp(-(np.hypot(x + 0.35, y + 0.4) / 0.18) ** 2) * 1.4
        return to_surface(np.clip(rim + spot, 0, 1)[..., None] * np.array([200, 235, 255.0]))

    # ------------------------------------------------------------ camera
    def camera(self, seconds):
        """Dive in just below the surface looking up at the sun, then level out and sway."""
        phase, t = self.timing(seconds)
        e = float(smoothstep(0, 1, t))
        eye = np.array([0.4 * math.sin(phase), -0.35 - 3.3 * e + 0.12 * math.sin(2 * phase), -1.5 + 1.5 * e])
        tilt = -1.15 * (1 - e) - 0.08 * e + 0.03 * math.sin(3 * phase)
        w, h = self.size
        cam = Camera((w / 2, h / 2), FOCAL * w, 0.0, target=eye)
        cam.set(0.07 * math.sin(phase) * e, tilt)
        return cam, eye

    # ------------------------------------------------------------ water, surface and sand
    def caustics(self, x, z, t):
        """Two slices of the caustic tile, sliding and warping across each other."""
        k = TEX / TAU
        u1 = (x * 1.7 + 0.35 * np.sin(z * 0.9 + t * 0.9)) * k
        v1 = (z * 1.7 + 0.3 * t + 0.35 * np.sin(x * 0.8 - t * 0.7)) * k
        u2 = ((0.8 * x - 0.6 * z) * 1.3 - 0.25 * t + 0.3 * np.sin(z * 1.1 - t)) * k
        v2 = ((0.6 * x + 0.8 * z) * 1.3 + 0.2 * t) * k
        a = self.ctex[v1.astype(np.int32) % TEX, u1.astype(np.int32) % TEX]
        b = self.ctex[v2.astype(np.int32) % TEX, u2.astype(np.int32) % TEX]
        return 0.6 * (a + b) + 1.4 * np.sqrt(a * b)

    def water(self, cam, eye, seconds):
        d = self.dcam @ cam.rot.astype(F32)                       # camera rays -> world rays
        dy = d[..., 1]
        col = np.zeros(d.shape, F32)
        dist = np.full(dy.shape, 60.0, F32)
        up, down = dy > 0.015, dy < -0.015

        # rays that meet the surface: refract out to the sky, or reflect back (TIR)
        du = d[up]
        ts = F32(-eye[1]) / du[:, 1]
        px, pz = eye[0] + ts * du[:, 0], eye[2] + ts * du[:, 2]
        gx, gz = np.zeros_like(px), np.zeros_like(px)
        for i, (ang, length, amp) in enumerate(WAVES):            # deep-water waves, w = sqrt(g k)
            k = TAU / length
            c = amp * k * np.cos(k * (math.cos(ang) * px + math.sin(ang) * pz) - math.sqrt(9.8 * k) * seconds + i)
            gx += c * F32(math.cos(ang))
            gz += c * F32(math.sin(ang))
        calm = np.exp(-ts / 18)                                   # waves too small to see far away
        n = unit(np.stack([-gx * calm, np.ones_like(gx), -gz * calm], -1))
        c = np.einsum("ij,ij->i", du, n)
        sin2 = ETA ** 2 * (1 - c ** 2)
        cos_t = np.sqrt(np.clip(1 - sin2, 0, 1))
        out = unit(ETA * du - (ETA * c - cos_t)[:, None] * n)
        sun = np.clip(out @ SUN_AIR, 0, 1)
        sky = SKY_HORIZON + (SKY_ZENITH - SKY_HORIZON) * np.clip(out[:, 1:2], 0, 1) ** 0.6
        sky = sky * 0.9 + (sun ** 900 * 60 + sun ** 14 * 0.8)[:, None]
        fresnel = np.where(sin2 >= 1, 1.0, 0.02 + 0.98 * (1 - cos_t) ** 3)[:, None]
        mirror = WATER_DOWN + (WATER_UP - WATER_DOWN) * (0.1 + 0.5 * (1 - c[:, None]) ** 2)
        col[up] = (1 - fresnel) * sky + fresnel * mirror
        dist[up] = ts

        # rays that meet the sand: dunes, ripples, caustics, darker with depth
        dd = d[down]
        tf = F32(FLOOR_Y - eye[1]) / dd[:, 1]
        for _ in range(2):                                        # settle onto the dunes
            tf = (floor_height(eye[0] + tf * dd[:, 0], eye[2] + tf * dd[:, 2]) - F32(eye[1])) / dd[:, 1]
        fx, fz = eye[0] + tf * dd[:, 0], eye[2] + tf * dd[:, 2]
        slope = 0.21 * np.cos(0.35 * fx + 0.2 * fz) - 0.105 * np.cos(0.8 * fz - 0.3 * fx + 1)
        lambert = np.clip(0.85 - 0.5 * slope, 0, 1)               # dunes facing the sun are brighter
        ripple = 0.88 + 0.12 * np.sin(5.2 * (0.8 * fx + 0.6 * fz) + 1.2 * np.sin(0.9 * fz)) * np.exp(-tf / 14)
        detail = np.exp(-tf / 14)                                 # caustics blur away in the distance
        light = self.caustics(fx, fz, seconds) * detail + 0.42 * (1 - detail)
        light = 0.22 + lambert * (0.15 + 1.8 * light)
        down_light = np.exp(-SIGMA * (-FLOOR_Y))
        col[down] = SAND * (light * ripple)[:, None] * down_light * 1.5
        dist[down] = tf

        # water between: red light dies first, the rest fades to a deep or bright blue
        trans = np.exp(-SIGMA * np.minimum(dist, 200)[..., None])
        k = np.clip((dy + F32(0.7)) / F32(1.45), 0, 1)[..., None]
        tint = WATER_DOWN + (WATER_UP - WATER_DOWN) * (k * k * (3 - 2 * k))
        self.tint = tint
        return col * trans + tint * (1 - trans), d, dist

    def shafts(self, cam, d, dist, seconds):
        """God rays: slanted sheets of light that all point back to the sun's vanishing point."""
        vx, vy, vz = cam.project(cam.eye + SUN_UP * 1e4)
        if vz <= 0:
            return np.zeros(dist.shape, F32)
        lh, lw = dist.shape
        sx = (np.arange(lw, dtype=F32) + 0.5) / RES - vx
        sy = (np.arange(lh, dtype=F32) + 0.5) / RES - vy
        ang = np.arctan2(sx[None, :], sy[:, None]) * 40
        f = sum(np.sin(ang * k + seconds * s + o) for k, s, o in ((0.7, 0.35, 0), (1.3, -0.5, 2), (2.9, 0.8, 4),
                                                                    (5.3, -1.1, 1), (8.1, 0.6, 3)))
        beams = np.clip(f / 3.2 + 0.2, 0, 1) ** 2.4
        depth = 1 - np.exp(-np.minimum(dist, 40) / 9)
        forward = 0.3 + 0.7 * np.clip(d @ SUN_UP, 0, 1) ** 3
        return beams * depth * forward

    # ------------------------------------------------------------ things in the water
    def fogged(self, rgb, depth, sx, sy, y):
        """Light colours for their depth below the surface and fog them like the water behind."""
        lh, lw = self.tint.shape[:2]
        fog = self.tint[np.clip(np.asarray(sy) * RES, 0, lh - 1).astype(int), np.clip(np.asarray(sx) * RES, 0, lw - 1).astype(int)]
        trans = np.exp(-SIGMA * np.asarray(depth, F32)[..., None])
        sunk = np.exp(-SIGMA * -np.minimum(np.asarray(y, F32), 0)[..., None])
        return aces((rgb * sunk * trans + fog * (1 - trans)) * 1.3)

    def draw_rocks(self, cam):
        for pos, rw, rh, sprite in sorted(self.rocks, key=lambda r: -cam.project(r[0])[2]):
            sx, sy, depth = cam.project(pos)
            if depth < 1:
                continue
            scale = cam.focal / depth
            img = pygame.transform.smoothscale(sprite, (max(2, round(rw * scale)), max(2, round(rh * scale))))
            alpha = pygame.surfarray.array_alpha(img)              # fills below must not touch alpha
            trans = np.exp(-SIGMA * depth) * np.exp(-SIGMA * -pos[1]) * 2.0
            fog = self.fogged(np.zeros(3, F32), depth, sx, sy - rh * scale / 2, pos[1])
            img.fill([int(v) for v in np.clip(trans * 255, 0, 255)], special_flags=pygame.BLEND_RGB_MULT)
            img.fill([int(v) for v in fog], special_flags=pygame.BLEND_RGB_ADD)
            pygame.surfarray.pixels_alpha(img)[...] = alpha
            self.canvas.blit(img, img.get_rect(midbottom=(sx, sy)))

    def draw_fish(self, cam, eye, seconds):
        s = min(seconds / DT, len(self.fish_p) - 1.001)
        i, f = int(s), s - int(s)
        pos = self.fish_p[i] * (1 - f) + self.fish_p[i + 1] * f
        vel = self.fish_v[i] * (1 - f) + self.fish_v[i + 1] * f
        bank = self.fish_bank[i] * (1 - f) + self.fish_bank[i + 1] * f + 0.3 * np.sin(9 * seconds + self.fish_phase)
        head = unit(vel)
        # flank normal: sideways, rolled by the bank; the mirror image of the view ray tells
        # whether the fish reflects the bright surface (flash) or the deep blue below
        side = unit(np.stack([head[:, 2], np.zeros(FISH, F32), -head[:, 0]], -1))
        nrm = side * np.cos(bank)[:, None] + np.array([0, 1, 0], F32) * np.sin(bank)[:, None]
        view = unit(pos - eye)
        nrm *= -np.sign(np.einsum("ij,ij->i", nrm, view))[:, None]
        refl = view - 2 * np.einsum("ij,ij->i", view, nrm)[:, None] * nrm
        flash = smoothstep(-0.15, 0.7, refl[:, 1]) ** 2
        body = BACK + (SILVER - BACK) * flash[:, None].astype(F32)
        length = FISH_LEN * self.fish_size
        tails, noses = pos - head * length[:, None] / 2, pos + head * length[:, None] / 2
        width, color, y = length * 0.25, body, pos[:, 1]
        pred = predator_at(seconds)
        if pred is not None:                                      # the barracuda joins the list
            p, v = pred
            h = v / np.linalg.norm(v)
            tails, noses = np.vstack([tails, p - h * 1.2]), np.vstack([noses, p + h * 1.2])
            width, y = np.append(width, 0.3), np.append(y, p[1])
            color = np.vstack([color, lin((70, 80, 90))])
        x0, y0, d0 = cam.project(tails)
        x1, y1, d1 = cam.project(noses)
        depth = (d0 + d1) / 2
        rgb = self.fogged(color, depth, (x0 + x1) / 2, (y0 + y1) / 2, y).astype(int).tolist()
        wpx = width * cam.focal / np.maximum(depth, 0.1)
        keep = [k for k in np.argsort(-depth) if min(d0[k], d1[k]) > 0.6]
        drawn = [(x0[k], y0[k], x1[k], y1[k], wpx[k], rgb[k]) for k in keep]
        u = np.linspace(0, 1, 9)
        prof = np.sin(np.pi * u ** 0.75)                          # body outline, tail to nose
        for x0, y0, x1, y1, wpx, rgb in drawn:
            ax, ay = x1 - x0, y1 - y0
            ln = max(math.hypot(ax, ay), 1e-3)
            if ln < wpx * 1.2:                                    # seen head-on: keep a minimum length
                ax, ay, ln = ax / ln * wpx * 1.2, ay / ln * wpx * 1.2, wpx * 1.2
            px, py = -ay / ln * wpx / 2, ax / ln * wpx / 2
            top = [(x0 + ax * a + px * b, y0 + ay * a + py * b) for a, b in zip(u, prof)]
            bot = [(x0 + ax * a - px * b, y0 + ay * a - py * b) for a, b in zip(u, prof)]
            fin = [(x0 - ax * 0.2 + px * 0.9, y0 - ay * 0.2 + py * 0.9), (x0 + ax * 0.08, y0 + ay * 0.08),
                   (x0 - ax * 0.2 - px * 0.9, y0 - ay * 0.2 - py * 0.9)]
            pygame.draw.polygon(self.canvas, rgb, top + bot[::-1])
            pygame.draw.polygon(self.canvas, rgb, fin)
            if wpx > 3:
                pygame.draw.aalines(self.canvas, rgb, True, top + bot[::-1])
        return min(len(drawn), FISH)

    def draw_particles(self, cam, eye, seconds):
        # marine snow: wrapped in a box that travels with the camera
        lo = eye[[0, 2]] + np.array([-10, 0.5])
        p = self.snow + self.snow_drift * seconds
        p[:, [0, 2]] = lo + np.mod(p[:, [0, 2]] - lo, [20, 25.5])
        x, y, z = cam.project(p)
        for k in np.argsort(-z):
            if z[k] < 0.5 or p[k, 1] > -0.1:
                continue
            idx = 4 if z[k] < 1.5 else 3 if z[k] < 3 else 2 if z[k] < 6 else 1 if z[k] < 12 else 0
            level = int(np.clip(150 * math.exp(-z[k] / 14) / (1 + idx * 0.6), 0, 255))
            img = self.dots[idx].copy()
            img.fill((level, level, level), special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(img, img.get_rect(center=(x[k], y[k])), special_flags=pygame.BLEND_RGB_ADD)
        # bubbles: a burst from the dive, then two thin streams rising from the reef
        for start, t0, speed, radius in self.bubbles:
            age = seconds if t0 is None else (seconds - t0) % 22.0 if seconds > t0 else -1
            if age < 0:
                continue
            q = start + np.array([0.1 * math.sin(7 * age + start[0] * 9), speed * age, 0.1 * math.cos(6 * age)])
            if q[1] > -0.05:
                continue
            bx, by, bz = cam.project(q)
            if bz < 0.4:
                continue
            r = max(2, round(radius * cam.focal / bz))
            img = pygame.transform.smoothscale(self.bubble, (2 * r, 2 * r))
            fade = int(255 * math.exp(-bz / 18))
            img.fill((fade, fade, fade), special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(img, (bx - r, by - r), special_flags=pygame.BLEND_RGB_ADD)

    # ------------------------------------------------------------ frame
    def draw(self, seconds):
        cam, eye = self.camera(seconds)
        col, d, dist = self.water(cam, eye, seconds)
        rays = self.shafts(cam, d, dist, seconds)
        self.canvas.blit(to_surface(aces(col * 1.3), self.size), (0, 0))
        self.draw_rocks(cam)
        count = self.draw_fish(cam, eye, seconds)
        light = rays[..., None] * np.array([110, 190, 210], F32) * 0.5
        self.canvas.blit(to_surface(light, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_particles(cam, eye, seconds)
        splash = 1 - float(smoothstep(0.0, 0.9, seconds))         # white-out as we break the surface
        if splash > 0:
            v = int(230 * splash)
            self.canvas.fill((v, v, v), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_glow(70)
        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"fish {count:3d}", f"depth {-eye[1]:4.1f} m"])
        return self.canvas


if __name__ == "__main__":
    run(Reef, "day11_reef", "A shallow reef from below: caustics, Snell's window and a flashing boids school")
