"""Day 01 - one galaxy, 100,000 suns.

A spiral galaxy built from a cloud of 100,000 stars. Two logarithmic arms carry the young blue
stars and the pink H-II nurseries, an old yellow bulge glows in the middle, and dark dust lanes
dim the light that passes behind them. Every star orbits at its own speed (the inner ones
faster), the galaxy condenses out of scattered dust in the first seconds, and the camera swings
slowly from edge-on to nearly face-on.

How it is drawn: each frame the stars are projected and splatted into two light buffers - a sharp
full-resolution one for pin-point stars and a small blurred one for the soft unresolved glow - and
both are tone-mapped like a long-exposure photograph.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day01_galaxy.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Camera, Scene, TAU, glow_sprite, mix, run, smoothstep, to_surface

SEED = 1
ARMS = 2
PITCH = math.radians(21)        # how tightly the arms wind
BULGE_STARS, DISK_STARS, ARM_STARS = 24_000, 46_000, 28_000
CLOUDS = 700                    # clumpy star clouds along the arms
NURSERIES, NURSERY_STARS = 170, 12  # pink H-II knots along the arms
DUST = 44_000                   # invisible particles that only absorb light
ROTATION = 0.014                # flat rotation curve: angular speed = ROTATION / (r + 0.08)
MYR_PER_SECOND = 9              # galactic years shown in the HUD
CAMERA_DISTANCE = 6.0
DUST_OPACITY = 1.1
SHARP_EXPOSURE, SOFT_EXPOSURE = 0.55, 0.2
GLOW_SCALE = 4                  # the soft glow buffer is 4x smaller than the canvas

BULGE = (1.00, 0.76, 0.50)      # old, warm stars
DISK = (1.00, 0.90, 0.78)
YOUNG = (0.60, 0.76, 1.00)      # hot blue stars in the arms
NURSERY = (1.00, 0.36, 0.62)    # hydrogen-alpha pink
REDDENING = np.array([0.75, 1.0, 1.35])   # dust swallows blue light first
SPACE_TOP, SPACE_BOTTOM = (3, 4, 10), (6, 5, 12)


def blur(img: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Box blur over the first two axes (repeated, it approaches a Gaussian)."""
    span = 2 * radius + 1
    for _ in range(passes):
        for axis in (0, 1):
            pad = [(0, 0)] * img.ndim
            pad[axis] = (radius + 1, radius)
            total = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis, dtype=np.float32)
            ahead = total[span:] if axis == 0 else total[:, span:]
            behind = total[:-span] if axis == 0 else total[:, :-span]
            img = (ahead - behind) / span
    return img


def arm_angle(r, arm):
    """Trailing logarithmic spiral: angle falls as the radius grows."""
    return arm * TAU / ARMS - np.log(np.maximum(r, 0.02) / 0.12) / math.tan(PITCH)


class Galaxy(Scene):
    TITLE, DAY = "one galaxy · 100,000 suns", 1
    LINES = ("this light left before we were born",
             "inner stars hurry, outer ones wait",
             "dust is stars that have not begun",
             "the dark between is only distance")
    BACKGROUND = SPACE_TOP

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        span = min(width, height * 0.8) * 0.36      # screen radius of the disk edge
        self.camera = Camera((width / 2, height * 0.475), span * CAMERA_DISTANCE, CAMERA_DISTANCE)
        self.small = (width // GLOW_SCALE, height // GLOW_SCALE)

        # --- star populations: radius, angle, height above the disk, colour, brightness, speed
        parts = [self._bulge(rng), self._disk(rng), self._arms(rng), self._nurseries(rng)]
        r, theta, y, color, lum, pattern = (np.concatenate(v) for v in zip(*parts))
        self.stars = self._orbits(rng, r, theta, y, pattern)
        self.color = color * lum[:, None]
        self.count = len(r)

        # --- dust: hugging the inner edge of each arm plus a thin patchy disk
        r = 0.10 + rng.gamma(2.4, 0.16, DUST)
        lane = rng.random(DUST) < 0.7
        theta = np.where(lane, arm_angle(r, rng.integers(ARMS, size=DUST)) + 0.24 + rng.normal(0, 0.15, DUST),
                         rng.uniform(0, TAU, DUST))
        y = rng.normal(0, 0.008 + 0.006 * r, DUST)
        self.dust = self._orbits(rng, r, theta, y, np.full(DUST, 0.6))
        self.dust_weight = np.where(lane, 1.0, 0.5) * smoothstep(1.25, 0.55, r)

        self.background = self._background(rng)
        self.spike = [self._spike_sprite(round(70 * self.k), level / 6) for level in range(1, 7)]
        self.fore = self._foreground(rng)
        self.flare = self._flare_sprite()
        self.layer = pygame.Surface(self.size, 0, 24)
        self.pixels = np.zeros((width, height, 3), np.uint8)     # backing store of the sharp layer
        self.touched = np.zeros(0, np.int64)

    # ------------------------------------------------------------ populations
    def _bulge(self, rng):
        n = BULGE_STARS
        r = 0.22 * rng.gamma(1.4, 0.55, n) ** 1.4               # very concentrated, de Vaucouleurs-like
        lift = rng.uniform(-1, 1, n)                              # point on a sphere, then flattened
        y = r * lift * 0.62
        r = r * np.sqrt(1 - lift ** 2)
        tint = mix(BULGE, (1.0, 0.86, 0.66), rng.random(n))
        return r, rng.uniform(0, TAU, n), y, tint, 0.35 + rng.pareto(2.6, n), np.zeros(n)

    def _disk(self, rng):
        n = DISK_STARS
        r = rng.gamma(1.6, 0.22, n)
        r = r[np.argsort(rng.random(n))]
        arm = rng.integers(ARMS, size=n)
        on_arm = rng.random(n) < 0.35                             # density wave: older stars bunch up too
        theta = np.where(on_arm, arm_angle(r, arm) + rng.normal(0, 0.35, n), rng.uniform(0, TAU, n))
        y = rng.normal(0, 0.018 + 0.02 * np.exp(-r / 0.2), n)
        tint = mix(DISK, BULGE, smoothstep(0.5, 0.05, r) * rng.random(n))
        return r, theta, y, tint, 0.35 + rng.pareto(2.4, n) * 0.9, np.where(on_arm, 0.5, 0.0)

    def _arms(self, rng):
        n = ARM_STARS
        # half the young stars live in clumpy star clouds strung along the arms, half are spread out
        clouds = 0.16 + rng.gamma(2.0, 0.2, CLOUDS)
        cloud_angle = arm_angle(clouds, rng.integers(ARMS, size=CLOUDS)) + rng.normal(0, 0.12, CLOUDS)
        pick = rng.integers(CLOUDS, size=n)
        size = rng.uniform(0.012, 0.035, CLOUDS)[pick]
        clumped = rng.random(n) < 0.5
        r_free = 0.14 + rng.gamma(2.0, 0.2, n)
        r = np.where(clumped, clouds[pick] + rng.normal(0, 1, n) * size, r_free)
        theta = np.where(clumped, cloud_angle[pick] + rng.normal(0, 1, n) * size / np.maximum(r, 0.05),
                         arm_angle(r_free, rng.integers(ARMS, size=n)) + rng.normal(0, 0.16, n))
        spur = ~clumped & (rng.random(n) < 0.25)                   # feathery spurs between the arms
        theta = theta + spur * rng.uniform(0.25, 0.9, n)
        y = rng.normal(0, 0.010, n)
        tint = mix(YOUNG, (0.92, 0.95, 1.0), rng.random(n) ** 2)
        lum = (0.3 + rng.pareto(1.7, n)) * smoothstep(1.35, 0.7, r)
        return r, theta, y, tint, np.minimum(lum, 14), np.ones(n)

    def _nurseries(self, rng):
        knots = 0.22 + rng.gamma(2.2, 0.17, NURSERIES)
        angles = arm_angle(knots, rng.integers(ARMS, size=NURSERIES)) + rng.normal(0, 0.05, NURSERIES)
        r = np.repeat(knots, NURSERY_STARS) + rng.normal(0, 0.008, NURSERIES * NURSERY_STARS)
        theta = np.repeat(angles, NURSERY_STARS) + rng.normal(0, 0.012, NURSERIES * NURSERY_STARS)
        n = len(r)
        tint = mix(NURSERY, (1.0, 0.62, 0.78), rng.random(n) * 0.5)
        return r, theta, rng.normal(0, 0.006, n), tint, 0.6 + rng.pareto(2.0, n), np.ones(n)

    def _orbits(self, rng, r, theta, y, pattern):
        """Orbit data plus a scattered starting point for the opening condensation."""
        own = ROTATION / (r + 0.08)                               # differential rotation
        wave = ROTATION / (0.6 + 0.08)                            # arm pattern speed
        rate = own + (wave - own) * pattern * 0.6                 # arm stars partly follow the wave
        n = len(r)
        cloud = rng.normal(0, 1, (n, 3)) * np.array([1.6, 0.9, 1.6]) + rng.normal(0, 0.15, (n, 3))
        delay = 0.15 + 1.6 * rng.random(n) + 0.6 * np.minimum(r, 1.2)
        return dict(r=r, theta=theta, y=y, rate=rate, cloud=cloud, delay=delay)

    def positions(self, o, seconds):
        """World positions at a time: disk in the x-z plane, y up."""
        form = smoothstep(o["delay"], o["delay"] + 2.2, seconds)   # 0 = scattered dust, 1 = in orbit
        angle = o["theta"] + o["rate"] * seconds + (1 - form) * 2.4   # swirl inwards while forming
        disk = np.stack([o["r"] * np.cos(angle), o["y"], o["r"] * np.sin(angle)], axis=1)
        return disk + (o["cloud"] - disk) * (1 - form)[:, None] ** 2, form

    # ------------------------------------------------------------ static layers
    def _background(self, rng):
        w, h = self.size
        g = np.linspace(0, 1, h)[:, None, None]
        img = np.broadcast_to(mix(SPACE_TOP, SPACE_BOTTOM, g[..., 0]), (h, w, 3)).copy()
        n = 3500                                                  # far, faint stars
        xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
        img[ys, xs] += (rng.pareto(3.0, n)[:, None] * 34 + 6) * mix((0.8, 0.85, 1.0), (1.0, 0.9, 0.8), rng.random(n))
        surf = to_surface(img)
        for _ in range(14):                                       # tiny distant galaxies
            size = rng.uniform(5, 16) * self.k
            blob = pygame.Surface((round(size * 4), round(size * 4)))
            c = [int(v) for v in np.array((40, 34, 30)) * rng.uniform(0.5, 1.2)]
            pygame.draw.ellipse(blob, c, blob.get_rect().inflate(-size * 2, -size * rng.uniform(2.6, 3.6)))
            blob = pygame.transform.rotate(pygame.transform.smoothscale(
                pygame.transform.smoothscale(blob, (6, 6)), blob.get_size()), rng.uniform(0, 360))
            surf.blit(blob, (rng.uniform(0, w), rng.uniform(0, h)), special_flags=pygame.BLEND_RGB_ADD)
        return surf

    def _spike_sprite(self, radius, level):
        """JWST-style six-point diffraction spikes around a bright foreground star."""
        r = radius
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
        d = np.hypot(x, y) + 1e-6
        light = np.exp(-d / (0.06 * r)) * 1.4
        for a in (0, 60, 120, 90):
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            along, across = np.abs(x * c + y * s), np.abs(-x * s + y * c)
            weight = 0.35 if a == 90 else 1.0
            light += weight * np.exp(-across / 0.9) * np.clip(1 - along / r, 0, 1) ** 2.2
        return to_surface(np.minimum(light, 1)[..., None] * np.array([235, 240, 255]) * level)

    def _foreground(self, rng):
        w, h = self.size
        n = 90
        return dict(x=rng.uniform(0, w, n), y=rng.uniform(0, h, n), depth=rng.uniform(0.3, 1.0, n),
                    lum=0.4 + rng.pareto(1.6, n), speed=rng.uniform(1.5, 4.0, n), phase=rng.uniform(0, TAU, n),
                    color=mix((0.75, 0.85, 1.0), (1.0, 0.85, 0.7), rng.random(n)), spiky=np.arange(n) < 5)

    def _flare_sprite(self):
        """Soft halo plus a faint horizontal anamorphic streak for the galactic core."""
        w, h = round(900 * self.k), round(140 * self.k)
        y, x = np.mgrid[-h // 2:h // 2, -w // 2:w // 2].astype(float)
        streak = np.exp(-np.abs(y) / (2.2 * self.k)) * np.exp(-np.abs(x) / (110 * self.k))
        halo = np.exp(-np.hypot(x, y) / (40 * self.k))
        return to_surface(streak[..., None] * np.array([120, 150, 255]) + halo[..., None] * np.array([255, 220, 170]) * 0.7)

    # ------------------------------------------------------------ rendering
    def project(self, pos, roll):
        sx, sy, depth = self.camera.project(pos)
        cx, cy = self.camera.center
        c, s = math.cos(roll), math.sin(roll)
        dx, dy = sx - cx, sy - cy
        return cx + dx * c - dy * s, cy + dx * s + dy * c, depth

    @staticmethod
    def corners(sx, sy, w, h):
        """Bilinear footprint of each point: four pixel indices (x-major, as pygame stores them)
        and their weights, so a star sliding between pixels never flickers."""
        x0, y0 = np.floor(sx), np.floor(sy)
        inside = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
        fx, fy = (sx - x0)[inside].astype(np.float32), (sy - y0)[inside].astype(np.float32)
        idx = (x0[inside] * h + y0[inside]).astype(np.int64)
        idx = np.concatenate([idx, idx + h, idx + 1, idx + h + 1])
        wts = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
        return idx, wts, inside

    def splat(self, sx, sy, rgb, shape):
        """Dense (w, h, 3) light buffer - used for the small glow layer."""
        w, h = shape
        idx, wts, inside = self.corners(sx, sy, w, h)
        rgb = np.tile(rgb[inside].astype(np.float32), (4, 1)) * wts[:, None]
        out = np.empty((w * h, 3), np.float32)
        for c in range(3):
            out[:, c] = np.bincount(idx, rgb[:, c], minlength=w * h)
        return out.reshape(w, h, 3)

    def sharp_layer(self, sx, sy, rgb):
        """Full-resolution pin-point stars. Only the touched pixels are summed and written, which
        is far cheaper than developing a whole 2.6 megapixel float image every frame."""
        w, h = self.size
        idx, wts, inside = self.corners(sx, sy, w, h)
        light = rgb[inside] * SHARP_EXPOSURE
        light = np.minimum(light / (1 + light) * 300, 255).astype(np.float32)   # per-star tone curve
        pixels, slot = np.unique(idx, return_inverse=True)
        value = np.empty((len(pixels), 3), np.float32)
        for c in range(3):
            value[:, c] = np.bincount(slot, wts * np.tile(light[:, c], 4), minlength=len(pixels))
        flat = self.pixels.reshape(-1, 3)
        flat[self.touched] = 0                                     # clear last frame's stars
        flat[pixels] = np.minimum(value, 255)
        self.touched = pixels
        pygame.surfarray.blit_array(self.layer, self.pixels)
        return self.layer

    @staticmethod
    def develop(light, exposure):
        """Film-like tone curve: bright cores roll off smoothly instead of clipping."""
        light = light * exposure
        return np.minimum(light / (1 + light) * 290, 255).astype(np.uint8)

    def extinction(self, seconds, roll, star_x, star_y, star_depth):
        """How much light each star keeps after passing through the dust in front of it."""
        pos, form = self.positions(self.dust, seconds)
        sx, sy, depth = self.project(pos, roll)
        w, h = self.small
        ix, iy = (sx / GLOW_SCALE).astype(int), (sy / GLOW_SCALE).astype(int)
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        cell = iy[ok] * w + ix[ok]
        weight = (self.dust_weight * form ** 3)[ok]
        amount = np.bincount(cell, weight, minlength=w * h)
        mean_depth = np.bincount(cell, weight * depth[ok], minlength=w * h) / np.maximum(amount, 1e-6)
        amount = blur(amount.reshape(h, w), 2).ravel()
        sx_i = np.clip((star_x / GLOW_SCALE).astype(int), 0, w - 1)
        sy_i = np.clip((star_y / GLOW_SCALE).astype(int), 0, h - 1)
        cell = sy_i * w + sx_i
        behind = np.clip(0.5 + (star_depth - mean_depth[cell]) * 4.0, 0.08, 1.0)   # light from behind the lane
        tau = amount[cell] * behind * DUST_OPACITY
        return np.exp(-tau[:, None] * REDDENING)

    def draw(self, seconds):
        w, h = self.size
        swing = float(smoothstep(2.5, 24.5, seconds))
        tilt = mix(0.06, 1.18, swing).item()                   # edge-on -> nearly face-on
        roll = mix(-0.42, -0.14, swing).item()
        self.camera.set(0.35 + 0.012 * seconds, tilt)

        pos, form = self.positions(self.stars, seconds)
        sx, sy, depth = self.project(pos, roll)
        light = self.color * (0.25 + 0.75 * form)[:, None] * self.extinction(seconds, roll, sx, sy, depth)

        # foreground stars: fixed in space, a little parallax as the camera swings, twinkling
        f = self.fore
        twinkle = f["lum"] * (0.75 + 0.25 * np.sin(seconds * f["speed"] + f["phase"])) * smoothstep(0.0, 2.0, seconds)
        fx, fy = f["x"] + tilt * 30 * self.k * f["depth"], (f["y"] - tilt * 90 * self.k * f["depth"]) % h
        fore_rgb = f["color"] * twinkle[:, None] * 2.5

        # sharp layer: pin-point stars at full resolution
        layer = self.sharp_layer(np.concatenate([sx, fx]), np.concatenate([sy, fy]),
                                 np.concatenate([light, fore_rgb]))
        canvas = self.canvas
        canvas.blit(self.background, (0, 0))
        canvas.blit(layer, (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        # soft layer: unresolved starlight, nebular glow and bloom, from a 4x smaller buffer
        gw, gh = self.small
        soft = self.splat(sx / GLOW_SCALE, sy / GLOW_SCALE, light, (gw, gh))
        half = soft.reshape(gw // 2, 2, gh // 2, 2, 3).mean(axis=(1, 3))     # wide halo at half size
        wide = blur(half, 7).repeat(2, axis=0).repeat(2, axis=1)
        soft = blur(soft, 1) * 0.5 + blur(soft, 4) * 0.33 + wide * 0.17
        glow = pygame.surfarray.make_surface(self.develop(soft, SOFT_EXPOSURE))
        canvas.blit(pygame.transform.smoothscale(glow, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)

        # core flare, breathing slowly and growing as the bright bulge turns towards us
        core = self.project(np.zeros((1, 3)), roll)
        strength = float(smoothstep(1.5, 5.0, seconds)) * (0.40 + 0.18 * swing + 0.05 * math.sin(seconds * 1.3))
        flare = self.flare.copy()
        flare.fill([round(255 * strength)] * 3, special_flags=pygame.BLEND_RGB_MULT)
        canvas.blit(flare, flare.get_rect(center=(core[0][0], core[1][0])), special_flags=pygame.BLEND_RGB_ADD)

        # a handful of bright foreground stars with diffraction spikes
        for i in np.flatnonzero(f["spiky"]):
            level = min(5, int(twinkle[i] * 1.6))
            sprite = self.spike[level]
            canvas.blit(sprite, sprite.get_rect(center=(fx[i], fy[i])), special_flags=pygame.BLEND_RGB_ADD)

        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"stars {self.count:,}", f"tilt {math.degrees(tilt):4.1f}°",
                                     f"+{seconds * MYR_PER_SECOND:5.1f} Myr"])
        return canvas


if __name__ == "__main__":
    run(Galaxy, "day01_galaxy", "A spiral galaxy of 100,000 stars forms from dust and turns towards us.")
