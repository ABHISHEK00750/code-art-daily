"""Day 30: the finale. Flying above a sea of clouds at sunrise.

The camera glides low over two layers of cloud: a slow, deep floor and a thinner veil above it,
both made of tileable fractal noise and lit from the sun so every billow has a bright rim and a
blue shadow. Mountain peaks break through the sea, catching the first light on one face. The sun
climbs out of the haze, god rays fan through the veil, and at the end the picture fades into a
closing title card for the whole series.

Every pixel is a ray hitting a cloud plane, so any frame can be rendered on its own.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day30_sea_of_clouds.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, mix, run, smoothstep, to_surface

SEED = 30
RES = 0.4                       # internal render scale
TEX = 512                       # tileable noise texture size
HORIZON = 0.44                  # horizon height (fraction of the picture)
SPEED = 0.9                     # forward flight, world units per second
CARD = (20.5, 22.0)             # fade into the closing card
SKY_TOP = np.array([0.16, 0.20, 0.42], np.float32)
SKY_LOW = np.array([1.00, 0.62, 0.38], np.float32)
SUN = np.array([1.00, 0.86, 0.62], np.float32)
CLOUD_LIT = np.array([1.00, 0.80, 0.64], np.float32)
CLOUD_SHADE = np.array([0.38, 0.40, 0.62], np.float32)
ROCK = np.array([0.20, 0.17, 0.22], np.float32)
CARD_LINES = ("30 days, 30 scenes", "every pixel from code", "thank you for flying along")


def fbm(rng, size, octaves=5):
    """Tileable fractal noise: band-limited random fields, summed with falling weights."""
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    f = np.hypot(fx, fy)
    out = np.zeros((size, size), np.float32)
    for o in range(octaves):
        centre = 4 * 2 ** o / size
        band = np.exp(-((f - centre) / (0.6 * centre)) ** 2)
        field = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * band))
        out += (field / field.std() * 0.55 ** o).astype(np.float32)
    out -= out.min()
    return out / out.max()


def sample(tex, x, y):
    """Bilinear lookup that wraps around (x, y in texels)."""
    n = tex.shape[0]
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0).astype(np.float32), (y - y0).astype(np.float32)
    x0, y0 = x0.astype(np.int64) % n, y0.astype(np.int64) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    top = tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx
    bottom = tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


class SeaOfClouds(Scene):
    TITLE = "above a sea of clouds, at sunrise"
    DAY = 30
    TAG = "day 30 · finale"
    LINES = ("thirty days ago this was an empty file",
             "every morning, one more idea",
             "this one is for the view")
    LINE_START = 2.5
    BACKGROUND = (30, 30, 60)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        self.sx = (px - self.iw / 2) / self.ih          # screen x, aspect-correct
        self.sy = py / self.ih                          # 0 top .. 1 bottom
        self.below = np.maximum(self.sy - HORIZON, 1e-3)
        self.cloud = fbm(rng, TEX)
        self.veil = fbm(rng, TEX, 4)
        self.rays = rng.random(720).astype(np.float32)
        self.grain = (rng.random((self.ih, self.iw)).astype(np.float32) - 0.5) * 5
        # mountain ridges: (distance, height, x offset, roughness) - far ones are paler
        self.peaks = [(d, rng.uniform(0.6, 1.0), rng.uniform(0, 100), rng.random(64)) for d in (9.0, 5.5, 3.4)]
        font = self.text.latin(round(64 * self.k), "segoeuil.ttf")
        small = self.text.latin(round(40 * self.k), "segoeuisl.ttf")
        self.card = [font.render(CARD_LINES[0], True, (255, 246, 236)).convert_alpha()] + \
                    [small.render(s, True, (240, 226, 214)).convert_alpha() for s in CARD_LINES[1:]]

    # ------------------------------------------------------------ pieces
    def sun(self, t):
        """Sun position on screen: rises from the haze over the reel."""
        return 0.12, HORIZON + 0.02 - 0.10 * float(smoothstep(0.0, 20.0, t))

    def ridge(self, x, roughness, offset):
        """1-D mountain profile: a few sharp peaks with jagged detail."""
        u = x + offset
        base = np.zeros_like(u)
        for i, a in enumerate((1.0, 0.45, 0.2, 0.1)):
            f = 0.9 * 2.3 ** i
            base += a * (1 - np.abs(np.sin(u * f + roughness[i] * 6)))
        return base

    def draw(self, seconds):
        t = seconds
        sun_x, sun_y = self.sun(t)
        dawn = float(smoothstep(-1.0, 16.0, t))
        sx, sy = self.sx, self.sy
        dist_sun = np.hypot(sx - sun_x, (sy - sun_y) * 1.1)

        # sky: deep blue overhead, warm glow down at the horizon, brighter around the sun
        h = np.clip((HORIZON - sy) / HORIZON, 0, 1)
        sky = mix(SKY_LOW * (0.7 + 0.3 * dawn), SKY_TOP * (0.8 + 0.4 * dawn), h ** 0.55)
        sky = sky + SUN * (0.9 * np.exp(-dist_sun / 0.07) + 0.35 * np.exp(-dist_sun / 0.3))[..., None] * (0.5 + 0.5 * dawn)
        rgb = sky

        # mountains, far to near, lit on the sun-facing slope
        drift = t * SPEED
        for dist, height, offset, rough in self.peaks:
            x = sx * dist * 2.2 - 0.06 * drift * 3 / dist
            top = HORIZON + 0.015 - 0.11 * height / dist * 3.4 * self.ridge(x, rough, offset) / 1.75
            slope = self.ridge(x + 0.01, rough, offset) - self.ridge(x - 0.01, rough, offset)
            lit = np.clip(0.5 + 8 * slope * np.sign(sun_x - sx), 0, 1)
            haze = 1 - 1.6 / dist
            col = mix(ROCK, CLOUD_LIT * 0.9, lit * 0.55 * dawn)
            col = mix(col, rgb, haze * 0.9)
            mask = smoothstep(top - 0.002, top + 0.002, sy)
            rgb = mix(rgb, col, mask)

        # the cloud sea: a ray from the eye to the plane below, sampled in world space
        z = 0.11 / self.below                                     # depth along the ground
        wx = sx * z * 2.0
        wz = z + drift
        far = smoothstep(0.0, 0.05, self.sy - HORIZON)
        d1 = sample(self.cloud, wx * 90, wz * 90) * 0.7 + sample(self.cloud, wx * 260 + 40, wz * 260) * 0.3
        d1 = d1 * (0.6 + 0.4 * far) + 0.4 * (1 - far)
        # shading from the slope towards the sun: compare with a sample nudged sunward
        e = sample(self.cloud, wx * 90 - 1.5, wz * 90 + 1.5) * 0.7 + sample(self.cloud, wx * 260 + 38.5, wz * 260 + 1.5) * 0.3
        light = np.clip(0.5 + 4.0 * (d1 - e), 0, 1)
        dens = smoothstep(0.28, 0.6, d1)
        fog = np.exp(-z * 0.35)
        cloud = mix(CLOUD_SHADE, CLOUD_LIT, light * (0.4 + 0.6 * dawn)) * (0.75 + 0.35 * dens[..., None])
        cloud = cloud + SUN * (0.6 * np.exp(-np.abs(sx - sun_x) / 0.2) * (1 - fog) * dawn)[..., None]
        cloud = mix(sky, cloud, fog * 0.85 + 0.15)
        below = smoothstep(HORIZON - 0.004, HORIZON + 0.02, sy)
        sea = mix(rgb, cloud, 1 - (1 - dens) * 0.12)
        rgb = mix(rgb, sea, below)

        # the thin veil, a little higher and faster, drifting across everything near the horizon
        vz = 0.05 / self.below
        veil = sample(self.veil, sx * vz * 160 + t * 3, (vz + drift * 1.4) * 160)
        veil = smoothstep(0.45, 0.85, veil) * below * np.exp(-vz * 0.4) * 0.5
        rgb = mix(rgb, CLOUD_LIT * (0.6 + 0.5 * dawn), veil)

        # god rays: angular streaks from the sun, slowly turning
        ang = np.arctan2(sy - sun_y, sx - sun_x)
        k = (ang / math.tau % 1) * len(self.rays) / 6 + t * 0.4
        i0 = k.astype(np.int64)
        f = k - i0
        streak = self.rays[i0 % len(self.rays)] * (1 - f) + self.rays[(i0 + 1) % len(self.rays)] * f
        rays = smoothstep(0.55, 1.0, streak) * np.exp(-dist_sun / 0.45) * 0.45 * dawn
        rgb = rgb + SUN[None, None] * rays[..., None]

        # title room at the top, a filmic curve, grain
        rgb = rgb * (1 - 0.35 * (1 - smoothstep(0.0, 0.18, sy)))[..., None]
        rgb = 255 * np.clip(1.1 * rgb / (1 + 0.15 * rgb), 0, 1) + self.grain[..., None]

        self.canvas.blit(to_surface(rgb, self.size), (0, 0))
        self.draw_glow(40)
        self.draw_vignette(0.5)
        card = float(smoothstep(*CARD, t))
        if card < 1:
            self.draw_text(seconds, hud=[f"altitude {3200 + 40 * t:5.0f} m", f"sun {10 * (HORIZON + 0.02 - sun_y) / 0.1:4.1f}°"])
        if card > 0:
            self.draw_card(card, t)
        return self.canvas

    def draw_card(self, a, t):
        """Closing card: the picture dims, three lines rise in one after another."""
        w, h = self.size
        shade = pygame.Surface(self.size)
        shade.fill((14, 12, 26))
        shade.set_alpha(int(200 * a))
        self.canvas.blit(shade, (0, 0))
        y = h * 0.4
        for i, surf in enumerate(self.card):
            f = float(smoothstep(CARD[0] + 0.6 * i, CARD[0] + 0.6 * i + 1.2, t))
            surf.set_alpha(int(255 * f))
            self.canvas.blit(surf, surf.get_rect(center=(w / 2, y + (1 - f) * 14 * self.k)))
            y += surf.get_height() * (1.9 if i == 0 else 1.5)
        self.draw_hud(["the end · thank you"])


if __name__ == "__main__":
    run(SeaOfClouds, "day30_sea_of_clouds", "Flying above a sea of clouds at sunrise, the series finale")
