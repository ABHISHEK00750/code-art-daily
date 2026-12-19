"""Day 02: an open ocean at sunset, ray traced one pixel at a time.

Every pixel shoots a ray from a gently bobbing boat. Rays that go up see a sunset sky with
clouds lit from below; rays that go down hit the sea, a sum of twelve sharp-crested sine waves.
The wave normals give Fresnel reflections of that sky, the sun's glitter path, turquoise light
through the crests, a little foam and haze at the horizon. Waves too small for a pixel are not
dropped: their slope is handed to the specular roughness, which is what spreads the sun into
a long glittering road. Everything is driven by time, so any frame can be rendered alone.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day02_ocean.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame
import pygame.gfxdraw

from daily_common import Scene, TAU, normalize, run, smoothstep, to_surface

SEED = 2
RES = 1 / 3                   # internal render scale, smooth-scaled up to the canvas
FOCAL = 1.05                 # focal length in canvas widths (about 51 degrees across)
HORIZON_Y = 0.45             # where the horizon sits on screen
EYE_HEIGHT = 3.0             # metres above the water
WAVE_COUNT = 12
WIND = math.radians(-18)     # main wave direction, swell rolls towards the camera
FOG_DISTANCE = 2600.0        # metres until the haze has eaten ~63 % of the sea
CLOUD_HEIGHT = 1400.0
SUN_RADIUS = math.radians(0.95)
SUN_AZIMUTH = math.radians(5)
SUN_ELEVATION = (math.radians(5.5), math.radians(0.6))   # over the 25 s reel


def lin(rgb):
    """sRGB 0..255 -> linear light, so the mixing happens like real light does."""
    return (np.asarray(rgb, np.float32) / 255) ** 2.2


ZENITH, HORIZON = lin((30, 42, 96)), lin((250, 128, 70))
BAND, HALO = lin((255, 84, 28)), lin((255, 170, 90))
SUN_LOW, SUN_HIGH = lin((255, 96, 36)), lin((255, 214, 150))
CLOUD_SHADOW, CLOUD_LIT = lin((70, 52, 88)), lin((255, 140, 90))
DEEP = lin((3, 14, 24))
TURQUOISE = lin((40, 190, 170))
FOAM = lin((236, 224, 220))


def ease(lo, hi, x):
    """smoothstep that stays in float32 (the shared one promotes to float64, twice as slow)."""
    x = np.clip((x - lo) * (1.0 / (hi - lo)), 0, 1)
    return x * x * (3 - 2 * x)


def aces(x):
    """Filmic tone curve: bright sun rolls off softly instead of clipping."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


class Ocean(Scene):
    TITLE = "the sea, in twelve sine waves"
    DAY = 2
    LINES = ("the tide doesn't hurry, neither should you",
             "every wave is the sea practising letting go",
             "the light leaves slowly, so you can watch it",
             "rest now. the water keeps the rhythm")
    BACKGROUND = (10, 8, 18)
    INTRO_SECONDS = 3.0
    LOOP_SECONDS = 22.0

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self.focal = FOCAL * self.iw
        self.cx, self.cy = self.iw / 2, self.ih * HORIZON_Y
        # one ray per pixel in camera space (x right, y up, z forward), rotated each frame
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        rays = np.stack([(px - self.cx) / self.focal, (self.cy - py) / self.focal, np.ones_like(px)], -1)
        self.local = normalize(rays).astype(np.float32)
        self.waves = self._make_waves(rng)
        self.noise = self._make_noise(rng, 128)
        self.haze_x = np.linspace(-0.8, 0.8, 128).astype(np.float32)
        self.gulls = [dict(az=rng.uniform(-0.45, 0.1), el=rng.uniform(0.07, 0.2), speed=rng.uniform(0.006, 0.014),
                           span=rng.uniform(7, 13) * self.k, rate=rng.uniform(1.6, 2.4), phase=rng.uniform(0, TAU))
                      for _ in range(4)]

    # ------------------------------------------------------------ building blocks
    def _make_waves(self, rng):
        """Wavelengths from a 70 m swell down to 0.5 m ripples, each with deep-water speed."""
        waves = []
        for i, length in enumerate(np.geomspace(70.0, 0.5, WAVE_COUNT)):
            angle = WIND + rng.normal(0, 0.35 + 0.05 * i)        # short waves wander more
            k = TAU / length
            amp = 0.018 * length ** 0.8 * rng.uniform(0.8, 1.2)  # short waves relatively steeper
            omega = math.sqrt(9.81 * k)                           # dispersion: long waves travel faster
            waves.append((k * math.sin(angle), -k * math.cos(angle), k, omega, amp, rng.uniform(0, TAU)))
        return waves

    @staticmethod
    def _make_noise(rng, n):
        """Tileable fractal noise (white noise shaped by 1/f in Fourier space), values 0..1."""
        f = np.fft.fftfreq(n)
        k = np.hypot(f[:, None], f[None, :])
        k[0, 0] = 1.0
        spectrum = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / k ** 1.7
        spectrum[0, 0] = 0
        field = np.real(np.fft.ifft2(spectrum))
        field = (field - field.min()) / (field.max() - field.min())
        return field.astype(np.float32)

    def sample(self, u, v):
        """Bilinear lookup in the wrapping noise tile (its size is a power of two)."""
        n = self.noise.shape[0]
        u, v = u * n, v * n
        u0, v0 = np.floor(u), np.floor(v)
        fu, fv = u - u0, v - v0
        i, j = u0.astype(np.int32) & (n - 1), v0.astype(np.int32) & (n - 1)
        flat, i1, j1 = self.noise.ravel(), (i + 1) & (n - 1), ((j + 1) & (n - 1)) * n
        j = j * n
        a = flat[j + i] + (flat[j + i1] - flat[j + i]) * fu
        b = flat[j1 + i] + (flat[j1 + i1] - flat[j1 + i]) * fu
        return a + (b - a) * fv

    def pose(self, seconds):
        """The boat: slow heave, pitch and roll from a few out-of-step sines."""
        s = seconds
        heave = 0.22 * math.sin(0.9 * s) + 0.08 * math.sin(1.7 * s + 1.0)
        pitch = -0.035 + 0.010 * math.sin(0.9 * s + 0.8) + 0.004 * math.sin(2.1 * s)
        roll = 0.018 * math.sin(0.7 * s + 2.0) + 0.006 * math.sin(1.9 * s)
        yaw = 0.025 * math.sin(0.23 * s)
        cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                                  math.cos(roll), math.sin(roll))
        turn = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        lean = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        return (0.0, EYE_HEIGHT + heave, 0.0), (turn @ tilt @ lean).astype(np.float32)

    def sun(self, seconds):
        """Sun direction and colour: it sinks over the reel and reddens near the horizon."""
        elev = SUN_ELEVATION[0] + (SUN_ELEVATION[1] - SUN_ELEVATION[0]) * float(smoothstep(0, 25, seconds))
        d = np.array([math.sin(SUN_AZIMUTH) * math.cos(elev), math.sin(elev),
                      math.cos(SUN_AZIMUTH) * math.cos(elev)], np.float32)
        warm = float(smoothstep(0.0, math.radians(6), elev))
        return d, SUN_LOW + (SUN_HIGH - SUN_LOW) * warm, elev

    # ------------------------------------------------------------ sky
    def sky(self, d, sun, sun_rgb, eye, disc=True, clouds=True):
        """Radiance seen along unit directions d (n, 3): gradient, sun glow, clouds, sun disc.
        Work is done on one number per ray where possible; colours are mixed in at the end."""
        y = np.clip(d[:, 1], 0, 1)
        mu = np.clip(d @ sun, -1, 1)
        toward = ((1 + mu) * 0.5) ** 5                                # 1 facing the sun, 0 behind
        up_mix = np.sqrt(ease(0, 0.55, y))
        bright = 0.35 + 0.8 * toward
        band = np.exp(y * -20) * (0.25 + 1.4 * toward)                # hot band along the horizon
        halo = 0.35 * np.exp((mu - 1) * 60) + 1.6 * np.exp((mu - 1) * 1500)
        col = (np.outer(bright * (1 - up_mix), HORIZON) + np.outer(bright * up_mix, ZENITH)
               + np.outer(band, BAND) + np.outer(halo, HALO))

        # clouds: thin stratus on a flat layer, drifting, lit from below by the low sun
        if clouds:
            up = np.flatnonzero(d[:, 1] > 0.004)
            du = d[up]
            t = CLOUD_HEIGHT / du[:, 1]
            x, z = eye[0] + du[:, 0] * t, eye[2] + du[:, 2] * t
            n = self.sample(x / 9000 + self.drift, z / 2600) * 0.7 + self.sample(x / 2500, z / 900 + self.drift) * 0.3
            dens = ease(0.50, 0.78, n) * np.exp(-t / 30000) * ease(0.004, 0.05, du[:, 1])
            m = mu[up]
            if disc:                                                  # the sun, where clouds let it through
                edge = ease(math.cos(SUN_RADIUS * 1.04), math.cos(SUN_RADIUS * 0.96), m) * (1 - 0.92 * dens)
                col[up] += np.outer(edge, sun_rgb * 14 + 2)
            cloudy = dens > 0
            up, dens, m = up[cloudy], dens[cloudy], m[cloudy]
            lit = ((1 + m) * 0.5) ** 3 * (1 - 0.45 * dens)
            lining = 6 * np.exp((m - 1) * 120) * (1 - dens)           # silver lining near the sun
            cloud = (np.outer(1 - lit, CLOUD_SHADOW) + np.outer(lit, CLOUD_LIT * (0.6 + 0.6 * sun_rgb / SUN_HIGH))
                     + np.outer(lining, sun_rgb))
            a = (0.92 * dens)[:, None]
            col[up] = col[up] * (1 - a) + cloud * a
        return col

    # ------------------------------------------------------------ sea
    def heights(self, x, z, seconds, foot, slopes=True, count=WAVE_COUNT):
        """Sum of sharp-crested waves e^(sin - 1). Waves smaller than the pixel footprint fade
        out, and their lost slope variance is returned so the shading can stay rough.
        Pixels arrive sorted by footprint, so each wave only touches the first n that see it."""
        h = np.zeros_like(x)
        hx, hz = np.zeros_like(x), np.zeros_like(x)
        lost = np.zeros_like(x)
        ks = np.array([w[2] for w in self.waves[:count]], np.float32) * 0.4
        ends = np.searchsorted(foot, 2.2 / ks)                    # beyond these, keep < 1 %
        sharps = np.searchsorted(foot, 0.08 / ks)                 # before these, keep > 99 %
        for (kx, kz, k, omega, amp, phase), n, sharp in zip(self.waves[:count], ends, sharps):
            if slopes:
                lost[n:] += 0.3 * (amp * k) ** 2                  # fully lost: all slope to roughness
            if n == 0:
                continue
            keep = np.ones(n, np.float32)
            keep[sharp:] = np.exp(-(foot[sharp:n] * (k * 0.4)) ** 2)
            theta = kx * x[:n] + kz * z[:n] + (phase - omega * seconds)
            e = np.exp(np.sin(theta) - 1)                        # 1 on the crest, e^-2 in the trough
            a = amp * keep * e
            h[:n] += a - amp * keep * 0.466                # minus its mean: sea level stays 0
            if slopes:
                c = a * np.cos(theta)
                hx[:n] += c * kx
                hz[:n] += c * kz
                lost[:n] += 0.3 * (amp * k) ** 2 * (1 - keep * keep)
        return h, hx, hz, lost

    def sea(self, d, eye, seconds, sun, sun_rgb):
        dy = -d[:, 1]
        t = eye[1] / dy                                              # hit the flat plane y = 0 ...
        foot = 0.9 * t / (self.focal * np.maximum(dy, 0.004))        # pixel length on the sea, in metres
        order = np.argsort(foot)                                     # near (sharp) pixels first
        d, dy, t, foot = d[order], dy[order], t[order], foot[order]
        h, _, _, _ = self.heights(eye[0] + d[:, 0] * t, eye[2] + d[:, 2] * t, seconds, foot, False, 7)
        t = np.maximum((eye[1] - h) / dy, 0.1)                       # ... then once more on the waves
        x, z = eye[0] + d[:, 0] * t, eye[2] + d[:, 2] * t
        h, hx, hz, lost = self.heights(x, z, seconds, foot)
        n = np.stack([-hx, np.ones_like(hx), -hz], 1)
        n /= np.sqrt(np.sum(n * n, 1, keepdims=True))

        v = -d
        nv = np.clip(np.sum(n * v, 1), 1e-3, 1)
        fres = (0.02 + 0.98 * (1 - nv) ** 5)[:, None]                # Schlick, water F0 = 0.02
        r = d + 2 * nv[:, None] * n
        r[:, 1] = np.abs(r[:, 1])                                    # rays bent into the sea look up
        reflection = self.sky(r, sun, sun_rgb, eye, disc=False)

        # the sun's glitter path: microfacet highlight, roughness grows with what pixels can't hold
        half = sun + v
        half /= np.sqrt(np.sum(half * half, 1, keepdims=True))
        nh = np.clip(np.sum(n * half, 1), 1e-3, 1)
        m2 = 0.006 + lost
        beck = np.exp(-(1 - nh * nh) / (nh * nh * m2)) / (math.pi * m2 * nh ** 4)
        lit = beck > 0.3                                             # glitter only where the sun is seen
        beck[lit] *= 0.4 + 3.0 * ease(0.62, 0.9, self.sample(x[lit] / 5 + 0.04 * seconds, z[lit] / 3 - 0.06 * seconds))
        spec = (beck * 0.04 / (4 * nv + 0.15))[:, None] * sun_rgb * 1.6

        # light through the water: turquoise in crests between us and the sun
        crest = np.clip(h / 0.45, 0, 1) ** 2
        facing = np.clip(np.sum(d[:, [0, 2]] * sun[[0, 2]], 1), 0, 1) ** 3
        steep = np.hypot(hx, hz)
        body = DEEP + TURQUOISE * (crest * facing * 0.35)[:, None] * sun_rgb

        # soft foam on the steepest crests, broken up by noise
        foam = ease(0.17, 0.32, steep) * crest
        some = foam > 0
        foam[some] *= ease(0.35, 0.75, self.sample(x[some] / 7, z[some] / 7 + 0.1 * seconds))
        lightfoam = FOAM * (0.18 + 0.5 * sun_rgb / SUN_HIGH)

        col = reflection * fres + body * (1 - fres) + spec
        col = col + (lightfoam - col) * (foam * 0.8)[:, None]

        # haze: far sea melts into the colour of the sky just above the horizon
        side = d[:, 0] / np.hypot(d[:, 0], d[:, 2])                  # sideways angle of each ray
        haze = np.stack([np.interp(side, self.haze_x, c) for c in self.horizon_sky(sun, sun_rgb, eye).T], 1)
        fog = (1 - np.exp(-t / FOG_DISTANCE))[:, None]
        out = np.empty_like(col)
        out[order] = col + (haze - col) * fog                       # back to screen order
        return out

    def horizon_sky(self, sun, sun_rgb, eye):
        """Sky colour just above the horizon, as a small table over the sideways angle."""
        x = self.haze_x
        flat = np.stack([x, np.full_like(x, 0.01), np.sqrt(1 - x * x)], 1).astype(np.float32)
        return self.sky(flat, sun, sun_rgb, eye, disc=False, clouds=False)

    # ------------------------------------------------------------ frame
    def render(self, seconds):
        eye, rot = self.pose(seconds)
        sun, sun_rgb, elev = self.sun(seconds)
        self.drift = seconds * 0.0016
        d = (self.local @ rot.T).reshape(-1, 3).astype(np.float32)
        water = d[:, 1] < -1e-4
        img = np.empty_like(d)
        img[~water] = self.sky(d[~water], sun, sun_rgb, eye)
        img[water] = self.sea(d[water], eye, seconds, sun, sun_rgb)
        exposure = 0.55 * (0.03 + 0.97 * float(smoothstep(0.0, 3.2, seconds)))
        rgb = aces(img * exposure) ** (1 / 2.2) * 255
        return rgb.reshape(self.ih, self.iw, 3), rot, elev

    def draw_gulls(self, seconds, rot):
        """Tiny silhouettes gliding along the horizon, wings flapping now and then."""
        for g in self.gulls:
            az = g["az"] + g["speed"] * seconds
            el = g["el"] + 0.01 * math.sin(0.5 * seconds + g["phase"])
            world = np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
            cam = rot.T @ world
            if cam[2] <= 0:
                continue
            x = (self.cx + self.focal * cam[0] / cam[2]) / RES
            y = (self.cy - self.focal * cam[1] / cam[2]) / RES
            beat = math.sin(TAU * g["rate"] * seconds + g["phase"])
            flap = beat if math.sin(0.6 * seconds + g["phase"]) > -0.2 else 0.25   # glide between bursts
            s = g["span"]
            tip, elbow = s * (0.12 + 0.45 * flap), s * (0.30 + 0.08 * flap)
            top = [(x - s, y - tip), (x - 0.42 * s, y - elbow), (x, y - 0.06 * s),
                   (x + 0.42 * s, y - elbow), (x + s, y - tip)]
            under = [(x + 0.42 * s, y - elbow + 0.16 * s), (x, y + 0.1 * s), (x - 0.42 * s, y - elbow + 0.16 * s)]
            wings = top + under
            pygame.gfxdraw.filled_polygon(self.canvas, wings, (38, 24, 34))
            pygame.gfxdraw.aapolygon(self.canvas, wings, (38, 24, 34))

    def draw(self, seconds):
        rgb, rot, elev = self.render(seconds)
        self.canvas.blit(to_surface(rgb, self.size), (0, 0))
        self.draw_gulls(seconds, rot)
        self.draw_glow(70)
        self.draw_vignette(0.45)
        self.draw_text(seconds, hud=[f"waves {WAVE_COUNT}   sun {math.degrees(elev):4.1f} deg",
                                     f"fresnel F0 0.02   rays {self.iw * self.ih:,}"])
        return self.canvas


if __name__ == "__main__":
    run(Ocean, "day02_ocean", "An open ocean at sunset, ray traced from a sum of sine waves")
