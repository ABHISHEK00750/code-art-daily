"""Day 13: an orbital sunrise, ray traced against a planet one pixel at a time.

We hang 760 km above a night-side Earth, looking east. Every pixel shoots a ray at a unit
sphere. Rays that hit it read continents, clouds and city lights from procedural maps wrapped
round the globe, get sun glint on the oceans and haze from the air they crossed. Rays that miss
it graze the atmosphere: a few lines of Rayleigh-style scattering (blue light is scattered
1/lambda^4 harder) turn a thin shell of air into layers of red, white and deep blue, and the
planet's own shadow decides which layers the sun can reach. So the first thing to light up is
the top of the sky, a thin line over a black limb, before the sun bursts over the edge.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day13_orbit_sunrise.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import Scene, TAU, box_blur, normalize, run, to_surface

SEED = 13
RES = 0.5                    # internal render scale, smooth-scaled up to the canvas
FOCAL = 0.9                  # focal length in canvas widths
ALTITUDE = 0.12              # camera height in planet radii (0.12 * 6371 km)
DIP = math.acos(1 / (1 + ALTITUDE))   # how far below level the horizon sits
LOOK_BELOW = math.radians(4.5)        # aim a little under the limb, so it sits high in frame
ROLL = math.radians(-6)
SPIN = 0.012                 # radians per second the planet turns under us
MAP_W, MAP_H = 4096, 2048    # equirectangular maps: longitude x latitude ...
MAP_LON, MAP_LAT = math.radians(96), math.radians(48)   # ... of just the region we fly over
SCALE_H = 0.0045             # atmosphere scale height (exaggerated ~3x for the camera)
SUN_RADIUS = 0.011           # radians, a little generous
SUN_AZIMUTH = math.radians(-7)
# sun height above the limb (radians) at these times: dark, first light, burst, climbing
SUN_KEYS = ((0.0, 4.0, 8.0, 14.0, 25.0), (-0.24, -0.1, 0.004, 0.10, 0.27))


def lin(rgb):
    """sRGB 0..255 -> linear light, so colours mix like real light does."""
    return (np.asarray(rgb, np.float32) / 255) ** 2.2


BETA = np.array([0.18, 0.42, 1.0], np.float32)    # Rayleigh: 1/lambda^4 for 680, 550, 440 nm
SUN_DEPTH = 0.45             # optical depth of the sunlight's path straight down to the ground
VIEW_DEPTH = 7.0             # optical depth of a view ray grazing the ground
OCEAN, SHALLOW = lin((3, 14, 34)), lin((14, 62, 80))
DESERT, FOREST = lin((190, 152, 104)), lin((52, 74, 38))
CLOUD = lin((240, 242, 246))
CITY = lin((255, 172, 86))
BOLT = lin((190, 205, 255))
TWILIGHT = lin((70, 96, 170)) * 0.08              # skylight from the lit air past the terminator
AIRGLOW = lin((40, 120, 60)) * 0.2


def smooth(lo, hi, x):
    """float32 smoothstep."""
    x = np.clip((x - np.float32(lo)) / np.float32(hi - lo), 0, 1)
    return x * x * (3 - 2 * x)


def aces(x):
    """Filmic tone curve: the bright sun rolls off softly instead of clipping."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def fractal(rng, h, w, slope, stretch=1.0):
    """Wrapping fractal noise from 1/f^slope shaped white noise, values 0..1."""
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    k = np.hypot(fy, fx * stretch)
    k[0, 0] = 1.0
    spec = (rng.normal(size=k.shape) + 1j * rng.normal(size=k.shape)) / k ** slope
    spec[0, 0] = 0
    f = np.fft.irfft2(spec, s=(h, w)).astype(np.float32)
    return (f - f.min()) / (f.max() - f.min())


def blur(img, r):
    return box_blur(box_blur(img, r, 0), r, 1).astype(np.float32)


def bilinear(tex, u, v):
    """Sample an (h, w, c) uint8 map at texel coordinates -> float32 0..1; longitude wraps."""
    h, w, c = tex.shape
    u0, v0 = np.floor(u), np.floor(v)
    fu, fv = (u - u0)[:, None], (v - v0)[:, None]
    i0 = u0.astype(np.int32) % w
    i1 = (i0 + 1) % w
    j0 = np.clip(v0.astype(np.int32), 0, h - 1) * w
    j1 = np.clip(v0.astype(np.int32) + 1, 0, h - 1) * w
    flat = tex.reshape(-1, c)
    top = flat[j0 + i0] * (1 - fu) + flat[j0 + i1] * fu
    bottom = flat[j1 + i0] * (1 - fu) + flat[j1 + i1] * fu
    return (top * (1 - fv) + bottom * fv) * np.float32(1 / 255)


def mipmapped(near, far, u, v, blend):
    """Sharp map up close, the 4x smaller one where a pixel covers many texels; each only where needed."""
    out = np.zeros((len(u), near.shape[2]), np.float32)
    a, b = blend < 1, blend > 0
    out[a] = bilinear(near, u[a], v[a])
    if b.any():
        out[b] += (bilinear(far, u[b] / 4, v[b] / 4) - out[b]) * blend[b, None]
    return out


class OrbitSunrise(Scene):
    TITLE = "sunrise from orbit · one ray per pixel, one sphere"
    DAY = 13
    LINES = ("from up here, every night is only a shadow",
             "the air is thinner than a coat of paint",
             "and still it holds every colour of the morning",
             "somewhere below, someone's alarm just rang")
    BACKGROUND = (2, 3, 8)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self.focal = FOCAL * self.iw
        self.cx, self.cy = self.iw / 2, self.ih / 2
        py, px = np.mgrid[0:self.ih, 0:self.iw].astype(np.float32) + 0.5
        rays = np.stack([(px - self.cx) / self.focal, (self.cy - py) / self.focal, np.ones_like(px)], -1)
        self.local = normalize(rays).reshape(-1, 3).astype(np.float32)
        self.eye = np.array([0.0, 1 + ALTITUDE, 0.0], np.float32)
        self.surface, self.clouds = self._make_maps(rng)
        self.surface_far, self.clouds_far = self._shrink(self.surface), self._shrink(self.clouds)
        stars = normalize(rng.normal(size=(2600, 3))).astype(np.float32)
        self.stars = stars, (rng.pareto(2.2, 2600) * 0.05 + 0.01).astype(np.float32)
        self.bolts = self._make_lightning(rng, 40)
        self.burst = self._make_burst(round(420 * self.k))
        self.ghosts = [(f, self._ghost_sprite(r * self.k, c)) for f, r, c in
                       ((0.55, 20, (60, 40, 20)), (1.25, 52, (20, 40, 60)), (1.6, 26, (50, 30, 50)),
                        (1.95, 84, (14, 24, 22)))]

    # ------------------------------------------------------------ planet maps
    def _make_maps(self, rng):
        """Continents, moisture, city lights and shallow seas, plus a separate cloud layer."""
        h, w = MAP_H, MAP_W
        elev = fractal(rng, h, w, 1.75)
        sea = np.quantile(elev[::8, ::8], 0.64)
        land = smooth(sea - 0.003, sea + 0.003, elev)
        shallow = smooth(sea - 0.05, sea, elev) * (1 - land)
        moist = fractal(rng, h, w, 1.5)
        # cities: sparse points, thickest along coasts and in a few crowded regions
        coast = np.exp(-((elev - sea) / 0.03) ** 2) * land
        crowd = smooth(0.55, 0.85, fractal(rng, h, w, 1.4)) ** 2
        chance = land * (0.0005 + 0.012 * coast + 0.06 * crowd)
        dots = (rng.random((h, w), np.float32) < chance) * (rng.random((h, w), np.float32) ** 3 * 2.5 + 0.4)
        cities = dots + 0.8 * blur(dots, 1) + 2.0 * blur(blur(dots, 3), 3)
        surface = np.stack([land, moist, np.clip(cities / 3, 0, 1), shallow], -1)
        # start the flight where the next 40 degrees east hold about as much land as sea
        band = land[h // 2 - h // 5:h // 2 + h // 5].mean(0)
        span = w * 40 // 96
        ahead = np.convolve(np.concatenate([band, band[:span]]), np.ones(span) / span, "valid")[:w]
        self.lon0 = -MAP_LON * float(np.argmin(np.abs(ahead - 0.45))) / w
        # clouds: stretched east-west like weather bands, with a finer octave for texture
        c = 0.75 * fractal(rng, h, w, 1.7, stretch=0.55) + 0.25 * fractal(rng, h, w, 1.1)
        clouds = smooth(0.50, 0.72, c)[..., None]
        return (surface * 255 + 0.5).astype(np.uint8), (clouds * 255 + 0.5).astype(np.uint8)

    @staticmethod
    def _shrink(tex):
        h, w, c = tex.shape
        return (tex.reshape(h // 4, 4, w // 4, 4, c).mean((1, 3)) + 0.5).astype(np.uint8)

    def _make_lightning(self, rng, count):
        """Flashes inside night-side storm clouds: where (on the turning globe), when, how bright."""
        bolts = []
        for _ in range(count):
            t0 = rng.uniform(0.3, 24.5)
            theta = math.radians(rng.uniform(2, 14))            # angle from the point below us
            az = math.radians(rng.uniform(-35, 35))
            p = np.array([math.sin(theta) * math.sin(az), math.cos(theta), math.sin(theta) * math.cos(az)])
            a = -SPIN * t0                                     # undo the spin at t0 -> map position
            q = np.array([p[0], p[1] * math.cos(a) - p[2] * math.sin(a), p[1] * math.sin(a) + p[2] * math.cos(a)])
            pulses = [(rng.uniform(0, 0.3), rng.uniform(0.3, 1.0)) for _ in range(rng.integers(2, 5))]
            bolts.append((t0, q.astype(np.float32), rng.uniform(0.0015, 0.004), pulses))
        return bolts

    @staticmethod
    def _make_burst(r):
        """Starburst for the sun: eight long diffraction spikes, twelve faint ones, a soft halo."""
        y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
        d, a = np.hypot(x, y) + 1e-3, np.arctan2(y, x) + math.radians(6) + ROLL
        spikes = np.abs(np.cos(4 * a)) ** 300 + 0.35 * np.abs(np.cos(6 * a + 0.26)) ** 600
        f = spikes * np.clip(1 - d / r, 0, 1) ** 2 * 40 / (d + 30) + 0.45 * np.exp(-d / (0.12 * r)) \
            + 2.5 * np.exp(-(d / (0.025 * r)) ** 2)
        return to_surface(np.clip(f, 0, 1)[..., None] * 255 * np.ones(3))

    @staticmethod
    def _ghost_sprite(r, color):
        y, x = np.mgrid[-round(r):round(r) + 1, -round(r):round(r) + 1]
        d = np.hypot(x, y)
        f = smooth(r, r * 0.8, d) * (0.6 + 0.4 * smooth(0.4 * r, r, d))
        return to_surface(f[..., None] * np.asarray(color, float))

    # ------------------------------------------------------------ camera and sun
    def camera(self, s):
        """Rotation camera -> world: look east just under the limb, with a slow drift and roll."""
        pitch = DIP + LOOK_BELOW - 0.02 * float(smooth(8, 25, s))
        yaw = 0.03 * math.sin(0.11 * s + 0.4)
        roll = ROLL + 0.012 * math.sin(0.17 * s)
        cy, sy, cp, sp, cr, sr = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                                  math.cos(roll), math.sin(roll))
        turn = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        tilt = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        lean = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
        return (turn @ tilt @ lean).astype(np.float32)

    def sun(self, s):
        over = float(np.interp(s, *SUN_KEYS))                   # radians above the limb
        e = over - DIP
        d = np.array([math.sin(SUN_AZIMUTH) * math.cos(e), math.sin(e), math.cos(SUN_AZIMUTH) * math.cos(e)])
        return d.astype(np.float32), over

    # ------------------------------------------------------------ light
    @staticmethod
    def sunlight(alt, mu, radius):
        """Sunlight reaching a point at height alt whose 'up' makes cos = mu with the sun:
        cut off by the planet's shadow, reddened by the air it crossed (a Chapman-ish airmass)."""
        low = np.where(mu >= 0, alt, radius * np.sqrt(np.clip(1 - mu * mu, 0, 1)) - 1)   # lowest point of the ray
        lit = smooth(-0.001, 0.002, low)
        depth = SUN_DEPTH * np.exp(-np.maximum(low, 0) / SCALE_H) / (np.maximum(mu, 0) + 0.09)
        return np.exp(-BETA * depth[:, None]) * lit[:, None]

    def sky(self, d, tc, b, sun):
        """Rays that miss the planet: layers of lit air, airglow, the sun's disc."""
        alt = np.where(tc > 0, b - 1, ALTITUDE)
        pc = self.eye + d * np.maximum(tc, 0)[:, None]           # where the ray skims lowest
        mu = (pc @ sun) / np.maximum(b, 1)
        light = self.sunlight(alt, mu, np.maximum(b, 1))
        cosg = d @ sun
        tau = BETA * VIEW_DEPTH * np.exp(-alt / SCALE_H)[:, None]
        rayleigh = (1 - np.exp(-tau)) * light * (0.75 * (1 + cosg * cosg))[:, None] * 0.5
        haze = (1 - np.exp(-3 * np.exp(-alt / (SCALE_H * 0.5))))[:, None]
        mie = haze * light * (0.3 * np.exp((cosg - 1) * 25) + 2.0 * np.exp((cosg - 1) * 600))[:, None]
        glow = AIRGLOW * np.exp(-((alt - 0.0105) / 0.0009) ** 2)[:, None]
        disc = smooth(math.cos(SUN_RADIUS * 1.1), math.cos(SUN_RADIUS * 0.9), cosg)[:, None]
        return rayleigh + mie + glow + disc * 60 * np.exp(-tau)

    def ground(self, d, tc, b, sun, s):
        """Rays that hit the planet: maps, sunlight, glint, city lights, lightning, haze."""
        t = tc - np.sqrt(np.clip(1 - b * b, 0, 1))
        n = self.eye + d * t[:, None]                            # on the unit sphere: position = normal
        view = np.clip(-np.sum(d * n, 1), 0, 1)
        ndl = n @ sun
        # turn the globe: rotate about the x axis (our north-south line) into map coordinates
        ca, sa = math.cos(SPIN * s), math.sin(SPIN * s)
        my, mz = n[:, 1] * ca + n[:, 2] * sa, n[:, 2] * ca - n[:, 1] * sa
        u = (np.arctan2(mz, my) - np.float32(self.lon0)) * np.float32(MAP_W / MAP_LON)
        v = (np.arcsin(np.clip(n[:, 0], -1, 1)) / np.float32(MAP_LAT) + 0.5) * MAP_H
        far = smooth(1.5, 5.0, MAP_W / MAP_LON * t / (self.focal * np.sqrt(view + 0.01)))
        surf = mipmapped(self.surface, self.surface_far, u, v, far)
        cov = mipmapped(self.clouds, self.clouds_far, u + 0.008 * s * MAP_W / MAP_LON, v, far)[:, 0]
        land, moist, cities, shallow = surf[:, 0:1], surf[:, 1:2], surf[:, 2] * 3, surf[:, 3:4]

        light = self.sunlight(np.zeros_like(ndl), ndl, np.ones_like(ndl))
        # cloud tops and the air above sit higher, so they catch the dawn before the ground does
        high = self.sunlight(np.full_like(ndl, 0.002), ndl, np.full_like(ndl, 1.002))
        green = smooth(0.35, 0.65, moist)
        albedo = (OCEAN + (SHALLOW - OCEAN) * shallow) * (1 - land) + (DESERT + (FOREST - DESERT) * green) * land
        sky_light = TWILIGHT * smooth(-0.3, 0.1, ndl)[:, None]
        cloud = CLOUD * (high * (0.1 + 2 * np.clip(ndl + 0.03, 0, 1))[:, None] + sky_light * 1.5)
        col = albedo * (light * np.clip(ndl, 0, 1)[:, None] * 2.2 + sky_light)
        col = col + (cloud - col) * (cov * 0.95)[:, None]

        # sun glint: the mirror image of the sun in open water, sharp core plus a wide sheen
        rs = (d - 2 * np.sum(d * n, 1)[:, None] * n) @ sun
        glint = 6 * np.exp((rs - 1) * 700) + 0.3 * np.exp((rs - 1) * 50)
        col += light * (glint * (1 - land[:, 0]) * (1 - cov))[:, None]

        night = 1 - smooth(-0.1, 0.03, ndl)
        col += CITY * (cities * night * (1 - 0.8 * cov) * 0.6)[:, None]
        for t0, q, radius, pulses in self.bolts:
            if -0.05 < s - t0 < 0.5:
                flash = sum(a * math.exp(-((s - t0 - dt) / 0.03) ** 2) for dt, a in pulses)
                c = np.array([q[0], q[1] * ca - q[2] * sa, q[1] * sa + q[2] * ca], np.float32)
                spot = np.exp(-np.sum((n - c) ** 2, 1) / radius ** 2) * (0.15 + cov) * night
                col += BOLT * (flash * 0.8 * spot)[:, None]

        # the air between us and the ground: extinction plus in-scatter, thick near the limb
        tau = BETA * (VIEW_DEPTH / 70) / (view + 0.02)[:, None]
        return col * np.exp(-tau) + (1 - np.exp(-tau)) * high * 0.4

    # ------------------------------------------------------------ frame
    def render(self, s):
        rot = self.camera(s)
        sun, over = self.sun(s)
        d = self.local @ rot.T
        tc = -(d @ self.eye)
        b = np.sqrt(np.maximum(np.sum(self.eye ** 2) - tc * tc, 0))   # closest approach to the centre
        # 1 = sky, 0 = planet, blended across one pixel at the limb so the edge doesn't stair-step
        edge = np.where(tc > 0, smooth(-0.5, 0.5, (b - 1) * self.focal / np.maximum(tc, 1e-3)), 1)
        img = np.zeros_like(d)
        up, down = edge > 0, edge < 1
        img[up] = self.sky(d[up], tc[up], b[up], sun) * edge[up, None]
        img[down] += self.ground(d[down], tc[down], b[down], sun, s) * (1 - edge[down, None])
        hit = edge < 0.5

        # stars: project fixed directions, keep the ones not behind the planet, fade with daylight
        dirs, mag = self.stars
        cam = dirs @ rot
        front = cam[:, 2] > 0.1
        cam, mag = cam[front], mag[front]
        x = (self.cx + self.focal * cam[:, 0] / cam[:, 2]).astype(int)
        y = (self.cy - self.focal * cam[:, 1] / cam[:, 2]).astype(int)
        inside = (x >= 0) & (x < self.iw) & (y >= 0) & (y < self.ih)
        idx = y[inside] * self.iw + x[inside]
        keep = ~hit[idx]
        fade = 1 - float(smooth(6.0, 13.0, s))
        np.add.at(img, idx[keep], (mag[inside][keep] * fade)[:, None] * lin((200, 214, 255)))

        # the eye adapts: wide open for the night side, stopping down once the sun is out
        exposure = (2.4 + (0.9 - 2.4) * float(smooth(6.5, 11.0, s))) * float(smooth(0.0, 2.5, s) * 0.97 + 0.03)
        rgb = aces(img * exposure) ** (1 / 2.2) * 255
        return rgb.reshape(self.ih, self.iw, 3), rot, sun, over

    def draw_flare(self, rot, sun, over):
        """Starburst and lens ghosts, as bright as the share of the sun's disc above the limb."""
        cam = rot.T @ sun
        show = float(smooth(-SUN_RADIUS, SUN_RADIUS * 1.5, over))
        if cam[2] <= 0 or show <= 0.01:
            return
        x = (self.cx + self.focal * cam[0] / cam[2]) / RES
        y = (self.cy - self.focal * cam[1] / cam[2]) / RES
        warm = float(smooth(0.0, 0.12, over))                    # deep orange at the edge, whiter later
        tint = (255 * show, (150 + 90 * warm) * show, (70 + 150 * warm) * show)
        burst = self.burst.copy()
        burst.fill(tuple(int(c) for c in tint), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(burst, burst.get_rect(center=(x, y)), special_flags=pygame.BLEND_RGB_ADD)
        w, h = self.size
        for f, sprite in self.ghosts:                             # ghosts line up through the frame centre
            g = sprite.copy()
            g.fill((int(255 * show),) * 3, special_flags=pygame.BLEND_RGB_MULT)
            self.canvas.blit(g, g.get_rect(center=(x + (w / 2 - x) * f, y + (h * 0.45 - y) * f)),
                             special_flags=pygame.BLEND_RGB_ADD)

    def draw(self, seconds):
        rgb, rot, sun, over = self.render(seconds)
        self.canvas.blit(to_surface(rgb, self.size), (0, 0))
        self.draw_flare(rot, sun, over)
        self.draw_glow(80)
        self.draw_vignette(0.5)
        self.draw_text(seconds, hud=[f"altitude {ALTITUDE * 6371:,.0f} km   sun {math.degrees(over):+5.1f} deg",
                                     f"rayleigh 1/lambda^4   rays {self.iw * self.ih:,}"])
        return self.canvas


if __name__ == "__main__":
    run(OrbitSunrise, "day13_orbit_sunrise", "An orbital sunrise over a procedural Earth, ray traced per pixel")
