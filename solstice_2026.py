"""Winter solstice 2026: the longest night, as a solargraph of 184 sun paths.

A pinhole camera left on a frozen lake at 52 deg N from the June solstice to the December one
would burn one line into its paper for every day the sun crossed the sky. Here every one of those
lines is computed, not drawn by hand: the sun's declination for each date (a low-precision
almanac formula), then its hour angle from sunrise to sunset, turned into a direction in the sky
and projected through an equidistant fisheye. The arcs sink lower and shorter as the year darkens,
the day length readout shrinks with them, and after the last and lowest arc night falls. The
camera turns north, the stars wheel round the pole, and a small cabin keeps its window lit.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py solstice_2026.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import datetime
import math

import numpy as np
import pygame

from daily_common import Scene, TAU, glow_sprite, run, smoothstep, to_surface

# the seed is a sentence in ASCII, for whoever decodes it
WISH = (108, 105, 103, 104, 116, 32, 114, 101, 116, 117, 114, 110, 115)
SEED = sum(WISH)
RES = 0.5                        # internal render scale for the landscape
FOCAL = 0.48                     # fisheye: canvas widths per radian
LAT = math.radians(52.0)         # roughly Amsterdam, Berlin, Warsaw, Kyiv
H0 = math.radians(-0.833)        # sunrise: upper limb on the horizon, with refraction
FIRST = datetime.date(2026, 6, 21)
DAYS = 184                       # jun 21 .. dec 21, both solstices included
J2000 = datetime.datetime(2000, 1, 1, 12)
CAM_H = 1.7                      # metres: we stand on the ice

# the film: when each thing happens (seconds)
ARC0, ARC_STEP, ARC_DRAW = 0.8, 0.088, 0.8   # one arc starts every 88 ms
LAST0, LAST_DRAW = 16.9, 2.3                 # the solstice arc is drawn slowly
PAN = (19.4, 21.8)                           # turn from south to north
TRAILS0 = 19.6                               # shutter open on the stars
EGG_AT, EGG_LEN = 23.1, 0.4
TOMORROW = 23.4
SUNSET_AZ = math.radians(228)                # where the december sun goes down


def lin(*rgb):
    """sRGB 0..255 -> linear light."""
    return (np.array(rgb, np.float32) / 255) ** 2.2


def aces(x):
    """Filmic tone curve."""
    return np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


# ------------------------------------------------------------------ the astronomy
def declination(days):
    """Sun declination (radians) for days since J2000.0, Astronomical Almanac low precision."""
    g = np.radians(357.529 + 0.98560028 * days)
    lam = np.radians(280.459 + 0.98564736 * days + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    return np.arcsin(np.sin(np.radians(23.439)) * np.sin(lam))


def sunset_angle(dec):
    """Hour angle (radians) at which the sun touches the horizon."""
    c = (math.sin(H0) - math.sin(LAT) * np.sin(dec)) / (math.cos(LAT) * np.cos(dec))
    return np.arccos(np.clip(c, -1, 1))


def day_length(noon):
    """Seconds from sunrise to sunset, re-evaluating the declination at both ends."""
    h = sunset_angle(declination(noon))
    for _ in range(3):
        h = (sunset_angle(declination(noon - h / TAU)) + sunset_angle(declination(noon + h / TAU))) / 2
    return float(h / math.pi * 86400)


def sky_dir(dec, ha):
    """Equatorial (declination, hour angle) -> unit vector (east, up, north)."""
    cd = np.cos(dec)
    return np.stack([-cd * np.sin(ha),
                     np.sin(dec) * math.sin(LAT) + cd * np.cos(ha) * math.cos(LAT),
                     np.sin(dec) * math.cos(LAT) - cd * np.cos(ha) * math.sin(LAT)], -1)


def to_equatorial(v):
    """Inverse of sky_dir."""
    pole = np.array([0, math.sin(LAT), math.cos(LAT)])
    meridian = np.array([0, math.cos(LAT), -math.sin(LAT)])
    return np.arcsin(np.clip(v @ pole, -1, 1)), np.arctan2(-v[..., 0], v @ meridian)


def noon_of(day):
    d = datetime.datetime.combine(FIRST + datetime.timedelta(day), datetime.time(12))
    return (d - J2000).total_seconds() / 86400


# ------------------------------------------------------------------ the lens
class Fisheye:
    """Equidistant fisheye: distance from centre is proportional to angle off the axis."""

    def __init__(self, yaw, pitch, width, height):
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        self.basis = np.array([[cy, 0, -sy],                    # right
                               [-sp * sy, cp, -sp * cy],        # up
                               [sy * cp, sp, cy * cp]])         # forward
        self.f, self.c = FOCAL * width, np.array([width / 2, height / 2])

    def project(self, v):
        """World directions -> pixel x, y and angle off the axis."""
        c = v @ self.basis.T
        theta = np.arccos(np.clip(c[..., 2], -1, 1))
        r = self.f * theta / (np.hypot(c[..., 0], c[..., 1]) + 1e-9)
        return self.c[0] + r * c[..., 0], self.c[1] - r * c[..., 1], theta

    def rays(self, w, h):
        y, x = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        dx, dy = x - self.c[0], self.c[1] - y
        theta = np.hypot(dx, dy) / self.f
        phi = np.arctan2(dy, dx)
        st = np.sin(theta)
        local = np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], -1)
        return local @ self.basis


def vnoise(x, y, seed=0.0):
    """Smooth value noise, -1..1."""
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)

    def h(a, b):
        return np.modf(np.sin(a * 127.1 + b * 311.7 + seed) * 43758.5453)[0] * 2

    top = h(ix, iy) * (1 - fx) + h(ix + 1, iy) * fx
    bot = h(ix, iy + 1) * (1 - fx) + h(ix + 1, iy + 1) * fx
    return top * (1 - fy) + bot * fy


def gap(a, b):
    """Angle between two azimuths."""
    return abs((a - b + math.pi) % TAU - math.pi)


def lake(gx, gz):
    """Inside the frozen lake? It stretches south of us, its north shore just in front."""
    wob = 0.12 * vnoise(gx / 60, gz / 60, 3.0)
    return (gx / 170) ** 2 + ((gz + 235) / 225) ** 2 < 1 + wob


class Solstice(Scene):
    TITLE = "the longest night · 184 sun paths from one formula"
    DAY = 0
    TAG = "winter solstice · dec 21"
    LINES = ("every day since june, a little less light",
             "the arcs sink lower, the nights grow longer",
             "tonight is the longest one of the year",
             "and from tomorrow, it starts coming back")
    BACKGROUND = (3, 5, 12)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.iw, self.ih = round(width * RES), round(height * RES)
        self._make_sun_paths(rng)
        self._make_land(rng)
        self._make_stars(rng)
        self.views = {}
        mono = pygame.font.match_font("consolas,couriernew,monospace")
        self.f_big = pygame.font.Font(mono, round(66 * self.k))
        self.f_small = self.text.latin(round(30 * self.k), "segoeuisl.ttf")
        self.sun_glow = glow_sprite(70 * self.k, (255, 200, 130), 2.6)
        self.head_glow = glow_sprite(9 * self.k, (255, 190, 120), 2.0)

    # -------------------------------------------------------------- precompute
    def _make_sun_paths(self, rng):
        noons = np.array([noon_of(i) for i in range(DAYS)])
        self.dec = declination(noons)
        self.length = np.array([day_length(n) for n in noons])
        self.gain = day_length(noon_of(DAYS)) - self.length[-1]      # dec 22 minus dec 21
        u = np.linspace(-1, 1, 150)
        hs = sunset_angle(self.dec)[:, None]
        self.paths = sky_dir(self.dec[:, None], u[None, :] * hs * 1.02)   # (days, 150, 3)
        # some days were cloudy: the paper got nothing for part of the day
        ph = rng.uniform(0, TAU, (DAYS, 2))
        cloud = np.sin(u[None] * 5 + ph[:, :1]) + 0.6 * np.sin(u[None] * 13 + ph[:, 1:])
        cloudy = rng.random(DAYS) < 0.35
        self.clear = np.where(cloudy[:, None], np.clip((cloud + 0.4) * 2, 0, 1), 1.0)
        self.clear *= rng.uniform(0.55, 1.0, (DAYS, 1))
        self.start = np.minimum(ARC0 + np.arange(DAYS) * ARC_STEP, LAST0)
        self.dur = np.full(DAYS, ARC_DRAW)
        self.start[-1], self.dur[-1] = LAST0, LAST_DRAW

    def _make_land(self, rng):
        az = np.radians(np.arange(3600) / 10)
        ph = rng.uniform(0, TAU, 8)
        # far hills, then a band of spruce along the far shore, nearer to the north
        self.hills = np.radians(1.0 + 0.8 * np.sin(2 * az + ph[0]) + 0.6 * np.sin(5 * az + ph[1])
                                + 0.3 * np.sin(11 * az + ph[2]) + 0.6)
        self.forest_d = 330 - 170 * np.cos(az)
        top = np.radians(0.25 + 0.25 * np.sin(7 * az + ph[3]))
        for _ in range(2600):
            a, hgt = rng.uniform(0, TAU), rng.uniform(9, 24)
            d = 330 - 170 * math.cos(a) + rng.uniform(0, 40)
            half = 2.6 / d
            b = np.arange(int((a - half) * 1800 / math.pi), int((a + half) * 1800 / math.pi) + 1)
            off = np.abs(np.radians(b / 10) - a) * d / 2.6
            prof = np.arctan((hgt * (1 - off) - CAM_H) / d)
            np.maximum.at(top, b % 3600, prof)
        self.forest = top
        # a few big spruces close by, standing on the snow, not on the ice
        self.trees = []
        while len(self.trees) < 16:
            a, d = rng.uniform(0, TAU), rng.uniform(16, 70)
            if gap(a, math.pi) < 0.6 or gap(a, 0) < 0.45 or lake(d * math.sin(a), d * math.cos(a)):
                continue                              # keep the views south and north open
            self.trees.append((a, d, rng.uniform(13, 24), rng.uniform(2.6, 3.6), rng.uniform(0, 9)))
        # the cabin, across the snow to the north
        self.cabin = (math.radians(4), 60.0)

    def _make_stars(self, rng):
        n = 2600
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        dec, ha = to_equatorial(v)
        keep = dec > -math.radians(36)
        self.star_dec, self.star_ha = dec[keep], ha[keep]
        self.star_b = np.clip(rng.pareto(2.0, keep.sum()) * 0.25 + 0.15, 0, 1.6)
        tint = rng.random(keep.sum())
        self.star_col = np.where(tint[:, None] < 0.2, (255, 200, 160), np.where(tint[:, None] > 0.8,
                                 (190, 210, 255), (240, 240, 255)))
        self.star_dec = np.append(self.star_dec, math.radians(89.26))   # Polaris
        self.star_ha = np.append(self.star_ha, 0.4)
        self.star_b = np.append(self.star_b, 1.5)
        self.star_col = np.vstack([self.star_col, (255, 248, 230)])

    # -------------------------------------------------------------- the camera's path
    @staticmethod
    def aim(s):
        p = float(smoothstep(*PAN, s))
        return math.radians(180 + 180 * p), math.radians(19.5 + 10.5 * p)

    @staticmethod
    def rotation(s):
        x = max(0.0, s - TRAILS0)
        return math.radians(40) * x * x / (x + 0.8)      # the sky turns, faster once started

    # -------------------------------------------------------------- the landscape, as light layers
    def sky(self, alt, az):
        """Three skies for one set of directions: blue hour, night, and the sunset glow."""
        a = np.maximum(alt, 0)[..., None]
        g = np.exp(-a / 0.18)
        anti = np.maximum(0, np.cos(az - SUNSET_AZ + math.pi))[..., None] ** 1.5
        dusk = lin(30, 52, 112) * (1 - g) + lin(150, 158, 190) * g
        dusk = dusk * (1 - 0.35 * anti * (1 - smoothstep(0.02, 0.09, a)))       # earth's shadow
        dusk = dusk + lin(215, 150, 175) * 0.55 * anti * np.exp(-((a - 0.11) / 0.06) ** 2)  # belt of venus
        night = lin(3, 6, 15) * (1 - g) + lin(14, 20, 40) * g
        daz = np.angle(np.exp(1j * (az - SUNSET_AZ)))[..., None]
        glow = (lin(255, 130, 60) * np.exp(-a / 0.05) + lin(255, 120, 140) * 0.5 * np.exp(-a / 0.16)) \
            * np.exp(-(daz / 0.6) ** 2) + lin(255, 170, 120) * 0.08 * g
        return dusk, night, glow

    def build_view(self, yaw, pitch):
        """Per-pixel layers for one camera direction; mixed each frame with time-varying weights."""
        cam = Fisheye(yaw, pitch, self.iw, self.ih)
        d = cam.rays(self.iw, self.ih)
        alt, az = np.arcsin(np.clip(d[..., 1], -1, 1)), np.arctan2(d[..., 0], d[..., 2]) % TAU
        b = (np.degrees(az) * 10).astype(int) % 3600
        dusk, night, glow = self.sky(alt, az)
        win = np.zeros_like(dusk)
        sky = alt > np.maximum(self.forest[b], self.hills[b])
        # --- ground: snow and ice
        dist = np.minimum(CAM_H / np.tan(np.maximum(-alt, 1e-4)), self.forest_d[b])
        gx, gz = dist * np.sin(az), dist * np.cos(az)
        ground = (alt < 0) & (dist < self.forest_d[b] - 1)
        ice = ground & lake(gx, gz)
        snow = ground & ~ice
        e = 0.3
        hf = lambda x, z: (0.3 * np.sin(0.13 * x + 0.8 * np.sin(0.05 * z)) + 0.2 * np.sin(0.21 * z + 0.09 * x)
                           + 0.25 * vnoise(x / 3, z / 3, 1.0))
        h0 = hf(gx, gz)
        nx, nz = -(hf(gx + e, gz) - h0) / e, -(hf(gx, gz + e) - h0) / e
        n = np.stack([nx, np.ones_like(nx), nz], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        sun = np.array([math.sin(SUNSET_AZ), 0.07, math.cos(SUNSET_AZ)])
        lit = np.clip(n @ sun / 0.6, 0, 1)[..., None] ** 1.5
        amb = (0.55 + 0.45 * n[..., 1:2]) * (0.82 + 0.08 * vnoise(gx / 1.5, gz / 1.5, 2.0)[..., None])
        sparkle = (np.modf(np.sin(np.floor(gx * 6) * 12.9 + np.floor(gz * 6) * 78.2) * 43758.5)[0] > 0.996)
        sparkle = sparkle[..., None] * 2.5 * np.exp(-dist / 40)[..., None]
        zen_d, zen_n, _ = self.sky(np.full(1, 0.8), np.zeros(1))
        hor_d, hor_n, hor_g = self.sky(np.full_like(alt, 0.02), az)
        snow_d = amb * (zen_d[0] * 1.6 + 0.4 * hor_d) + sparkle * hor_d
        snow_n = amb * (zen_n[0] * 2.0 + 0.4 * hor_n) + sparkle * 0.3
        snow_g = 0.9 * lit * lin(255, 160, 110) + 0.25 * hor_g
        # ice: a mirror for the sky, more so at grazing angles, with wind-blown snow streaks
        rd, rn, rg = self.sky(-alt, az)
        fres = (0.06 + 0.55 * (1 - np.sin(np.maximum(-alt, 0))) ** 8)[..., None]
        streak = np.clip(vnoise(gx / 25, gz / 2.5, 5.0) * 1.6 - 0.2, 0, 1)[..., None] * 0.7
        fres_s = fres * (1 - streak)
        ice_d = fres_s * rd + lin(40, 60, 80) * 0.5 * (1 - fres_s) + streak * snow_d
        ice_n = fres_s * rn + streak * snow_n
        ice_g = fres_s * rg + streak * snow_g
        fog = (1 - np.exp(-dist / 900))[..., None]
        for m, (cd, cn, cg) in ((snow, (snow_d, snow_n, snow_g)), (ice, (ice_d, ice_n, ice_g))):
            m3 = m[..., None]
            dusk = np.where(m3, cd * (1 - fog) + hor_d * fog, dusk)
            night = np.where(m3, cn * (1 - fog) + hor_n * fog, night)
            glow = np.where(m3, cg * (1 - fog) + hor_g * fog, glow)
        # --- far hills and the spruce band, hazy with distance
        far = ~sky & ~ground
        forest = far & (alt < self.forest[b])
        fog = np.where(forest, 1 - np.exp(-self.forest_d[b] / 700), 0.75)[..., None]
        flecks = (vnoise(az * 900, alt * 900, 7.0) > 0.55)[..., None] * 0.5
        alb = np.where(forest[..., None], 0.05 + flecks * 0.4, 0.55)
        for layer, hz, k in ((dusk, hor_d, 1.0), (night, hor_n, 1.0), (glow, hor_g, 0.6)):
            layer[far] = ((alb * hz * 1.3 * k) * (1 - fog) + hz * fog * 0.9)[far]
        # --- near spruces, each a stack of drooping snowy tiers
        for a, td, th, rad, seed in self.trees:
            off = np.angle(np.exp(1j * (az - a))) * td
            y = CAM_H + td * np.tan(alt)
            tier = np.modf(np.maximum(y, 0) / 1.6 + seed)[0]
            r = rad * (1 - y / th) * (0.55 + 0.45 * tier) + 0.25 * vnoise(off * 3, y * 3, seed)
            m = (np.abs(off) < np.maximum(r, 0.15 * (y < th - 1))) & (y > -0.5) & (y < th) & (alt > -0.5)
            snowy = ((tier > 0.55) & (vnoise(off * 4, y * 4, seed + 1) > -0.1))[..., None]
            col = np.where(snowy, 0.55, 0.035)
            dusk[m] = (col * zen_d[0] * 1.6 + col * 0.3 * hor_d)[m]
            night[m] = (col * zen_n[0] * 2.0)[m]
            glow[m] = (col * 0.25 * hor_g)[m]
            sky &= ~m
        # --- the cabin: log walls, snowy roof, two windows that will glow
        ca, cd_ = self.cabin
        x = np.angle(np.exp(1j * (az - ca))) * cd_
        y = CAM_H + cd_ * np.tan(alt)
        wall = (np.abs(x) < 3.8) & (y > 0) & (y < 3.0)
        roof = (np.abs(x) < 4.4) & (y >= 3.0) & (y < 3.0 + 2.5 * (1 - np.abs(x) / 4.4))
        chim = (np.abs(x - 2.2) < 0.35) & (y > 3.0) & (y < 6.0)
        drift = y < 0.45 + 0.15 * np.sin(x * 2.3)
        window = wall & ~drift & (y > 1.0) & (y < 2.1) & ((np.abs(x + 1.9) < 0.6) | (np.abs(x - 1.7) < 0.6))
        window &= ~((np.abs(np.abs(x + 1.9) - 0) < 0.05) | (np.abs(np.abs(x - 1.7)) < 0.05) | (np.abs(y - 1.55) < 0.05))
        logs = 0.06 + 0.03 * (np.modf(y / 0.28)[0] > 0.15)
        cab = wall | roof | chim
        alb = np.where(roof | (wall & drift), 0.7, np.where(chim, 0.05, logs))[..., None]
        for layer, base in ((dusk, zen_d[0] * 1.5), (night, zen_n[0] * 2.0), (glow, zen_d[0] * 0)):
            layer[cab] = (alb * base + 0 * layer)[cab]
        win[window] = lin(255, 168, 80) * 3.0
        # warm light spilling onto the snow in front of the cabin
        cx, cz = cd_ * math.sin(ca), cd_ * math.cos(ca) - 3
        spill = np.exp(-((gx - cx) ** 2 / 50 + (gz - cz) ** 2 / 90)) * (gz < cz) * snow
        win += spill[..., None] * lin(255, 160, 80) * 0.5 * amb
        win[cab & ~window] = 0
        sky &= ~cab
        sky_s = to_surface(np.repeat(sky[..., None] * 255.0, 3, -1), self.size)
        ice_s = to_surface(np.repeat(ice[..., None] * 255.0, 3, -1), self.size)
        return cam, (dusk, night, glow, win), sky, sky_s, ice_s

    def view(self, s):
        yaw, pitch = self.aim(s)
        key = (round(yaw, 4), round(pitch, 4))
        if key not in self.views:
            if len(self.views) > 3:
                self.views.pop(next(k for k in self.views if k not in ((3.1416, 0.3403), (6.2832, 0.5236))))
            self.views[key] = self.build_view(yaw, pitch)
        return self.views[key]

    # -------------------------------------------------------------- overlays drawn at full size
    def draw_arcs(self, cam, s, layer, mirror):
        """Every day's sun path burnt in so far; the newest still being traced by its sun."""
        scale = 1 / RES
        heads = []
        for i in range(DAYS):
            f = (s - self.start[i]) / self.dur[i]
            if f <= 0:
                break
            n = min(150, int(f * 149) + 2)
            for surf, sign in ((layer, 1), (mirror, -1)):
                v = self.paths[i, :n] * (1, sign, 1)
                x, y, th = cam.project(v)
                x, y = x * scale, y * scale
                alt = np.abs(v[:, 1])
                last = i == DAYS - 1
                warm = smoothstep(0.0, 0.25, alt)          # low sun is redder and fainter
                bright = self.clear[i, :n] * (0.35 + 0.65 * warm) * (1.6 if last else 1) * (0.55 if sign < 0 else 1)
                for j in range(0, n - 1, 10):
                    k = slice(j, min(n, j + 11))
                    if th[k].max() > 1.75 or bright[k].mean() < 0.05:
                        continue
                    w = warm[k].mean()
                    c = np.array((255, 150 + 90 * w, 70 + 150 * w)) * min(1.0, bright[k].mean())
                    if last:
                        c = np.array((255, 205, 120)) * min(1.0, bright[k].mean())
                    pts = list(zip(x[k], y[k]))
                    pygame.draw.aalines(surf, c, False, pts)
                    if last:
                        pygame.draw.aalines(surf, c, False, [(px, py + 1) for px, py in pts])
                if sign > 0 and f < 1:
                    heads.append((x[-1], y[-1], last, alt[-1]))
        return heads

    def draw_stars(self, cam, s, layer, alpha):
        rho = self.rotation(s)
        k = max(2, min(70, int(math.degrees(rho) / 3) + 2))
        ha = self.star_ha[:, None] + np.linspace(0, rho, k)[None, :]
        v = sky_dir(self.star_dec[:, None], ha)
        x, y, th = cam.project(v)
        x, y = x / RES, y / RES
        w, h = self.size
        for j in range(len(x)):
            if th[j].min() > 1.7 or v[j, :, 1].max() < -0.02:
                continue
            if x[j].max() < 0 or x[j].min() > w or y[j].max() < 0 or y[j].min() > h:
                continue
            c = np.minimum(255, self.star_col[j] * self.star_b[j] * alpha * (0.85 if k > 2 else 1.2))
            pts = list(zip(x[j], y[j]))
            pygame.draw.aalines(layer, c, False, pts)
            if self.star_b[j] > 0.8:
                pygame.draw.aalines(layer, c * 0.6, False, [(px + 1, py) for px, py in pts])
        return rho

    def draw_egg(self, cam, s, layer):
        """For a blink, a few stars spell a word. They move with the sky like all the others."""
        a = float(smoothstep(EGG_AT - EGG_LEN / 2, EGG_AT - 0.05, s) * (1 - smoothstep(EGG_AT + 0.05, EGG_AT + EGG_LEN / 2, s)))
        if a <= 0:
            return
        if not hasattr(self, "egg"):
            glyphs = {"L": ("#...",) * 6 + ("####",), "I": ("###",) + (".#.",) * 5 + ("###",),
                      "G": (".###.", "#....", "#....", "#.###", "#...#", "#...#", ".###."),
                      "H": ("#...#",) * 3 + ("#####",) + ("#...#",) * 3, "T": ("#####",) + ("..#..",) * 6}
            pts, col = [], 0
            for ch in "LIGHT":
                g = glyphs[ch]
                pts += [(col + c, r) for r in range(7) for c in range(len(g[r])) if g[r][c] == "#"]
                col += len(g[0]) + 1
            p = np.array(pts, float)
            p -= p.mean(0)
            end = Fisheye(*self.aim(PAN[1]), self.iw, self.ih)
            px, py, _ = end.project(sky_dir(math.radians(89.26), 0.4))
            sx, sy = px + p[:, 0] * 7.0, py + 150 + p[:, 1] * 7.0      # internal pixels, below the pole
            dx, dy = sx - end.c[0], end.c[1] - sy
            theta, phi = np.hypot(dx, dy) / end.f, np.arctan2(dy, dx)
            local = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1)
            dec, ha = to_equatorial(local @ end.basis)
            self.egg = dec, ha - self.rotation(EGG_AT)
        dec, ha = self.egg
        x, y, _ = cam.project(sky_dir(dec, ha + self.rotation(s)))
        dot = glow_sprite(5 * self.k, (255, 240, 215), 1.6)
        dot.set_alpha(int(255 * a))
        for px, py in zip(x / RES, y / RES):
            layer.blit(dot, dot.get_rect(center=(px, py)), special_flags=pygame.BLEND_RGB_ADD)

    def draw_readout(self, s, day):
        w, h = self.size
        x0, y0 = round(70 * self.k), round(h * 0.715)
        night = s > LAST0 + LAST_DRAW + 0.5
        L = self.length[day]
        if s >= TOMORROW:
            g = round(self.gain)
            label, big, sub = "dec 22 · day length", f"+{g // 60}m {g % 60:02d}s", "tomorrow. the days grow again"
            color = (255, 214, 150)
        elif night:
            n = 86400 - L
            label, big, sub = "dec 21 · the night", f"{int(n // 3600)}h {int(n % 3600 // 60):02d}m {int(n % 60):02d}s", "the longest of 2026 at 52°N"
            color = (205, 220, 255)
        else:
            date = (FIRST + datetime.timedelta(day)).strftime("%b %d").lower()
            label, big, sub = f"{date} · day length · 52°N", f"{int(L // 3600)}h {int(L % 3600 // 60):02d}m {int(L % 60):02d}s", ""
            color = (255, 236, 210)
        a = int(255 * smoothstep(0.8, 2.2, s) * (1 - 0.0))
        fade = smoothstep(TOMORROW, TOMORROW + 0.5, s) if s >= TOMORROW else 1.0
        for text, font, col, dy in ((label, self.f_small, (190, 200, 225), 0), (big, self.f_big, color, 38),
                                    (sub, self.f_small, (200, 206, 226), 122)):
            if text:
                surf = font.render(text, True, col)
                surf.set_alpha(int(a * fade))
                self.canvas.blit(surf, (x0, y0 + dy * self.k))
        # sparkline of day length since june, drawn up to today
        if not night:
            sw, sh = 330 * self.k, 70 * self.k
            sx0, sy0 = w - x0 - sw, y0 + 48 * self.k
            t = np.arange(day + 1)
            ys = sy0 + sh * (1 - (self.length[: day + 1] - 26000) / (62000 - 26000))
            pts = list(zip(sx0 + sw * t / (DAYS - 1), ys))
            pygame.draw.line(self.canvas, (60, 70, 100), (sx0, sy0 + sh), (sx0 + sw, sy0 + sh))
            if len(pts) > 1:
                pygame.draw.aalines(self.canvas, (255, 210, 150), False, pts)
            pygame.draw.circle(self.canvas, (255, 230, 190), pts[-1], max(2, round(4 * self.k)))

    # -------------------------------------------------------------- the frame
    def draw(self, seconds):
        s = seconds
        cam, (dusk, night, glow, win), sky, sky_s, ice_s = self.view(s)
        day = int(np.clip((s - ARC0) / ARC_STEP, 0, DAYS - 2)) if s < LAST0 else DAYS - 1
        season = day / (DAYS - 1)
        fade = float(smoothstep(0.0, 2.2, s))
        wd = (1 - 0.3 * season) * (1 - float(smoothstep(18.6, 21.6, s)))
        wn = float(smoothstep(18.8, 21.6, s))
        wg = (0.45 + 0.75 * float(smoothstep(16.5, 18.9, s))) * (1 - float(smoothstep(19.2, 21.2, s)))
        ww = float(smoothstep(19.2, 19.9, s))
        img = (dusk * wd + night * wn + glow * wg + win * ww) * (2.2 * fade)
        self.canvas.blit(to_surface(255 * aces(img) ** (1 / 2.2), self.size), (0, 0))
        # light layers, then hide whatever is behind trees, hills and the cabin
        arcs = pygame.Surface(self.size)
        mirror = pygame.Surface(self.size)
        heads = self.draw_arcs(cam, s, arcs, mirror)
        stars = pygame.Surface(self.size)
        alpha = float(smoothstep(19.0, 21.0, s))
        if alpha > 0:
            self.draw_stars(cam, s, stars, alpha)
            self.draw_egg(cam, s, stars)
            arcs.blit(stars, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        fa = int(255 * fade)
        arcs.fill((fa, fa, fa), special_flags=pygame.BLEND_RGB_MULT)
        soft = pygame.transform.smoothscale(pygame.transform.smoothscale(arcs, (self.size[0] // 6, self.size[1] // 6)), self.size)
        arcs.blit(soft, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        arcs.blit(sky_s, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(arcs, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        mirror = pygame.transform.smoothscale(pygame.transform.smoothscale(mirror, (self.size[0] // 3, self.size[1] // 3)), self.size)
        mirror.blit(ice_s, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        self.canvas.blit(mirror, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        # the sun at the head of the newest arc, and small sparks on the others
        for hx, hy, last, alt in heads:
            ix, iy = int(hx * RES), int(hy * RES)
            if not (0 <= ix < self.iw and 0 <= iy < self.ih) or not sky[iy, ix]:
                continue
            sprite = self.sun_glow if last else self.head_glow
            sprite.set_alpha(int(255 * fade * (0.5 + 0.5 * smoothstep(0, 0.1, alt))))
            self.canvas.blit(sprite, sprite.get_rect(center=(hx, hy)), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_glow(70)
        self.draw_vignette(0.5)
        self.draw_readout(s, day)
        dec = math.degrees(self.dec[day])
        self.draw_text(s, hud=[f"δ sun {dec:+.2f}°", f"noon alt {90 - 52 + dec:.1f}°"])
        return self.canvas


if __name__ == "__main__":
    run(Solstice, "solstice_2026", "the longest night: a solargraph of 184 computed sun paths over a frozen lake")
