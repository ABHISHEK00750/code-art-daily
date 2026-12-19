"""Day 08 - a black hole, ray-traced through curved spacetime.

Every pixel shoots a ray of light from the camera toward a Schwarzschild black hole and
follows its bent path. Rays that pass close swing around the hole: some cross the thin,
hot accretion disk (once in front, again behind, again in the photon ring), some fall
in (the pitch-black shadow), and the rest escape to a star field that is visibly lensed
into an Einstein ring. The disk turns faster near the hole, and its approaching side is
Doppler-boosted: brighter and bluer than the side moving away.

How it works:
  * a photon in Schwarzschild spacetime stays in one plane and obeys
        u'' + u = 1.5 u^2         (u = 1/r, r in Schwarzschild radii, ' = d/dphi)
    so its path depends only on its impact parameter b. In __init__ we integrate that
    equation (RK4) once for 1,600 values of b and keep the table u(b, phi);
  * per frame, each pixel finds its b and its orbital plane, looks up where that plane
    crosses the disk (phi0, phi0 + pi, phi0 + 2 pi) and where the ray escapes or dies;
  * the disk is a blackbody at T ~ r^-3/4, shifted by g = gravity x Doppler, with
    turbulence streaks that rotate at the Kepler rate (inner parts faster);
  * everything is HDR, tone-mapped with a filmic curve, with bloom and a lens streak.

    python day08_black_hole.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day08_black_hole.py --landscape  # 16:9 scene only
    python day08_black_hole.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Camera, Scene, box_blur, run, smoothstep, to_surface

# ---------------------------------------------------------------- the geometry (units: r_s = 1)
DISTANCE = 24.0          # camera distance from the hole
R_IN, R_OUT = 3.0, 13.0  # disk from the innermost stable orbit outward
B_MAX, NB = 16.0, 1600   # impact parameters in the lookup table
PHI_MAX, NPHI = 4 * math.pi, 2600
ELEVATION = (0.035, 0.42)  # camera height above the disk plane (radians), start -> end
T_PEAK = 6600.0          # hottest disk temperature, kelvin
GLOW, EXPOSURE = 1.0, 0.9  # disk brightness and camera exposure
SPIN = TAU / 6.0         # angular speed of the inner edge (rad per reel second)
DOWNSAMPLE = 2.5         # trace at 1/2.5 resolution, then upscale
SEED = 8


def lerp(a, b, t):
    """Linear blend from a to b (t = 0..1); works for scalars and arrays."""
    return a + (b - a) * t


def filmic(x):
    """ACES-like tone curve: linear HDR in, 0..1 out."""
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def blackbody_table(n=512, t_lo=800.0, t_hi=40000.0):
    """RGB (0..1) of a blackbody for n temperatures on a log scale (Helland's fit)."""
    t = np.geomspace(t_lo, t_hi, n) / 100.0
    r = np.where(t <= 66, 255.0, 329.7 * np.maximum(t - 60, 1e-6) ** -0.1332)
    g = np.where(t <= 66, 99.47 * np.log(t) - 161.12, 288.12 * np.maximum(t - 60, 1e-6) ** -0.0755)
    b = np.where(t >= 66, 255.0, np.where(t <= 19, 0.0, 138.52 * np.log(np.maximum(t - 10, 1e-6)) - 305.04))
    rgb = np.clip(np.stack([r, g, b], axis=1), 0, 255) / 255.0
    return (rgb ** 2.2).astype(np.float32), math.log(t_lo), math.log(t_hi)


def upsample(grid, shape):
    """Smooth bilinear resize; wraps around in x (azimuth / longitude), clamps in y."""
    h, w = grid.shape
    y = np.linspace(0, h - 1, shape[0])
    x = np.arange(shape[1]) * w / shape[1]
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = smoothstep(0, 1, y - y0)[:, None], smoothstep(0, 1, x - x0)[None, :]
    y1, x1 = np.minimum(y0 + 1, h - 1), (x0 + 1) % w
    top = grid[y0][:, x0] * (1 - fx) + grid[y0][:, x1] * fx
    low = grid[y1][:, x0] * (1 - fx) + grid[y1][:, x1] * fx
    return top * (1 - fy) + low * fy


def fbm(rng, shape, cells, octaves, gain=0.55):
    """Fractal noise: random grids of growing size, resized and summed. cells = (rows, cols)."""
    out, amp = np.zeros(shape, np.float32), 1.0
    for o in range(octaves):
        g = rng.normal(size=(cells[0] * 2 ** o + 1, cells[1] * 2 ** o))
        out += amp * upsample(g, shape).astype(np.float32)
        amp *= gain
    return out / out.std()


def trace_photons():
    """Integrate u'' = -u + 1.5 u^2 for every impact parameter b. Returns the tables."""
    b = np.linspace(0.002, B_MAX, NB)
    u = np.full(NB, 1.0 / DISTANCE)
    du = np.sqrt(np.maximum(1 / b ** 2 - u ** 2 + u ** 3, 0.0))   # rays start heading inward
    dphi = PHI_MAX / (NPHI - 1)
    U, DU = np.empty((NB, NPHI), np.float32), np.empty((NB, NPHI), np.float32)
    end = np.full(NB, PHI_MAX)                       # where each ray escapes or falls in
    escaped = np.zeros(NB, bool)
    alive = np.ones(NB, bool)

    def f(u, du):
        return du, -u + 1.5 * u * u

    h = dphi / 2
    for i in range(NPHI):
        U[:, i], DU[:, i] = u, du
        for _ in range(2):                           # two RK4 substeps per stored sample
            k1 = f(u, du)
            k2 = f(u + h / 2 * k1[0], du + h / 2 * k1[1])
            k3 = f(u + h / 2 * k2[0], du + h / 2 * k2[1])
            k4 = f(u + h * k3[0], du + h * k3[1])
            nu = u + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            ndu = du + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            u, du = np.where(alive, nu, u), np.where(alive, ndu, du)
        phi = (i + 1) * dphi
        out = alive & (u <= 0)                       # back at infinity: escaped
        fell = alive & (u >= 1)                      # inside the horizon
        end[out] = phi - dphi * u[out] / (u[out] - U[out, i])     # exact crossing of u = 0
        end[fell] = phi
        escaped |= out
        alive &= ~(out | fell)
        u = np.where(out, 0.0, np.where(fell, 50.0, u))           # dead rays never hit the disk
        du = np.where(out | fell, 0.0, du)
    # Below the critical b = 3 sqrt(3) / 2 every ray falls in without turning, so phi(u) is a
    # plain integral, phi = int du / sqrt(1/b^2 - u^2 + u^3): exact even for rays aimed
    # straight at the hole, where the RK4 step above is far too coarse.
    us = np.linspace(1.0 / DISTANCE, 1.0, 6000)
    grid = np.arange(NPHI) * dphi
    for j in np.nonzero(b < 2.55)[0]:
        slope = 1.0 / np.sqrt(1 / b[j] ** 2 - us ** 2 + us ** 3)
        phi = np.concatenate([[0.0], np.cumsum((slope[1:] + slope[:-1]) * 0.5 * np.diff(us))])
        end[j], escaped[j] = phi[-1], False
        U[j] = np.where(grid < phi[-1], np.interp(grid, phi, us), 50.0)
        DU[j] = np.where(grid < phi[-1], np.sqrt(np.maximum(1 / b[j] ** 2 - U[j] ** 2 + U[j] ** 3, 0)), 0.0)
    return U, DU, end, escaped, dphi


class BlackHole(Scene):
    TITLE, DAY = "black hole  ·  every pixel's light bent by gravity", 8
    LINES = ("light falls in, and some of it comes back",
             "the far side of the disk, folded over the top",
             "one side races toward you and burns blue",
             "nothing returns from the dark in the middle")
    BACKGROUND = (0, 0, 0)

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        rng = np.random.default_rng(SEED)
        self.small = (int(width / DOWNSAMPLE) // 4 * 4, int(height / DOWNSAMPLE) // 4 * 4)
        w, h = self.small
        self.camera = Camera((w / 2, h * (0.47 if portrait else 0.5)), w * 0.95, DISTANCE)
        self.U, self.DU, self.end, self.escaped, self.dphi = trace_photons()
        # The camera always looks at the hole, so in camera space every pixel keeps its
        # impact parameter b and its orbital plane (angle psi around the screen centre).
        sy, sx = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
        dx = (sx - self.camera.center[0]) / self.camera.focal
        dy = -(sy - self.camera.center[1]) / self.camera.focal
        off = np.hypot(dx, dy)
        b = DISTANCE * off / np.sqrt(1 + off ** 2)                # D sin(angle off axis)
        self.ib = np.rint((b - 0.002) / (B_MAX - 0.002) * (NB - 1)).astype(np.int32).ravel()
        psi = np.arctan2(dy, dx).ravel()
        self.cpsi, self.spsi = np.cos(psi).astype(np.float32), np.sin(psi).astype(np.float32)
        self.pix_end = self.end[self.ib].astype(np.float32)
        smooth_end = np.interp(b.ravel(), np.linspace(0.002, B_MAX, NB), self.end)  # no b steps
        # where escaping rays leave, as (ahead, right, up) weights in camera space
        self.esc = np.nonzero(self.escaped[self.ib])[0]
        pe = smooth_end[self.esc]
        self.out_w = np.stack([-np.cos(pe), np.sin(pe) * self.cpsi[self.esc],
                               np.sin(pe) * self.spsi[self.esc]]).astype(np.float32)
        self.bb, self.log_lo, self.log_hi = blackbody_table()
        self._build_disk(rng)
        self._build_sky(rng)

    # ---------------------------------------------------------------- textures
    def _build_disk(self, rng):
        """Turbulent gas: long streaks along the orbit, fine lanes across it."""
        nr, na = 320, 2048
        streaks = fbm(rng, (nr, na), (6, 3), 6, gain=0.62)
        lanes = fbm(rng, (nr, na), (40, 2), 3, gain=0.5)
        self.disk_tex = np.clip(0.8 + 0.45 * streaks + 0.12 * lanes, 0.15, 2.2).astype(np.float32)

    def _build_sky(self, rng):
        """Equirectangular sky: milky-way band, coloured nebula, 30,000 stars."""
        H, W = 1536, 3072
        lat = (0.5 - (np.arange(H) + 0.5) / H)[:, None] * math.pi
        lon = ((np.arange(W) + 0.5) / W - 0.5)[None, :] * TAU
        dirs = np.stack(np.broadcast_arrays(np.cos(lat) * np.sin(lon), np.sin(lat),
                                            np.cos(lat) * np.cos(lon)), axis=-1)
        band_axis = np.array([0.35, 0.80, -0.48]) / np.linalg.norm([0.35, 0.80, -0.48])
        band = np.exp(-(dirs @ band_axis) ** 2 / 0.05)
        cloud, tint = fbm(rng, (H, W), (6, 12), 7), fbm(rng, (H, W), (3, 6), 4)
        glow = np.clip(0.55 + 0.45 * cloud, 0, None) ** 2 * (0.25 + band)
        warm, cold = np.array([0.55, 0.22, 0.35]), np.array([0.16, 0.26, 0.55])
        mixing = smoothstep(-1.2, 1.2, tint)[..., None]
        sky = glow[..., None] * lerp(cold, warm, mixing) * 0.07
        dust = smoothstep(0.3, 1.4, fbm(rng, (H, W), (8, 16), 5)) * band   # dark lanes in the band
        sky *= (1 - 0.8 * dust)[..., None]
        # stars: uniform on the sphere, more of them in the band, power-law brightness
        n = 30000
        z, a = rng.uniform(-1, 1, n), rng.uniform(0, TAU, n)
        p = np.stack([np.sqrt(1 - z * z) * np.cos(a), z, np.sqrt(1 - z * z) * np.sin(a)], 1)
        keep = rng.random(n) < 0.35 + 0.65 * np.exp(-(p @ band_axis) ** 2 / 0.05)
        p = p[keep]
        bright = 0.08 * rng.pareto(1.6, len(p)) + 0.03
        temp = rng.choice([3500, 5000, 6500, 9000, 15000], len(p), p=[.25, .25, .2, .2, .1])
        color = self.blackbody(temp.astype(float)) * bright[:, None]
        # splat each star over 2 x 2 texels by its sub-texel position, so it stays round
        row = (0.5 - np.arcsin(p[:, 1]) / math.pi) * H - 0.5
        col = (np.arctan2(p[:, 0], p[:, 2]) / TAU + 0.5) * W - 0.5
        r0, c0 = np.floor(row).astype(int), np.floor(col).astype(int)
        fr, fc = (row - r0)[:, None], (col - c0)[:, None]
        for dr, dc, wgt in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc),
                            (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
            np.add.at(sky, (np.clip(r0 + dr, 0, H - 1), (c0 + dc) % W), color * wgt * 1.6)
        # a small bright galaxy directly behind the hole, to show the Einstein ring
        behind = -self.eye_at(12.0) / DISTANCE
        galaxy = np.exp(-np.sum((dirs - behind) ** 2, -1) / 0.0003)
        sky += galaxy[..., None] * np.array([0.7, 0.82, 1.0]) * 0.16
        self.sky = sky.astype(np.float32)
        self.sky_flat = self.sky.reshape(-1, 3)

    def sample_sky(self, x, y, z):
        """Look up the sky in world directions (x, y, z)."""
        H, W = self.sky.shape[:2]
        row = np.minimum(((0.5 - np.arcsin(np.clip(y, -1, 1)) * (1 / math.pi)) * H).astype(np.int32), H - 1)
        col = ((np.arctan2(x, z) * (1 / TAU) + 0.5) * W).astype(np.int32) % W
        return self.sky_flat[row * W + col]

    def blackbody(self, kelvin):
        i = (np.log(np.clip(kelvin, 801, 39999)) - self.log_lo) / (self.log_hi - self.log_lo)
        return self.bb[(i * (len(self.bb) - 1)).astype(int)]

    # ---------------------------------------------------------------- camera
    def view(self, seconds):
        """The camera rises slowly from the disk plane and drifts around the hole."""
        rise = smoothstep(1.0, 24.0, seconds)
        return 0.6 + 0.012 * seconds, lerp(ELEVATION[0], ELEVATION[1], rise)

    def eye_at(self, seconds):
        self.camera.set(*self.view(seconds))
        return self.camera.eye.copy()

    # ---------------------------------------------------------------- the disk
    def shade_disk(self, phi, u, du, e1, e2, seconds, heat):
        """Emission and opacity of the disk where rays cross it at angle phi of their orbit."""
        r = 1.0 / u
        c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
        radial = c * e1 + s * e2
        p = r[:, None] * radial
        # direction the photon travels at the crossing: back toward the camera
        tangent = (-du / u ** 2)[:, None] * radial + r[:, None] * (c * e2 - s * e1)
        k = -tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
        theta = np.arctan2(p[:, 2], p[:, 0])
        sin_t, cos_t = np.sin(theta), np.cos(theta)
        beta = np.minimum(np.sqrt(0.5 / (r - 1)), 0.7)                # Kepler speed / c
        toward = -sin_t * k[:, 0] + cos_t * k[:, 2]                    # velocity . photon dir
        g = np.sqrt(1 - 1 / r) * np.sqrt(1 - beta ** 2) / (1 - beta * toward)  # gravity x Doppler
        # turbulence: texture turns at the local Kepler rate, inner parts faster
        nr, na = self.disk_tex.shape
        spin = theta - SPIN * (R_IN / r) ** 1.5 * seconds
        ia = ((spin / TAU) % 1.0 * na).astype(np.int32) % na
        ir = np.clip(((r - R_IN) / (R_OUT - R_IN) * nr).astype(np.int32), 0, nr - 1)
        gas = self.disk_tex[ir, ia]
        # thin-disk temperature profile (peak = 1 near r = 4), lit from the inside out
        profile = (r / R_IN) ** -0.75 * np.maximum(1 - np.sqrt(R_IN / r), 0) ** 0.25 / 0.488
        fire = heat * smoothstep(-1.0, 1.5, R_IN + 3.6 * seconds - r)
        edge = smoothstep(R_IN, R_IN + 0.35, r) * (1 - smoothstep(R_OUT * 0.5, R_OUT, r))
        kelvin = T_PEAK * profile * g * lerp(0.35, 1.0, fire)
        light = profile ** 2.6 * g ** 3.5 * gas * lerp(0.03, 1.0, fire) * GLOW
        # optically thin gas: a grazing ray passes through more of it
        alpha = 1 - np.exp(-0.5 * gas * edge / np.maximum(np.abs(k[:, 1]), 0.05))
        return self.blackbody(kelvin) * (light * alpha)[:, None], alpha

    # ---------------------------------------------------------------- frame
    def draw(self, seconds):
        w, h = self.small
        heat = float(smoothstep(0.2, 4.2, seconds)) ** 1.3
        yaw, tilt = self.view(seconds)
        self.camera.set(yaw, tilt)
        right, up, ahead = self.camera.rot.astype(np.float32)   # camera axes in world space
        e1 = (-ahead).astype(np.float32)                    # phi = 0: from the hole to the camera
        # the disk plane (y = 0) cuts each ray's orbital plane at phi0, phi0 + pi, phi0 + 2 pi
        e2y = self.cpsi * right[1] + self.spsi * up[1]
        phi0 = np.arctan2(-e1[1], e2y) % math.pi
        n = len(phi0)
        color = np.zeros((n, 3), np.float32)
        trans = np.ones(n, np.float32)
        for k in range(3):                                  # direct, far side, photon ring
            phi = phi0 + k * math.pi
            idx = np.nonzero(phi < self.pix_end)[0]
            x = phi[idx] / self.dphi
            i0 = x.astype(np.int32)
            f = x - i0
            flat = self.ib[idx] * NPHI + i0
            u = np.take(self.U, flat) * (1 - f) + np.take(self.U, flat + 1) * f
            hit = (u < 1 / R_IN) & (u > 1 / R_OUT)
            idx, u, f, flat = idx[hit], u[hit], f[hit], flat[hit]
            if not len(idx):
                continue
            du = np.take(self.DU, flat) * (1 - f) + np.take(self.DU, flat + 1) * f
            e2 = self.cpsi[idx, None] * right + self.spsi[idx, None] * up
            emit, alpha = self.shade_disk(phi[idx], u, du, e1, e2, seconds, heat)
            color[idx] += trans[idx, None] * emit
            trans[idx] *= 1 - alpha

        # rays that escape see the sky where they leave; the rest fell in and stay black
        a, r_, u_ = self.out_w
        world = [a * ahead[i] + r_ * right[i] + u_ * up[i] for i in range(3)]
        esc = self.esc
        color[esc] += trans[esc, None] * self.sample_sky(*world) * lerp(0.45, 1.0, heat)
        hdr = color.reshape(h, w, 3)

        # tone map, bloom and an anamorphic lens streak
        light = filmic(hdr * EXPOSURE) ** (1 / 2.2) * 255
        small = hdr[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4, 3).mean(axis=(1, 3))
        glow, streak = np.empty_like(small), np.empty_like(small)
        for ch in range(3):
            g = box_blur(box_blur(small[..., ch], 5, 0), 5, 1)
            glow[..., ch] = box_blur(box_blur(g, 14, 0), 14, 1)
            streak[..., ch] = box_blur(box_blur(small[..., ch], 1, 0), 70, 1)
        tint = np.array([0.55, 0.75, 1.25], np.float32)        # lens flares read slightly blue
        bloom = filmic((glow * 0.6 + streak * 0.25 * tint) * EXPOSURE) ** (1 / 2.2) * 120

        self.canvas.blit(to_surface(light, self.size), (0, 0))
        self.canvas.blit(to_surface(bloom, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_vignette(0.45)
        peak = T_PEAK * lerp(0.35, 1.0, heat)
        self.draw_text(seconds, hud=[f"inclination {math.degrees(tilt):5.1f}°",
                                     f"disk peak {peak:6,.0f} K"])
        return self.canvas


if __name__ == "__main__":
    run(BlackHole, "day08_black_hole", "A black hole ray-traced through curved spacetime, with a lensed accretion disk")
