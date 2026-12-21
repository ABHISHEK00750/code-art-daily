"""Day 14 - ink in water.

Macro footage of four drops of ink falling into a glass tank of clear water, lit from
behind by a white light box. Each drop rolls up into a vortex ring that sinks, wobbles,
breaks into smaller rings and leaves long, slow tendrils behind; where the colours meet
they mix the way real inks do - by absorbing more of the light.

How it works:
  * every drop is a vortex ring with an analytic velocity field: a Lamb-Oseen swirl
    around its (wavy) core circle, plus the "bubble" of fluid that it carries along;
  * the core wobble grows (the Widnall instability) until the ring breaks into a few
    smaller rings, which take over its ink;
  * 128,000 tracer particles are advected through those rings plus a divergence-free
    curl-noise field, once, in __init__ (RK2); each frame only interpolates the samples;
  * the tracers are splatted as ink density, blurred for depth of field, and the light
    box is filtered through it with Beer-Lambert: colour = light * exp(-density * k).

    python day14_ink.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day14_ink.py --landscape  # 16:9 scene only
    python day14_ink.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, run, smoothstep, to_surface
from love_common import USERNAME

# ---------------------------------------------------------------- the inks
# (name, absorption per R/G/B channel, x where it lands, depth z, time it hits, wobble mode)
DROPS = (("indigo",  (1.00, 0.80, 0.30), -0.05, 0.00, 1.0, 6),
         ("crimson", (0.10, 0.95, 0.75), 0.48, 0.12, 5.0, 5),
         ("teal",    (0.95, 0.28, 0.40), -0.50, -0.14, 9.0, 7),
         ("gold",    (0.06, 0.30, 0.95), 0.16, 0.22, 13.0, 5))
PER_DROP = 32_000           # tracers per drop -> 128,000 in all
REEL_SECONDS = 25.0
DT = 1 / 40                 # simulation step (s)
SAMPLE_HZ = 12              # stored samples per second (interpolated in between)
SCALE = 600                 # pixels per world unit at full resolution
SURFACE_Y = 0.15            # water surface, as a fraction of the art height
DROP_R0 = 0.085             # starting ring radius (world units)
LIGHT = np.array([247.0, 247.0, 244.0])     # the light box behind the tank
INK_TEXT = (38, 40, 52)


def lamb_oseen(d2, core):
    """Swirl strength / distance^2 for a smoothed vortex (finite at the core)."""
    return (1.0 - np.exp(-d2 / core ** 2)) / np.maximum(d2, 1e-9)


class Ring:
    """A vortex ring: where it is, how big, how fast and how wavy - all functions of time."""

    def __init__(self, centre, axis, radius, speed, start, mode, phase, growth, grow_from=0.0):
        self.c0 = np.asarray(centre, float)
        self.axis = np.asarray(axis, float) / np.linalg.norm(axis)
        # two unit vectors across the axis, to measure the azimuth around the ring
        side = np.cross(self.axis, (0.3, 0.0, 1.0))
        self.e1 = side / np.linalg.norm(side)
        self.e2 = np.cross(self.axis, self.e1)
        self.r0, self.u0, self.start = radius, speed, start
        self.mode, self.phase, self.growth, self.grow_from = mode, phase, growth, grow_from
        self.fade_at = None            # set when the ring breaks up

    def age(self, t):
        return max(0.0, t - self.start)

    def travel(self, t):
        """Distance along the axis: a fast start that slows, then a gentle sink."""
        a = self.age(t)
        return self.u0 * 2.4 * (1 - math.exp(-a / 2.4)) + 0.018 * a

    def speed(self, t):
        return self.u0 * math.exp(-self.age(t) / 2.4) + 0.018

    def radius(self, t):
        return self.r0 * (1 + 0.45 * (1 - math.exp(-self.age(t) / 3.0)))

    def wobble(self, t):
        """Amplitude of the core wave: tiny at first, growing exponentially, then capped."""
        return min(0.55, 0.012 * math.exp(self.growth * max(0.0, self.age(t) - self.grow_from)))

    def strength(self, t):
        on = smoothstep(self.start - 0.05, self.start + 0.25, t)
        off = 1.0 if self.fade_at is None else 1 - 0.85 * smoothstep(self.fade_at, self.fade_at + 1.4, t)
        return float(on * off)

    def centre(self, t):
        return self.c0 + self.axis * self.travel(t)

    def core(self, phi, t):
        """Point on the wavy core circle at azimuth phi: (radial distance, axial offset)."""
        r, a = self.radius(t), self.wobble(t)
        wave = self.mode * phi + self.phase
        return r * (1 + 0.22 * a * np.cos(wave)), 0.9 * a * r * np.sin(wave)

    def velocity(self, p, t):
        """Fluid velocity at points p (n, 3): swirl around the core + the carried bubble."""
        w = self.strength(t)
        out = np.zeros_like(p)
        r = self.radius(t)
        rel = p - self.centre(t)
        near = np.einsum("ij,ij->i", rel, rel) < (3.2 * r) ** 2
        if w < 1e-3 or not near.any():
            return out
        rel = rel[near]
        h = rel @ self.axis                                  # along the axis
        radial = rel - h[:, None] * self.axis
        rho = np.linalg.norm(radial, axis=1) + 1e-9
        er = radial / rho[:, None]
        phi = np.arctan2(rel @ self.e2, rel @ self.e1)
        rc, hc = self.core(phi, t)
        dr, dh = rho - rc, h - hc
        d2 = dr * dr + dh * dh
        u = self.speed(t)
        core = 0.28 * r
        gamma = 2.6 * u * core * TAU                         # circulation, scaled with speed
        swirl = gamma / TAU * lamb_oseen(d2, core) * np.exp(-d2 / (1.6 * r) ** 2)
        v_r, v_h = swirl * dh, -swirl * dr                   # inner side moves forward
        # the bubble of fluid that travels with the ring, plus the motion of the wavy core
        body = 1.0 / (1.0 + ((rho / (1.45 * r)) ** 2 + (h / (1.05 * r)) ** 2) ** 3)
        rc2, hc2 = self.core(phi, t + 0.05)
        hug = np.exp(-d2 / (0.55 * r) ** 2)
        v_r = v_r + (rc2 - rc) / 0.05 * hug + (self.radius(t + 0.05) - r) / 0.05 * body
        v_h = v_h + (hc2 - hc) / 0.05 * hug + u * body
        out[near] = w * (v_r[:, None] * er + v_h[:, None] * self.axis)
        return out


class CurlNoise:
    """A sum of travelling sine waves, each perpendicular to its wave vector: divergence-free."""

    def __init__(self, rng, count=14):
        dirs = rng.normal(size=(count, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        self.k = dirs * rng.uniform(2.5, 14.0, (count, 1))
        amp = np.cross(dirs, rng.normal(size=(count, 3)))   # perpendicular to k
        amp /= np.linalg.norm(amp, axis=1, keepdims=True)
        self.a = amp * (0.055 / np.linalg.norm(self.k, axis=1, keepdims=True) ** 0.55)
        self.w = rng.uniform(0.15, 0.6, count)
        self.phase = rng.uniform(0, TAU, count)

    def velocity(self, p, t):
        s = np.sin(p @ self.k.T + self.w * t + self.phase)  # (n, count)
        return s @ self.a


class Ink(Scene):
    TITLE, DAY = "ink  ·  128,000 tracers riding four vortex rings", 14
    LINES = ("one drop, and the water starts to think",
             "every ring forgets its shape slowly",
             "colours meet and keep a little of each other",
             "nothing settles, it only softens")
    BACKGROUND = (247, 247, 244)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self._dark_text(portrait)
        w, h = self.size
        self.half = (w // 2, h // 2)                         # internal render size
        self.scale = SCALE * w / 1440 / 2                    # pixels per unit, internal
        self.surface = SURFACE_Y * h / 2                     # surface row, internal
        self.absorb = np.array([d[1] for d in DROPS], np.float32)
        self._simulate()
        self.backdrop = self._backdrop()
        self.grain = np.random.default_rng(3).normal(0, 1.6, (self.half[1], self.half[0], 1)).astype(np.float32)

    # ------------------------------------------------------------ text on a light page
    def _dark_text(self, portrait):
        """The base class draws pale text for dark scenes; ink needs dark text with a soft halo."""
        size = round((40 if portrait else 26) * self.k)
        self.title = self._halo(self.text.latin(size, "segoeuil.ttf"), self.TITLE)
        font = self.text.latin(round((50 if portrait else 40) * self.k), "segoeuisl.ttf")
        self.lines = [self._halo(font, s) for s in self.LINES]

    @staticmethod
    def _halo(font, text):
        ink = font.render(text, True, INK_TEXT)
        pad = 24
        surf = pygame.Surface((ink.get_width() + 2 * pad, ink.get_height() + 2 * pad), pygame.SRCALPHA)
        glow = font.render(text, True, (255, 255, 255))
        for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (2, 2), (2, -2), (-2, 2)):
            surf.blit(glow, (pad + dx, pad + dy))
        small = pygame.transform.smoothscale(surf, (surf.get_width() // 4, surf.get_height() // 4))
        surf = pygame.transform.smoothscale(small, surf.get_size())
        surf.blit(ink, (pad, pad))
        return surf.convert_alpha()

    def draw_hud(self, lines):
        font, margin = self.hud_font, round(40 * self.k)
        step = round(font.get_linesize() * 1.25)
        rows = [(USERNAME, INK_TEXT), (f"day {self.DAY:02d}", (110, 112, 124))] + [(s, (110, 112, 124)) for s in lines]
        for i, (s, color) in enumerate(rows):
            surf = font.render(s, True, color)
            self.canvas.blit(surf, (self.size[0] - margin - surf.get_width(),
                                    round(38 * self.k) + i * step + round(60 * self.k)))

    # ------------------------------------------------------------ precompute the fluid
    def _seed(self, rng, ring):
        """Tracers for one drop: a rolled-up torus, a looser shell and a trailing stem."""
        n = PER_DROP
        kind = rng.choice(3, n, p=(0.58, 0.27, 0.15))
        phi = rng.uniform(0, TAU, n)
        spread = np.where(kind == 0, 0.09, 0.30) * ring.r0
        rho = ring.r0 + rng.normal(0, 1, n) * spread
        h = rng.normal(0, 1, n) * spread
        ring_pts = (ring.c0 + rho[:, None] * (np.cos(phi)[:, None] * ring.e1 + np.sin(phi)[:, None] * ring.e2)
                    + h[:, None] * ring.axis)
        # the stem: ink left on the axis as the ring pulls away from the surface
        depth = rng.uniform(0.0, 1.0, n) ** 1.4 * 0.85
        jitter = rng.normal(0, 1, (n, 3)) * 0.010 * (1 + 2 * depth[:, None])
        stem_pts = ring.c0 + depth[:, None] * ring.axis + jitter
        stem = kind == 2
        pts = np.where(stem[:, None], stem_pts, ring_pts)
        # stem tracers appear once the ring (and its bubble) has passed their depth
        behind = np.clip(1 - (depth + 1.9 * ring.r0) / (ring.u0 * 2.4), 1e-3, 1)
        wake = np.where(stem, ring.start - 2.4 * np.log(behind), ring.start).astype(np.float32)
        return pts, wake

    def _simulate(self):
        rng = np.random.default_rng(14)
        self.rings, pts, wake, owner = [], [], [], []
        for i, (_, _, x, z, t_hit, mode) in enumerate(DROPS):
            axis = (rng.uniform(-0.12, 0.12), 1.0, rng.uniform(-0.1, 0.1))
            ring = Ring((x, 0.04, z), axis, DROP_R0 * rng.uniform(0.9, 1.15), rng.uniform(0.40, 0.48),
                        t_hit, mode, rng.uniform(0, TAU), growth=rng.uniform(0.85, 1.05), grow_from=0.6)
            ring.children_at = t_hit + rng.uniform(4.2, 5.0)
            self.rings.append(ring)
            p, wk = self._seed(rng, ring)
            pts.append(p), wake.append(wk), owner.append(np.full(PER_DROP, i))
        p = np.concatenate(pts)
        self.wake = np.concatenate(wake).astype(np.float32)
        self.owner = np.concatenate(owner).astype(np.int8)
        self.sink = rng.uniform(0.0, 0.035, len(p))          # heavier ink sinks a little faster
        noise = CurlNoise(rng)

        def field(q, t, live):
            v = noise.velocity(q, t) * (0.4 + 0.6 * smoothstep(0, 6, t - self.wake[live]))[:, None]
            v[:, 1] += self.sink[live] * smoothstep(1.5, 6.0, t - self.wake[live])
            for ring in self.rings:
                v += ring.velocity(q, t)
            return v

        steps = int(REEL_SECONDS / DT) + 2
        every = round(1 / (DT * SAMPLE_HZ)) if SAMPLE_HZ * DT < 1 else 1
        self.sample_dt = every * DT
        frames = steps // every + 4
        self.xy = np.empty((frames, len(p), 2), np.float16)
        self.z = np.empty((frames, len(p)), np.int8)
        for s in range(frames * every):
            t = s * DT
            self._break_up(rng, t)
            if s % every == 0:
                self.xy[s // every] = p[:, :2]
                self.z[s // every] = np.clip(p[:, 2] * 200, -127, 127)
            live = self.wake <= t
            if live.any():
                q = p[live]
                mid = q + 0.5 * DT * field(q, t, live)          # RK2 (midpoint)
                p[live] = q + DT * field(mid, t + 0.5 * DT, live)

    def _break_up(self, rng, t):
        """When a ring's wobble has grown enough, its forward lobes become new, smaller rings."""
        for ring in list(self.rings):
            at = getattr(ring, "children_at", None)
            if at is None or t < at:
                continue
            ring.children_at, ring.fade_at = None, t
            r, c = ring.radius(t), ring.centre(t)
            for k in range(ring.mode):
                phi = (math.pi / 2 - ring.phase + TAU * k) / ring.mode   # where sin(wave) = 1
                rc, hc = ring.core(phi, t)
                er = math.cos(phi) * ring.e1 + math.sin(phi) * ring.e2
                lobe = c + rc * er + hc * ring.axis
                axis = ring.axis + er * rng.uniform(0.25, 0.6)
                child = Ring(lobe, axis, r * rng.uniform(0.30, 0.42), rng.uniform(0.16, 0.26), t,
                             3, rng.uniform(0, TAU), growth=0.5)
                self.rings.append(child)

    # ------------------------------------------------------------ the tank
    def _backdrop(self):
        """Light box through glass: bright in the middle, a faint cool tint at the edges."""
        w, h = self.half
        y, x = np.mgrid[0:h, 0:w] / np.array([h, w], float)[:, None, None]
        glow = np.exp(-((x - 0.5) ** 2 * 1.6 + (y - 0.48) ** 2 * 1.1))
        rgb = LIGHT * (0.90 + 0.10 * glow)[..., None]
        edge = smoothstep(0.25, 0.75, np.hypot(x - 0.5, (y - 0.5) * 0.8))[..., None]
        rgb = rgb * (1 - edge * np.array([0.07, 0.035, 0.03]))
        water = (y * h > self.surface)[..., None]
        return np.where(water, rgb * np.array([0.975, 0.99, 0.99]), rgb * 1.01).astype(np.float32)

    def _surface_line(self, seconds):
        """Row of the water surface per column, rippled by every drop that has landed."""
        w = self.half[0]
        x = (np.arange(w) - w / 2) / self.scale
        y = np.full(w, self.surface)
        for _, _, x0, _, t_hit, _ in DROPS:
            a = seconds - t_hit
            if 0 < a < 6:
                d = np.abs(x - x0)
                front = smoothstep(0.0, 0.05, 0.55 * a - d + 0.05)
                y += 7 * front * np.exp(-a / 1.2) * np.exp(-d * 2.5) * np.cos(40 * d - 14 * a)
        return y

    # ------------------------------------------------------------ rendering
    def _positions(self, seconds):
        """Catmull-Rom interpolation between the stored samples."""
        f = float(np.clip(seconds / self.sample_dt, 0, len(self.xy) - 3.001))
        i, u = int(f), f - int(f)
        p0, p1, p2, p3 = (self.xy[max(j, 0)].astype(np.float32) for j in (i - 1, i, i + 1, i + 2))
        xy = 0.5 * ((2 * p1) + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
                    + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)
        z = self.z[i].astype(np.float32) / 200
        return xy, z

    def _density(self, seconds):
        """Optical depth per channel, with a sharp layer in focus and a soft one out of it."""
        w, h = self.half
        xy, z = self._positions(seconds)
        live = smoothstep(0.0, 0.25, seconds - self.wake)
        persp = 1 / (1 - 0.35 * z)                           # nearer ink looks a little larger
        sx = w / 2 + xy[:, 0] * self.scale * persp
        sy = self.surface + xy[:, 1] * self.scale * persp
        ix, iy = sx.astype(np.int32), sy.astype(np.int32)
        ok = (ix >= 0) & (ix < w) & (iy > self.surface - 1) & (iy < h) & (live > 0)
        cell = iy[ok] * w + ix[ok]
        blur = smoothstep(0.06, 0.22, np.abs(z[ok]))
        weight = live[ok] * 0.32
        k = self.absorb[self.owner[ok]]
        tau = np.zeros((h, w, 3), np.float32)
        for layer, part, r in ((0, 1 - blur, 1), (1, blur, 5)):
            for c in range(3):
                d = np.bincount(cell, weights=weight * part * k[:, c], minlength=h * w).reshape(h, w)
                d = box_blur(box_blur(d, r, 0), r, 1)
                if layer:
                    d = box_blur(box_blur(d, r, 0), r, 1)
                tau[..., c] += d
        return tau

    def _falling_drops(self, seconds, tau):
        """Drops still in the air: small dark spheres that fall from above the frame."""
        w, h = self.half
        lights = []
        for i, (_, k, x0, z, t_hit, _) in enumerate(DROPS):
            a = seconds - (t_hit - 0.5)
            if not 0 <= a < 0.5:
                continue
            y = self.surface - (1 - (a / 0.5) ** 2) * (self.surface + 40)
            x = w / 2 + x0 * self.scale
            r = 0.032 * self.scale
            y0, y1 = int(max(0, y - 2 * r)), int(min(h, y + 2 * r + 1))
            x0i, x1i = int(x - 2 * r), int(x + 2 * r + 1)
            if y1 <= y0:
                continue
            gy, gx = np.mgrid[y0:y1, x0i:x1i]
            q = ((gx - x) / r) ** 2 + ((gy - y) / (r * 1.25)) ** 2
            thick = np.sqrt(np.clip(1 - q, 0, 1))
            # clip the drop's window to the image (drops can sit partly outside the frame)
            th, tw = tau.shape[:2]
            cy0, cy1, cx0, cx1 = max(y0, 0), min(y1, th), max(x0i, 0), min(x1i, tw)
            if cy1 > cy0 and cx1 > cx0:
                tau[cy0:cy1, cx0:cx1] += (thick[cy0 - y0:cy1 - y0, cx0 - x0i:cx1 - x0i][..., None]
                                          * np.array(k) * 3.2)
            lights.append((x - 0.3 * r, y - 0.45 * r, r))
        return lights

    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.half
        tau = self._density(seconds)
        lights = self._falling_drops(seconds, tau)
        rgb = self.backdrop * np.exp(-tau)
        # ink a little out of focus still scatters some light back: soften the darkest cores
        rgb += 10 * (1 - np.exp(-tau.mean(axis=2, keepdims=True) * 0.6))

        # the surface seen edge-on: a thin grey meniscus with a bright line beneath it
        line = self._surface_line(seconds)
        rows = np.arange(h, dtype=np.float32)[:, None] - line[None, :]
        rgb *= (1 - 0.32 * np.exp(-(rows / 1.4) ** 2) - 0.08 * np.exp(-((rows + 4) / 3) ** 2))[..., None]
        rgb += (22 * np.exp(-((rows - 3.5) / 1.6) ** 2))[..., None]
        for x, y, r in lights:                               # specular glint on falling drops
            y0, x0, n = int(y - r), int(x - r), 2 * int(r)
            gy, gx = np.mgrid[y0:y0 + n, x0:x0 + n]
            glint = (200 * np.exp(-(((gx - x) ** 2 + (gy - y) ** 2) / (0.09 * r * r))))[..., None]
            cy0, cy1, cx0, cx1 = max(y0, 0), min(y0 + n, rgb.shape[0]), max(x0, 0), min(x0 + n, rgb.shape[1])
            if cy1 > cy0 and cx1 > cx0:                      # drops can be partly above the frame
                rgb[cy0:cy1, cx0:cx1] += glint[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0]

        rgb += self.grain * (0.5 + 0.5 * np.exp(-tau.mean(axis=2, keepdims=True)))
        self.canvas.blit(to_surface(rgb, self.size), (0, 0))
        self.draw_vignette(0.18)

        active = sum(1 for r in self.rings if r.strength(seconds) > 0.2)
        self.draw_text(seconds, hud=[f"rings {active:3d}", f"tracers {int((self.wake <= seconds).sum()):,}"])
        return self.canvas


if __name__ == "__main__":
    run(Ink, "day14_ink", "Ink in water: four drops, vortex rings and 128,000 tracer particles")
