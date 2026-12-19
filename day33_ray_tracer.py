"""Day 33: a ray tracer, written from scratch, rendering live.

A small numpy path tracer renders a still life: a glass ball, a chrome ball, a gold one and two
matte ones on a lacquered checker floor, under one square area light and a dusk sky. Nothing is
faked with sprites: every colour on screen is the average of light paths traced through the scene.

What the reel shows is how a render actually happens:
  * bucket pass: four "threads" sweep 48x48 tiles in a spiral from the centre, each tile scanned
    row by row, giving the first sample per pixel - very noisy, because one path is one guess;
  * progressive pass: samples pile up 1, 2, 4 ... 512 per pixel and the noise melts away;
  * an inset follows ONE ray from one pixel: where it hits, how it bounces, what it finds;
  * at the end a gentle edge-aware denoise wipes across the frame, then bloom.

The integrator: thin-lens camera (depth of field), next-event estimation toward the area light
(soft shadows), Lambert diffuse, fuzzy metal, glass with Snell refraction and Schlick Fresnel,
and a floor with a clear coat. Rendering 512 passes takes minutes, so it is done once (on all
cores) and cached in day33_ray_tracer.npz next to this file; every frame then only blends images.

Keys: Space pause · R restart · F fullscreen · S record (Shift+S social mp4) · Esc quit
CLI:  py day33_ray_tracer.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s)
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pygame

from daily_common import Scene, box_blur, mix, normalize, run, smoothstep, to_surface

# ---------------------------------------------------------------- render settings
W, H = 432, 348                   # internal resolution (upscaled 3.15x on screen)
SPP, MAX_BOUNCES, EPS = 512, 7, 1e-4
LEVELS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)  # snapshots
CACHE = Path(__file__).with_suffix(".npz")
TILE, THREADS = 48, 4             # bucket size and how many buckets render at once

# ---------------------------------------------------------------- the scene (metres)
EYE, LOOK, VFOV = np.array([0.0, 1.55, 7.5]), np.array([0.0, 0.85, 0.0]), 34.0
APERTURE, FOCUS = 0.07, 7.45      # lens radius and focus distance (on the glass ball)
DIFFUSE, METAL, GLASS = 0, 1, 2   # sphere materials; the floor is handled on its own
IOR = 1.5
#                   centre                 radius kind     colour               fuzz
SPHERES = [((-1.25, 1.00, 0.20), 1.00, GLASS, (0.97, 0.99, 0.98), 0.0),
           ((1.35, 1.00, -0.80), 1.00, METAL, (0.92, 0.93, 0.95), 0.015),
           ((0.40, 0.50, 1.55), 0.50, DIFFUSE, (0.72, 0.26, 0.16), 0.0),
           ((2.05, 0.42, 1.45), 0.42, METAL, (0.95, 0.70, 0.36), 0.22),
           ((-0.55, 0.36, -1.75), 0.36, DIFFUSE, (0.20, 0.33, 0.55), 0.0)]
CENTER = np.array([s[0] for s in SPHERES])
RADIUS = np.array([s[1] for s in SPHERES])
KIND = np.array([s[2] for s in SPHERES])
COLOR = np.array([s[3] for s in SPHERES])
FUZZ = np.array([s[4] for s in SPHERES])
CREAM, INK, COAT = np.array([0.78, 0.74, 0.67]), np.array([0.05, 0.05, 0.06]), 0.05
LIGHT_C, LIGHT_HALF = np.array([-1.6, 5.0, 2.2]), 1.25   # square light facing down
LIGHT_E = np.array([11.0, 9.8, 8.4])
LIGHT_AREA = (2 * LIGHT_HALF) ** 2
HORIZON, ZENITH = np.array([0.15, 0.105, 0.085]), np.array([0.012, 0.018, 0.04])


# ---------------------------------------------------------------- geometry
def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sphere_ts(o, d):
    """Distance along each ray to every sphere, inf on a miss: shape (n, spheres)."""
    oc = o[:, None, :] - CENTER[None]
    b = np.einsum("nsk,nk->ns", oc, d)
    disc = b * b - (np.einsum("nsk,nsk->ns", oc, oc) - RADIUS ** 2)
    root = np.sqrt(np.maximum(disc, 0))
    t = np.where(-b - root > EPS, -b - root, -b + root)     # from inside glass: the far side
    return np.where((disc > 0) & (t > EPS), t, np.inf)


def sky(d):
    up = smoothstep(-0.02, 0.55, d[:, 1])[:, None]
    glow = np.clip(dot(d, np.tile(unit(np.array([-0.6, 0.12, -1.0])), (len(d), 1))), 0, 1) ** 12
    return HORIZON * (1 - up) + ZENITH * up + glow[:, None] * np.array([0.7, 0.32, 0.12])


def camera_rays(rng, px, py, jitter=True):
    """Thin-lens camera: rays leave a disc on the lens and meet on the focus plane."""
    fwd = unit(LOOK - EYE)
    right = unit(np.cross(fwd, [0.0, 1.0, 0.0]))
    up = np.cross(right, fwd)
    th = math.tan(math.radians(VFOV) / 2)
    jx, jy = (rng.random(len(px)), rng.random(len(px))) if jitter else (0.5, 0.5)
    u = ((px + jx) / W * 2 - 1) * th * W / H
    v = (1 - (py + jy) / H * 2) * th
    d = unit(fwd + u[:, None] * right + v[:, None] * up)
    focus = EYE + d * (FOCUS / (d @ fwd))[:, None]
    if not jitter:
        return np.tile(EYE, (len(px), 1)), d
    r, a = APERTURE * np.sqrt(rng.random(len(px))), rng.random(len(px)) * 2 * math.pi
    o = EYE + (r * np.cos(a))[:, None] * right + (r * np.sin(a))[:, None] * up
    return o, unit(focus - o)


def random_unit(rng, n):
    return unit(rng.normal(size=(n, 3)))


def checker(p):
    odd = (np.floor(p[:, 0]) + np.floor(p[:, 2])) % 2 == 1
    fade = 0.25 + 0.75 * np.exp(-(p[:, 0] ** 2 + (p[:, 2] - 0.5) ** 2) / 40)   # a pool of light
    return np.where(odd[:, None], INK, CREAM) * fade[:, None]


# ---------------------------------------------------------------- one bounce at a time
def light_sample(rng, p, n, albedo):
    """Next-event estimation: aim a shadow ray at a random point on the light."""
    m = len(p)
    q = LIGHT_C + np.stack([(rng.random(m) - 0.5) * 2 * LIGHT_HALF, np.zeros(m),
                            (rng.random(m) - 0.5) * 2 * LIGHT_HALF], 1)
    wi = q - p
    dist = np.linalg.norm(wi, axis=1)
    wi /= dist[:, None]
    cos_s, cos_l = np.maximum(dot(n, wi), 0), np.maximum(wi[:, 1], 0)
    ts = sphere_ts(p + n * EPS, wi)
    blocked = ts < dist[:, None]
    seen = np.prod(np.where(blocked, np.where(KIND == GLASS, 0.7, 0.0), 1.0), axis=1)  # glass: dim
    g = cos_s * cos_l * LIGHT_AREA / dist ** 2 * seen
    return albedo / math.pi * LIGHT_E * g[:, None]


def trace(rng, o, d, log=None):
    """Follow n paths for up to MAX_BOUNCES; returns radiance (n, 3) and rays cast.
    With log=[] (and a single ray) every event is recorded for the inset diagram."""
    n = len(o)
    L, T = np.zeros((n, 3)), np.ones((n, 3))
    idx, spec, rays = np.arange(n), np.ones(n, bool), 0
    for bounce in range(MAX_BOUNCES):
        if not len(idx):
            break
        rays += len(idx)
        ts = sphere_ts(o, d)
        k = np.argmin(ts, 1)
        t = ts[np.arange(len(idx)), k]
        tf = np.where(d[:, 1] < -1e-6, -o[:, 1] / np.minimum(d[:, 1], -1e-6), np.inf)
        tf[tf > 60] = np.inf                                   # the floor ends far away
        tl = np.where(d[:, 1] > 1e-6, (LIGHT_C[1] - o[:, 1]) / np.maximum(d[:, 1], 1e-6), np.inf)
        ql = o + d * np.minimum(tl, 1e3)[:, None]
        tl[np.maximum(abs(ql[:, 0] - LIGHT_C[0]), abs(ql[:, 2] - LIGHT_C[2])) > LIGHT_HALF] = np.inf
        floor = tf < t
        t = np.minimum(t, tf)
        lamp, miss = tl < t, ~np.isfinite(np.minimum(t, tl))
        L[idx[miss]] += T[miss] * sky(d[miss])
        hit_lamp = lamp & spec                                 # diffuse hits were counted by NEE
        L[idx[hit_lamp]] += T[hit_lamp] * LIGHT_E
        if log is not None and (miss[0] or lamp[0]):
            log.append((o[0] + d[0] * (tl[0] if lamp[0] else 4.0), "light" if lamp[0] else "sky"))
        live = ~(miss | lamp)
        o, d, T, idx, spec = o[live], d[live], T[live], idx[live], spec[live]
        k, t, floor = k[live], t[live], floor[live]
        p = o + d * t[:, None]
        nrm = np.where(floor[:, None], [0.0, 1.0, 0.0], (p - CENTER[k]) / RADIUS[k][:, None])
        kind = np.where(floor, -1, KIND[k])
        cosi = -dot(d, nrm)
        new_d, new_o = d.copy(), p.copy()
        # floor: a clear coat reflects (Fresnel) or the paint scatters
        coat = floor & (rng.random(len(p)) < COAT + (1 - COAT) * np.clip(1 - cosi, 0, 1) ** 5)
        diffuse = (kind == DIFFUSE) | (floor & ~coat)
        albedo = np.where(floor[:, None], checker(p), COLOR[k])
        if diffuse.any():
            m = diffuse
            L[idx[m]] += T[m] * light_sample(rng, p[m] + nrm[m] * EPS, nrm[m], albedo[m])
            new_d[m] = unit(nrm[m] + random_unit(rng, m.sum()) * 0.999)
            T[m] *= albedo[m]
        mirror = coat | (kind == METAL)
        if mirror.any():
            m = mirror
            fuzz = np.where(floor[m], 0.04, FUZZ[k[m]])[:, None]
            new_d[m] = unit(d[m] + 2 * cosi[m][:, None] * nrm[m] + fuzz * random_unit(rng, m.sum()))
            T[m] *= np.where(coat[m][:, None], 1.0, COLOR[k[m]])
        glass = kind == GLASS
        if glass.any():
            m = glass
            c, nn = cosi[m], nrm[m].copy()
            inside = c < 0                                     # leaving the ball
            nn[inside], c = -nn[inside], np.abs(c)
            eta = np.where(inside, IOR, 1 / IOR)
            k2 = 1 - eta ** 2 * (1 - c ** 2)
            f0 = ((1 - IOR) / (1 + IOR)) ** 2
            fresnel = np.where(k2 < 0, 1.0, f0 + (1 - f0) * (1 - c) ** 5)   # Schlick
            refl = rng.random(m.sum()) < fresnel
            dm = d[m]
            out = np.where(refl[:, None], dm + 2 * c[:, None] * nn,
                           eta[:, None] * dm + (eta * c - np.sqrt(np.maximum(k2, 0)))[:, None] * nn)
            new_d[m] = unit(out)
            new_o[m] = p[m] + np.where(refl[:, None], nn, -nn) * EPS * 10
            T[m] *= COLOR[k[m]]
        spec = ~diffuse
        new_o[~glass] = p[~glass] + nrm[~glass] * EPS * 10
        if log is not None and len(p):
            name = "floor" if floor[0] else ("glass", "chrome", "clay", "gold", "slate")[k[0]]
            how = "coat" if coat[0] else "diffuse" if diffuse[0] else "mirror" if mirror[0] else \
                "reflect" if dot(new_d[:1], nrm[:1])[0] * cosi[0] > 0 else "refract"
            log.append((p[0], f"{name} {how}"))
        ok = dot(new_d, nrm) * np.where(glass, 0, 1) >= 0      # fuzzy reflections under the surface die
        o, d, T, idx, spec = new_o[ok], new_d[ok], T[ok], idx[ok], spec[ok]
    return L, rays


# ---------------------------------------------------------------- baking (once, cached)
def render_passes(first: int, count: int):
    """Sum of `count` full-frame passes; each pass is one path per pixel."""
    py, px = np.divmod(np.arange(W * H), W)
    total, rays = np.zeros((W * H, 3)), 0
    for i in range(first, first + count):
        rng = np.random.default_rng(3300 + i)
        L, r = trace(rng, *camera_rays(rng, px, py))
        total += np.minimum(L, 40)                             # clamp rare fireflies
        rays += r + W * H
    return total, rays


def guides():
    """First-hit normal and albedo per pixel: what the denoiser uses to keep edges sharp."""
    py, px = np.divmod(np.arange(W * H), W)
    o, d = camera_rays(None, px, py, jitter=False)
    ts = sphere_ts(o, d)
    k, t = np.argmin(ts, 1), ts.min(1)
    tf = np.where(d[:, 1] < 0, -o[:, 1] / np.minimum(d[:, 1], -1e-9), np.inf)
    p = o + d * np.minimum(np.minimum(t, tf), 60)[:, None]
    nrm = np.where((tf < t)[:, None], [0.0, 1.0, 0.0], (p - CENTER[k]) / RADIUS[k][:, None])
    alb = np.where((tf < t)[:, None], checker(p), COLOR[k])
    return np.concatenate([nrm, alb], 1).reshape(H, W, 6)


def bake() -> dict:
    jobs = []
    for a, b in zip((0,) + LEVELS[:-1], LEVELS):               # chunks never cross a snapshot
        jobs += [(s, min(16, b - s)) for s in range(a, b, 16)]
    with ProcessPoolExecutor() as pool:
        parts = list(pool.map(render_passes, *zip(*jobs)))
    acc, rays, snaps, counts = np.zeros((W * H, 3)), 0, [], []
    for (s, c), (img, r) in zip(jobs, parts):
        acc, rays = acc + img, rays + r
        if s + c in LEVELS:
            snaps.append((acc / (s + c)).reshape(H, W, 3).astype(np.float16))
            counts.append(rays)
    data = dict(snaps=np.array(snaps), rays=np.array(counts), guides=guides().astype(np.float16))
    np.savez_compressed(CACHE, **data)
    return data


# ---------------------------------------------------------------- finishing
def denoise(img, guide, radius=3):
    """Cross-bilateral filter: average neighbours that share normal, albedo and brightness."""
    out, wsum = np.zeros_like(img), np.zeros(img.shape[:2])
    lum = np.log1p(img.mean(2))
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            sh = lambda a: np.roll(a, (dy, dx), (0, 1))
            w = np.exp(-(dx * dx + dy * dy) / 5.0
                       - ((guide - sh(guide)) ** 2).sum(2) * 40 - (lum - sh(lum)) ** 2 * 30)
            out += sh(img) * w[..., None]
            wsum += w
    return out / wsum[..., None]


def blur(img, r):
    return np.dstack([box_blur(box_blur(img[..., ch], r, 0), r, 1) for ch in range(3)])


def bloom(img):
    bright = np.maximum(img - 1.4, 0)
    glow = sum(blur(blur(bright, r), r) * wgt for r, wgt in ((2, 0.22), (8, 0.14), (22, 0.1)))
    return img + glow


def tonemap(hdr, exposure=1.15):
    """ACES-style filmic curve, then display gamma, to 0..255."""
    x = hdr * exposure
    x = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return x ** (1 / 2.2) * 255


def spiral_tiles():
    cols, rows = math.ceil(W / TILE), math.ceil(H / TILE)
    cx, cy = (cols - 1) / 2, (rows - 1) / 2
    tiles = [(c, r) for r in range(rows) for c in range(cols)]
    return sorted(tiles, key=lambda q: (max(abs(q[0] - cx), abs(q[1] - cy) * 1.2),
                                        math.atan2(q[1] - cy, q[0] - cx)))


# ---------------------------------------------------------------- the reel
class RayTracer(Scene):
    TITLE, DAY = "a ray tracer from scratch · 512 samples per pixel", 33
    LINES = ("every pixel asks the room a question",
             "light answers, one bounce at a time",
             "the noise is just an unfinished answer",
             "five hundred guesses later, a picture")
    BACKGROUND = (9, 10, 14)
    BUCKETS = (0.5, 5.0)          # the first pass, tile by tile
    PROGRESS = (5.0, 18.0)        # 1 -> 512 samples per pixel
    DENOISE, BLOOM = (18.6, 20.6), (21.0, 22.6)
    PIXELS = ((118, 168), (300, 190), (282, 282))   # the pixels whose ray the inset follows

    def __init__(self, width, height, portrait=False):
        super().__init__(width, height, portrait)
        data = dict(np.load(CACHE)) if CACHE.exists() else bake()
        hdr = data["snaps"].astype(np.float32)
        self.rays = data["rays"]
        self.levels = [tonemap(h) for h in hdr]
        self.clean = denoise(hdr[-1], data["guides"].astype(np.float32) * [1, 1, 1, 2, 2, 2])
        self.denoised, self.final = tonemap(self.clean), tonemap(bloom(self.clean))
        margin = round(40 * self.k * 0.75)
        vw = width - 2 * margin
        self.view = pygame.Rect(margin, round(height * 0.167), vw, round(vw * H / W))
        self.tiles = spiral_tiles()
        self.font = pygame.font.Font(pygame.font.match_font("consolas,couriernew,monospace"),
                                     max(10, round(17 * self.k)))
        self.paths = [self.follow(x, y) for x, y in self.PIXELS]

    # ------------------------------------------------------------ one ray, recorded
    @staticmethod
    def follow(x, y):
        """Trace a single path from pixel (x, y): prefer one that bounces and then finds the lamp."""
        best = None
        for seed in range(300):
            rng = np.random.default_rng(seed)
            o, d = camera_rays(rng, np.array([x]), np.array([y]))
            log = [(o[0], "camera")]
            trace(rng, o, d, log)
            if 4 <= len(log) <= 6 and log[-1][1] == "light":
                return log
            if best is None or (len(log) >= 4 and log[-1][1] == "sky" and len(best) < 4):
                best = log
        return best

    def spp(self, s):
        """Samples per pixel shown at time s (fractional, for blending snapshots)."""
        a, b = self.PROGRESS
        return 2 ** (9 * smoothstep(a, b, s) ** 1.15) if s >= a else 1.0

    def image(self, s):
        spp = self.spp(s)
        j = int(np.searchsorted(LEVELS, spp, side="right")) - 1
        if j >= len(LEVELS) - 1:
            img = self.levels[-1]
        else:
            f = (spp - LEVELS[j]) / (LEVELS[j + 1] - LEVELS[j])
            img = mix(self.levels[j], self.levels[j + 1], f)
        a, b = self.DENOISE
        wipe = smoothstep(a, b, s) * (W + 40) - 20             # denoised to the left of this x
        if wipe > -20:
            left = (np.arange(W) < wipe)[None, :, None]
            img = np.where(left, self.denoised, img)
        bl = float(smoothstep(*self.BLOOM, s))
        return mix(img, self.final, bl) if bl > 0 else img, wipe, spp, j

    # ------------------------------------------------------------ drawing
    def draw(self, seconds):
        c, v, k = self.canvas, self.view, self.k
        c.fill(self.BACKGROUND)
        img, wipe, spp, j = self.image(seconds)
        a0, a1 = self.BUCKETS
        done, pending, active = len(self.tiles), [], []
        if seconds < a1:                                       # bucket pass: tiles appear
            dur = (a1 - a0) / (len(self.tiles) / THREADS + 0.6)
            mask = np.zeros((H, W))
            for i, (tx, ty) in enumerate(self.tiles):
                start = a0 + (i // THREADS) * dur + (i % THREADS) * dur * 0.15
                f = (seconds - start) / dur
                if f <= 0:
                    pending.append((tx, ty))
                    continue
                rows = int(min(f, 1) * TILE)
                mask[ty * TILE:ty * TILE + rows, tx * TILE:(tx + 1) * TILE] = 1
                if f < 1:
                    active.append((tx, ty, f))
            done = len(self.tiles) - len(pending) - len(active)
            img = img * mask[..., None] + np.array(self.BACKGROUND) * (1 - mask[..., None])
        c.blit(to_surface(img, v.size), v.topleft)
        if seconds < a1:
            self.draw_grid(pending, active)
        self.draw_wipe(seconds, wipe)
        self.draw_inset(seconds)
        pygame.draw.rect(c, (52, 56, 68), v.inflate(2, 2), 1)
        self.draw_status(seconds, spp, done)
        self.draw_glow(26)
        rays = self.rays[0] * min(1, done / len(self.tiles)) if seconds < a1 else \
            self.rays[max(j, 0)] * spp / LEVELS[max(j, 0)]
        self.draw_text(seconds, hud=[f"spp {min(spp, SPP):5.0f} / {SPP}", f"rays {rays / 1e6:6.1f} M"])
        return c

    def to_screen(self, x, y):
        v = self.view
        return v.x + x * v.w / W, v.y + y * v.h / H

    def draw_grid(self, pending, active):
        """Waiting tiles show a faint grid; active buckets get corner brackets and a scanline."""
        c, s = self.canvas, self.view.w / W
        c.set_clip(self.view)                                  # the last row of tiles is partial
        for tx, ty in pending:
            x, y = self.to_screen(tx * TILE, ty * TILE)
            pygame.draw.rect(c, (24, 27, 34), (x, y, TILE * s + 1, TILE * s + 1), 1)
        amber = (255, 176, 64)
        for tx, ty, f in active:
            x, y = self.to_screen(tx * TILE, ty * TILE)
            w = min(TILE, W - tx * TILE) * s
            h = min(TILE, H - ty * TILE) * s
            scan = y + f * TILE * s
            if scan < y + h:
                band = pygame.Surface((int(w), max(2, int(6 * self.k))), pygame.SRCALPHA)
                band.fill((255, 190, 90, 120))
                c.blit(band, (x, scan - band.get_height() / 2))
            L = 12 * self.k
            for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), 
                                   (x + w, y + h, -1, -1)):
                pygame.draw.line(c, amber, (cx, cy), (cx + dx * L, cy), 3)
                pygame.draw.line(c, amber, (cx, cy), (cx, cy + dy * L), 3)
        c.set_clip(None)

    def draw_wipe(self, s, wipe):
        a, b = self.DENOISE
        if not a < s < b + 0.3:
            return
        x, _ = self.to_screen(wipe, 0)
        v, alpha = self.view, float(1 - smoothstep(b, b + 0.3, s))
        line = pygame.Surface((max(2, int(3 * self.k)), v.h), pygame.SRCALPHA)
        line.fill((140, 220, 255, int(220 * alpha)))
        self.canvas.blit(line, (x, v.y))
        tag = self.font.render("denoise", True, (140, 220, 255))
        tag.set_alpha(int(255 * alpha))
        self.canvas.blit(tag, (x + 8 * self.k, v.bottom - tag.get_height() - 10 * self.k))

    INSET_EYE, INSET_AT = np.array([10.0, 6.5, 4.0]), np.array([0.0, 1.6, 2.5])

    def raw(self, p):
        """Inset camera: a high three-quarter view of the whole set, camera included."""
        f = normalize(self.INSET_AT - self.INSET_EYE)
        r = normalize(np.cross(f, [0, 1, 0]))
        q = np.asarray(p, float) - self.INSET_EYE
        z = q @ f
        return np.array([q @ r / z, -(q @ np.cross(r, f)) / z]), z

    def project(self, p, box):
        """Fit the set (floor patch, light, camera) into `box`, keeping proportions."""
        if not hasattr(self, "fit"):
            keys = [EYE, LIGHT_C + [0, 0.3, 0], (-2.6, 0, -2.2), (2.6, 0, -2.2),
                    (2.6, 0, 7.6), (-2.6, 0, 7.6)]
            pts = [self.raw(q)[0] for q in keys]
            lo, hi = np.min(pts, 0), np.max(pts, 0)
            self.fit = ((lo + hi) / 2, hi - lo)
        (x, y), z = self.raw(p)
        mid, span = self.fit
        u = 0.92 * min(box.w / span[0], box.h / span[1])
        return box.centerx + (x - mid[0]) * u, box.centery + (y - mid[1]) * u, z / u

    def draw_inset(self, s):
        """One ray's life, as a line diagram: camera -> hits -> light or sky."""
        start = self.BUCKETS[0] + 3.0
        if s < start:
            return
        slot = (s - start) / ((25.0 - start) / len(self.paths))
        i, f = min(int(slot), len(self.paths) - 1), slot - int(slot)
        path, k, c = self.paths[i], self.k, self.canvas
        appear = float(smoothstep(start, start + 0.6, s))
        last = i == len(self.paths) - 1
        fade = appear * (1.0 if last else float(1 - smoothstep(0.92, 1.0, f)))
        fade *= float(smoothstep(0.0, 0.06, f)) if i else 1.0
        dim = lambda col, a=appear: tuple(int(x * a) for x in col)
        box = pygame.Rect(self.view.x + 14 * k, self.view.y + 14 * k, 430 * k, 196 * k)
        panel = pygame.Surface(box.size, pygame.SRCALPHA)
        panel.fill((7, 9, 14, int(236 * appear)))
        pygame.draw.rect(panel, (78, 86, 106, int(255 * appear)), panel.get_rect(), 1, round(8 * k))
        c.blit(panel, box.topleft)
        diag = pygame.Rect(box.x + 6 * k, box.y + 4 * k, box.w * 0.52, box.h - 8 * k)
        c.set_clip(diag)
        for g in range(-2, 3):                                 # floor grid
            z = g * 2.45 + 2.7
            for a, b in (((g * 1.3, 0, -2.2), (g * 1.3, 0, 7.6)), ((-2.6, 0, z), (2.6, 0, z))):
                a, b = self.project(a, diag)[:2], self.project(b, diag)[:2]
                pygame.draw.line(c, dim((40, 46, 60)), a, b, 1)
        h = LIGHT_HALF
        corners = ((-h, -h), (h, -h), (h, h), (-h, h))
        quad = [self.project(LIGHT_C + [dx, 0, dz], diag)[:2] for dx, dz in corners]
        pygame.draw.polygon(c, dim((255, 222, 150)), quad, 2)
        for cen, rad, kind, col, _ in SPHERES:
            x, y, z = self.project(cen, diag)
            tint = (150, 210, 255) if kind == GLASS else tuple(int(min(255, 70 + 220 * q)) for q in col)
            pygame.draw.circle(c, dim(tint), (x, y), max(3, rad / z), 2)
        # the path grows segment by segment, as the ray travels
        pts = [self.project(p, diag)[:2] for p, _ in path]
        grow = float(smoothstep(0.03, 0.5, f)) * (len(pts) - 1)
        warm, head = dim((255, 196, 100), fade), dim((255, 250, 230), fade)
        for n in range(len(pts) - 1):
            part = min(1.0, grow - n)
            if part <= 0:
                break
            (ax, ay), (bx, by) = pts[n], pts[n + 1]
            end = (ax + (bx - ax) * part, ay + (by - ay) * part)
            pygame.draw.line(c, warm, (ax, ay), end, max(2, int(2.5 * k)))
            if part >= 1 and "diffuse" in path[n + 1][1]:      # next-event estimation: shadow ray
                lx, ly = self.project(LIGHT_C, diag)[:2]
                for q in np.arange(0, 1, 0.1):                 # dashed line toward the lamp
                    a = (bx + (lx - bx) * q, by + (ly - by) * q)
                    b = (bx + (lx - bx) * (q + 0.05), by + (ly - by) * (q + 0.05))
                    pygame.draw.line(c, dim((150, 200, 255), fade * 0.8), a, b, 1)
            pygame.draw.circle(c, head, end, 3.5 * k)
        cam = self.project(EYE, diag)[:2]
        pygame.draw.circle(c, dim((200, 210, 230)), cam, 5 * k, 2)
        c.set_clip(None)
        # event log on the right
        x0, lh = box.x + box.w * 0.52, self.font.get_linesize()
        title = self.font.render(f"ray @ px {self.PIXELS[i][0]},{self.PIXELS[i][1]}", True, (210, 214, 228))
        title.set_alpha(int(255 * fade))
        c.blit(title, (x0, box.y + 12 * k))
        shown = int(grow) + 1
        for n, (_, e) in enumerate(path[1:shown + 1]):
            col = (255, 214, 140) if n == shown - 1 else (150, 156, 176)
            line = self.font.render(f"{n + 1} {e}", True, col)
            line.set_alpha(int(255 * fade))
            c.blit(line, (x0, box.y + 18 * k + (n + 1) * lh * 1.05))
        # crosshair on that pixel in the render itself
        px, py = self.to_screen(self.PIXELS[i][0] + 0.5, self.PIXELS[i][1] + 0.5)
        r = 14 * k
        pygame.draw.circle(c, warm, (px, py), r, 2)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = (px + dx * r * 0.55, py + dy * r * 0.55), (px + dx * r * 1.6, py + dy * r * 1.6)
            pygame.draw.line(c, warm, a, b, 2)

    def draw_status(self, s, spp, done):
        """Status bar under the viewport: what the renderer is doing right now."""
        v, k, c = self.view, self.k, self.canvas
        y = v.bottom + 18 * k
        if s < self.BUCKETS[1]:
            prog = done / len(self.tiles)
            phase = f"bucket pass   {done:3d}/{len(self.tiles)} tiles · {THREADS} threads"
        elif s < self.DENOISE[0]:
            prog = math.log2(spp) / 9
            phase = f"progressive   {min(spp, SPP):5.0f} spp · bounces <= {MAX_BOUNCES}"
        elif s < self.BLOOM[0]:
            phase, prog = "denoise       cross-bilateral · normal + albedo guides", 1.0
        else:
            phase, prog = f"finish        bloom · ACES tonemap · {W}x{H} · done", 1.0
        c.blit(self.font.render(phase, True, (176, 182, 200)), (v.x, y))
        bar = pygame.Rect(v.x, y + 30 * k, v.w, max(3, int(4 * k)))
        c.fill((28, 31, 40), bar)
        c.fill((255, 176, 64) if prog < 1 else (120, 210, 150), (bar.x, bar.y, bar.w * min(1, prog), bar.h))
        label = self.font.render(f"render view · {W}x{H} · path tracer", True, (110, 116, 134))
        c.blit(label, (v.x, v.y - label.get_height() - 10 * k))


if __name__ == "__main__":
    run(RayTracer, "day33_ray_tracer", "Day 33: a path tracer written from scratch, rendering live.")
