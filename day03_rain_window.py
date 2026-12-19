"""A rainy night seen through a window: the city melts into bokeh, the glass holds the rain.

Behind the pane is a street at night, out of focus: street lamps, neon signs, lit windows and
the head and tail lights of passing cars all open into big soft discs. The camera focuses on
the glass instead, where hundreds of droplets sit. Every drop is a tiny lens: it shows a sharp,
upside-down, squeezed copy of the street (we sample the in-focus city at a point mirrored
through the drop's normal), with a dark rim and a bright specular glint. Big drops grow, then
slide down in stick-slip jerks, swallow the drops in their way, leave beads behind and wipe a
clear trail through the condensation. Everything is a pure function of time: drop paths are
planned once in __init__, so any frame can be drawn on its own.

CLI:  py day03_rain_window.py [--export social] [--landscape] [--scale 1.5]   (default: 9:16 reel, 25 s, code below)
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Scene, box_blur, mix, run, smoothstep

SEED = 3
RES = 2 / 3                  # internal render scale (upscaled smoothly at the end)
DROPS = 640                  # sitting drops: the lenses
MIST = 2600                  # tiny condensation beads
SLIDERS = 30                 # big drops that run down the pane
LENS = 0.32                  # how far a drop "looks" (fraction of width): sets the inversion
WIPE_SCALE = 0.25            # trails are soft, so they are drawn at quarter size
FOG = 0.85                   # condensation strength
FLASH_AT = 15.4              # one far-off lightning flash
WARM, COOL = np.array((255, 178, 110)), np.array((150, 185, 255))
NEON = ((255, 50, 140), (40, 225, 255), (255, 120, 30), (170, 80, 255), (60, 255, 150))


def blur(img: np.ndarray, factor: int) -> np.ndarray:
    """Cheap wide blur: shrink by `factor` with area averaging, then grow back bilinearly."""
    w, h = img.shape[:2]
    surf = pygame.surfarray.make_surface(np.clip(img, 0, 255).astype(np.uint8))
    for f in (factor // 3 or 1, factor):
        surf = pygame.transform.smoothscale(surf, (max(1, w // f), max(1, h // f)))
    surf = pygame.transform.smoothscale(surf, (max(1, w * 3 // factor), max(1, h * 3 // factor)))
    return pygame.surfarray.array3d(pygame.transform.smoothscale(surf, (w, h))).astype(np.float32)


def bokeh_disc(r, color, stretch=1.0, eye=(0.0, 0.0)) -> np.ndarray:
    """One out-of-focus light as a coloured patch: a flat disc with a brighter rim, cut into a
    cat's eye by a second circle shifted by `eye` (how a wide-open lens vignettes at the edges)."""
    hw, hh = int(r) + 2, int(r * stretch) + 2
    px = np.arange(-hw, hw + 1, dtype=np.float32)[:, None]
    py = np.arange(-hh, hh + 1, dtype=np.float32)[None, :] / stretch
    d = np.maximum(np.hypot(px, py), np.hypot(px + eye[0] * r, py + eye[1] * r)) / r
    a = np.clip((1 - d) * r * 0.45, 0, 1) * (0.72 + 0.4 * d ** 6)
    return a[..., None] * np.asarray(color, np.float32)


def paste(img: np.ndarray, patch: np.ndarray, x: float, y: float) -> None:
    """Add a patch centred on (x, y), clipped to the image."""
    w, h = img.shape[:2]
    pw, ph = patch.shape[:2]
    x0, y0 = int(x) - pw // 2, int(y) - ph // 2
    a, b = max(0, -x0), max(0, -y0)
    c, d = min(pw, w - x0), min(ph, h - y0)
    if a < c and b < d:
        img[x0 + a:x0 + c, y0 + b:y0 + d] += patch[a:c, b:d]


class RainWindow(Scene):
    TITLE = "rain, 600 lenses at a time"
    DAY = 3
    LINES = ("some nights are for staying in",
             "the city goes soft at the edges",
             "every drop holds the whole street",
             "let it rain a little longer")
    BACKGROUND = (6, 8, 14)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        self.w, self.h = W, H = round(width * RES), round(height * RES)
        rng = np.random.default_rng(SEED)
        # pixel grids in surfarray order (x, y), so no transposes are needed anywhere
        self.X, self.Y = np.mgrid[0:W, 0:H].astype(np.float32)
        self.lights: list[tuple] = []                 # (x, y, colour, disc radius)
        self.sharp = self.build_city(rng)             # the street in focus (seen inside drops)
        self.soft = self.defocus(rng)                 # the street as the camera sees it
        self.haze = blur(self.soft, 40) * 1.5 + np.float32((20, 23, 32))   # light scattered by fog
        self.lens_view = self.sharp + blur(self.sharp, 3) * 1.5            # what a drop focuses
        self.lens_base = self.lens_view.copy()
        self.fog_shift = self.haze - self.soft                             # how fog changes the view
        self.fog = self.fog_field(rng).astype(np.float32)
        self.sky = (1.2 - smoothstep(0.0, 0.7, self.Y / H))[..., None].astype(np.float32)
        self.cars = self.plan_traffic(rng)
        self.plan_rain(rng)
        self.sprites: dict = {}
        self.normals = pygame.Surface((W, H), 0, 24)  # rg = drop normal, b = coverage
        self.wipe = pygame.Surface((round(W * WIPE_SCALE), round(H * WIPE_SCALE)), 0, 24)  # trails cleared of fog

    # ------------------------------------------------------------ the city behind the glass
    def build_city(self, rng) -> np.ndarray:
        W, H = self.w, self.h
        ground = int(0.645 * H)
        img = mix((4, 7, 17), (50, 30, 46), smoothstep(0.05, 0.64, self.Y / H)).astype(np.float32)
        # two rows of buildings: far ones hazy blue, near ones darker with bigger windows
        for top, shade, cell, lit in (((0.30, 0.50), (17, 19, 32), 9, 0.30), ((0.12, 0.42), (9, 9, 15), 14, 0.22)):
            x = -rng.uniform(0, 60)
            while x < W:
                bw, y0 = rng.uniform(0.08, 0.2) * W, int(rng.uniform(*top) * H)
                x0, x1 = int(max(0, x)), int(min(W, x + bw))
                img[x0:x1, y0:ground] = shade
                for gx in range(x0 + 4, x1 - cell, cell):
                    for gy in range(y0 + 5, ground - cell, int(cell * 1.4)):
                        if rng.random() < lit:
                            c = (WARM if rng.random() < 0.7 else COOL) * rng.uniform(0.25, 0.85)
                            img[gx:gx + cell // 2, gy:gy + cell // 2] = c
                            if rng.random() < 0.16:
                                self.lights.append((gx, gy, c * 0.4, rng.uniform(0.022, 0.034) * W))
                x += bw + rng.uniform(0, 0.03) * W
        # neon signs: thin glowing outlines, each a row of strong bokeh lights
        for i in range(7):
            c = np.array(NEON[i % len(NEON)], np.float32)
            sx, sy = rng.uniform(0.05, 0.9) * W, rng.uniform(0.36, 0.58) * H
            sw, sh = rng.uniform(0.05, 0.12) * W, rng.uniform(0.015, 0.04) * H
            x0, y0, x1, y1 = int(sx), int(sy), int(sx + sw), int(sy + sh)
            for a, b in (((x0, x1), (y0, y0 + 2)), ((x0, x1), (y1, y1 + 2)), ((x0, x0 + 2), (y0, y1)), ((x1, x1 + 2), (y0, y1 + 2))):
                img[a[0]:a[1], b[0]:b[1]] = c
            for f in np.linspace(0.1, 0.9, 3):
                self.lights.append((sx + f * sw, sy + sh / 2, c * 0.42, rng.uniform(0.04, 0.06) * W))
        # sodium street lamps receding along the far kerb, and a pair of traffic signals
        for i in range(8):
            lx, ly = (i + 0.5) / 8 * W + rng.uniform(-20, 20), (0.585 + 0.012 * math.sin(i)) * H
            img[int(lx) - 2:int(lx) + 3, int(ly) - 2:int(ly) + 3] = (255, 200, 140)
            self.lights.append((lx, ly, np.array((255, 140, 50), np.float32) * 0.75, rng.uniform(0.05, 0.07) * W))
        for lx, c in ((0.31, (255, 40, 30)), (0.74, (40, 255, 120))):
            self.lights.append((lx * W, 0.55 * H, np.array(c, np.float32) * 0.6, 0.04 * W))
        # wet asphalt, with every light smeared into a vertical reflection
        img[:, ground:] = mix((20, 16, 22), (8, 8, 12), smoothstep(ground, H, self.Y[:, ground:]))
        for lx, ly, c, r in list(self.lights):
            if ly < ground:
                ry = ground + (ground - ly) * 0.5
                img[int(lx) - 1:int(lx) + 2, int(ry):int(ry + 0.08 * H)] += c * 0.8
                self.lights.append((lx, ry + 0.03 * H, c * 0.3, r * 0.9, 1.7))
        return img

    def defocus(self, rng) -> np.ndarray:
        """The background as the lens sees it: a wide blur plus one bokeh disc per light."""
        soft = blur(self.sharp, 22) * 0.85
        w, h = self.w, self.h
        for x, y, c, r, *stretch in self.lights:
            eye = ((x / w - 0.5) * 0.9, (y / h - 0.5) * 0.6)
            paste(soft, bokeh_disc(r, c, *stretch, eye=eye), x, y)
        return soft

    def fog_field(self, rng) -> np.ndarray:
        """Condensation: blotchy, heavier near the frame, with a fine frosted grain."""
        W, H = self.w, self.h
        low = self.upscale(rng.random((W // 60 + 2, H // 60 + 2)) * 255)
        fine = self.upscale(rng.random((W // 14 + 2, H // 14 + 2)) * 255)
        f = 0.65 * low + 0.35 * fine
        edge = np.maximum(np.abs(self.X / W - 0.5) * 1.3, np.abs(self.Y / H - 0.5))
        grain = rng.uniform(0.95, 1.04, (W, H)).astype(np.float32)
        return np.clip(smoothstep(70, 200, f) * 0.8 + smoothstep(0.25, 0.5, edge) * 0.5, 0, 1) * grain

    def upscale(self, field: np.ndarray) -> np.ndarray:
        surf = pygame.surfarray.make_surface(np.repeat(field[..., None], 3, 2).astype(np.uint8))
        return pygame.surfarray.array3d(pygame.transform.smoothscale(surf, (self.w, self.h)))[..., 0].astype(np.float32)

    # ------------------------------------------------------------ traffic (moves with time)
    def plan_traffic(self, rng) -> list[tuple]:
        W, H = self.w, self.h
        cars = []
        for lane, (y, direction, color) in enumerate(((0.70, 1, (255, 232, 200)), (0.665, -1, (255, 35, 25)))):
            for _ in range(6):
                c, r = np.array(color, np.float32) * rng.uniform(0.32, 0.55), 0.06 * W * (1.1 - 0.2 * lane)
                # lamp disc and its smeared reflection on the wet road, coloured once here
                cars.append((y * H, direction, rng.uniform(0.10, 0.22) * W, rng.uniform(0, 1.6 * W), c,
                             bokeh_disc(r, c), bokeh_disc(r * 0.9, c * 0.28, 1.8)))
        return cars

    def draw_traffic(self, bg: np.ndarray, sharp: np.ndarray, seconds: float) -> list:
        W, dots = self.w, []
        for y, direction, speed, offset, color, lamp, mirror in self.cars:
            x = (offset + direction * speed * seconds) % (1.6 * W) - 0.3 * W
            for dx in (-0.045 * W, 0.045 * W):                    # two lamps per car
                paste(bg, lamp, x + dx, y)
                paste(bg, mirror, x + dx, y + 0.07 * self.h)
                xi, yi = int(x + dx), int(y)
                if 2 <= xi < W - 2:
                    dots.append(np.s_[xi - 2:xi + 3, yi - 1:yi + 2])
                    sharp[dots[-1]] = color * 2
        return dots

    # ------------------------------------------------------------ rain on the glass (planned once)
    def plan_rain(self, rng) -> None:
        W, H = self.w, self.h
        # sliders: grow in place, then run down in stick-slip jerks with a little sideways wander
        n = SLIDERS
        self.s_spawn = np.sort(rng.uniform(2.0, 22.5, n))
        self.s_go = self.s_spawn + rng.uniform(0.8, 2.5, n)
        self.s_x0, self.s_y0 = rng.uniform(0.04, 0.96, n) * W, rng.uniform(-0.02, 0.55, n) * H
        self.s_r = rng.uniform(0.010, 0.015, n) * W
        self.s_v = rng.uniform(0.10, 0.26, n) * H
        self.s_wob = rng.uniform(0, TAU, (n, 4))
        # sitting drops (power-law sizes) and mist; rain starts at t = 0 and keeps falling
        r = 0.0036 * W * (1 + 3.0 * rng.random(DROPS) ** 3)
        on = np.where(rng.random(DROPS) < 0.6, 4.5 * np.sqrt(rng.random(DROPS)), rng.uniform(4, 25, DROPS))
        mist_on = np.where(rng.random(MIST) < 0.7, -1.0, rng.uniform(0, 10, MIST))
        xs = [rng.uniform(0, W, DROPS), rng.uniform(0, W, MIST)]
        ys = [rng.uniform(0, H, DROPS), rng.uniform(0, H, MIST)]
        rs, ons, owner = [r, rng.uniform(0.0008, 0.0022, MIST) * W], [on, mist_on], [np.full(DROPS + MIST, -1)]
        # walk every slider path once: it leaves small beads behind as it goes
        self.paths = []
        for i in range(n):
            t = np.arange(self.s_spawn[i], 26.0, 1 / 60)
            px, py = self.slider_at(i, t)
            keep = py < H + 3 * self.s_r[i]
            t, px, py = t[keep], px[keep], py[keep]
            self.paths.append((t, px, py))
            gaps = np.cumsum(rng.uniform(0.02, 0.06, 200) * H)
            idx = np.searchsorted(py - py[0], gaps)
            idx = idx[idx < len(t)]
            k = len(idx)
            xs.append(px[idx] + rng.normal(0, 0.25, k) * self.s_r[i])
            ys.append(py[idx] - 0.6 * self.s_r[i])
            rs.append(self.s_r[i] * rng.uniform(0.22, 0.45, k))
            ons.append(t[idx])
            owner.append(np.full(k, i))
        self.d_x, self.d_y, self.d_r = (np.concatenate(a).astype(np.float32) for a in (xs, ys, rs))
        self.d_on, owner = np.concatenate(ons), np.concatenate(owner)
        self.d_aspect = rng.uniform(0.85, 1.15, len(self.d_x))
        # a drop vanishes the first time another slider passes over it (it gets swallowed)
        self.d_off = np.full(len(self.d_x), 99.0)
        for i, (t, px, py) in enumerate(self.paths):
            t, px, py = t[::2, None], px[::2, None], py[::2, None]
            hit = (np.hypot(px - self.d_x, py - self.d_y) < self.s_r[i] + 0.6 * self.d_r) & (t > self.d_on)
            hit &= owner != i
            first = np.where(hit.any(0), t[hit.argmax(0), 0], 99.0)
            self.d_off = np.minimum(self.d_off, first)

    def slider_at(self, i: int, t):
        """Position of slider i at time t (array): u eases in, the sine makes it stick and slip."""
        tau = np.maximum(0.0, np.asarray(t, np.float64) - self.s_go[i])
        u = tau * tau / (tau + 0.8)
        w, ph = 4.0 + self.s_wob[i, 0], self.s_wob[i, 1]
        drop = self.s_v[i] * (u - 0.8 * (np.sin(w * u + ph) - np.sin(ph)) / w)
        k = self.w / 960
        x = self.s_x0[i] + k * (9 * np.sin(drop * 0.012 + self.s_wob[i, 2]) + 4 * np.sin(drop * 0.05 + self.s_wob[i, 3])
                               - 9 * np.sin(self.s_wob[i, 2]) - 4 * np.sin(self.s_wob[i, 3]))
        return x, self.s_y0[i] + drop

    def sprite(self, rx: float, ry: float) -> pygame.Surface:
        """A drop as a normal-map stamp: red/green = surface normal, blue = coverage, alpha = edge."""
        key = (max(1, round(rx * 2)), max(1, round(ry * 2)))
        if key not in self.sprites:
            rx, ry = key[0] / 2, key[1] / 2
            hw, hh = math.ceil(rx) + 1, math.ceil(ry) + 1
            x, y = np.mgrid[-hw:hw + 1, -hh:hh + 1].astype(np.float32)
            u, v = x / rx, (y + 0.15 * ry) / ry        # weight sits a little low, like real drops
            d = np.hypot(u, v)
            s = 0.96 / np.maximum(d, 1)
            surf = pygame.Surface(x.shape, pygame.SRCALPHA)
            rgb = pygame.surfarray.pixels3d(surf)
            rgb[..., 0], rgb[..., 1], rgb[..., 2] = 128 + 127 * u * s, 128 + 127 * v * s, 255
            del rgb
            alpha = pygame.surfarray.pixels_alpha(surf)
            alpha[:] = np.clip((1 - d) * min(rx, ry) + 0.5, 0, 1) * 255
            del alpha
            self.sprites[key] = surf
        return self.sprites[key]

    # ------------------------------------------------------------ one frame
    def draw(self, seconds: float) -> pygame.Surface:
        W, H = self.w, self.h
        sharp = self.lens_view

        # 1. stamp every drop on the glass into the normal map
        live = np.nonzero((self.d_on <= seconds) & (seconds < self.d_off))[0]
        r = self.d_r[live] * (0.6 + 0.4 * smoothstep(0.0, 0.15, seconds - self.d_on[live]))  # landing drops spread
        rx, ry = r * self.d_aspect[live], r / self.d_aspect[live]
        stamps = []
        for x, y, a, b in zip(self.d_x[live].astype(int).tolist(), self.d_y[live].astype(int).tolist(),
                              rx.tolist(), ry.tolist()):
            spr = self.sprite(a, b)
            stamps.append((spr, (x - spr.get_width() // 2, y - spr.get_height() // 2)))
        self.wipe.fill((0, 0, 0))
        q, sliding = WIPE_SCALE, 0
        for i, (t, px, py) in enumerate(self.paths):
            n = int(np.searchsorted(t, seconds))
            if n == 0 or n >= len(t):
                continue
            sliding += seconds > self.s_go[i]
            r = self.s_r[i] * (0.4 + 0.6 * float(smoothstep(self.s_spawn[i], self.s_go[i], seconds)))
            spr = self.sprite(r * 0.92, r * (1 + 0.35 * float(smoothstep(0, 0.6, seconds - self.s_go[i]))))
            stamps.append((spr, (int(px[n]) - spr.get_width() // 2, int(py[n]) - spr.get_height() // 2)))
            # the trail (drawn at low res): clear of fog, misting over again from its oldest end
            width = max(1, round(1.3 * r * q))
            for a in range(0, n, 8):
                b = min(n, a + 9)
                if b - a > 1:
                    v = int(255 * min(1.0, max(0.0, (14.0 - (seconds - t[a])) / 11.0)))
                    pygame.draw.lines(self.wipe, (v, v, v), False,
                                      np.stack((px[a:b] * q, (py[a:b] - 0.2 * r) * q), 1), width)
        self.normals.fill((128, 128, 0))
        self.normals.blits(stamps, doreturn=False)

        # 2. the fogged glass over the soft city; trails wipe the fog away
        small = pygame.surfarray.array_red(self.wipe).astype(np.float32)
        small = box_blur(box_blur(small, 2, 0), 2, 1)                  # soft wet edges, no stair-steps
        soft_wipe = pygame.surfarray.make_surface(np.repeat(small[..., None], 3, 2).astype(np.uint8))
        clear = pygame.surfarray.pixels_red(pygame.transform.smoothscale(soft_wipe, (W, H)))
        f = FOG * self.fog * (1 - clear * np.float32(0.9 / 255))
        glass = self.fog_shift * f[..., None]
        glass += self.soft
        dots = self.draw_traffic(glass, sharp, seconds)   # moving car lamps: bokeh + sharp dots

        # 3. each covered pixel is a lens: look through the drop at the mirrored, focused street
        nm = pygame.surfarray.pixels3d(self.normals)
        cover = nm[..., 2]
        m = np.nonzero(cover > 4)
        nx, ny = (nm[..., 0][m] - 128.0) / 127, (nm[..., 1][m] - 128.0) / 127
        c = (cover[m] / 255.0)[:, None]
        del nm, cover
        sx = np.clip(m[0] - nx * LENS * W, 0, W - 1).astype(np.int32)
        # vertically the view is pulled toward the street band, so even drops high up hold it
        sy = np.clip(0.55 * m[1] + 0.28 * H - ny * LENS * W, 0, H - 1).astype(np.int32)
        r2 = nx * nx + ny * ny
        nz = np.sqrt(np.clip(1 - r2, 0, 1))
        rim = 1 - 0.88 * smoothstep(0.35, 0.92, r2)                 # total internal reflection
        spec = np.clip(-0.38 * nx - 0.5 * ny + 0.78 * nz, 0, 1) ** 90 * 330   # glint from above left
        glow = smoothstep(0.3, 0.9, ny) * nz * 0.6                   # light pooling at the bottom
        # focused, flipped street + the light already behind the drop, both dimmed at the rim
        lens = (sharp[sx, sy] * 1.3 + glass[m] * 0.55) * (rim + glow)[:, None] + spec[:, None] * np.float32((1.0, 0.97, 0.92))
        glass[m] = glass[m] * (1 - c) + lens * c
        for spot in dots:                                    # undo the painted car lamps
            sharp[spot] = self.lens_base[spot]

        # 4. far lightning: two quick pulses lift the sky and everything it lights
        flash = math.exp(-((seconds - FLASH_AT) / 0.05) ** 2) * 0.6 + \
            (seconds > FLASH_AT + 0.18) * math.exp(-max(0.0, seconds - FLASH_AT - 0.18) / 0.4)
        if flash > 0.01:
            glass += self.sky * (np.float32((70, 80, 110)) * flash)

        # 5. tone curve x * 595 / (x + 340): lifts the darks, rolls bright overlaps into white
        glass *= 595 / (glass + 340)
        np.minimum(glass, 255, out=glass)
        frame = pygame.surfarray.make_surface(glass.astype(np.uint8))
        pygame.transform.smoothscale(frame, self.size, self.canvas)
        self.draw_vignette(0.6)
        self.draw_text(seconds, hud=[f"lenses {np.count_nonzero(self.d_r[live] > 0.003 * W)}", f"sliding {sliding}"])
        return self.canvas


if __name__ == "__main__":
    run(RainWindow, "day03_rain_window", "Rain on a window at night: 600 drops, each a lens on the city.")
