"""Day 07 - chaos, made of light.

Three thousand points of light start from (almost) the same place in the Lorenz system.
They are closer together than a pixel, so at first they paint one white thread. But the
Lorenz attractor is chaotic: tiny differences keep doubling, the thread frays into a
rainbow, and the rainbow scatters over both wings - the butterfly effect, photographed
as a long exposure in a dark studio.

How it works:
  * every trajectory is integrated once in __init__ (RK4, fixed step), so a frame only
    looks up a window of the precomputed paths - frames are independent;
  * the window is projected through a slowly orbiting camera, each segment is cut into
    pixel-sized pieces and splatted into a float HDR buffer (np.bincount), fading with
    trail age and depth;
  * the buffer is tone-mapped through a filmic lookup table, then bloomed and laid over
    a studio backdrop.

    python day07_chaos.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day07_chaos.py --landscape  # 16:9 scene only
    python day07_chaos.py --export ... # record the video and exit
"""
from __future__ import annotations

import math

import numpy as np
import pygame

from daily_common import TAU, Camera, Scene, run, smoothstep, to_surface

# ---------------------------------------------------------------- the system
SIGMA, RHO, BETA = 10.0, 28.0, 8.0 / 3.0   # the classic Lorenz parameters
COUNT = 3000            # particles (butterflies)
CLUSTER = 1e-3          # how far apart they start: well under a pixel
STEP = 0.01             # stored time step (Lorenz time units)
SUBSTEPS = 3            # RK4 steps per stored sample
SPEED = 0.8             # Lorenz time per reel second
REEL_SECONDS = 25.0
LONG_TRAIL = 3.2        # trail length while they still move as one (Lorenz time)
SHORT_TRAIL = 1.3       # trail length once they have scattered
THREADS_PER_UNIT = 60   # threads drawn per world unit of spread (they overlap below that)
MAX_STRIDE = 64         # while they move as one, 1 in 64 is enough to draw the thread
MIN_STRIDE = 2          # once scattered, 1 in 2 (weighted x2) keeps frames fast

# ---------------------------------------------------------------- the film
FILM = 0.5              # the light is exposed at half resolution, then scaled up softly
LUT_SIZE, LUT_RANGE = 16384, 24.0   # tone curve lookup: exposed light 0..LUT_RANGE


def lorenz(p: np.ndarray) -> np.ndarray:
    """dx/dt for an (n, 3) array of points."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return np.stack([SIGMA * (y - x), x * (RHO - z) - y, x * y - BETA * z], axis=1)


def rk4(p: np.ndarray, h: float) -> np.ndarray:
    """One fourth-order Runge-Kutta step."""
    k1 = lorenz(p)
    k2 = lorenz(p + 0.5 * h * k1)
    k3 = lorenz(p + 0.5 * h * k2)
    k4 = lorenz(p + h * k3)
    return p + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def spectrum(u: np.ndarray) -> np.ndarray:
    """Smooth rainbow for u in 0..1 (red -> gold -> green -> cyan -> blue -> violet)."""
    hue = 0.02 + 0.78 * u
    rgb = 0.5 + 0.5 * np.cos(TAU * (hue[:, None] - np.array([0.0, 1 / 3, 2 / 3])))
    rgb = rgb ** 1.6                       # purer, more saturated colours
    return rgb / rgb.mean(axis=0)          # all of them together add up to white


def filmic(x: np.ndarray) -> np.ndarray:
    """ACES-like curve: soft toe, long shoulder, 0..1 out."""
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


class Chaos(Scene):
    TITLE, DAY = "chaos  ·  3,000 butterflies, one starting point", 7
    LINES = ("they began closer than a pixel",
             "tiny choices, very different skies",
             "same rules, never the same path",
             "and still, all of it is light")
    BACKGROUND = (5, 6, 9)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        w, h = self.size
        self.camera = Camera((w / 2, h * (0.49 if portrait else 0.5)),
                             (1640 if portrait else 1000) * self.k, 100.0)
        self.paths = self._integrate()
        # how far the swarm has spread at every sample: drives trail length and exposure
        centre = self.paths.mean(axis=1, keepdims=True)
        self.spread = np.linalg.norm(self.paths - centre, axis=2).mean(axis=1)
        self.colors = spectrum(np.linspace(0.0, 1.0, COUNT)).astype(np.float32)
        # the film: compress highlights (power 0.6) then a filmic shoulder, as 8-bit
        v = np.linspace(0.0, LUT_RANGE, LUT_SIZE)
        self.lut = (filmic(v ** 0.6 * 0.8) * 255 + 0.5).astype(np.uint8)
        self.backdrop = self._backdrop()
        self.film = (round(w * FILM), round(h * FILM))

    # ------------------------------------------------------------ precompute
    def _integrate(self) -> np.ndarray:
        """All trajectories, shape (samples, COUNT, 3), in world space (y is up)."""
        p = np.array([[1.0, 1.0, 1.0]])
        for _ in range(3000):              # settle onto the attractor first
            p = rk4(p, 0.01)
        # the cluster: a tiny line segment, ordered so neighbours share a colour
        offset = np.linspace(-0.5, 0.5, COUNT)[:, None] * np.array([1.0, 0.6, -0.3])
        p = p + CLUSTER * offset
        samples = int(math.ceil(REEL_SECONDS * SPEED / STEP)) + 3
        paths = np.empty((samples, COUNT, 3), np.float32)
        for i in range(samples):
            # Lorenz (x, y, z) -> world (x, z up, y as depth), centred on the wings
            paths[i] = p[:, [0, 2, 1]] - np.array([0.0, 25.0, 0.0])
            for _ in range(SUBSTEPS):
                p = rk4(p, STEP / SUBSTEPS)
        return paths

    def _backdrop(self) -> pygame.Surface:
        """Dark studio: a soft gradient wall with a faint glow behind the subject."""
        w, h = self.size
        y, x = np.mgrid[0:h // 4, 0:w // 4] / np.array([h / 4, w / 4])[:, None, None]
        glow = np.exp(-((x - 0.5) ** 2 * 3.5 + (y - 0.47) ** 2 * 5))
        floor = smoothstep(0.7, 1.0, y) * 0.35
        rgb = (0.55 + 0.45 * glow + floor)[..., None] * np.array(self.BACKGROUND, float)
        return to_surface(rgb, self.size)

    # ------------------------------------------------------------ rendering
    def _window(self, seconds: float):
        """The lit part of the paths: (samples, particles, 3), ages 0..1, stride, scatter."""
        head = seconds * SPEED / STEP
        # 0 while they move as one thread, 1 once they cover the whole attractor
        scatter = float(smoothstep(-0.6, 1.1, math.log10(self.spread[int(head)] + 1e-9)))
        trail = LONG_TRAIL * (SHORT_TRAIL / LONG_TRAIL) ** scatter   # eases geometrically
        # draw only as many threads as can be told apart; power-of-two strides are nested,
        # so when the stride halves the old threads stay and new ones appear in between
        wanted = COUNT / max(1.0, self.spread[int(head)] * THREADS_PER_UNIT)
        stride = int(np.clip(2 ** math.floor(math.log2(max(wanted, 1.0))), MIN_STRIDE, MAX_STRIDE))
        i0, i1 = int(max(0.0, head - trail / STEP)), int(head)
        pts = self.paths[i0:i1 + 1, ::stride]
        f = np.float32(head - i1)           # the head sits between two samples
        tip = self.paths[i1, ::stride] + (self.paths[i1 + 1, ::stride] - self.paths[i1, ::stride]) * f
        pts = np.concatenate([pts, tip[None]], axis=0)
        index = np.append(np.arange(i0, i1 + 1, dtype=np.float32), head)
        age = np.clip((head - index) * STEP / trail, 0.0, 1.0).astype(np.float32)
        return pts, age, stride, scatter

    def _strokes(self, pts, age, gap: float):
        """Project the trails and cut every segment into pieces `gap` px long: x, y, brightness, id."""
        cam = self.camera
        p = (pts - cam.target.astype(np.float32)) @ cam.rot.T.astype(np.float32)
        depth = p[..., 2] + np.float32(cam.distance)
        scale = np.float32(cam.focal) / depth
        sx = (cam.center[0] + p[..., 0] * scale) * np.float32(FILM)   # film pixels
        sy = (cam.center[1] - p[..., 1] * scale) * np.float32(FILM)
        # brightest at the head, fading along the tail; nearer is brighter
        lum = (1.0 - age[:, None]) ** 1.6 * (100.0 / depth) ** 1.5 * np.float32(gap)
        lum[-1] *= 3.0                                      # a bright spark at the head
        dx, dy, dl = sx[1:] - sx[:-1], sy[1:] - sy[:-1], lum[1:] - lum[:-1]
        n = np.clip(np.ceil(np.hypot(dx, dy) / gap), 1, 200).astype(np.int32).ravel()
        seg = np.repeat(np.arange(n.size, dtype=np.int32), n)   # segment of every piece
        f = np.arange(seg.size, dtype=np.float32)
        f -= np.repeat((np.cumsum(n) - n).astype(np.float32), n)
        f /= n[seg]
        x = sx[:-1].ravel()[seg] + dx.ravel()[seg] * f
        y = sy[:-1].ravel()[seg] + dy.ravel()[seg] * f
        b = lum[:-1].ravel()[seg] + dl.ravel()[seg] * f
        return x, y, b, seg % pts.shape[1]

    def _expose(self, x, y, b, pid, colors) -> np.ndarray:
        """Long exposure: add every piece of light into an (h, w, 3) float buffer."""
        w, h = self.film
        ix, iy = x.astype(np.int32), y.astype(np.int32)
        cell = iy * w + ix
        ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
        if not ok.all():
            cell, b, pid = cell[ok], b[ok], pid[ok]
        rgb = colors[pid] * b[:, None]
        hdr = np.empty((h, w, 3), np.float32)
        for c in range(3):
            hdr[..., c].flat = np.bincount(cell, weights=rgb[:, c], minlength=h * w)
        # soften the strokes a touch, so they read as light rather than pixels
        soft = hdr * 0.5
        soft[1:] += hdr[:-1] * 0.125
        soft[:-1] += hdr[1:] * 0.125
        soft[:, 1:] += hdr[:, :-1] * 0.125
        soft[:, :-1] += hdr[:, 1:] * 0.125
        return soft

    def _bloom(self, light: pygame.Surface) -> pygame.Surface:
        """Two soft halos (tight and wide) from downscaled copies of the light."""
        w, h = self.size
        tight = pygame.transform.smoothscale(light, (w // 6, h // 6))
        wide = pygame.transform.smoothscale(pygame.transform.smoothscale(tight, (w // 24, h // 24)),
                                            (w // 48, h // 48))
        tight.fill((90, 90, 90), special_flags=pygame.BLEND_RGB_MULT)
        wide.fill((170, 170, 170), special_flags=pygame.BLEND_RGB_MULT)
        halo = pygame.transform.smoothscale(tight, self.size)
        halo.blit(pygame.transform.smoothscale(wide, self.size), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        return halo

    def draw(self, seconds: float) -> pygame.Surface:
        w, h = self.size
        _, intro = self.timing(seconds)
        # a slow orbit that never loses the butterfly view, rising a little
        drift = float(smoothstep(0.0, REEL_SECONDS, seconds))
        self.camera.set(-0.45 + 0.4 * drift, 0.05 + 0.12 * drift)

        pts, age, stride, scatter = self._window(max(seconds, 0.05))
        # once the swarm fills the wings, coarser dots are enough (they overlap anyway)
        x, y, b, pid = self._strokes(pts, age, 0.8 + 0.7 * scatter)
        hdr = self._expose(x, y, b, pid, self.colors[::stride] * stride)

        # exposure: the united bundle burns white; the scattered swarm keeps its colours
        exposure = (0.16 + (0.011 - 0.16) * scatter) * (0.3 + 0.7 * intro)
        hdr *= exposure * (LUT_SIZE - 1) / LUT_RANGE
        np.minimum(hdr, LUT_SIZE - 1, out=hdr)
        image = self.lut[hdr.astype(np.uint16)]
        light = pygame.image.frombuffer(image.tobytes(), self.film, "RGB")
        light = pygame.transform.smoothscale(light, self.size)

        self.canvas.blit(self.backdrop, (0, 0))
        self.canvas.blit(self._bloom(light), (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.canvas.blit(light, (0, 0), special_flags=pygame.BLEND_RGB_ADD)
        self.draw_vignette(0.5)

        spread = float(self.spread[min(int(seconds * SPEED / STEP), len(self.spread) - 1)])
        self.draw_text(seconds, hud=[f"spread {spread:8.4f}", f"t {seconds * SPEED:7.2f}"])
        return self.canvas


if __name__ == "__main__":
    run(Chaos, "day07_chaos", "Chaos, made of light: 3,000 Lorenz trajectories diverging from one point")
