"""Day 27 - a puzzle, undone and done again.

A Rubik's cube floats in a dark studio. It is scrambled with twenty quick face turns, rests
for a breath, then solves itself by walking the very same turns backwards - every move undone
by its inverse, last one first - until all six faces are whole again.

How it works:
  * the cube is 27 cubies, each with an integer position and a 3x3 orientation matrix; a face
    turn rotates every cubie in one layer by a quarter turn about one axis;
  * the state at any moment is rebuilt from the solved cube by replaying the finished moves,
    and the move in progress is drawn as a partial (eased) rotation - frames are independent;
  * each cubie is a black plastic block with inset coloured stickers; visible faces are
    projected through an orbiting camera, sorted back to front and shaded (Lambert + specular).

    python day27_cube_puzzle.py              # 9:16 reel with the code panel (2K, 60 fps)
    python day27_cube_puzzle.py --landscape  # 16:9 scene only
    python day27_cube_puzzle.py --export ... # record the video and exit
"""
from __future__ import annotations

import math
import random

import numpy as np
import pygame

from daily_common import TAU, Camera, Scene, normalize, run, smoothstep, to_surface

# ---------------------------------------------------------------- the puzzle
MOVES = 20              # scramble length
SEED = 27
SCRAMBLE_START = 2.0    # seconds
SCRAMBLE_STEP = 0.30    # seconds per scramble turn
REST = 1.2              # pause between scramble and solve
SOLVE_STEP = 0.52       # seconds per solving turn
HALF = 0.47             # half size of a cubie (gaps between them)
STICKER = 0.40          # half size of a sticker
LIFT = 0.004            # stickers sit just above the plastic
FACES = {"R": (0, 1), "L": (0, -1), "U": (1, 1), "D": (1, -1), "B": (2, 1), "F": (2, -1)}
COLORS = {(0, 1): (220, 40, 46), (0, -1): (255, 132, 20), (1, 1): (244, 244, 238),
          (1, -1): (255, 214, 0), (2, 1): (20, 90, 220), (2, -1): (14, 170, 80)}
PLASTIC = (14, 14, 18)
LIGHT = normalize(np.array([-0.45, 0.8, -0.6]))


def quarter(axis: int, angle: float) -> np.ndarray:
    """Rotation matrix about a coordinate axis."""
    c, s = math.cos(angle), math.sin(angle)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    m = np.eye(3)
    m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
    return m


def scramble() -> list[tuple[str, int]]:
    """Random face turns (name, +1 / -1), never the same face twice in a row."""
    rng, moves, last = random.Random(SEED), [], ""
    while len(moves) < MOVES:
        face = rng.choice([f for f in FACES if f != last])
        moves.append((face, rng.choice((1, -1))))
        last = face
    return moves


def label(face: str, turn: int) -> str:
    return face + ("" if turn > 0 else "'")


class CubePuzzle(Scene):
    TITLE, DAY = "a puzzle  ·  scrambled, then solved backwards", 27
    LINES = ("twenty turns to make a mess",
             "every move has an undo",
             "walk it back, one turn at a time",
             "and everything falls into place")
    BACKGROUND = (10, 10, 16)

    def __init__(self, width: int, height: int, portrait: bool = False):
        super().__init__(width, height, portrait)
        w, h = self.size
        self.camera = Camera((w / 2, h * (0.45 if portrait else 0.5)), (1500 if portrait else 1050) * self.k, 9.0)
        mess = scramble()
        self.moves = mess + [(f, -t) for f, t in reversed(mess)]
        self.starts = [SCRAMBLE_START + i * SCRAMBLE_STEP for i in range(MOVES)]
        solve0 = SCRAMBLE_START + MOVES * SCRAMBLE_STEP + REST
        self.starts += [solve0 + i * SOLVE_STEP for i in range(MOVES)]
        self.steps = [SCRAMBLE_STEP] * MOVES + [SOLVE_STEP] * MOVES
        self.solved_at = solve0 + MOVES * SOLVE_STEP
        self.home = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float)
        self.backdrop = self._backdrop()
        # the 6 local faces of a cubie: normal, and the two in-plane axes
        self.local = []
        for axis in range(3):
            for sign in (1, -1):
                n = np.zeros(3)
                n[axis] = sign
                u, v = np.zeros(3), np.zeros(3)
                u[(axis + 1) % 3], v[(axis + 2) % 3] = 1, 1
                self.local.append((axis, sign, n, u, v))

    def _backdrop(self) -> pygame.Surface:
        w, h = self.size
        y, x = np.mgrid[0:h // 4, 0:w // 4] / np.array([h / 4, w / 4])[:, None, None]
        cy = self.camera.center[1] / h
        glow = np.exp(-((x - 0.5) ** 2 * 4 + (y - cy) ** 2 * 6))
        shadow = 1 - 0.6 * np.exp(-((x - 0.5) ** 2 * 30 + (y - cy - 0.2) ** 2 * 900))
        rgb = (0.6 + 1.6 * glow)[..., None] * np.array(self.BACKGROUND, float) * shadow[..., None]
        rgb += np.array([30, 14, 40]) * np.exp(-((x - 0.5) ** 2 * 3 + (y - 1.0) ** 2 * 6))[..., None]
        return to_surface(rgb, self.size)

    # ------------------------------------------------------------ state
    def state(self, seconds: float):
        """Cubie positions, orientations, and the turn in progress (axis, layer, angle) or None."""
        pos, rot = self.home.copy(), np.repeat(np.eye(3)[None], 27, 0)
        active, index = None, -1
        for i, (face, turn) in enumerate(self.moves):
            axis, layer = FACES[face]
            # a clockwise turn, seen from outside the face
            angle = -layer * turn * TAU / 4
            f = (seconds - self.starts[i]) / self.steps[i]
            if f <= 0:
                break
            index = i
            if f < 1:
                active = (axis, layer, angle * float(smoothstep(0.0, 1.0, f)))
                break
            q = np.round(quarter(axis, angle))
            sel = np.round(pos[:, axis]) == layer
            pos[sel] = np.round(pos[sel] @ q.T)
            rot[sel] = q @ rot[sel]
        return pos, rot, active, index

    # ------------------------------------------------------------ rendering
    def _polys(self, pos, rot, active):
        """Every visible quad: (depth, points, colour, normal)."""
        cam = self.camera
        out = []
        for c in range(27):
            r, p = rot[c], pos[c]
            if active and round(p[active[0]]) == active[1]:
                q = quarter(active[0], active[2])
                r, p = q @ r, q @ p
            centre_depth = cam.project(p)[2]
            for axis, sign, n, u, v in self.local:
                normal = r @ n
                centre = p + normal * HALF
                if (cam.eye - centre) @ normal <= 0:
                    continue
                uu, vv = r @ u, r @ v
                quads = [(HALF, centre, PLASTIC)]
                if round(self.home[c][axis]) == sign:
                    quads.append((STICKER, centre + normal * LIFT, COLORS[(axis, sign)]))
                for size, mid, color in quads:
                    corners = np.array([mid + size * (a * uu + b * vv) for a, b in
                                        ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    sx, sy, _ = cam.project(corners)
                    out.append((centre_depth, size == HALF, list(zip(sx, sy)), color, normal, mid))
        out.sort(key=lambda o: (-o[0], not o[1]))
        return out

    def _shade(self, color, normal, mid) -> tuple[int, int, int]:
        diffuse = max(float(normal @ LIGHT), 0.0)
        view = normalize(self.camera.eye - mid)
        spec = max(float(normal @ normalize(LIGHT + view)), 0.0) ** 40
        lit = np.asarray(color, float) * (0.32 + 0.68 * diffuse) + 255 * 0.35 * spec
        return tuple(int(v) for v in np.clip(lit, 0, 255))

    def draw(self, seconds: float) -> pygame.Surface:
        _, intro = self.timing(seconds)
        drift = seconds / 25.0
        celebrate = float(smoothstep(self.solved_at, self.solved_at + 2.0, seconds))
        self.camera.distance = 9.0 + 4.0 * (1 - float(smoothstep(0.0, 2.0, seconds)))
        self.camera.set(0.62 + 0.9 * drift + 2.2 * celebrate, 0.5 + 0.12 * math.sin(seconds * 0.6))

        pos, rot, active, index = self.state(seconds)
        self.canvas.blit(self.backdrop, (0, 0))
        for _, body, pts, color, normal, mid in self._polys(pos, rot, active):
            rgb = self._shade(color, normal, mid)
            pygame.draw.polygon(self.canvas, rgb, pts)
            if not body:
                pygame.draw.aalines(self.canvas, rgb, True, pts)
        self.draw_glow(int(40 + 60 * celebrate))
        self.draw_vignette(0.5)
        if intro < 1:
            self.canvas.fill((int(255 * intro),) * 3, special_flags=pygame.BLEND_RGB_MULT)

        if index < 0:
            status, move = "solved", "-"
        elif index < MOVES:
            status, move = "scrambling", label(*self.moves[index])
        elif seconds < self.solved_at:
            status, move = "solving", label(*self.moves[index])
        else:
            status, move = "solved", "-"
        done = max(0, index + 1 - MOVES) if seconds < self.solved_at else MOVES
        self.draw_text(seconds, hud=[status, f"move {move:>3}", f"undone {done:2d}/{MOVES}"])
        return self.canvas


if __name__ == "__main__":
    run(CubePuzzle, "day27_cube_puzzle", "A Rubik's cube scrambled with 20 turns, then solved by undoing them")
