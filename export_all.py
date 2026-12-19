"""Export reels one at a time, each one split across every CPU core, skipping reels already done.

    py export_all.py rose day01_galaxy ...       # scenes to export, in order (file names without .py)
    py export_all.py --all                       # every flower scene and every dayNN_*.py
    py export_all.py rose --jobs 6               # use 6 worker processes instead of all cores
    py export_all.py rose --cpu-encode           # libx264 instead of the default Intel Quick Sync (iGPU) encoder

How it works: the 1500 frames of a reel are cut into one chunk per core. Each worker process
builds the scene, renders its chunk to its own mp4, and the chunks are joined losslessly at the end
(ffmpeg concat, no re-encode). Scenes are deterministic in `seconds`, so chunks join seamlessly.
Logs: video/logs/<scene>.log and video/logs/summary.log. Done = video/<scene>_reel.mp4 at 1440x2560, 30 fps (60 fps reels also count).
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIDEO = HERE / "video"
LOGS = VIDEO / "logs"
CHUNKS = VIDEO / "chunks"
FLOWERS = ("blossom_tree", "lotus_pond", "rose", "sunflower", "tulip_field")
SIZE = (1440, 2560)
FPS = 30                       # export frame rate (the scenes are time-based, so any rate works)
ENCODE = ["-crf", "14", "-preset", "medium", "-tune", "animation", "-profile:v", "high",
          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
ENCODE_QSV = ["-global_quality", "16", "-look_ahead", "1", "-preset", "veryslow", "-profile:v", "high",
              "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]


def ffmpeg() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def is_done(name: str) -> bool:
    path = VIDEO / f"{name}_reel.mp4"
    if not path.exists():
        return False
    info = subprocess.run([ffmpeg(), "-i", str(path)], capture_output=True, text=True).stderr
    return ("1440x2560" in info and bool(re.search(r"\b(30|60) fps", info))
            and bool(re.search(r"Duration: 00:00:2[45]", info)))


def scene_class(module):
    """The scene class defined in a scene module (a Stage or Scene subclass)."""
    from love_common import Stage
    from daily_common import Scene
    found = [c for _, c in inspect.getmembers(module, inspect.isclass)
             if c.__module__ == module.__name__ and issubclass(c, (Stage, Scene))]
    if not found:
        raise RuntimeError(f"no scene class in {module.__name__}")
    return found[0]


def render_chunk(job) -> str:
    """Worker: render frames [start, stop) of one scene to a chunk mp4."""
    name, index, start, stop = job
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    sys.path.insert(0, str(HERE))
    import imageio.v2 as imageio
    import pygame
    import love_common as lc
    pygame.init()
    pygame.display.set_mode((1, 1), pygame.HIDDEN)
    module = importlib.import_module(name)
    reel = lc.CodeReel(scene_class(module), *SIZE, Path(module.__file__))
    path = CHUNKS / name / f"part_{index:02d}.mp4"
    if os.environ.get("EXPORT_ENCODER", "qsv") == "qsv":    # Intel iGPU Quick Sync: frees CPU cores for rendering
        writer = imageio.get_writer(str(path), fps=FPS, codec="h264_qsv", quality=None, pixelformat="nv12",
                                    macro_block_size=2, ffmpeg_params=ENCODE_QSV)
    else:
        writer = imageio.get_writer(str(path), fps=FPS, codec="libx264", quality=None, pixelformat="yuv420p",
                                    macro_block_size=2, ffmpeg_params=ENCODE)
    with open(LOGS / f"{name}.log", "a", encoding="utf-8") as log:
        for f in range(start, stop):
            canvas = reel.draw(f / FPS)
            writer.append_data(pygame.surfarray.array3d(canvas).swapaxes(0, 1).copy())
            if (f - start) % 30 == 0:
                log.write(f"chunk {index}: frame {f - start}/{stop - start}\n")
                log.flush()
    writer.close()
    pygame.quit()
    return str(path)


def export(name: str, jobs: int) -> str:
    if is_done(name):
        return f"{name}: already done"
    import love_common as lc
    total = round(lc.REEL_SECONDS * FPS)
    folder = CHUNKS / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*"):
        old.unlink()
    (LOGS / f"{name}.log").write_text(f"{time.strftime('%H:%M:%S')} start, {jobs} workers\n", encoding="utf-8")
    bounds = [round(total * i / jobs) for i in range(jobs + 1)]
    start = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        parts = list(pool.map(render_chunk, [(name, i, bounds[i], bounds[i + 1]) for i in range(jobs)]))
    listing = folder / "list.txt"
    listing.write_text("".join(f"file '{Path(p).as_posix()}'\n" for p in parts), encoding="utf-8")
    out = VIDEO / f"{name}_reel.mp4"
    subprocess.run([ffmpeg(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    try:                                             # OneDrive may briefly lock the chunk folder
        for p in folder.glob("*"):
            p.unlink()
        folder.rmdir()
    except OSError:
        pass
    ok = is_done(name)
    return f"{name}: {'ok' if ok else 'FAILED'} in {(time.time() - start) / 60:.1f} min"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--cpu-encode", action="store_true", help="encode with libx264 instead of Intel Quick Sync")
    args = parser.parse_args()
    if args.cpu_encode:
        os.environ["EXPORT_ENCODER"] = "x264"
    names = list(args.scenes)
    if args.all:
        names += [n for n in FLOWERS + tuple(sorted(p.stem for p in HERE.glob("day[0-9][0-9]_*.py")))
                  if n not in names]
    os.environ.setdefault("OMP_NUM_THREADS", "1")          # one core per worker, no oversubscription
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    LOGS.mkdir(parents=True, exist_ok=True)
    for name in names:
        try:
            line = export(name, max(1, args.jobs))
        except Exception as error:                       # keep the queue going
            line = f"{name}: FAILED ({error})"
        print(line, flush=True)
        with open(LOGS / "summary.log", "a", encoding="utf-8") as summary:
            summary.write(time.strftime("%Y-%m-%d %H:%M  ") + line + "\n")


if __name__ == "__main__":
    main()
