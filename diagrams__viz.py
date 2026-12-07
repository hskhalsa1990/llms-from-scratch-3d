"""Unified command line for the rotating 3D diagram galleries.

    python viz.py list
    python viz.py render --gallery chart_types --only pie3d --frames 36
    python viz.py render --jobs 4            # every gallery, 4 worker processes
    python viz.py render --format mp4        # needs ffmpeg; plays in any phone gallery (4 loops per clip)
    python viz.py optimize gifs --max-kb 700 # shrink heavy GIFs in place (fewer colours, then every 2nd frame)
    python viz.py check                      # fast smoke test: every builder renders 1 frame

Galleries are registered in GALLERIES below; adding a new gallery module means adding one entry.
Upstream code (c) Sebastian Raschka, Apache 2.0.
"""

import argparse
import importlib
import io
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("viz")


@dataclass(frozen=True)
class Gallery:
    module: str          # python module that defines the builders
    attr: str            # list of builder functions inside that module
    prefix_len: int      # characters stripped from a builder name to get its slug (e.g. "c_")
    theme_offset: int    # keeps themes varied across galleries
    frames: int          # default number of frames per GIF
    out_dir: str         # default output folder (relative to this file)


GALLERIES = {
    "rotating": Gallery("generate_rotating_diagrams", "DIAGRAMS", 4, 0, 36, "gifs"),
    "cinematic": Gallery("generate_cinematic_gallery", "CHARTS", 2, 0, 24, "cinematic"),
    "mesh_contour": Gallery("generate_mesh_contour_gallery", "CHARTS", 2, 3, 24, "mesh_contour"),
    "chart_types": Gallery("generate_chart_types_gallery", "CHARTS", 2, 0, 24, "chart_types"),
    "graphs": Gallery("generate_graph_gallery", "CHARTS", 2, 2, 24, "graphs"),
    "flowcharts": Gallery("generate_flowchart_gallery", "CHARTS", 2, 5, 24, "flowcharts"),
}


@dataclass(frozen=True)
class Job:
    gallery: str
    index: int
    slug: str
    theme: str
    frames: int
    path: str
    fmt: str = "gif"   # gif | mp4 | both


def _load(gallery):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return importlib.import_module(GALLERIES[gallery].module)


def plan(names, only=None, frames=None, theme=None, out=None, fmt="gif"):
    """Return the list of render jobs. Pure function (no rendering), so it is cheap to test."""
    jobs = []
    for name in names:
        g, mod = GALLERIES[name], _load(name)
        builders = getattr(mod, g.attr)
        themes = list(mod.THEME_ORDER)
        if theme and theme not in themes:
            raise ValueError(f"theme {theme!r} is not available for {name!r}; choose from {themes}")
        folder = Path(out) / name if out else Path(__file__).resolve().parent / g.out_dir
        for i, b in enumerate(builders):
            slug = b.__name__[g.prefix_len:]
            if only and not any(o in slug for o in only):
                continue
            jobs.append(Job(name, i, slug, theme or themes[(i + g.theme_offset) % len(themes)],
                            frames or g.frames, str(folder / f"{i + 1:02d}_{slug}.gif"), fmt))
    return jobs


def run_job(job):
    """Render one GIF. Top-level function so it can run in a worker process."""
    mod = _load(job.gallery)
    builder = getattr(mod, GALLERIES[job.gallery].attr)[job.index]
    Path(job.path).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    mod.render_gif(builder, job.theme, job.path, job.frames)
    if job.fmt in ("mp4", "both"):
        gif_to_mp4(job.path)
        if job.fmt == "mp4":
            Path(job.path).unlink()
            return job.path[:-4] + ".mp4", Path(job.path[:-4] + ".mp4").stat().st_size, time.perf_counter() - t0
    return job.path, Path(job.path).stat().st_size, time.perf_counter() - t0


def gif_to_mp4(gif, loops=4):
    """Convert a GIF to a looping-friendly H.264 mp4 (the clip is repeated `loops` times). Requires ffmpeg."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found on PATH; install it or use --format gif")
    out = str(gif)[:-4] + ".mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", str(loops - 1), "-i", str(gif),
                    "-movflags", "+faststart", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "23",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", out], check=True)
    return out


def optimize_gif(path, colors=64, max_kb=None):
    """Re-encode a GIF in place with fewer colours; if still above max_kb, also keep every 2nd frame.
    The file is only replaced when the result is smaller. Returns (kb_before, kb_after)."""
    from PIL import Image
    path = Path(path)
    before = path.stat().st_size
    with Image.open(path) as im:
        duration = im.info.get("duration", 90)
        frames = []
        for i in range(im.n_frames):
            im.seek(i)
            frames.append(im.convert("RGB"))

    def encode(fr, dur):
        q = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in fr]
        buf = io.BytesIO()
        q[0].save(buf, format="GIF", save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
        return buf.getvalue()

    data = encode(frames, duration)
    if max_kb and len(data) > max_kb * 1024 and len(frames) >= 12:
        data = encode(frames[::2], duration * 2)
    if len(data) < before:
        path.write_bytes(data)
        return before // 1024, len(data) // 1024
    return before // 1024, before // 1024


def render(jobs, workers=1):
    failed = []
    if workers <= 1:
        results = ((j, run_safely(j)) for j in jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        futures = {pool.submit(run_job, j): j for j in jobs}
        results = ((futures[f], f.exception() or f.result()) for f in as_completed(futures))
    for job, res in results:
        if isinstance(res, Exception):
            log.error("FAILED %s: %s", job.path, res)
            failed.append(job)
        else:
            log.info("wrote %s (%d KB, %s, %.1fs)", res[0], res[1] // 1024, job.theme, res[2])
    return failed


def run_safely(job):
    try:
        return run_job(job)
    except Exception as exc:  # report and keep rendering the rest
        return exc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list galleries and charts")
    op = sub.add_parser("optimize", help="shrink GIFs in place")
    op.add_argument("paths", nargs="+", help="GIF files or folders")
    op.add_argument("--colors", type=int, default=64)
    op.add_argument("--max-kb", type=int, help="if a GIF is still bigger after colour reduction, also drop every 2nd frame")
    for cmd, helptext in (("render", "render GIFs"), ("check", "render 1 frame of every chart into a temp dir")):
        p = sub.add_parser(cmd, help=helptext)
        p.add_argument("--gallery", "-g", action="append", choices=sorted(GALLERIES), help="repeatable; default: all")
        p.add_argument("--only", "-o", action="append", help="substring of a chart name; repeatable")
        p.add_argument("--theme", "-t", help="force one theme for every chart")
        p.add_argument("--jobs", "-j", type=int, default=1, help="parallel worker processes")
        if cmd == "render":
            p.add_argument("--frames", "-f", type=int, help="frames per GIF (default depends on gallery)")
            p.add_argument("--out", help="output root; one sub-folder per gallery (default: in-place)")
            p.add_argument("--format", choices=["gif", "mp4", "both"], default="gif", help="mp4 needs ffmpeg")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.cmd == "optimize":
        files = [f for p in map(Path, args.paths) for f in ([p] if p.is_file() else sorted(p.rglob("*.gif")))]
        saved = 0
        for f in files:
            a, b = optimize_gif(f, args.colors, args.max_kb)
            saved += a - b
            log.info("%s: %d KB -> %d KB", f, a, b)
        log.info("optimized %d files, saved %d KB", len(files), saved)
        return 0
    names = args.gallery if getattr(args, "gallery", None) else list(GALLERIES)

    if args.cmd == "list":
        for j in plan(names):
            print(f"{j.gallery:13s} {j.index + 1:02d} {j.slug:28s} {j.theme}")
        return 0

    if args.cmd == "check":
        with tempfile.TemporaryDirectory() as tmp:
            jobs = plan(names, args.only, frames=1, theme=args.theme, out=tmp)
            failed = render(jobs, args.jobs)
        log.info("checked %d charts, %d failed", len(jobs), len(failed))
        return 1 if failed else 0

    jobs = plan(names, args.only, args.frames, args.theme, args.out, args.format)
    if not jobs:
        log.error("no chart matches --only %s", args.only)
        return 2
    failed = render(jobs, args.jobs)
    log.info("done: %d rendered, %d failed", len(jobs) - len(failed), len(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
