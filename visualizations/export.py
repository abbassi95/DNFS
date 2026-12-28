"""Writing of figures (PNG, SVG, PDF) and animations (MP4, GIF)."""

import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt

from . import style

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
PNG_DPI = 300


def save_figure(fig, name, output=None, dpi=PNG_DPI):
    """Write ``name`` as PNG and, in the subfolder vector, as SVG and PDF."""
    output = Path(output or FIGURES)
    vector = output / "vector"
    vector.mkdir(parents=True, exist_ok=True)
    paths = [output / f"{name}.png", vector / f"{name}.svg", vector / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=dpi, pil_kwargs={"optimize": True})
    fig.savefig(paths[1], metadata={"Date": None})
    fig.savefig(paths[2], metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    return paths


def ffmpeg(*args):
    """Run the ffmpeg binary that comes with imageio-ffmpeg."""
    import imageio_ffmpeg
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *map(str, args)]
    subprocess.run(command, check=True)


_scene = None


def _start_worker(factory):
    global _scene
    style.apply()
    _scene = factory()


def _render_frame(job):
    index, time, folder, dpi = job
    fig = _scene.draw(time)
    fig.savefig(Path(folder) / f"{index:05d}.png", dpi=dpi, pil_kwargs={"compress_level": 1})
    plt.close(fig)


def render(factory, name, output=None, fps=60, gif_fps=20, gif_width=1100, width=1920,
           mp4=True, workers=8, colors=128):
    """Render a scene to GIF and MP4.

    ``factory`` returns an object with ``duration`` (seconds), ``size`` (inches) and
    ``draw(time)``, which returns the figure at that time. Frames are drawn at ``width`` pixels
    in parallel processes; the GIF is scaled down from them with one palette for all frames.
    A GIF stores the time of a frame in hundredths of a second, so other rates than 10, 20, 25
    or 50 frames per second would give frames of unequal length.
    """
    if 100 % gif_fps or (mp4 and fps % gif_fps):
        raise ValueError(f"{gif_fps} frames per second in the GIF do not fit 1/100 s or {fps}")
    output = Path(output or FIGURES)
    output.mkdir(parents=True, exist_ok=True)
    scene = factory()
    dpi = width / scene.size[0]
    if not mp4:
        fps = gif_fps  # draw no frames that the GIF does not use
    n = round(scene.duration * fps)
    paths = []
    with tempfile.TemporaryDirectory() as folder:
        jobs = [(k, k / fps, folder, dpi) for k in range(n)]
        with ProcessPoolExecutor(workers, initializer=_start_worker,
                                 initargs=(factory,)) as pool:
            list(pool.map(_render_frame, jobs, chunksize=4))
        frames = ["-framerate", fps, "-i", f"{folder}/%05d.png"]
        if mp4:
            path = output / f"{name}.mp4"
            ffmpeg(*frames, "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white", "-c:v",
                   "libx264", "-preset", "slow", "-crf", 18, "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", path)
            paths.append(path)
        path = output / f"{name}.gif"
        scale = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
        ffmpeg(*frames, "-filter_complex",
               f"{scale},split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle", "-loop", 0, path)
        paths.append(path)
    return paths
