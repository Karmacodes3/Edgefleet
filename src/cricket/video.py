"""Video reading / writing helpers (OpenCV in, ffmpeg H.264 out)."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoMeta:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe(path: str) -> VideoMeta:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoMeta(path, float(fps), n, w, h)


def iter_frames(path: str) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (frame_index, BGR frame) for every frame."""
    cap = cv2.VideoCapture(path)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i, frame
        i += 1
    cap.release()


def sample_frames(path: str, target_fps: float) -> tuple[list[np.ndarray], list[int], VideoMeta]:
    """Read a video and keep frames at ~target_fps.

    Returns (RGB frames, source frame indices, meta). Sampling is by timestamp,
    so it works for any source frame rate.
    """
    meta = probe(path)
    step = meta.fps / target_fps
    frames, idxs = [], []
    next_t = 0.0
    for i, frame in iter_frames(path):
        if i + 1e-6 >= next_t:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            idxs.append(i)
            next_t += step
    return frames, idxs, meta


class H264Writer:
    """Pipe raw BGR frames into ffmpeg -> browser-playable H.264 MP4."""

    def __init__(self, path: str, width: int, height: int, fps: float, crf: int = 21):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found on PATH (needed to write MP4s)")
        cmd = ["ffmpeg", "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.6f}", "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.size = (width, height)

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed while writing video")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
