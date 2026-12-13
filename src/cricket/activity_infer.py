"""Run the activity model over a whole video: live (causal) predictions,
smoothing, event segments and a clip-level verdict."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .activity_data import to_window
from .activity_model import load_checkpoint
from .backbones import FrameEncoder, pick_device
from .video import VideoMeta, sample_frames


@dataclass
class ActivityResult:
    classes: list[str]
    meta: VideoMeta
    step_frames: np.ndarray            # source frame index of each feature step
    probs_live: np.ndarray             # [S, C] causal-window probabilities
    probs_smooth: np.ndarray           # [S, C] EMA-smoothed
    clip_probs: np.ndarray             # [C] whole-video prediction
    events: list[dict] = field(default_factory=list)
    step_event: list = field(default_factory=list)  # per step: (label, conf) or None

    def step_for_frame(self, frame_idx: int) -> int:
        return max(0, int(np.searchsorted(self.step_frames, frame_idx, side="right")) - 1)

    @property
    def verdict(self) -> tuple[str, float]:
        i = int(self.clip_probs.argmax())
        return self.classes[i], float(self.clip_probs[i])


class ActivityPredictor:
    def __init__(self, checkpoint: str, device: str = "auto", pretrained: bool = True):
        self.device = pick_device(device)
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        f = self.meta["features"]
        self.encoder = FrameEncoder(f["backbone"], f["crops"], device,
                                    pretrained=pretrained and f.get("pretrained", True))
        self.fps = f["fps"]
        self.classes = self.meta["classes"]
        self.max_len = self.meta["max_len"]
        self.fixed_steps = self.meta.get("fixed_steps", 0)

    @torch.no_grad()
    def _probs(self, windows: list[np.ndarray]) -> np.ndarray:
        out = []
        for i in range(0, len(windows), 128):
            xs, ms = zip(*(to_window(w, self.max_len, self.fixed_steps) for w in windows[i:i + 128]))
            logits = self.model(torch.stack(xs).to(self.device), torch.stack(ms).to(self.device))
            out.append(torch.softmax(logits, -1).cpu().numpy())
        return np.concatenate(out)

    def run(self, video: str, mode: str = "clip", ema: float = 0.35,
            on_thr: float = 0.6, off_thr: float = 0.4, min_event_s: float = 0.6,
            window_s: float | None = None, fuse_clip=None) -> ActivityResult:
        """fuse_clip: optional function(video_path, tcn_clip_probs) -> fused clip probs
        (used by the TCN + 3D CNN ensemble for the clip-level verdict)."""
        frames, idxs, meta = sample_frames(video, self.fps)
        feats = self.encoder.encode(frames)
        S = len(feats)
        # Causal windows: at step t the model sees only the last `window_s` seconds.
        # Stream mode defaults to ~one delivery (6 s) so a past event does not
        # leak into the next ball; clip mode uses the full training window.
        if window_s is None:
            window_s = 6.0 if mode == "stream" else self.max_len / self.fps
        W = max(2, min(self.max_len, int(round(window_s * self.fps))))
        min_steps = max(2, int(2 * self.fps))
        wins = [feats[max(0, t - W + 1): t + 1] if t + 1 >= min_steps
                else feats[: min_steps] for t in range(S)]
        live = self._probs(wins)
        smooth = np.zeros_like(live)
        for t in range(S):
            smooth[t] = live[t] if t == 0 else ema * live[t] + (1 - ema) * smooth[t - 1]
        clip_probs = self._probs([feats])[0]
        if fuse_clip is not None:
            clip_probs = fuse_clip(video, clip_probs)
        res = ActivityResult(self.classes, meta, np.asarray(idxs), live, smooth, clip_probs)
        normal = self.classes.index("normal")
        step_s = 1.0 / self.fps
        step_event: list = [None] * S

        if mode == "clip":
            # Trimmed delivery: one outcome per clip (the clip-level verdict).
            # The overlay switches on once the live score for it becomes convincing.
            lab, conf = res.verdict
            if lab != "normal":
                c = self.classes.index(lab)
                hits = np.where(smooth[:, c] >= off_thr)[0]
                start = int(hits[0]) if len(hits) else max(0, S - int(2 * self.fps))
                for t in range(start, S):
                    step_event[t] = (lab, conf)
                res.events.append({"label": lab, "confidence": round(conf, 4),
                                   "start_s": round(start * step_s, 2),
                                   "end_s": round(meta.duration, 2),
                                   "start_frame": int(idxs[start]), "end_frame": meta.n_frames - 1})
        else:
            # Untrimmed footage: hysteresis on the smoothed non-normal scores.
            cur, seg = None, []
            def close():
                if cur and len(seg) * step_s >= min_event_s:
                    c = self.classes.index(cur)
                    conf = float(smooth[seg, c].max())
                    for t in seg:
                        step_event[t] = (cur, conf)
                    res.events.append({"label": cur, "confidence": round(conf, 4),
                                       "start_s": round(seg[0] * step_s, 2),
                                       "end_s": round((seg[-1] + 1) * step_s, 2),
                                       "start_frame": int(idxs[seg[0]]),
                                       "end_frame": int(idxs[seg[-1]])})
            for t in range(S):
                p = smooth[t].copy()
                p[normal] = -1
                c = int(p.argmax())
                lab = self.classes[c]
                keep = cur == lab and p[c] >= off_thr
                start = p[c] >= on_thr
                if keep:
                    seg.append(t)
                elif start:
                    close()
                    cur, seg = lab, [t]
                else:
                    close()
                    cur, seg = None, []
            close()
        res.step_event = step_event
        return res
