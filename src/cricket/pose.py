"""Person boxes + body keypoints (COCO-17 order) and striker selection.

Backends:
  * "yolo"      - Ultralytics YOLO-pose: every person, boxes + 17 keypoints in one pass
                  (recommended: multi-person, fast, no extra model).
  * "mediapipe" - YOLO person boxes, then MediaPipe PoseLandmarker on the striker crop
                  (MediaPipe itself is single-person, so it needs the crop).
"""
from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import numpy as np

KP = {"l_sh": 5, "r_sh": 6, "l_el": 7, "r_el": 8, "l_wr": 9, "r_wr": 10, "l_hip": 11,
      "r_hip": 12, "l_kn": 13, "r_kn": 14, "l_an": 15, "r_an": 16}
SKELETON = [(5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10),
            (11, 13), (13, 15), (12, 14), (14, 16)]
# MediaPipe 33-landmark index for each COCO-17 keypoint
MP_TO_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
MP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_full/float16/latest/pose_landmarker_full.task")


@dataclass
class Person:
    box: np.ndarray          # x0, y0, x1, y1
    conf: float
    kpts: np.ndarray | None  # [17, 3] x, y, visibility

    @property
    def feet(self):
        return (self.box[0] + self.box[2]) / 2, self.box[3]

    @property
    def height(self):
        return self.box[3] - self.box[1]


class YoloPose:
    def __init__(self, weights="yolo11n-pose.pt", imgsz=960, device=None):
        from ultralytics import YOLO
        self.model, self.imgsz, self.device = YOLO(weights), imgsz, device

    def __call__(self, frame) -> list[Person]:
        r = self.model.predict(frame, imgsz=self.imgsz, conf=0.25, classes=[0],
                               verbose=False, device=self.device)[0]
        if r.keypoints is None:
            return []
        kp = r.keypoints.data.cpu().numpy()
        return [Person(b, float(c), k) for b, c, k in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), kp)]


class MediaPipePose:
    """YOLO finds people; MediaPipe refines the pose of one chosen person."""

    def __init__(self, model_path="weights/pose_landmarker_full.task",
                 det_weights="yolo11n.pt", device=None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        from ultralytics import YOLO
        if not os.path.exists(model_path):
            os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
            print(f"downloading MediaPipe pose model -> {model_path}")
            urllib.request.urlretrieve(MP_MODEL_URL, model_path)
        self.mp = mp
        self.det = YOLO(det_weights)
        self.device = device
        self.lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_poses=1))

    def __call__(self, frame) -> list[Person]:
        r = self.det.predict(frame, imgsz=960, conf=0.25, classes=[0], verbose=False,
                             device=self.device)[0]
        return [Person(b, float(c), None) for b, c in
                zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]

    def refine(self, frame, person: Person) -> Person:
        import cv2
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = person.box
        pw, ph = (x1 - x0) * 0.25, (y1 - y0) * 0.15
        X0, Y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
        X1, Y1 = int(min(W, x1 + pw)), int(min(H, y1 + ph))
        crop = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB)
        if crop.size == 0:
            return person
        res = self.lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                           data=np.ascontiguousarray(crop)))
        if not res.pose_landmarks:
            return person
        lms = res.pose_landmarks[0]
        k = np.array([[X0 + lms[i].x * (X1 - X0), Y0 + lms[i].y * (Y1 - Y0),
                       getattr(lms[i], "visibility", 1.0) or 1.0] for i in MP_TO_COCO], np.float32)
        return Person(person.box, person.conf, k)


def build_pose(kind: str, device=None):
    if kind == "yolo":
        return YoloPose(device=device)
    if kind == "mediapipe":
        return MediaPipePose(device=device)
    if kind == "none":
        return None
    raise ValueError(kind)


def pick_striker(people: list[Person], pitch) -> Person | None:
    """End-on view: the striker stands on the far (upper) part of the pitch.
    Among people whose feet are on/near the pitch in its upper 45 %, take the
    tallest box (the wicketkeeper is further away, so smaller)."""
    if pitch is None or not people:
        return None
    span = pitch.y_bottom - pitch.y_top
    best = None
    for p in people:
        fx, fy = p.feet
        if not (pitch.y_top - 0.1 * span <= fy <= pitch.y_top + 0.45 * span):
            continue
        l, r = pitch.edges_at(fy)
        margin = 0.6 * (r - l)
        if l - margin <= fx <= r + margin and (best is None or p.height > best.height):
            best = p
    return best
