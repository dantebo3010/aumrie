# Copyright (c) OpenMMLab. All rights reserved.
# Modifications copyright the Darg Labs contributors. Licensed under the Apache License 2.0.
#
# Person detection, top-down pose estimation and PoseC3D/ST-GCN recognition,
# ported from pyskl's skeleton demo as adapted by the 2024 prototype. All
# OpenMMLab imports are lazy so the rest of aumrie works without mmcv.
"""Pose path backend (extra ``[interaction]``: pyskl + mmcv-full + mmdet + mmpose)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .tracking import pose_tracking

# Defaults from the 2024 demo. Config paths are relative to a pyskl checkout
# (pass ``pyskl_root``); checkpoints are OpenMMLab's public downloads.
PYSKL_COMMIT = "f2bf3a6b08e2e8dec744692d64efdb187fd6719a"
DEFAULTS = {
    "config": "configs/posec3d/slowonly_r50_ntu120_xsub/joint.py",
    "checkpoint": "https://download.openmmlab.com/mmaction/pyskl/ckpt/posec3d/"
    "slowonly_r50_ntu120_xsub/joint.pth",
    "det_config": "demo/faster_rcnn_r50_fpn_1x_coco-person.py",
    "det_checkpoint": "https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/"
    "faster_rcnn_r50_fpn_1x_coco-person/"
    "faster_rcnn_r50_fpn_1x_coco-person_20201216_175929-d022e227.pth",
    "pose_config": "demo/hrnet_w32_coco_256x192.py",
    "pose_checkpoint": "https://download.openmmlab.com/mmpose/top_down/hrnet/"
    "hrnet_w32_coco_256x192-c78dce93_20200708.pth",
    "label_map": "tools/data/label_map/nturgbd_120.txt",
}


def _require(module: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on extras
        raise ImportError(
            f"the pose path needs {module}; install the legacy OpenMMLab stack with "
            "pip install 'aumrie[interaction]' (see README, 'Pose path')"
        ) from exc


@dataclass
class PoseBackendConfig:
    pyskl_root: str = "."
    config: str = DEFAULTS["config"]
    checkpoint: str = DEFAULTS["checkpoint"]
    det_config: str = DEFAULTS["det_config"]
    det_checkpoint: str = DEFAULTS["det_checkpoint"]
    pose_config: str = DEFAULTS["pose_config"]
    pose_checkpoint: str = DEFAULTS["pose_checkpoint"]
    label_map: str = DEFAULTS["label_map"]
    det_score_thr: float = 0.9
    device: str = "cpu"

    def path(self, p: str) -> str:
        if p.startswith(("http://", "https://")) or Path(p).is_absolute():
            return p
        return str(Path(self.pyskl_root) / p)


class PoseBackend:
    """Person detection -> HRNet keypoints -> skeleton action recognition."""

    def __init__(self, cfg: PoseBackendConfig | None = None):
        self.cfg = cfg or PoseBackendConfig()
        self._det = self._pose = self._rec = None
        self._label_map: list[str] | None = None

    # ---- models (lazy)
    def _detector(self):
        if self._det is None:
            mmdet_apis = _require("mmdet.apis")
            self._det = mmdet_apis.init_detector(
                self.cfg.path(self.cfg.det_config), self.cfg.det_checkpoint, self.cfg.device
            )
            if self._det.CLASSES[0] != "person":
                raise RuntimeError("the person detector must be trained on COCO")
        return self._det

    def _pose_model(self):
        if self._pose is None:
            mmpose_apis = _require("mmpose.apis")
            self._pose = mmpose_apis.init_pose_model(
                self.cfg.path(self.cfg.pose_config), self.cfg.pose_checkpoint, self.cfg.device
            )
        return self._pose

    def _recogniser(self):
        if self._rec is None:
            mmcv = _require("mmcv")
            pyskl_apis = _require("pyskl.apis")
            config = mmcv.Config.fromfile(self.cfg.path(self.cfg.config))
            config.data.test.pipeline = [
                x for x in config.data.test.pipeline if x["type"] != "DecompressPose"
            ]
            self._rec_config = config
            self._rec = pyskl_apis.init_recognizer(config, self.cfg.checkpoint, self.cfg.device)
        return self._rec

    def labels(self) -> list[str]:
        if self._label_map is None:
            text = Path(self.cfg.path(self.cfg.label_map)).read_text()
            self._label_map = [x.strip() for x in text.splitlines()]
        return self._label_map

    # ---- inference
    def detect(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        """Person boxes per frame, ``(N, 5)`` [x0, y0, x1, y1, score], score >= threshold."""
        inference_detector = _require("mmdet.apis").inference_detector
        model = self._detector()
        out = []
        for f in frames:
            res = inference_detector(model, np.ascontiguousarray(f[..., ::-1]))  # RGB -> BGR
            res = res[0][res[0][:, 4] >= self.cfg.det_score_thr]
            out.append(res)
        return out

    def estimate(
        self, frames: Sequence[np.ndarray], boxes: Sequence[np.ndarray]
    ) -> list[list[dict]]:
        """Top-down pose per detected person; each dict has ``keypoints`` (17, 3) and ``bbox``."""
        inference = _require("mmpose.apis").inference_top_down_pose_model
        model = self._pose_model()
        out = []
        for f, d in zip(frames, boxes):
            persons = [dict(bbox=x) for x in list(d)]
            out.append(
                inference(model, np.ascontiguousarray(f[..., ::-1]), persons, format="xyxy")[0]
            )
        return out

    def keypoints(self, frames: Sequence[np.ndarray]) -> list[list[np.ndarray]]:
        """Convenience: frames -> per-frame list of (17, 3) keypoint arrays."""
        poses = self.estimate(frames, self.detect(frames))
        return [[np.asarray(p["keypoints"]) for p in persons] for persons in poses]

    def recognise(
        self, poses: Sequence[Sequence[np.ndarray]], width: int, height: int
    ) -> tuple[str, int]:
        """Classify a pose sequence (a whole video or one clip). Returns (label, index)."""
        inference_recognizer = _require("pyskl.apis").inference_recognizer
        model = self._recogniser()
        config = self._rec_config
        num_frame = len(poses)
        anno = dict(
            frame_dir="",
            label=-1,
            img_shape=(height, width),
            original_shape=(height, width),
            start_index=0,
            modality="Pose",
            total_frames=num_frame,
        )
        if "GCN" in config.model.type:
            fmt = [op for op in config.data.test.pipeline if op["type"] == "FormatGCNInput"][0]
            kp, kps = pose_tracking(poses, max_tracks=fmt.get("num_person", 1))
            if kp is None:
                return "", -1
        else:
            num_person = max([len(x) for x in poses] + [0])
            if num_person == 0:
                return "", -1
            kp = np.zeros((num_person, num_frame, 17, 2), dtype=np.float16)
            kps = np.zeros((num_person, num_frame, 17), dtype=np.float16)
            for i, persons in enumerate(poses):
                for j, p in enumerate(persons):
                    kp[j, i] = np.asarray(p)[:, :2]
                    kps[j, i] = np.asarray(p)[:, 2]
        anno["keypoint"], anno["keypoint_score"] = kp, kps
        results = inference_recognizer(model, anno)
        idx = int(results[0][0])
        return self.labels()[idx], idx

    def visualise(
        self,
        frames: Sequence[np.ndarray],
        poses: list[list[dict]],
        label: str,
        out_path: str | Path,
        fps: float = 24.0,
    ) -> Path:
        """Overlay skeletons and the recognised label (the 2024 demo video)."""
        vis_pose_result = _require("mmpose.apis").vis_pose_result
        cv2 = _require("cv2")
        from .frames import write_video

        model = self._pose_model()
        vis = []
        for f, p in zip(frames, poses):
            v = vis_pose_result(model, np.ascontiguousarray(f[..., ::-1]), p)
            cv2.putText(v, label, (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 1, 1)
            vis.append(v[..., ::-1])
        return write_video(vis, out_path, fps)
