"""LeRobot dataset writer: creates and populates datasets in LeRobot v2/v3 format.

Schema (from PROJECT_PLAN):
    observation.images.front  — RGB image (256, 256, 3)
    observation.images.wrist — RGB image (256, 256, 3)
    observation.state        — float32 (7,)
    action                   — float32 (7,)
    task                     — string
"""

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from robot_vla_mujoco.common.types import normalize_cameras


def _make_config_hash(env_config: dict | None = None) -> str:
    raw = json.dumps(env_config or {}, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def build_lerobot_features(
    cameras: list | None = None,
    state_dim: int = 7,
    action_dim: int = 7,
) -> dict:
    """Build the LeRobot ``features`` dict from a camera set.

    Image features are generated dynamically from ``cameras`` (default front +
    wrist), so the schema follows the configured camera set rather than
    hard-coded names.
    """
    cam_specs = normalize_cameras(cameras)
    features: dict = {}
    for cam in cam_specs:
        features[f"observation.images.{cam.name}"] = {
            "dtype": "image",
            "shape": [cam.height, cam.width, 3],
            "names": ["height", "width", "channels"],
        }
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (state_dim,),
        "names": ["state"],
    }
    features["action"] = {
        "dtype": "float32",
        "shape": (action_dim,),
        "names": ["action"],
    }
    return features


def ensure_dataset(
    repo_id: str,
    root: str | Path,
    fps: int = 20,
    features: dict | None = None,
    cameras: list | None = None,
) -> Any:
    """Create or open a LeRobot dataset. Returns a LeRobotDataset instance."""
    import shutil
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = Path(root)
    meta_dir = root / "meta"

    # Try to re-open existing dataset
    if meta_dir.exists() and (meta_dir / "info.json").exists():
        try:
            return LeRobotDataset(repo_id=repo_id, root=root)
        except Exception:
            # Dataset is incomplete or corrupted — delete and recreate
            shutil.rmtree(root)

    # Clean up any stale directory
    if root.exists():
        shutil.rmtree(root)

    if features is None:
        features = build_lerobot_features(cameras=cameras)

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=root,
        use_videos=False,
    )
    return dataset


def write_episode_metadata(
    dataset: Any,
    episode_index: int,
    metadata: dict[str, Any],
) -> None:
    """Merge episode-level metadata into ``meta/episodes.jsonl``.

    LeRobot already wrote a row for this episode (containing ``length`` and
    ``tasks``). We merge our extra fields (success, seed, ...) into that row
    instead of appending a new one — appending a second row with the same
    ``episode_index`` would shadow ``length`` and break ``LeRobotDataset``
    loading (KeyError: 'length').
    """
    meta_path = Path(dataset.root) / "meta" / "episodes.jsonl"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if meta_path.exists():
        rows = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
    merged = False
    for row in rows:
        if row.get("episode_index") == episode_index:
            row.update(metadata)
            merged = True
            break
    if not merged:
        rows.append({"episode_index": episode_index, **metadata})
    with open(meta_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


class DatasetCollector:
    """Convenience wrapper for collecting episodes into a LeRobot dataset."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path,
        fps: int = 20,
        features: dict | None = None,
        env_config: dict | None = None,
        cameras: list | None = None,
    ):
        self._repo_id = repo_id
        self._root = Path(root)
        self._fps = fps
        self._cameras = normalize_cameras(cameras)
        self._dataset = ensure_dataset(
            repo_id=repo_id, root=root, fps=fps, features=features, cameras=self._cameras
        )
        self._env_config = env_config
        self._config_hash = _make_config_hash(env_config)

    @property
    def dataset(self):
        return self._dataset

    def start_episode(self, task: str = "") -> None:
        self._task = task
        self._frames: list[dict] = []
        self._t_start = time.time()

    def add_frame(self, obs: dict, action: np.ndarray) -> None:
        import cv2

        frame: dict[str, Any] = {
            "observation.state": obs.get("observation.state"),
            "action": action.astype(np.float32),
        }
        # Pull every configured camera from the obs dict (keys are
        # observation.images.<name>) and resize to that camera's target size.
        for cam in self._cameras:
            key = f"observation.images.{cam.name}"
            img = obs.get(key)
            if img is not None and tuple(img.shape[:2]) != (cam.height, cam.width):
                img = cv2.resize(img, (cam.width, cam.height), interpolation=cv2.INTER_AREA)
            frame[key] = img

        self._dataset.add_frame(frame, task=self._task)
        self._frames.append(frame)

    def save_episode(self, metadata: dict | None = None) -> None:
        self._dataset.save_episode()
        if metadata:
            write_episode_metadata(self._dataset, self._dataset.num_episodes - 1, metadata)

    @property
    def num_episodes(self) -> int:
        return self._dataset.num_episodes

    @property
    def num_frames(self) -> int:
        return self._dataset.num_frames
