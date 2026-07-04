"""Shared types for the project."""

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CameraSpec:
    """Single source of truth for one camera.

    The env / dataset writer / policy adapter all derive their behaviour from a
    list of CameraSpec, so no layer hard-codes a camera name.

    Attributes:
        name: LeRobot feature suffix, e.g. "front" -> "observation.images.front".
        mujoco_cam: The ``<camera name="...">`` in the scene XML, e.g. "agentview".
        width / height: Target image size stored in the dataset feature shape.
    """

    name: str
    mujoco_cam: str
    width: int = 256
    height: int = 256

    @classmethod
    def from_dict(cls, d: dict) -> "CameraSpec":
        return cls(
            name=d["name"],
            mujoco_cam=d.get("mujoco_cam", d["name"]),
            width=d.get("width", 256),
            height=d.get("height", 256),
        )


# Default camera set: kept identical to the legacy hard-coded front/wrist pair so
# existing datasets (omy_pick_place) and checkpoints remain compatible.
DEFAULT_CAMERAS: list[CameraSpec] = [
    CameraSpec(name="front", mujoco_cam="agentview", width=256, height=256),
    CameraSpec(name="wrist", mujoco_cam="egocentric", width=256, height=256),
]


def normalize_cameras(cameras: list | None) -> list[CameraSpec]:
    """Coerce a raw list (dicts or CameraSpec) into list[CameraSpec].

    ``None`` falls back to ``DEFAULT_CAMERAS`` (front + wrist).
    """
    if cameras is None:
        return [copy.deepcopy(c) for c in DEFAULT_CAMERAS]
    out: list[CameraSpec] = []
    for cam in cameras:
        out.append(cam if isinstance(cam, CameraSpec) else CameraSpec.from_dict(cam))
    return out


@dataclass
class Observation:
    images: dict[str, np.ndarray] = field(default_factory=dict)
    state: np.ndarray | None = None
    task: str = ""

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, img in self.images.items():
            result[f"observation.images.{key}"] = img
        if self.state is not None:
            result["observation.state"] = self.state
        if self.task:
            result["task"] = self.task
        return result


@dataclass
class ActionTrajectory:
    """Output of a policy: shape (horizon, action_dim)."""
    data: np.ndarray

    @property
    def horizon(self) -> int:
        return self.data.shape[0]

    @property
    def action_dim(self) -> int:
        return self.data.shape[1]


@dataclass
class EpisodeMetadata:
    episode_id: str
    task_id: str
    variant_id: str
    object_type: str
    object_initial_pose: list[float]
    target_pose: list[float]
    difficulty: str
    seed: int
    success: bool
    env_config_hash: str
