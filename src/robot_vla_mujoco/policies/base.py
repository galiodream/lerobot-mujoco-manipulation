"""Policy adapter base class and DummyPolicy for testing."""

from typing import Any

import numpy as np


# Maps a checkpoint's expected image feature key -> env camera name.
# pi0 / smolvla checkpoints trained on the LeRobot default naming expect the
# singular keys "observation.image" / "observation.wrist_image", while this
# project's env produces "observation.images.front" / ".wrist".
DEFAULT_CAM_MAPPING: dict[str, str] = {
    "observation.image": "front",
    "observation.wrist_image": "wrist",
}


def _image_to_tensor(img, image_size: int, img_transform):
    import torch
    from PIL import Image

    if img is None:
        return torch.zeros(3, image_size, image_size)
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.resize((image_size, image_size))
    return img_transform(img)


def build_policy_image_batch(
    policy,
    observation: dict[str, Any],
    image_size: int,
    img_transform,
    device: str,
    camera_mapping: dict[str, str] | None = None,
) -> dict:
    """Build the image portion of a policy batch from the checkpoint's expected
    image features.

    Iterates ``policy.config.image_features`` (the keys the checkpoint was
    trained with). For each key, looks up the env camera name via
    ``camera_mapping`` (default ``DEFAULT_CAM_MAPPING``), reads
    ``observation.images.<cam>`` (falling back to the checkpoint key itself for
    legacy obs), and packs a ``(1, 3, H, W)`` tensor. Missing images fall back
    to zeros.

    Returns ``dict[checkpoint_key -> tensor]`` so batch keys always match the
    checkpoint regardless of how many cameras it expects or how they are named.
    """
    import torch

    mapping = camera_mapping if camera_mapping is not None else dict(DEFAULT_CAM_MAPPING)
    image_features = getattr(policy.config, "image_features", {}) or {}
    batch: dict = {}
    for ckpt_key in image_features:
        cam_name = mapping.get(ckpt_key)
        img = observation.get(f"observation.images.{cam_name}") if cam_name else None
        if img is None:
            img = observation.get(ckpt_key)  # legacy singular key carried in obs
        tensor = _image_to_tensor(img, image_size, img_transform)
        batch[ckpt_key] = tensor.unsqueeze(0).to(device)
    return batch


class PolicyAdapter:
    """Unified policy interface.

    All policy backends (SmolVLA, pi0, pi0.5, LingBot-VLA) implement this.
    """

    def reset(self, task: str) -> None:
        pass

    def predict_action_trajectory(self, observation: dict[str, Any]) -> np.ndarray:
        """Return action trajectory of shape (horizon, action_dim)."""
        raise NotImplementedError

    def close(self) -> None:
        pass


class DummyPolicy(PolicyAdapter):
    """Dummy policy that outputs small random actions. For smoke-testing rollout."""

    def __init__(self, action_dim: int = 7, horizon: int = 1):
        self._action_dim = action_dim
        self._horizon = horizon
        self._task = ""
        import threading
        self._lock = threading.Lock()
        self._step = 0

    def reset(self, task: str) -> None:
        self._task = task

    def predict_action_trajectory(self, observation: dict[str, Any]) -> np.ndarray:
        with self._lock:
            t = self._step
            self._step = t + 1
        actions = np.zeros((self._horizon, self._action_dim), dtype=np.float32)
        actions[0, 0] = 0.01 * np.sin(t * 0.1)
        actions[0, 1] = 0.01 * np.cos(t * 0.1)
        actions[0, -1] = 0.0
        return actions

    def close(self) -> None:
        pass
