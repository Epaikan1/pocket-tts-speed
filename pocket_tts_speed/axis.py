from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn


def fingerprint(model: nn.Module) -> str:
    # Layer norms identify the trained backbone and stay in float32 with quantize=True. The voice
    # encoder does not count: it differs between the downloads with and without voice cloning.
    norms = [m for m in model.flow_lm.transformer.modules() if isinstance(m, nn.LayerNorm)]
    if not norms:
        raise ValueError("Cannot identify the model weights.")
    digest = hashlib.sha256()
    for norm in norms:
        for value in norm.state_dict().values():
            digest.update(value.float().cpu().numpy())
    return digest.hexdigest()


@dataclass
class Axis:
    layer: int
    direction: torch.Tensor
    coordinates: torch.Tensor
    speeds: torch.Tensor

    def coordinate(self, speed: float) -> float:
        low, high = float(self.speeds[0]), float(self.speeds[-1])
        if not low <= speed <= high:
            # Rounded inwards, so that both printed bounds are accepted.
            low, high = math.ceil(low * 1000) / 1000, math.floor(high * 1000) / 1000
            raise ValueError(f"Expected a speed from {low} to {high}, got {speed}.")
        return float(
            np.interp(math.log(speed), self.speeds.log().numpy(), self.coordinates.numpy())
        )

    def save(self, path: Path, model: nn.Module) -> None:
        save_file(
            {
                "layer": torch.tensor(self.layer),
                "direction": self.direction,
                "coordinates": self.coordinates,
                "speeds": self.speeds,
            },
            path,
            metadata={"weights_sha256": fingerprint(model)},
        )

    @classmethod
    def load(cls, path: Path, model: nn.Module) -> Axis:
        with safe_open(path, framework="pt") as data:
            expected = (data.metadata() or {}).get("weights_sha256")
            if not expected or expected != fingerprint(model):
                raise ValueError(f"{path}: missing or mismatched model weights fingerprint.")
            return cls(
                int(data.get_tensor("layer")),
                data.get_tensor("direction"),
                data.get_tensor("coordinates"),
                data.get_tensor("speeds"),
            )
