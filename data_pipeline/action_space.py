"""Discrete adaptive control action space loader and validator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ActionConfig:
    """Single discrete system configuration action evaluated in Dataset B."""

    action_id: str
    label: str
    batch_capacity: int
    workers: int
    strategy: str
    compression_level: int
    gossip_fanout: int
    message_batch_size: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_action_space(actions_cfg: dict[str, Any]) -> tuple[list[ActionConfig], dict[str, float]]:
    """Parse discrete actions and objective weights from ``config/action_space.yaml``."""
    actions = [ActionConfig(**item) for item in actions_cfg["actions"]]
    weights = {str(k): float(v) for k, v in actions_cfg["objective_weights"].items()}
    return actions, weights
