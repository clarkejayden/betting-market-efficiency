"""Load YAML configuration with optional CLI overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_cli_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Apply flat dotted-key overrides, e.g. value_bets.edge_threshold."""
    merged = dict(config)
    for key, value in overrides.items():
        if value is None:
            continue
        parts = key.split(".")
        target = merged
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return merged
