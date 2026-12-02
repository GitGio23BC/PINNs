from pathlib import Path

import yaml


def deep_merge(base: dict, override: dict | None) -> dict:
    if override is None:
        return base

    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path = "config.yaml") -> dict:
    config_path = Path(config_path)
    default_path = config_path.parent / "default.yaml"

    with default_path.open("r", encoding="utf-8") as f:
        default = yaml.safe_load(f) or {}

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg = deep_merge(default, cfg)
    curriculum_cfg = cfg["training"]["curriculum"]
    if curriculum_cfg["enabled"]:
        schedule_path = config_path.parent / curriculum_cfg["schedule_file"]
        with schedule_path.open("r", encoding="utf-8") as f:
            curriculum_cfg.update(yaml.safe_load(f) or {})

    return cfg
