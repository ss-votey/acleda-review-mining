from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml


@dataclass
class Paths:
    root_dir: Path
    raw_dir: Path
    processed_dir: Path
    out_dir: Path


@dataclass
class DateWindow:
    start_date: str
    end_date_exclusive: str


@dataclass
class Config:
    project: Dict[str, Any]
    dataset: DateWindow
    google_play: Dict[str, Any]
    app_store: Dict[str, Any]
    topic_modeling: Dict[str, Any]
    paths: Paths


def load_config(config_path: str = "config.yaml") -> Config:
    """
    Always resolve paths relative to the project root:
    project_root/
      config.yaml
      src/
      scripts/
      data/
      outputs/
    """
    # config.yaml is at project root, so root = config file's parent
    config_path = Path(config_path).resolve()
    root_dir = config_path.parent

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = (root_dir / cfg["outputs"]["raw_dir"]).resolve()
    processed_dir = (root_dir / cfg["outputs"]["processed_dir"]).resolve()
    out_dir = (root_dir / cfg["outputs"]["out_dir"]).resolve()

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    return Config(
        project=cfg["project"],
        dataset=DateWindow(
            start_date=cfg["dataset"]["start_date"],
            end_date_exclusive=cfg["dataset"]["end_date_exclusive"],
        ),
        google_play=cfg["google_play"],
        app_store=cfg["app_store"],
        topic_modeling=cfg["topic_modeling"],
        paths=Paths(
            root_dir=root_dir,
            raw_dir=raw_dir,
            processed_dir=processed_dir,
            out_dir=out_dir,
        ),
    )
