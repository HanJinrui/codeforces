"""集中加载 config.yaml，并提供点号访问与路径准备。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class Config:
    """对 dict 做递归点号访问的轻量包装。"""

    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getattr__(self, item: str) -> Any:
        if item.startswith("_"):
            raise AttributeError(item)
        try:
            value = self._data[item]
        except KeyError as exc:  # pragma: no cover - 防御
            raise AttributeError(item) from exc
        if isinstance(value, dict):
            return Config(value)
        return value

    def get(self, item: str, default: Any = None) -> Any:
        value = self._data.get(item, default)
        if isinstance(value, dict):
            return Config(value)
        return value

    def __contains__(self, item: str) -> bool:
        return item in self._data

    def to_dict(self) -> dict[str, Any]:
        return self._data


_CONFIG_CACHE: Config | None = None


def load_config(path: str | os.PathLike | None = None) -> Config:
    """加载配置（带进程内缓存）。"""
    global _CONFIG_CACHE
    if _CONFIG_CACHE is not None and path is None:
        return _CONFIG_CACHE
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    _apply_env_overrides(data)
    cfg = Config(data)
    if path is None:
        _CONFIG_CACHE = cfg
    return cfg


def _apply_env_overrides(data: dict[str, Any]) -> None:
    """少量环境变量覆盖，便于试跑/冒烟而不改 config.yaml。"""
    import re as _re

    mvp = data.setdefault("mvp", {})
    use_fixtures = os.environ.get("USE_FIXTURES")
    if use_fixtures is not None:
        mvp["use_fixtures"] = use_fixtures not in ("0", "false", "False", "")
    emb_backend = os.environ.get("EMB_BACKEND")
    if emb_backend:
        data.setdefault("embedding", {})["backend"] = emb_backend
    # 试跑用的规模开关
    if os.environ.get("MAX_PROBLEMS"):
        mvp["max_problems"] = int(os.environ["MAX_PROBLEMS"])
    if os.environ.get("PER_FAMILY_PROBLEMS"):
        mvp["per_family_problems"] = int(os.environ["PER_FAMILY_PROBLEMS"])
    if os.environ.get("PER_FAMILY_SIGNATURE_BUDGET"):
        mvp["per_family_signature_budget"] = int(os.environ["PER_FAMILY_SIGNATURE_BUDGET"])
    if os.environ.get("MAX_SUBMISSIONS_SCAN"):
        mvp["max_submissions_scan"] = int(os.environ["MAX_SUBMISSIONS_SCAN"])
    if os.environ.get("FAMILIES"):
        mvp["families"] = [f.strip() for f in _re.split(r"\s*[,|]\s*", os.environ["FAMILIES"]) if f.strip()]
    gates = os.environ.get("ENFORCE_GATES")
    if gates is not None:
        data.setdefault("quality", {})["enforce_gates"] = gates not in ("0", "false", "False", "")
    if os.environ.get("MIN_CLUSTER_SIZE"):
        data.setdefault("cluster", {})["min_cluster_size"] = int(os.environ["MIN_CLUSTER_SIZE"])


def resolve_path(rel: str) -> Path:
    """相对工程根目录解析路径。"""
    p = Path(rel)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p


def ensure_dirs(cfg: Config) -> None:
    """创建所有产物目录。"""
    for key in ("raw_dir", "interim_dir", "output_dir", "cache_dir"):
        resolve_path(getattr(cfg.paths, key)).mkdir(parents=True, exist_ok=True)
