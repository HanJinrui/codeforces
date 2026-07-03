"""产物读写、jsonl 工具与 LLM 磁盘缓存。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

try:
    import orjson

    def _dumps(obj: Any) -> bytes:
        return orjson.dumps(obj, option=orjson.OPT_NON_STR_KEYS)

    def _loads(b: bytes) -> Any:
        return orjson.loads(b)

except ModuleNotFoundError:  # 回退到标准库 json
    def _dumps(obj: Any) -> bytes:
        return json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")

    def _loads(b: bytes) -> Any:
        return json.loads(b)

from src.config import Config, resolve_path


# --------------------------------------------------------------------------- #
# parquet
# --------------------------------------------------------------------------- #
def write_parquet(df: pd.DataFrame, rel_or_abs: str | Path) -> Path:
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = resolve_path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_parquet(rel_or_abs: str | Path) -> pd.DataFrame:
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = resolve_path(str(path))
    return pd.read_parquet(path)


def as_list(x: Any) -> list:
    """把 parquet 回读得到的 ndarray/None/标量安全转成 list。"""
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    try:
        import numpy as np

        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass
    if isinstance(x, float):
        try:
            if pd.isna(x):
                return []
        except Exception:
            pass
    if isinstance(x, str):
        return [x]
    try:
        return list(x)
    except Exception:
        return [x]


def interim(cfg: Config, name: str) -> Path:
    return resolve_path(cfg.paths.interim_dir) / name


def raw(cfg: Config, name: str) -> Path:
    return resolve_path(cfg.paths.raw_dir) / name


def output(cfg: Config, name: str) -> Path:
    return resolve_path(cfg.paths.output_dir) / name


# --------------------------------------------------------------------------- #
# jsonl
# --------------------------------------------------------------------------- #
def write_jsonl(rows: Iterable[dict[str, Any]], rel_or_abs: str | Path) -> Path:
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = resolve_path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        for row in rows:
            fh.write(_dumps(row))
            fh.write(b"\n")
    return path


def read_jsonl(rel_or_abs: str | Path) -> list[dict[str, Any]]:
    path = Path(rel_or_abs)
    if not path.is_absolute():
        path = resolve_path(str(path))
    rows: list[dict[str, Any]] = []
    with open(path, "rb") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(_loads(line))
    return rows


# --------------------------------------------------------------------------- #
# LLM 磁盘缓存：按 (namespace, key) 落盘 json，重跑零成本
# --------------------------------------------------------------------------- #
class JsonCache:
    def __init__(self, cfg: Config, namespace: str):
        self.dir = resolve_path(cfg.paths.cache_dir) / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self.dir / f"{digest}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self._path(key)
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
            # 空 {} 视为未命中：历史被截断毒化的缓存可借此自动重试
            if isinstance(data, dict) and not data:
                return None
            return data
        return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        self._path(key).write_text(
            json.dumps(value, ensure_ascii=False), encoding="utf-8"
        )
