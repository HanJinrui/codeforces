"""deepseek-v4-pro 的 OpenAI 兼容客户端。

特性：
- 多 API key 并行：每个 key 一个子客户端，请求按 key 轮转，各自独立计并发/限速；
- 磁盘缓存（按 cache_key），重跑零成本、可断点续跑；
- tenacity 重试 + 超时；
- 鲁棒 JSON 解析（剥离 ```json 代码块）；
- 无 API key 时自动回退到调用方提供的确定性 mock，保证流程可离线跑通。
"""
from __future__ import annotations

import itertools
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from src.config import Config
from src.utils.io import JsonCache

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def _repair_truncated(text: str) -> str:
    """尽力修复被 max_tokens 截断的 JSON 对象：闭合未结束的字符串/括号。"""
    start = text.find("{")
    if start == -1:
        return text
    s = text[start:]
    out = []
    stack = []
    in_str = False
    esc = False
    for ch in s:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append(ch)
        elif ch in "}]":
            if stack:
                stack.pop()
    if in_str:
        out.append('"')
    # 去掉末尾可能不完整的 "key": 残片或逗号
    cleaned = "".join(out)
    cleaned = re.sub(r"[,\s]*\"[^\"]*\"\s*:?\s*$", "", cleaned)
    cleaned = re.sub(r",\s*$", "", cleaned)
    for br in reversed(stack):
        cleaned += "}" if br == "{" else "]"
    return cleaned


def _extract_json(text: str) -> dict[str, Any]:
    """从模型输出里尽力解析出一个 JSON 对象（含截断修复）。"""
    if not text:
        return {}
    text = text.strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    # 直接尝试
    try:
        return json.loads(text)
    except Exception:
        pass
    # 截取第一个 { 到最后一个 }
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            pass
    # 截断修复：闭合未结束的字符串/括号
    try:
        repaired = _repair_truncated(text)
        obj = json.loads(repaired)
        if isinstance(obj, dict) and obj:
            return obj
    except Exception:
        pass
    return {}


@dataclass
class _KeyClient:
    """单个 API key 对应的子客户端，独立计速率限制。"""
    client: Any
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_call: float = 0.0


def _collect_keys(cfg) -> list[str]:
    """从单 key 与多 key 两个环境变量收集去重后的 key 列表。"""
    keys: list[str] = []
    multi = os.environ.get(getattr(cfg, "api_keys_env", "") or "", "")
    if multi:
        keys.extend(re.split(r"[,\s]+", multi.strip()))
    single = os.environ.get(cfg.api_key_env, "").strip()
    if single:
        keys.append(single)
    seen, out = set(), []
    for k in keys:
        k = k.strip()
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


class LLMClient:
    def __init__(self, cfg: Config, cache_namespace: str):
        self.cfg = cfg.llm
        self.cache = JsonCache(cfg, f"llm/{cache_namespace}")
        self.keys = _collect_keys(self.cfg)
        self._clients: list[_KeyClient] = []
        self._rr = itertools.cycle([0])  # 占位，_init_real 后重建
        self._rr_lock = threading.Lock()
        self.mode = "real" if self.keys else "mock"
        self._min_interval = (
            60.0 / self.cfg.requests_per_minute
            if getattr(self.cfg, "requests_per_minute", 0)
            else 0.0
        )
        if self.mode == "real":
            self._init_real()

    def _init_real(self) -> None:
        try:
            from openai import OpenAI

            for key in self.keys:
                self._clients.append(
                    _KeyClient(
                        client=OpenAI(
                            base_url=self.cfg.base_url, api_key=key, timeout=self.cfg.timeout
                        )
                    )
                )
            self._rr = itertools.cycle(range(len(self._clients)))
            print(f"[LLMClient] 真实模式：{len(self._clients)} 个 API key 并行")
        except Exception as exc:  # pragma: no cover
            print(f"[LLMClient] 初始化真实客户端失败，回退 mock：{exc}")
            self.mode = "mock"
            self._clients = []

    @property
    def n_keys(self) -> int:
        return len(self._clients)

    def _pick(self) -> _KeyClient:
        with self._rr_lock:
            idx = next(self._rr)
        return self._clients[idx]

    # ------------------------------------------------------------------ #
    def chat_json(
        self,
        messages: list[dict],
        cache_key: str,
        mock_fn: Callable[[list[dict]], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cached = self.cache.get(cache_key)
        if cached:  # 空 {} 视为未命中，触发重试（修复历史被毒化的缓存）
            if not (self.mode == "real" and cached.get("_mock")):
                return cached

        # 仅用缓存模式：未命中直接返回空、绝不调用 API（零成本重跑 s06→s11）。
        if os.environ.get("LLM_CACHE_ONLY") not in (None, "", "0", "false", "False"):
            return {}

        if self.mode == "real":
            try:
                result = self._call_real(messages)
            except Exception as exc:
                # 多次重试后仍失败：不缓存，返回空让本条降级（下次可重试）
                print(f"[LLMClient] 调用失败（不缓存）：{cache_key}: {str(exc)[:120]}")
                return {}
            if not result:
                # 截断/解析失败：不缓存空结果，避免毒化后续运行
                print(f"[LLMClient] 空/截断结果（不缓存）：{cache_key}")
                return {}
        else:
            if not (self.cfg.allow_mock and mock_fn is not None):
                raise RuntimeError(
                    f"未设置 {self.cfg.api_key_env} 且无可用 mock，无法调用 LLM。"
                )
            result = mock_fn(messages)
            result["_mock"] = True

        self.cache.set(cache_key, result)
        return result

    def chat_json_many(self, requests: list[dict]) -> list[dict[str, Any]]:
        """并发执行多条请求（命中缓存的瞬时返回）。

        requests: [{cache_key, messages, mock_fn?}, ...]，返回与输入同序的结果。
        """
        from concurrent.futures import ThreadPoolExecutor

        results: list[dict[str, Any]] = [None] * len(requests)  # type: ignore
        if self.mode == "real":
            # 总并发 = 每 key 并发 * key 数量；缺省回退 max_concurrency
            per_key = getattr(self.cfg, "per_key_concurrency", 0) or self.cfg.max_concurrency
            workers = max(int(per_key) * self.n_keys, int(self.cfg.max_concurrency))
        else:
            workers = 1
        workers = max(1, int(workers))

        def _work(i: int, req: dict):
            return i, self.chat_json(req["messages"], req["cache_key"], req.get("mock_fn"))

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, res in ex.map(lambda p: _work(*p), list(enumerate(requests))):
                results[i] = res
        return results

    def _throttle(self, kc: _KeyClient) -> None:
        """每个 key 独立限速。"""
        if self._min_interval <= 0:
            return
        with kc.lock:
            now = time.monotonic()
            wait = self._min_interval - (now - kc.last_call)
            if wait > 0:
                time.sleep(wait)
            kc.last_call = time.monotonic()

    def _call_real(self, messages: list[dict]) -> dict[str, Any]:
        from tenacity import retry, stop_after_attempt, wait_exponential

        @retry(
            stop=stop_after_attempt(self.cfg.max_retries),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            reraise=True,
        )
        def _do() -> dict[str, Any]:
            kc = self._pick()  # 轮转选 key
            self._throttle(kc)
            kwargs: dict[str, Any] = dict(
                model=self.cfg.model,
                messages=messages,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            try:
                resp = kc.client.chat.completions.create(
                    response_format={"type": "json_object"}, **kwargs
                )
            except Exception:
                # 某些部署不支持 response_format，退回普通调用
                resp = kc.client.chat.completions.create(**kwargs)
            content = resp.choices[0].message.content or ""
            result = _extract_json(content)
            if not result:
                raise ValueError("empty or unparseable JSON response")
            return result

        return _do()
