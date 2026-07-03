"""s11: 两阶段验证（只复验最终入簇样本）。

文档：public/official tests 往往不够强；只对**最终入簇样本**用 generated tests +
checker 二次确认，而不是全量重跑。这里：
  1. 收集最终簇里所有正例题；
  2. 定向下载这些题所属 contest 的 generated tests（联网时；离线跳过）；
  3. 用 executor 复跑这些题的代表 accepted（official + generated tests）；
  4. 回写 candidate_clusters_v1.jsonl 的 validation_status / generated_tests_checked。

规模为千级条目（72*~5 正例题），不是百万级。

产物：原地更新 data/output/candidate_clusters_v1.jsonl
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path
from src.exec import executor
from src.utils.io import interim, output, read_jsonl, read_parquet, write_jsonl


def _load_official_tests(val) -> list[dict]:
    if val is None:
        return []
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return []
    try:
        return list(val)
    except Exception:
        return []


def _fetch_official_tests(cfg, pids: set) -> dict:
    """s01 不落盘全量 official_tests；这里只为最终入簇的小集合从 HF 拉回。"""
    if not pids or cfg.mvp.use_fixtures:
        return {}
    if os.environ.get("HF_HUB_OFFLINE") not in (None, "0", "", "false", "False"):
        print("[s11] HF_HUB_OFFLINE 已设置，跳过 official_tests 流式拉取")
        return {}
    try:
        from datasets import load_dataset
    except Exception as exc:
        print(f"[s11] 无法加载 datasets 拉取 official_tests：{exc}")
        return {}
    want = {str(p) for p in pids}
    found: dict[str, list] = {}
    try:
        stream = load_dataset(
            cfg.datasets.codeforces, name=cfg.datasets.codeforces_config,
            split="train", revision=cfg.revisions.get("codeforces"), streaming=True,
        )
        for ex in stream:
            pid = str(ex.get("id", ""))
            if pid in want:
                found[pid] = ex.get("official_tests") or []
                if len(found) >= len(want):
                    break
    except Exception as exc:
        print(f"[s11] 拉取 official_tests 失败：{exc}")
    print(f"[s11] 为 {len(found)}/{len(want)} 题取回 official_tests")
    return found


def _load_generated_tests(cfg, contest_ids: set) -> dict:
    """下载(联网且缺失时) + 解析候选 contest 的 generated tests。

    文件 generated_tests/test_cases_{contest}.parquet，列 problem_id/input/output/test_i。
    返回 {problem_id: [{input, output}, ...]}（每题最多 max_tests_per_problem 例）。
    离线时只解析磁盘上已有文件——历史运行已下载的可直接复用，无需联网。
    """
    if not contest_ids or cfg.mvp.use_fixtures:
        return {}
    base = resolve_path(cfg.execute.generated_tests_dir)
    cids = {str(c).split(".")[0] for c in contest_ids if c is not None and str(c) != "nan"}

    def _files_for(cid: str) -> list:
        return list(Path(base).rglob(f"test_cases_{cid}.parquet"))

    # 1) 联网且本地缺失才补下（离线直接跳过下载，用磁盘已有文件）
    online = os.environ.get("HF_HUB_OFFLINE") in (None, "0", "", "false", "False")
    missing = [cid for cid in cids if not _files_for(cid)]
    if online and missing:
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=cfg.datasets.codeforces,
                repo_type="dataset",
                revision=cfg.revisions.get("codeforces"),
                allow_patterns=[f"generated_tests/test_cases_{cid}.parquet" for cid in missing],
                max_workers=cfg.execute.download_max_workers,
                local_dir=str(base),
            )
        except Exception as exc:
            print(f"[s11] generated tests 下载失败（离线？）：{exc}")
    elif not online and missing:
        print(f"[s11] 离线：{len(missing)}/{len(cids)} 个 contest 的 generated tests 本地缺失，跳过这些题")

    # 2) 解析磁盘上已有的 parquet（无论在线离线）
    # generated tests 仅作"二次确认"，不必全量；部分题输入巨大(几万行)会反复触发
    # 5s 超时，不设上限会让全量复验跑数小时。取每题前若干例足以加强 official。
    cap = min(int(cfg.execute.max_tests_per_problem), 15)
    out: dict[str, list] = defaultdict(list)
    n_files = 0
    for cid in cids:
        for fp in _files_for(cid):
            n_files += 1
            try:
                df = pd.read_parquet(fp, columns=["problem_id", "input", "output", "test_i"])
            except Exception as exc:
                print(f"[s11] 读 {fp.name} 失败：{exc}")
                continue
            df = df.sort_values("test_i")
            for pid, g in df.groupby("problem_id"):
                bucket = out[str(pid)]
                for r in g.itertuples(index=False):
                    if len(bucket) >= cap:
                        break
                    bucket.append({"input": r.input, "output": r.output})
    print(f"[s11] 解析 generated tests：{n_files} 文件 -> 覆盖 {len(out)} 题（每题≤{cap} 例）")
    return dict(out)


def main() -> None:
    cfg = load_config()
    out_path = output(cfg, "candidate_clusters_v1.jsonl")
    if not out_path.exists():
        print("[s11] 无 candidate_clusters_v1.jsonl，跳过")
        return
    clusters = read_jsonl(out_path)
    if not clusters:
        print("[s11] 空产物，跳过")
        return

    problems = read_parquet(interim(cfg, "problems_clean.parquet")).set_index("problem_id")
    accepted = read_parquet(interim(cfg, "accepted_repr.parquet"))
    acc_by_pid = {pid: g for pid, g in accepted.groupby("problem_id")} if not accepted.empty else {}

    # 收集最终正例题 + 其 contest
    pos_pids = set()
    for c in clusters:
        for p in c.get("positive_examples", []):
            pos_pids.add(str(p["problem_id"]))
    contest_ids = set()
    for pid in pos_pids:
        if pid in problems.index:
            cidv = problems.loc[pid].get("contest_id")
            if cidv is not None:
                contest_ids.add(cidv)

    gen_map = _load_generated_tests(cfg, contest_ids)  # {pid: [generated tests]}
    tests_map = _fetch_official_tests(cfg, pos_pids)  # 按需取回最终集的 official_tests

    e = cfg.execute
    cap = int(e.max_tests_per_problem)
    cache: dict[str, tuple[str, bool]] = {}  # pid -> (status, 是否用 generated tests 实判过)
    n_total_pids = len(pos_pids)

    def _verify_problem(pid: str) -> tuple[str, bool]:
        if pid in cache:
            return cache[pid]
        idx = len(cache) + 1
        if pid not in problems.index or pid not in acc_by_pid:
            cache[pid] = ("skipped", False)
            print(f"[s11] 复验 {idx}/{n_total_pids} {pid}: skipped", flush=True)
            return cache[pid]
        official = (
            tests_map.get(pid) or _load_official_tests(problems.loc[pid].get("official_tests"))
        )
        gen = gen_map.get(pid, [])
        # official + generated 二次确认（文档：official tests 往往不够强）
        tests = list(official)[:cap] + list(gen)
        if not tests:
            cache[pid] = ("no_tests", False)
            print(f"[s11] 复验 {idx}/{n_total_pids} {pid}: no_tests", flush=True)
            return cache[pid]
        status = "failed"
        for _, sol in acc_by_pid[pid].iterrows():
            r = executor.evaluate(
                str(sol["source"]), sol["language"], tests,
                e.time_limit_s, e.memory_limit_mb, len(tests),
                backend=e.backend, piston_url=e.piston_url,
            )
            if r["status"] == "verified":
                status = "verified"
                break
            if r["status"] == "no_tests":
                status = "no_tests"
        cache[pid] = (status, bool(gen))
        print(
            f"[s11] 复验 {idx}/{n_total_pids} {pid}: {status} "
            f"(official={min(len(official), cap)}+gen={len(gen)})",
            flush=True,
        )
        return cache[pid]

    n_verified, n_gen = 0, 0
    for c in clusters:
        results = [_verify_problem(str(p["problem_id"])) for p in c.get("positive_examples", [])]
        statuses = [r[0] for r in results]
        if statuses and all(s == "verified" for s in statuses):
            c["validation_status"] = "verified"
            n_verified += 1
        elif any(s == "verified" for s in statuses):
            c["validation_status"] = "partial"
        elif statuses and all(s in ("skipped", "no_tests") for s in statuses):
            c["validation_status"] = "skipped"
        else:
            c["validation_status"] = "failed"
        # 仅当簇内每个正例题都确实用 generated tests 实判过，才记 True
        gen_checked = bool(results) and all(r[1] for r in results)
        c["generated_tests_checked"] = gen_checked
        if gen_checked:
            n_gen += 1

    write_jsonl(clusters, out_path)
    print(
        f"[s11] 复验完成：{n_verified}/{len(clusters)} 簇 validation_status=verified；"
        f"{n_gen}/{len(clusters)} 簇全部正例经 generated tests 实判"
    )


if __name__ == "__main__":
    main()
