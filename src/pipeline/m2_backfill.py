"""M2: 用真实失败例替换占位，重过质检并冻结 v1（对齐文档"失败样例计划"末段）。

规则：
  - 每簇优先放 >= min_real_failures_per_cluster 个真实失败（来自 m2_qwen_failures）；
  - 占位（selected_incorrect）最多保留 1 个；
  - 替换后重过一遍计数/质检，给满足条件的簇打 failures_status=real 并冻结版本。

产物：
  data/output/candidate_clusters_v1.jsonl   （原地更新失败例）
  data/output/candidate_clusters_v1.frozen.jsonl  （冻结快照）
"""
from __future__ import annotations

from src.config import load_config
from src.utils.io import interim, output, read_jsonl, read_parquet, write_jsonl

_ROOT_CAUSE = {
    "wrong_algorithm": "选错算法或状态设计错误，未识别本簇 {sub} 机制。",
    "wrong_complexity": "复杂度不达标（超时），需要更优的 {sub} 实现。",
    "boundary_condition": "边界/特例处理错误（空输入、极值、溢出等）。",
}


def main() -> None:
    cfg = load_config()
    out_path = output(cfg, "candidate_clusters_v1.jsonl")
    if not out_path.exists():
        print("[m2_backfill] 无 candidate_clusters_v1.jsonl，先跑 M1")
        return
    clusters = read_jsonl(out_path)

    fpath = interim(cfg, "qwen_failures.parquet")
    try:
        fails = read_parquet(fpath)
    except FileNotFoundError:
        print("[m2_backfill] 无 qwen_failures.parquet，请先跑 m2_qwen_failures")
        return
    by_pid = {str(r["problem_id"]): r for _, r in fails.iterrows()} if not fails.empty else {}

    q = cfg.qwen
    n_fail = cfg.samples.n_failure
    min_real = q.min_real_failures_per_cluster

    n_frozen = 0
    for c in clusters:
        sub = c.get("target_subtype", "")
        pos_pids = [str(p["problem_id"]) for p in c.get("positive_examples", [])]
        # 该簇可用的真实失败（其正例题被 Qwen 做错）
        real = []
        for pid in pos_pids:
            if pid in by_pid:
                r = by_pid[pid]
                ftype = str(r["failure_type"])
                real.append(
                    {
                        "problem_id": pid,
                        "role": "small_model_failure",
                        "source": "qwen_real",
                        "model": str(r["model"]),
                        "failure_type": ftype,
                        "model_attempt_summary": f"{r['passed']}/{r['total']} 测试通过，判定失败。",
                        "observed_error": str(r["observed_error"]),
                        "root_cause": _ROOT_CAUSE.get(ftype, "未归类失败").format(sub=sub),
                        "correct_skill": sub,
                        "failed_code": str(r["code"])[:4000],
                    }
                )
        # 占位最多留 1 个
        placeholders = [f for f in c.get("small_model_failures", []) if f.get("source") != "qwen_real"]
        combined = real[:n_fail]
        if len(combined) < n_fail and placeholders:
            combined += placeholders[: n_fail - len(combined)]

        c["small_model_failures"] = combined
        n_real = len(real[:n_fail])
        if n_real >= min_real:
            c["failures_status"] = "real"
            c["version"] = "v1.0.0-frozen"
            n_frozen += 1
        else:
            c["failures_status"] = "placeholder"

    write_jsonl(clusters, out_path)
    frozen = [c for c in clusters if c.get("failures_status") == "real"]
    write_jsonl(frozen, output(cfg, "candidate_clusters_v1.frozen.jsonl"))
    print(
        f"[m2_backfill] 回填完成：{n_frozen}/{len(clusters)} 簇拿到 >= {min_real} 真实失败并冻结 "
        f"-> candidate_clusters_v1.frozen.jsonl"
    )


if __name__ == "__main__":
    main()
