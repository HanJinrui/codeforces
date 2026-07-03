"""M2: 用 Qwen2.5-Coder-7B 真跑收集失败例（对齐文档"小模型失败样例计划"）。

流程：
  1. 取最终簇里所有正例题（按 family/contest 分桶）；
  2. 用文档 prompt + 采样参数（temperature 0.2/top_p 0.95/n 2）vLLM 批量生成；
  3. 在 Piston 沙箱里跑生成代码，对 official(+generated) tests 判题；
  4. 全部样本都失败的题记为失败例，按 verdict 归类失败类型。

需要 GPU + vllm + 一个运行中的 Piston 服务（execute.backend=piston）。
环境不满足时给出清晰提示并退出，不静默假装成功。

产物：interim/qwen_failures.parquet
"""
from __future__ import annotations

import json
import re

import pandas as pd

from src.config import load_config
from src.exec import executor
from src.llm.prompts import build_qwen_messages
from src.pipeline.s11_revalidate import _fetch_official_tests
from src.utils.io import interim, output, read_jsonl, read_parquet, write_parquet

_CODE_RE = re.compile(r"```(?:python|cpp|c\+\+)?\s*\n(.*?)```", re.S)


def _extract_code(text: str) -> str:
    m = _CODE_RE.findall(text or "")
    if m:
        return max(m, key=len).strip()
    return (text or "").strip()


def _load_tests(val) -> list[dict]:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except Exception:
            return []
    try:
        return list(val or [])
    except Exception:
        return []


def _generate(q, messages_list):
    """给每个 prompt 采样 q.n 份完成文本。

    优先 vLLM；当 vLLM 未安装或 CUDA 版本不匹配（如 vLLM 按 cu13 构建而 torch 为
    cu126，报 libcudart.so.13 找不到）时，回退到 transformers + torch 在 GPU 上生成。
    返回 list[list[str]]（每题 n 份文本）；若两条后端都不可用返回 None。
    """
    # ---- 优先 vLLM ----
    try:
        from vllm import LLM, SamplingParams

        llm = LLM(model=q.model, tensor_parallel_size=q.tensor_parallel_size)
        tok = llm.get_tokenizer()
        sampling = SamplingParams(
            n=q.n, temperature=q.temperature, top_p=q.top_p, max_tokens=q.max_new_tokens
        )
        prompts = [
            tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in messages_list
        ]
        outs = llm.generate(prompts, sampling)
        return [[c.text for c in o.outputs] for o in outs]
    except Exception as exc:
        print(f"[m2_qwen] vLLM 不可用（{exc}）→ 回退 transformers 生成。")

    # ---- 回退 transformers ----
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception as exc:
        print(f"[m2_qwen] transformers/torch 也不可用（{exc}），无法生成。")
        return None

    tok = AutoTokenizer.from_pretrained(q.model)
    model = AutoModelForCausalLM.from_pretrained(
        q.model, dtype="auto", device_map="auto"
    )
    model.eval()
    results = []
    for i, m in enumerate(messages_list):
        text = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **inputs,
                do_sample=True,
                temperature=q.temperature,
                top_p=q.top_p,
                max_new_tokens=q.max_new_tokens,
                num_return_sequences=q.n,
                pad_token_id=tok.eos_token_id,
            )
        plen = inputs["input_ids"].shape[1]
        results.append([tok.decode(g[plen:], skip_special_tokens=True) for g in gen])
        print(f"[m2_qwen] transformers 生成 {i + 1}/{len(messages_list)} 题", flush=True)
    return results


def main() -> None:
    cfg = load_config()
    out_path = output(cfg, "candidate_clusters_v1.jsonl")
    if not out_path.exists():
        print("[m2_qwen] 无 candidate_clusters_v1.jsonl，先跑完 M1")
        return
    clusters = read_jsonl(out_path)
    problems = read_parquet(interim(cfg, "problems_clean.parquet")).set_index("problem_id")

    # 收集 (cluster_id, problem_id)；按 family/contest 分桶仅影响日志顺序
    targets = []
    for c in clusters:
        for p in c.get("positive_examples", []):
            pid = str(p["problem_id"])
            if pid in problems.index:
                targets.append((c["cluster_id"], pid))
    # 去重题（同题可能属多簇，生成一次即可，失败再映射回各簇）
    uniq_pids = sorted({pid for _, pid in targets})
    if not uniq_pids:
        print("[m2_qwen] 无正例题")
        return
    print(f"[m2_qwen] 待跑 {len(uniq_pids)} 题（来自 {len(clusters)} 簇）")

    # 瘦身摄取后 problems_clean 不含全量 official_tests（仅计数），按需联网拉回
    # （与 s11 共用同一拉取逻辑；离线时返回空，会在判题处提示 no_tests）。
    tests_map = _fetch_official_tests(cfg, set(uniq_pids))
    print(f"[m2_qwen] 取回 official_tests 覆盖 {len(tests_map)}/{len(uniq_pids)} 题")

    q = cfg.qwen
    meta, messages_list = [], []
    for pid in uniq_pids:
        prow = problems.loc[pid]
        messages_list.append(
            build_qwen_messages(
                prow.get("statement", ""), prow.get("time_limit"),
                prow.get("memory_limit"), "Python",
            )
        )
        meta.append(pid)

    gen_texts = _generate(q, messages_list)
    if gen_texts is None:
        return  # 生成后端都不可用，已打印提示

    e = cfg.execute
    rows = []
    for pid, texts in zip(meta, gen_texts):
        prow = problems.loc[pid]
        tests = tests_map.get(pid) or _load_tests(prow.get("official_tests"))
        if not tests:
            continue
        attempts = []
        any_pass = False
        for text in texts:
            code = _extract_code(text)
            res = executor.evaluate(
                code, "Python", tests, e.time_limit_s, e.memory_limit_mb,
                e.max_tests_per_problem, backend=e.backend, piston_url=e.piston_url,
            )
            attempts.append({"code": code, "result": res})
            if res["status"] == "verified":
                any_pass = True
        if not attempts or any_pass:
            continue  # 无生成 / 小模型能做对，不是失败例
        # 取第一份失败样本归类
        first = attempts[0]
        ftype = executor.classify_failure(first["result"].get("first_error", ""))
        rows.append(
            {
                "problem_id": pid,
                "model": q.model,
                "failure_type": ftype,
                "code": first["code"],
                "observed_error": first["result"].get("first_error", ""),
                "passed": first["result"]["passed"],
                "total": first["result"]["total"],
                "n_samples": len(attempts),
            }
        )

    out_df = pd.DataFrame(rows)
    write_parquet(out_df, interim(cfg, "qwen_failures.parquet"))
    dist = out_df["failure_type"].value_counts().to_dict() if not out_df.empty else {}
    print(f"[m2_qwen] 收集到 {len(out_df)} 题真实失败例 (类型分布={dist})")


if __name__ == "__main__":
    main()
