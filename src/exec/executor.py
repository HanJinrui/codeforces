"""轻量本地执行器：跑 Python / C++ 解并对拍测试。

M1 用它复跑真人 accepted（低风险）；M2 复用同一接口跑 Qwen 输出时应改用
更硬的隔离后端（Piston，见 backend='piston'）。这里默认 subprocess + rlimit。
"""
from __future__ import annotations

import os
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass


@dataclass
class RunResult:
    ok: bool
    stdout: str
    error: str


def _limit(mem_mb: int):
    def _set():
        try:
            soft = mem_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
        except Exception:
            pass
    return _set


def run_python(source: str, stdin: str, timeout_s: float, mem_mb: int) -> RunResult:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(source)
        path = fh.name
    try:
        p = subprocess.run(
            [sys.executable, path],
            input=stdin, capture_output=True, text=True,
            timeout=timeout_s, preexec_fn=_limit(mem_mb),
        )
        if p.returncode != 0:
            return RunResult(False, p.stdout, p.stderr[:500] or f"exit {p.returncode}")
        return RunResult(True, p.stdout, "")
    except subprocess.TimeoutExpired:
        return RunResult(False, "", "TIME_LIMIT_EXCEEDED")
    except Exception as exc:
        return RunResult(False, "", f"{type(exc).__name__}: {exc}")
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass


def _gpp_available() -> bool:
    from shutil import which

    return which("g++") is not None


def run_cpp(source: str, stdin: str, timeout_s: float, mem_mb: int) -> RunResult:
    if not _gpp_available():
        return RunResult(False, "", "NO_GPP")
    d = tempfile.mkdtemp()
    src, exe = os.path.join(d, "m.cpp"), os.path.join(d, "m.out")
    try:
        with open(src, "w") as fh:
            fh.write(source)
        c = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-o", exe, src],
            capture_output=True, text=True, timeout=60,
        )
        if c.returncode != 0:
            return RunResult(False, "", "COMPILE_ERROR: " + c.stderr[:300])
        p = subprocess.run(
            [exe], input=stdin, capture_output=True, text=True,
            timeout=timeout_s, preexec_fn=_limit(mem_mb),
        )
        if p.returncode != 0:
            return RunResult(False, p.stdout, p.stderr[:500] or f"exit {p.returncode}")
        return RunResult(True, p.stdout, "")
    except subprocess.TimeoutExpired:
        return RunResult(False, "", "TIME_LIMIT_EXCEEDED")
    except Exception as exc:
        return RunResult(False, "", f"{type(exc).__name__}: {exc}")
    finally:
        import shutil

        shutil.rmtree(d, ignore_errors=True)


_PISTON_LANG = {"python": ("python", "3.10.0"), "c++": ("c++", "10.2.0"), "cpp": ("c++", "10.2.0")}


def run_via_piston(source: str, language: str, stdin: str, timeout_s: float,
                   piston_url: str) -> RunResult:
    """通过 Piston 沙箱执行（隔离不可信代码，M2 跑 Qwen 输出时用）。"""
    import requests

    lang = (language or "").lower()
    pl = next((v for k, v in _PISTON_LANG.items() if k in lang), None)
    if pl is None:
        return RunResult(False, "", f"UNSUPPORTED_LANG:{language}")
    ext = "py" if "python" in lang else "cpp"
    payload = {
        "language": pl[0],
        "version": pl[1],
        "files": [{"name": f"main.{ext}", "content": source}],
        "stdin": stdin,
        "run_timeout": int(timeout_s * 1000),
        "compile_timeout": 60000,
    }
    try:
        resp = requests.post(f"{piston_url.rstrip('/')}/api/v2/execute", json=payload, timeout=timeout_s + 70)
        resp.raise_for_status()
        data = resp.json()
        comp = data.get("compile") or {}
        if comp.get("code", 0) not in (0, None):
            return RunResult(False, "", "COMPILE_ERROR: " + (comp.get("stderr", "")[:300]))
        run = data.get("run") or {}
        if run.get("signal") == "SIGKILL":
            return RunResult(False, "", "TIME_OR_MEM_LIMIT")
        if run.get("code", 0) not in (0, None):
            return RunResult(False, run.get("stdout", ""), (run.get("stderr", "") or "")[:500])
        return RunResult(True, run.get("stdout", ""), "")
    except Exception as exc:
        return RunResult(False, "", f"PISTON_ERROR: {type(exc).__name__}: {exc}")


def _norm(s: str) -> str:
    return "\n".join(line.rstrip() for line in (s or "").strip().splitlines())


def run_solution(source: str, language: str, stdin: str, timeout_s: float, mem_mb: int,
                 backend: str = "subprocess", piston_url: str = "") -> RunResult:
    """backend='subprocess'（本地，适合真人 accepted）/ 'piston'（沙箱，适合不可信输出）。

    单测试入口；多测试请用 evaluate（C++ 只编译一次，省去逐测试重编译）。
    """
    if backend == "piston":
        return run_via_piston(source, language, stdin, timeout_s, piston_url)
    lang = (language or "").lower()
    if "python" in lang:
        return run_python(source, stdin, timeout_s, mem_mb)
    if "c++" in lang or lang == "cpp":
        return run_cpp(source, stdin, timeout_s, mem_mb)
    return RunResult(False, "", f"UNSUPPORTED_LANG:{language}")


def _noop() -> None:
    pass


def _prepare_local(source: str, language: str):
    """把源码准备成可反复执行的产物，**C++ 只编译一次**。

    返回 (kind, payload, cleanup)：
      kind='py'  payload=脚本路径
      kind='exe' payload=可执行文件路径
      kind='err' payload=错误信息（NO_GPP/COMPILE_ERROR/UNSUPPORTED_LANG）
    逐测试重复编译是 C++ 复验慢上百倍的根因，这里编译一次供 evaluate 复用。
    """
    lang = (language or "").lower()
    if "python" in lang:
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
            fh.write(source)
            path = fh.name
        return ("py", path, lambda: _safe_unlink(path))
    if "c++" in lang or lang == "cpp":
        if not _gpp_available():
            return ("err", "NO_GPP", _noop)
        import shutil

        d = tempfile.mkdtemp()
        src, exe = os.path.join(d, "m.cpp"), os.path.join(d, "m.out")
        with open(src, "w") as fh:
            fh.write(source)
        c = subprocess.run(
            ["g++", "-O2", "-std=c++17", "-o", exe, src],
            capture_output=True, text=True, timeout=60,
        )
        if c.returncode != 0:
            shutil.rmtree(d, ignore_errors=True)
            return ("err", "COMPILE_ERROR: " + c.stderr[:300], _noop)
        return ("exe", exe, lambda: shutil.rmtree(d, ignore_errors=True))
    return ("err", f"UNSUPPORTED_LANG:{language}", _noop)


def _safe_unlink(path: str) -> None:
    try:
        os.unlink(path)
    except Exception:
        pass


def _run_prepared(kind: str, payload: str, stdin: str, timeout_s: float, mem_mb: int) -> RunResult:
    cmd = [sys.executable, payload] if kind == "py" else [payload]
    try:
        p = subprocess.run(
            cmd, input=stdin, capture_output=True, text=True,
            timeout=timeout_s, preexec_fn=_limit(mem_mb),
        )
        if p.returncode != 0:
            return RunResult(False, p.stdout, p.stderr[:500] or f"exit {p.returncode}")
        return RunResult(True, p.stdout, "")
    except subprocess.TimeoutExpired:
        return RunResult(False, "", "TIME_LIMIT_EXCEEDED")
    except Exception as exc:
        return RunResult(False, "", f"{type(exc).__name__}: {exc}")


def evaluate(source: str, language: str, tests: list[dict], timeout_s: float, mem_mb: int,
             max_tests: int = 50, backend: str = "subprocess", piston_url: str = "") -> dict:
    """对一组 {input, output} 测试评测，返回通过情况与首个失败类型。

    本地后端下 C++ 只编译一次（compile-once），再对所有测试复用同一可执行文件。
    """
    tests = tests[:max_tests]
    total = len(tests)
    if total == 0:
        return {"passed": 0, "total": 0, "status": "no_tests", "first_error": ""}

    # 不可信代码（piston）保持逐测试隔离执行
    if backend == "piston":
        passed, first_err = 0, ""
        for t in tests:
            res = run_via_piston(source, language, t.get("input", ""), timeout_s, piston_url)
            if not res.ok:
                first_err = first_err or res.error
            elif _norm(res.stdout) == _norm(t.get("output", "")):
                passed += 1
            else:
                first_err = first_err or "WRONG_ANSWER"
        status = "verified" if passed == total else "failed"
        return {"passed": passed, "total": total, "status": status, "first_error": first_err}

    kind, payload, cleanup = _prepare_local(source, language)
    try:
        if kind == "err":
            # 编译失败/不支持语言：整题判失败，首错带原因
            return {"passed": 0, "total": total, "status": "failed", "first_error": payload}
        passed, first_err = 0, ""
        for t in tests:
            res = _run_prepared(kind, payload, t.get("input", ""), timeout_s, mem_mb)
            if not res.ok:
                first_err = first_err or res.error
            elif _norm(res.stdout) == _norm(t.get("output", "")):
                passed += 1
            else:
                first_err = first_err or "WRONG_ANSWER"
        status = "verified" if passed == total else "failed"
        return {"passed": passed, "total": total, "status": status, "first_error": first_err}
    finally:
        cleanup()


def classify_failure(first_error: str) -> str:
    """把执行器/对拍错误归到文档的三类失败。"""
    e = (first_error or "").upper()
    if "TIME" in e or "MEM" in e or "SIGKILL" in e:
        return "wrong_complexity"
    if "WRONG_ANSWER" in e:
        return "wrong_algorithm"
    if "COMPILE" in e or "ERROR" in e or "EXIT" in e:
        return "boundary_condition"
    return "wrong_algorithm"
