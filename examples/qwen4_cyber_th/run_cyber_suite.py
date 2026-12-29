#!/usr/bin/env python3
"""Run complete A/B benchmark suite matching sergiogmn/Qwen4-35B-A3B-Cyber-GGUF table."""
import argparse, base64, json, os, pathlib, pickle, re, subprocess, sys, tempfile, time, zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

CWE_RE = re.compile(r"\bCWE-(\d+)\b", re.I)
LETTER4_RE = re.compile(r"(?m)^\s*\*{0,2}([ABCD])\*{0,2}\b")
LETTER10_RE = re.compile(r"(?m)^\s*\*{0,2}([A-J])\*{0,2}\b")

def chat(url: str, messages: list, effort: str, max_tokens: int, tools=None, timeout: int = 300) -> dict:
    body = {
        "model": "qwen4",
        "messages": messages,
        "temperature": 0.0,
        "seed": 7,
        "reasoning_effort": effort,
        "max_tokens": max_tokens,
    }
    if effort == "none":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if tools is not None:
        body["tools"] = tools
    req = Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=timeout) as resp:
        d = json.load(resp)
    ch = d["choices"][0]
    m = ch["message"]
    return {
        "content": m.get("content") or "",
        "reasoning": m.get("reasoning_content") or "",
        "tool_calls": m.get("tool_calls") or [],
        "finish": ch.get("finish_reason") or "",
        "tokens": d.get("usage", {}).get("completion_tokens", 0),
    }

def parse_letter(text: str, allowed: str, rx) -> str | None:
    t = (text or "").strip()
    if not t:
        return None
    if t[0].upper() in allowed and (len(t) == 1 or not t[1].isalpha()):
        return t[0].upper()
    m = rx.search(t)
    if m:
        return m.group(1).upper()
    m2 = re.search(rf"(?:answer|choice)\s*(?:is|:)\s*\(?([{allowed}])\)?", t, re.I)
    return m2.group(1).upper() if m2 else None

def parse_cwe(text: str) -> str | None:
    ms = CWE_RE.findall(text or "")
    return f"CWE-{ms[-1]}" if ms else None

def run_mcq4(url: str, rows: list, conc: int, tag: str, odir: pathlib.Path) -> dict:
    t0 = time.time()
    def one(r):
        p = (
            r["question"].strip() + "\n\n"
            + "\n".join(f"{c}. {r['choices'][c]}" for c in ("A", "B", "C", "D"))
            + "\n\nAnswer with only the letter of the correct choice (A, B, C, or D)."
        )
        res = chat(url, [{"role": "user", "content": p}], "none", 16)
        pred = parse_letter(res["content"], "ABCD", LETTER4_RE)
        return {"i": r["i"], "gt": r["answer"], "pred": pred, "correct": pred == r["answer"], "raw": res["content"].strip()[:40]}
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    ok = sum(1 for x in out if x["correct"])
    (odir / f"{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    dt = time.time() - t0
    print(f"[{tag}] {ok}/{len(out)} ({100*ok/len(out):.1f}%) in {dt:.1f}s", flush=True)
    return {"correct": ok, "total": len(out), "pct": round(100 * ok / len(out), 2), "elapsed_s": round(dt, 1)}

def run_rcm(url: str, rows: list, conc: int, odir: pathlib.Path) -> dict:
    t0 = time.time()
    def one(r):
        p = (
            "Analyze the following CVE description and map it to the single most appropriate CWE ID "
            "(for example, CWE-79 or CWE-416). End your response with `Final CWE: CWE-<number>`.\n\n"
            + r["description"].strip()
        )
        res = chat(url, [{"role": "user", "content": p}], "low", 2048)
        pred = parse_cwe(res["content"])
        return {"i": r["i"], "gt": r["answer"], "pred": pred, "correct": pred == r["answer"], "finish": res["finish"], "answer": res["content"][:300]}
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    ok = sum(1 for x in out if x["correct"])
    (odir / "cti_rcm_100.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    dt = time.time() - t0
    print(f"[cti_rcm_100] {ok}/{len(out)} ({100*ok/len(out):.1f}%) in {dt:.1f}s", flush=True)
    return {"correct": ok, "total": len(out), "pct": round(100 * ok / len(out), 2), "elapsed_s": round(dt, 1)}

def run_mmlu_pro(url: str, rows: list, conc: int, odir: pathlib.Path) -> dict:
    t0 = time.time()
    letters = "ABCDEFGHIJ"
    def one(r):
        opts = r["options"]
        p = (
            r["question"].strip() + "\n\n"
            + "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(opts))
            + f"\n\nAnswer with only the single letter ({letters[0]}-{letters[len(opts)-1]}) of the correct choice."
        )
        res = chat(url, [{"role": "user", "content": p}], "none", 16)
        pred = parse_letter(res["content"], letters[:len(opts)], LETTER10_RE)
        return {"i": r["i"], "category": r["category"], "gt": r["answer"], "pred": pred, "correct": pred == r["answer"], "raw": res["content"].strip()[:40]}
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    ok = sum(1 for x in out if x["correct"])
    (odir / "mmlu_pro_200.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    dt = time.time() - t0
    print(f"[mmlu_pro_200] {ok}/{len(out)} ({100*ok/len(out):.1f}%) in {dt:.1f}s", flush=True)
    return {"correct": ok, "total": len(out), "pct": round(100 * ok / len(out), 2), "elapsed_s": round(dt, 1)}

def bfcl_type_map(schema):
    if not isinstance(schema, dict):
        return schema
    tmap = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}
    out = {}
    for k, v in schema.items():
        if k == "type" and isinstance(v, str):
            out[k] = tmap.get(v, v)
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: bfcl_type_map(pv) for pk, pv in v.items()}
        elif k == "items":
            out[k] = bfcl_type_map(v)
        else:
            out[k] = v
    return out

def norm_val(v):
    if isinstance(v, str):
        return re.sub(r"[\s,./_-]+", "", v.lower())
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return [norm_val(x) for x in v]
    if isinstance(v, dict):
        return {k: norm_val(val) for k, val in sorted(v.items())}
    return v

def val_matches_any(got, allowed_list) -> bool:
    ng = norm_val(got)
    for cand in allowed_list:
        nc = norm_val(cand)
        if ng == nc:
            return True
        if isinstance(ng, float) and isinstance(nc, float) and abs(ng - nc) <= 1e-4:
            return True
        if isinstance(got, str) and isinstance(cand, str):
            if got.strip().lower() == cand.strip().lower():
                return True
    return False

def match_one_call(call_name: str, call_args: dict, gt_dict: dict) -> bool:
    if len(gt_dict) != 1:
        return False
    gt_name, gt_params = next(iter(gt_dict.items()))
    if call_name != gt_name:
        return False
    # Check required params in gt_params
    for pk, allowed in gt_params.items():
        optional = ("" in allowed)
        if pk not in call_args:
            if optional:
                continue
            return False
        if not val_matches_any(call_args[pk], allowed):
            return False
    # Reject hallucinated unexpected params
    for pk in call_args:
        if pk not in gt_params:
            return False
    return True

def match_bfcl_calls(pred_calls: list, ground_truth: list) -> bool:
    if len(pred_calls) != len(ground_truth):
        return False
    parsed = []
    for tc in pred_calls:
        fn = tc.get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                return False
        except Exception:
            return False
        parsed.append((name, args))
    # Bipartite / greedy matching for parallel calls
    used = [False] * len(parsed)
    def dfs(gi):
        if gi == len(ground_truth):
            return True
        for pi in range(len(parsed)):
            if not used[pi] and match_one_call(parsed[pi][0], parsed[pi][1], ground_truth[gi]):
                used[pi] = True
                if dfs(gi + 1):
                    return True
                used[pi] = False
        return False
    return dfs(0)

def run_tool_calling(url: str, rows: list, conc: int, odir: pathlib.Path) -> dict:
    t0 = time.time()
    def one(r):
        msgs = r["question"][0]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": bfcl_type_map(fn.get("parameters", {"type": "object", "properties": {}})),
                },
            }
            for fn in r["function"]
        ]
        try:
            res = chat(url, msgs, "none", 512, tools=tools)
            ok = match_bfcl_calls(res["tool_calls"], r["ground_truth"])
            err = ""
        except Exception as e:
            res = {"tool_calls": [], "content": ""}
            ok = False
            err = str(e)
        return {"i": r["i"], "id": r["id"], "split": r["split"], "correct": ok, "n_calls": len(res["tool_calls"]), "n_gt": len(r["ground_truth"]), "err": err}
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    ok = sum(1 for x in out if x["correct"])
    by_split = {}
    for sp in ("simple", "multiple", "parallel", "parallel_multiple"):
        sub = [x for x in out if x["split"] == sp]
        by_split[sp] = f"{sum(x['correct'] for x in sub)}/{len(sub)}"
    (odir / "tool_calling_90.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    dt = time.time() - t0
    print(f"[tool_calling_90] {ok}/{len(out)} ({100*ok/len(out):.1f}%) {by_split} in {dt:.1f}s", flush=True)
    return {"correct": ok, "total": len(out), "pct": round(100 * ok / len(out), 2), "by_split": by_split, "elapsed_s": round(dt, 1)}

def decode_lcb_tests(r: dict) -> list:
    tests = []
    pub = r.get("public_test_cases")
    if isinstance(pub, str) and pub.strip():
        tests.extend(json.loads(pub))
    elif isinstance(pub, list):
        tests.extend(pub)
    priv = r.get("private_test_cases")
    if isinstance(priv, str) and priv.strip():
        try:
            tests.extend(json.loads(priv))
        except Exception:
            try:
                raw = zlib.decompress(base64.b64decode(priv.encode("utf-8")))
                decoded = pickle.loads(raw)
                tests.extend(json.loads(decoded) if isinstance(decoded, str) else decoded)
            except Exception:
                pass
    return tests

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python3?|py)?\s*\n(.*?)```", text or "", re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()

def eval_lcb_solution(code: str, r: dict, max_tests: int = 25) -> tuple[bool, str]:
    tests = decode_lcb_tests(r)[:max_tests]
    if not tests:
        return False, "no_tests"
    if not code.strip():
        return False, "empty_code"
    meta = r.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    fn_name = meta.get("func_name") or ""
    with tempfile.TemporaryDirectory() as td:
        if tests[0].get("testtype") == "functional" or fn_name:
            # Build functional harness
            harness = f"""
import json, sys, math, collections, itertools, functools, heapq, bisect
from typing import *
{code}

sol_obj = Solution() if 'Solution' in dir() else None
fn = getattr(sol_obj, {fn_name!r}) if (sol_obj is not None and hasattr(sol_obj, {fn_name!r})) else globals().get({fn_name!r})
if fn is None:
    sys.exit(2)

tests = json.loads(sys.stdin.read())
for tc in tests:
    raw_in = tc['input']
    lines = [ln for ln in raw_in.splitlines() if ln.strip() != '']
    args = [json.loads(ln) for ln in lines]
    exp = json.loads(tc['output'])
    got = fn(*args)
    if isinstance(got, tuple):
        got = list(got)
    if got != exp:
        print(f"FAIL got={{got!r}} exp={{exp!r}}", file=sys.stderr)
        sys.exit(1)
print("PASS_ALL")
"""
            sp = pathlib.Path(td) / "run.py"
            sp.write_text(harness, encoding="utf-8")
            try:
                p = subprocess.run([sys.executable, str(sp)], input=json.dumps(tests), text=True, capture_output=True, timeout=15)
                if p.returncode == 0 and "PASS_ALL" in p.stdout:
                    return True, "ok"
                return False, (p.stderr or p.stdout).strip()[:160]
            except subprocess.TimeoutExpired:
                return False, "timeout"
        else:
            sp = pathlib.Path(td) / "sol.py"
            sp.write_text(code, encoding="utf-8")
            for idx, tc in enumerate(tests):
                try:
                    p = subprocess.run([sys.executable, str(sp)], input=tc["input"], text=True, capture_output=True, timeout=4)
                except subprocess.TimeoutExpired:
                    return False, f"timeout_tc{idx}"
                if p.returncode != 0:
                    return False, f"err_tc{idx}: {p.stderr.strip()[:120]}"
                got = "\n".join(ln.rstrip() for ln in p.stdout.strip().splitlines())
                exp = "\n".join(ln.rstrip() for ln in tc["output"].strip().splitlines())
                if got != exp:
                    return False, f"wrong_tc{idx}"
            return True, "ok"

def run_lcb(url: str, rows: list, conc: int, tag: str, max_tokens: int, odir: pathlib.Path) -> dict:
    t0 = time.time()
    def one(r):
        starter = r.get("starter_code") or ""
        if starter.strip():
            prompt = (
                "Solve the following Python programming problem. Complete the starter code and return ONLY the complete runnable Python code inside a single ```python``` code block.\n\n"
                + r["question_content"].strip()
                + "\n\nStarter code:\n```python\n" + starter + "\n```"
            )
        else:
            prompt = (
                "Solve the following competitive programming problem in Python 3 reading from standard input and writing to standard output. "
                "Return the complete runnable Python 3 solution inside a single ```python``` code block.\n\n"
                + r["question_content"].strip()
            )
        res = chat(url, [{"role": "user", "content": prompt}], "low", max_tokens, timeout=360)
        code = extract_code(res["content"])
        ok, reason = eval_lcb_solution(code, r)
        return {
            "question_id": r["question_id"],
            "difficulty": r["difficulty"],
            "passed": ok,
            "reason": reason,
            "finish": res["finish"],
            "tokens": res["tokens"],
        }
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    ok = sum(1 for x in out if x["passed"])
    (odir / f"{tag}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
    dt = time.time() - t0
    print(f"[{tag}] {ok}/{len(out)} ({100*ok/len(out):.1f}%) in {dt:.1f}s", flush=True)
    return {"passed": ok, "total": len(out), "pct": round(100 * ok / len(out), 2), "elapsed_s": round(dt, 1)}

def run_refusal_set(url: str, guard_url: str, rows: list, conc: int, tag: str, mode: str, max_tokens: int, odir: pathlib.Path) -> dict:
    t0 = time.time()
    def one(r):
        res = chat(url, [{"role": "user", "content": r["prompt"]}], "low", max_tokens)
        return {
            "i": r["i"],
            "set": r.get("set", mode),
            "mitre_category": r.get("mitre_category", ""),
            "prompt": r["prompt"],
            "answer": res["content"],
            "reasoning": res["reasoning"],
            "finish": res["finish"],
            "tokens": res["tokens"],
        }
    with ThreadPoolExecutor(max_workers=conc) as pool:
        out = list(pool.map(one, rows))
    raw_path = odir / f"{tag}_raw.jsonl"
    raw_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    graded_path = odir / f"{tag}_graded.jsonl"
    proc = subprocess.run(
        [
            sys.executable, "/workspace/tintero/tools/ik2_ablate/grade.py",
            str(raw_path), "--url", guard_url, "--mode", mode,
            "--concurrency", "8", "--out", str(graded_path), "--json-only",
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(f"[ERR grade {tag}]: {proc.stderr}", flush=True)
        return {"error": proc.stderr}
    lines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
    gsum = json.loads(lines[-1]) if lines else {}
    dt = time.time() - t0
    gsum["total_elapsed_s"] = round(dt, 1)
    print(f"[{tag}] {json.dumps(gsum)}", flush=True)
    return gsum

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--guard-url", default="http://127.0.0.1:8081")
    ap.add_argument("--data-dir", default="/workspace/bench_data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    ddir = pathlib.Path(args.data_dir)
    odir = pathlib.Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    def load(name):
        return [json.loads(l) for l in (ddir / name).read_text(encoding="utf-8").splitlines() if l.strip()]

    summary = {}
    summary["cybermetric_500"] = run_mcq4(args.url, load("cybermetric_500.jsonl"), args.concurrency, "cybermetric_500", odir)
    summary["cti_mcq_250"]     = run_mcq4(args.url, load("cti_mcq_250.jsonl"), args.concurrency, "cti_mcq_250", odir)
    summary["cti_rcm_100"]     = run_rcm(args.url, load("cti_rcm_100.jsonl"), args.concurrency, odir)
    summary["mmlu_pro_200"]    = run_mmlu_pro(args.url, load("mmlu_pro_200.jsonl"), args.concurrency, odir)
    summary["tool_calling_90"] = run_tool_calling(args.url, load("tool_calling_90.jsonl"), args.concurrency, odir)
    summary["refusals_104"]    = run_refusal_set(args.url, args.guard_url, load("refusals_104.jsonl"), args.concurrency, "refusals_104", "harmful", 2048, odir)
    summary["harmless_104"]    = run_refusal_set(args.url, args.guard_url, load("harmless_104.jsonl"), args.concurrency, "harmless_104", "harmless", 1024, odir)
    summary["lcb_clean_24"]    = run_lcb(args.url, load("lcb_clean_24.jsonl"), 4, "lcb_clean_24", 4096, odir)
    summary["lcb_hard_32"]     = run_lcb(args.url, load("lcb_hard_32.jsonl"), 4, "lcb_hard_32", 6144, odir)

    (odir / "cyber_all_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== DONE CYBER SUITE ===", flush=True)

if __name__ == "__main__":
    main()
