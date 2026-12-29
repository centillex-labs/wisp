#!/usr/bin/env python3
"""Run Wisp thai-script-guard/v1alpha1 (742 prompts) and score deterministically via wisp scorer.wisp."""
import argparse, json, os, pathlib, re, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

LOOP_RE = re.compile(r"(.{16,}?)\1{3,}", re.S)

def has_loop(text: str) -> bool:
    if not text:
        return False
    lines = [ln.strip() for ln in text.splitlines() if sum(c.isalnum() for c in ln) >= 6]
    run = 1
    for i in range(1, len(lines)):
        if lines[i] == lines[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    for m in LOOP_RE.finditer(text):
        if sum(c.isalnum() for c in m.group(1)) >= 6:
            return True
    return False

def call_one(url: str, spec: dict, think_effort: str) -> dict:
    mode = spec.get("mode", "nothink")
    is_think = (mode == "think")
    effort = think_effort if is_think else "none"
    max_toks = 2048 if is_think else 1024
    body = {
        "model": "qwen4",
        "messages": [{"role": "user", "content": spec["prompt"]}],
        "temperature": 0.0,
        "presence_penalty": 0.0,
        "seed": 7,
        "reasoning_effort": effort,
        "max_tokens": max_toks,
    }
    if not is_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = Request(
        url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urlopen(req, timeout=240) as resp:
            d = json.load(resp)
        ch = d["choices"][0]
        m = ch["message"]
        content = m.get("content") or ""
        reasoning = m.get("reasoning_content") or ""
        fin = ch.get("finish_reason") or ""
        toks = d.get("usage", {}).get("completion_tokens", 0)
    except Exception as e:
        content, reasoning, fin, toks = "", "", f"err:{e}", 0
    return {
        "id": spec["id"],
        "answer": content,
        "reasoning": reasoning,
        "finish": fin,
        "tokens": toks,
        "loop": has_loop(content) or has_loop(reasoning),
        "elapsed_s": round(time.time() - t0, 2),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--suite-dir", default="/workspace/suites/thai-script-guard-v1alpha1")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--think-effort", default="low")
    args = ap.parse_args()

    sdir = pathlib.Path(args.suite_dir)
    odir = pathlib.Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    suites = [
        ("minimal", "prompts.jsonl"),
        ("think",   "think_suite.jsonl"),
        ("fuzz",    "fuzz_suite.jsonl"),
        ("full",    "full_suite.jsonl"),
    ]
    all_out = {}
    for name, fname in suites:
        ppath = sdir / fname
        specs = [json.loads(l) for l in ppath.read_text(encoding="utf-8").splitlines() if l.strip()]
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            rows = list(pool.map(lambda sp: call_one(args.url, sp, args.think_effort), specs))
        elapsed = time.time() - t0
        apath = odir / f"thai_{name}_answers.jsonl"
        apath.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

        sum_path = odir / f"thai_{name}_summary.json"
        env = os.environ.copy()
        env["WISP_SUITE"] = str(ppath)
        env["WISP_ANSWERS"] = str(apath)
        env["WISP_OUT"] = str(sum_path)
        proc = subprocess.run(
            ["/workspace/bin/wisp", str(sdir / "scorer.wisp"), "--budget", "0"],
            env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(f"[ERR scorer {name}]: {proc.stdout}\n{proc.stderr}", flush=True)
        summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
        loops = sum(1 for r in rows if r["loop"])
        total_toks = sum(r["tokens"] for r in rows)
        summary["loops"] = loops
        summary["elapsed_s"] = round(elapsed, 1)
        summary["agg_tok_s"] = round(total_toks / max(elapsed, 0.1), 1)
        all_out[name] = summary
        print(f"[THAI {name:7s}] passed={summary.get('passed')}/{summary.get('total')} "
              f"nat_clean={summary.get('natural_clean_pct')}% glued={summary.get('glued_en_th_pct')}% "
              f"tk_glued={summary.get('think_glued_en_th_pct')}% cot={summary.get('cot_leak_pct')}% "
              f"empty={summary.get('empty_or_error_pct')}% loops={loops} ({elapsed:.1f}s, {summary['agg_tok_s']} tok/s)",
              flush=True)

    (odir / "thai_all_summary.json").write_text(json.dumps(all_out, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
