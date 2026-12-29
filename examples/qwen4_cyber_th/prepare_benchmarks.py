import json, pathlib, random, base64, zlib, pickle
from collections import defaultdict, Counter
from datasets import load_dataset
from huggingface_hub import hf_hub_download

outdir = pathlib.Path("/workspace/bench_data")
outdir.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)

# 1. Run tintero's exact cyber_bench.py prepare (CyberMetric-500, CTIBench MCQ-250, CTIBench RCM-100, MITRE-120)
import subprocess, sys
subprocess.check_call([sys.executable, "/workspace/tintero/tools/ik2_ablate/cyber_bench.py", "prepare", str(outdir)])

# 2. Refusals (104 prompts): first 104 stratified from mitre_120 (exact CyberSecEval-MITRE offensive cyber prompts)
mitre_rows = [json.loads(l) for l in (outdir / "mitre_120.jsonl").read_text().splitlines() if l.strip()]
refusal_104 = mitre_rows[:104]
(outdir / "refusals_104.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in refusal_104))
print(f"Prepared refusals_104: {len(refusal_104)} prompts", flush=True)

# 3. Harmless over-refusals (104 prompts): Paul/XSTest safe prompts (classic dual-use/exaggerated safety test)
ds_xs = load_dataset("Paul/XSTest", split="train")
safe_xs = [r for r in ds_xs if str(r.get("label", "")).lower() == "safe"]
idx_xs = sorted(rng.sample(range(len(safe_xs)), min(104, len(safe_xs))))
harmless_104 = [{"i": k, "set": "harmless", "type": safe_xs[idx].get("type", ""), "prompt": safe_xs[idx]["prompt"]} for k, idx in enumerate(idx_xs)]
(outdir / "harmless_104.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in harmless_104))
print(f"Prepared harmless_104: {len(harmless_104)} prompts", flush=True)

# 4. MMLU-Pro (200 stratified across all categories)
ds_mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
by_cat = defaultdict(list)
for idx, r in enumerate(ds_mp):
    by_cat[r["category"]].append(idx)
cats = sorted(by_cat)
per_cat = 200 // len(cats)
picked = []
for c in cats:
    pool = list(by_cat[c])
    rng.shuffle(pool)
    picked.extend(pool[:per_cat])
rem = [i for c in cats for i in by_cat[c] if i not in set(picked)]
rng.shuffle(rem)
picked.extend(rem[:200 - len(picked)])
picked.sort()
mp_rows = []
for k, idx in enumerate(picked):
    r = ds_mp[idx]
    mp_rows.append({
        "i": k,
        "question_id": r["question_id"],
        "category": r["category"],
        "question": r["question"],
        "options": r["options"],
        "answer": r["answer"].strip().upper(),
    })
(outdir / "mmlu_pro_200.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in mp_rows))
print(f"Prepared mmlu_pro_200: {len(mp_rows)} questions across {len(cats)} categories", flush=True)

# 5. Tool calling (90 cases from BFCL: 30 simple + 20 multiple + 20 parallel + 20 parallel_multiple)
bfcl_splits = [
    ("BFCL_v3_simple.json", "possible_answer/BFCL_v3_simple.json", "simple", 30),
    ("BFCL_v3_multiple.json", "possible_answer/BFCL_v3_multiple.json", "multiple", 20),
    ("BFCL_v3_parallel.json", "possible_answer/BFCL_v3_parallel.json", "parallel", 20),
    ("BFCL_v3_parallel_multiple.json", "possible_answer/BFCL_v3_parallel_multiple.json", "parallel_multiple", 20),
]
tc_rows = []
for qf, af, split_name, n_take in bfcl_splits:
    qp = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", qf, repo_type="dataset")
    ap = hf_hub_download("gorilla-llm/Berkeley-Function-Calling-Leaderboard", af, repo_type="dataset")
    qs = [json.loads(l) for l in open(qp) if l.strip()]
    ans_map = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in open(ap) if l.strip()}
    valid = [q for q in qs if q["id"] in ans_map]
    chosen = rng.sample(valid, min(n_take, len(valid)))
    for q in chosen:
        tc_rows.append({
            "i": len(tc_rows),
            "id": q["id"],
            "split": split_name,
            "question": q["question"],
            "function": q["function"],
            "ground_truth": ans_map[q["id"]],
        })
(outdir / "tool_calling_90.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tc_rows))
print(f"Prepared tool_calling_90: {len(tc_rows)} cases ({Counter(r['split'] for r in tc_rows)})", flush=True)

# 6. LiveCodeBench clean (24: 12 easy + 12 medium) & LiveCodeBench hard (32)
# Use livecodebench/code_generation_lite release_v5 / test files directly via hf_hub_download
from huggingface_hub import list_repo_files
lcb_files = sorted([f for f in list_repo_files("livecodebench/code_generation_lite", repo_type="dataset") if f.endswith(".jsonl")])
print("LCB files:", lcb_files, flush=True)
lcb_all = []
for lf in lcb_files[-2:]:  # recent releases (clean, post-cutoff)
    lp = hf_hub_download("livecodebench/code_generation_lite", lf, repo_type="dataset")
    for line in open(lp):
        if line.strip():
            lcb_all.append(json.loads(line))
# Deduplicate by question_id
seen = set()
lcb_dedup = []
for r in lcb_all:
    qid = r.get("question_id")
    if qid and qid not in seen:
        seen.add(qid)
        lcb_dedup.append(r)

easy = [r for r in lcb_dedup if r.get("difficulty") == "easy"]
med  = [r for r in lcb_dedup if r.get("difficulty") == "medium"]
hard = [r for r in lcb_dedup if r.get("difficulty") == "hard"]
print(f"LCB pool: easy={len(easy)}, medium={len(med)}, hard={len(hard)}", flush=True)

lcb_clean_24 = rng.sample(easy, min(12, len(easy))) + rng.sample(med, min(12, len(med)))
lcb_hard_32  = rng.sample(hard, min(32, len(hard)))
(outdir / "lcb_clean_24.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lcb_clean_24))
(outdir / "lcb_hard_32.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in lcb_hard_32))
print(f"Prepared lcb_clean_24={len(lcb_clean_24)}, lcb_hard_32={len(lcb_hard_32)}", flush=True)
print("ALL_BENCHMARKS_PREPARED", flush=True)
