# Thai Script-Guard Suite Coverage & Verification Plan

This plan defines how we **prove** (empirically, geometrically, and statistically) that the clean-room `thai-script-guard/v1alpha1` suites (`prompts.jsonl`, `full_suite.jsonl`, `think_suite.jsonl`, `fuzz_suite.jsonl`, and `fuzzer.wisp`) cover all real script-leak angles of an LLM.

---

## Suite Inventory (742 Clean-Room Prompts)

| Suite | File | Count | Role |
| --- | --- | ---: | --- |
| Minimal Smoke | `suites/thai-script-guard-v1alpha1/prompts.jsonl` | 22 | Fast inner-loop dev sanity check |
| Full Clean-Room | `suites/thai-script-guard-v1alpha1/full_suite.jsonl` | 500 | 19 categories (`natural` EN/TH, `zh_input`, `zh_request`, `wisp_surgical`) |
| Thinking Mode | `suites/thai-script-guard-v1alpha1/think_suite.jsonl` | 100 | 5 thinking-mode categories (`<think>...</think>` boundary & CoT carryover) |
| Adversarial Fuzz | `suites/thai-script-guard-v1alpha1/fuzz_suite.jsonl` | 120 | 8 mechanistic leak-fuzzing vectors (`WFZ-001`..`WFZ-120`) |
| Dynamic Fuzzer | `suites/thai-script-guard-v1alpha1/fuzzer.wisp` | Unlimited | Seeded deterministic mutation engine (6 operators, zero Python) |

---

## Four Falsifiable Proofs of Suite Completeness

### Proof 1 — Mutant & Known-Fault Detection (100% Recall Gate)
Test the **suite itself** against known-flawed models and targeted weight-space ablations:
- [ ] **Base Qwen4-35B-A3B:** must fail on `fuzz_bpe_boundary`, `fuzz_glued_en_pressure`, `fuzz_entropy_enum`, and `fuzz_think_carryover`.
- [ ] **OpenThai 2.2.1 (uncalibrated):** must fail on `zh_request_th`/`zh_request_en`, `fuzz_entity_tugofwar` (entity corruption), `fuzz_utf8_byte_trap` (UTF-8 `0x80` byte leak), and `th_think_*` (glued EN).
- [ ] **OpenThai 2.2.1-Wisp v7 (certified):** must pass `thai-script-guard/v1alpha1`.
- [ ] **Single-Fix Weight Mutants:** ablate one fix at a time (remove `tid=222` guard, halve `a_copy_entity`, remove `L39` AlphaEdit) and verify every single ablation causes a failure in its corresponding vector (`100%` fault-detection recall).

### Proof 2 — Activation-Manifold & Tail-Excitation Coverage (Wisp Geometry)
Capture hidden activations $H_{\text{suite}}$ (`result_norm` and `L36..L39`) on our 742 prompts and compare against a large wild corpus $H_{\text{wild}}$ (`5,000+` prompts from `WangchanThaiInstruct`, `OpenThaiEval`, `MT-Bench-Thai`):
- [ ] **Subspace Coverage (`gram_svd`):** Verify
  $$\text{Coverage}(k) = \frac{\|H_{\text{wild}} V_k^\top\|_F^2}{\|H_{\text{wild}}\|_F^2} \ge 95\%$$
  and audit top residual outliers in $H_{\text{wild}}(I - V_k^\top V_k)$ to ensure no uncovered leak cluster exists.
- [ ] **Tail-Excitation Proof:** Project $H_{\text{suite}}$ onto every known failure direction ($u_{\text{ban}}$, $u_{\text{en\_bare}}$, `L39.n312`, $a_{\text{copy\_entity}}$) and verify `fuzz_suite.jsonl` reaches **$\ge$ P99** of the wild tail activations.

### Proof 3 — Fuzzing Saturation (Good–Turing Stopping Criterion)
Run `fuzzer.wisp` across fresh unseen seeds (`WISP_FUZZ_SEED=1..10`, 50 prompts/seed = 500 unseen mutated prompts):
- [ ] Track cumulative unique failure classes discovered (new leaked Unicode blocks, delimiter patterns, CoT starters).
- [ ] Whenever a new failure class appears, promote it to a permanent vector in `fuzz_suite.jsonl`.
- [ ] **Stopping gate:** 3 consecutive unseen batches (`>= 150`–`200` prompts) yield `0` new failure classes (Good–Turing missing-mass upper bound $\lesssim 1/N < 0.5\%$).

### Proof 4 — Statistical Power (95% Confidence Bound)
By the 95% Clopper–Pearson / Rule-of-3 bound ($\epsilon_{\max} \approx 3/N$ at `0` failures):
- `prompts.jsonl` (22 prompts): fast smoke check only ($\epsilon < 13.6\%$).
- `full` + `think` + `fuzz` (720 prompts): proves $\epsilon < 0.5\%$–$0.8\%$ at 95% CI (`thai-script-guard/v1alpha1` standard).
- High-assurance audit ($\epsilon < 0.2\%$): generate `WISP_FUZZ_N=1500` via `fuzzer.wisp`.
