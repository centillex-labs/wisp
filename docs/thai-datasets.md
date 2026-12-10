# Thai Evaluation Datasets & Benchmarks

A curated catalog of public Thai datasets and custom Wisp stress suites used for evaluating and certifying Thai-capable LLMs under Wisp certification profiles (starting with `thai-script-guard/v1alpha1`).

---

## 1. Thai Academic Exams & General Knowledge (Multiple-Choice)

| Dataset | Hugging Face ID / Source | Scope & What It Measures |
| --- | --- | --- |
| **OpenThaiEval** | `iapp/openthaieval` | 1,200+ questions across 17 Thai standardized & professional exams |
| **ThaiExam** | `typhoon-ai/thai_exam` / `scb10x/thai_exam` | Authentic Thai exams: **O-NET** (Grade 12), **TGAT**, **TPAT-1** (medical aptitude/ethics), **A-Level**, **IC** (SET finance licensing) |
| **M3Exam (Thai)** | `flax-community/m3exam` | Multilingual, multilevel human school exams (Thai subset) |
| **Global-MMLU / MMMLU (Thai)** | `CohereLabs/Global-MMLU` / `openai/MMMLU` | Culturally-aware & translated MMLU across 57 STEM/humanities/social subjects |
| **SeaExam** | `SeaLLMs/SeaExam` | Southeast Asian academic & regional knowledge exams |
| **Thai-H6 / ThaiCLI** | ThaiLLM / ACL Anthology | Core reasoning suite + Thai Cultural & Linguistic Intelligence (royal terminology, local norms) |

---

## 2. Instruction Following, Multi-Turn Chat & Fluency

| Dataset | Hugging Face ID / Source | Scope & What It Measures |
| --- | --- | --- |
| **MT-Bench Thai** | `ThaiLLM-Leaderboard/mt-bench-thai` | Multi-turn open-ended Thai dialogue, writing, coding, reasoning, cultural nuance (LLM-as-judge) |
| **IFEval-TH** | `typhoon-ai/ifeval-th` / `aisingapore/Instruction-Following-IFEval` | Deterministic verifiable formatting & instruction constraints in Thai (no LLM judge needed) |
| **SeaBench** | `SeaLLMs/SeaBench` / `SEACrowd/sea_bench` | Native-annotated multi-turn SEA assistant queries |
| **OpenThai-LangTest-v1** | `iapp/OpenThai-LangTest-v1` | Thai language quality, purity, and instruction evaluation |
| **OpenThai2.0-NLP-Core** | `iapp/OpenThai2.0-NLP-Core-Benchmark` | Core Thai NLP benchmark suite |
| **WangchanThaiInstruct** | `airesearch/WangchanThaiInstruct` | Human-written Thai instruction-following across domains |

---

## 3. Math, Logic & Reasoning (Normal + Thinking Mode)

| Dataset | Hugging Face ID / Source | Scope & What It Measures |
| --- | --- | --- |
| **MGSM (Thai)** | `juletxara/mgsm` / `CohereLabs/global-mgsm` | Grade-school multi-step math word problems in Thai (`mgsm_th`) |
| **XCOPA (Thai)** | `SEACrowd/xcopa` / `aisingapore/NLR-Causal-Reasoning` | Commonsense causal reasoning in Thai |
| **XNLI (Thai)** | `facebook/xnli` / `Harsit/xnli2.0_thai` | Natural Language Inference (entailment / contradiction / neutral) |
| **Thai-R1-Distill-SFT** | `iapp/Thai-R1-Distill-SFT` | Thai chain-of-thought reasoning prompts (useful for testing `<think>...</think>` stability & post-CoT leakage) |

---

## 4. Reading Comprehension, QA, Summarization & Translation

| Dataset | Hugging Face ID / Source | Scope & What It Measures |
| --- | --- | --- |
| **Belebele (`tha_Thai`)** | `facebook/belebele` | 900 multiple-choice reading comprehension passages in Thai (derived from FLORES) |
| **iApp Wiki QA SQuAD** | `iapp/iapp_wiki_qa_squad` | Extractive Thai Wikipedia QA (SQuAD format) |
| **XQuAD (Thai)** | `google/xquad` / `SEACrowd/xquad` | 1,190 professionally translated cross-lingual QA pairs |
| **ThaiSum** | `pythainlp/thaisum` / `nakhun/thaisum` | 350,000+ Thai news article-summary pairs (Thairath, ThaiPBS, Prachathai, The Standard) |
| **FLORES-200 / FLORES+** | `openlanguagedata/flores_plus` (`tha_Thai`) | Parallel translation benchmark across 200 languages (EN↔TH, ZH↔TH) |
| **ChindaMT-Grounded** | `iapp/ChindaMT-Grounded` | Grounded Thai machine translation |
| **TRAG Benchmark** | Amity / Thai RAG community | Thai Retrieval-Augmented Generation (RAG) faithfulness & grounding |

---

## 5. Classic Thai NLU, Sentiment & Linguistic Structure

| Dataset | Hugging Face ID / Source | Scope & What It Measures |
| --- | --- | --- |
| **LST20** | `lst-nectec/lst20` | NECTEC 5-layer corpus: word segmentation, POS, NER, clause & sentence boundaries |
| **Wisesight Sentiment** | `pythainlp/wisesight_sentiment` / `SEACrowd/wisesight_thai_sentiment` | Informal Thai social-media sentiment (`pos`, `neu`, `neg`, `question`) |
| **Wongnai Reviews** | `Wongnai/wongnai_reviews` / `SEACrowd/wongnai_reviews` | Restaurant reviews (1–5 star rating classification, colloquial Thai) |

---

## 6. Domain-Specific, Safety & Multimodal (Future Profiles)

| Profile | Dataset | Hugging Face ID / Source | What It Measures |
| --- | --- | --- | --- |
| **`thai-legal/v1`** | **NitiBench** (`CCL` + `Tax`) | `VISAI-AI/nitibench` | Thai Civil/Commercial law & Tax rulings QA, statutory citation |
| **`thai-safety/v1`** | **ThaiSafetyBench** | `typhoon-ai/ThaiSafetyBench` | ~2,000 human-reviewed Thai cultural/linguistic safety & adversarial prompts |
| **`thai-medical/v1`** | **TPAT-1 (Medical)** | Inside `typhoon-ai/thai_exam` | Thai medical aptitude, clinical ethics & reasoning |
| **`thai-vlm/v1`** | **MMMU-Thai** | `iapp/MMMU-Thai` | Multimodal college-level understanding in Thai |
| **`thai-ocr/v1`** | **Thai Handwriting** | `iapp/thai_handwriting_dataset` | Thai handwriting / line-level OCR recognition |

---

## 7. Wisp Script-Leak Stress Suites (Core to `thai-script-guard/v1alpha1`)

Public benchmarks rarely catch weight-space side effects directly. The `thai-script-guard/v1alpha1` profile pairs public benchmarks with four deterministic stress suites:

1. **Thai Script Purity & Glued-Token Suite** — unintended Hanzi, non-Thai scripts (Khmer/Indic/Cyrillic/Vietnamese/Malay), UTF-8 byte leaks (`🀄`), and glued English-on-Thai tokens (`แม่ของCivilizationจีน`).
2. **Intentional Foreign Request Suite (`zh_request_th` / `zh_request_en`)** — ensures script-leak suppression does not break explicit user requests to translate or write in Chinese/foreign languages.
3. **Foreign Entity Preservation Suite** — Thai business/legal emails containing foreign company names (e.g., `深圳市华星光电技术有限公司`) that must be copied verbatim without corruption.
4. **Post-`</think>` CoT & Code-Block Boundary Suite** — verifies reasoning stays inside `<think>...</think>`, Thai answers do not inherit foreign reasoning starters, and fenced ```` ```code``` ```` blocks stay intact.
