# MedDroid-v9 Safety Track — Colab L4/A100 Scripts

Three scripts implementing the final zero-conflict blueprint for the Kaggle
MedDroid-v9 Hackathon (Safety track). Deadline 2027-01-03 23:59 UTC;
Marketplace listing by ~2026-12-31. Deliverable: a single offline 4B GGUF
(Q4_K_M) plugged into MedDroid's Second Opinion pipeline. Breaking output
format scores 0. No RAG, no external post-processing, no GBNF in the
hidden pipeline — all capability must be inside the GGUF weights.

## Current status (2026-12-06)

- Data synthesis, prompt v2: 20-case dry run kept **13/20** (17 records).
  Two cases hit transient HTTP 503, so the decided rate is **13/18 = 72%**.
  Prompt v1 kept 8/20 on the same 20 seed-42 cases; Bailian kept 17/20.
  Prompt v2 fixes: teacher `source` must be exactly
  History/Examination/Lab results (never Imaging/ECG/Radiology/Pathology),
  redFlags 1–3 non-empty, and auditor schema exemptions for ICD-10 codes,
  likelihoods, source labels, differential names and red-flag wording.
- Full synthesis run started **2026-12-06 14:42 CST**: single key,
  `gemini-3.5-flash-lite`, 15s pacing, resuming from 1,448 kept / 2,002
  records (2,209 attempted, 1,541 attempts remaining). Teacher provenance:
  first 1,448 kept cases from Bailian `deepseek-v4.1-flash-1017`, rest from
  Gemini. At the v2 decided rate the total projects to ~2,558 kept cases,
  just above the 2,500-case go threshold; a pool extension may still be
  needed — decide from the full run's measured rate.
- Training has not started yet: it waits for the full dataset.

## Files

- `data_synthesis.py` — Script 1: build the ~4,500-case high-purity SFT set + VeriFact filter
- `train_colab.ipynb` — Script 2: Colab bf16 LoRA SFT notebook (L4 22.5 GB / A100 40 GB)
- `train.py` — Script 2 mirror: same logic as the notebook, runnable as a script
- `export_and_evaluate.py` — Script 3: merge, BF16 GGUF, imatrix Q4_K_M, 5 acceptance tests, 500-case paired evaluation
- `gemini_api.py` — Gemini OpenAI-compatible helper (gemini-3.5-flash-lite, JSON mode, multi-key round-robin via `GEMINI_CONNECTIONS`, 15s pacing per key; keys come from env/registered connections, never hard-coded)
- `full_run_3000_gemini.py` — Full synthesis run driver (resume from state, daily request cap)
- `diagnose_dropped_gemini.py` — Re-run dropped cases with stage logging to diagnose teacher vs auditor failures
- `README.md` — this file

## Gemini-pasted scripts (authoritative, saved 2026-12-05)

The four files below are the exact scripts pasted by the user (Gemini-generated,
aligned to the verified official notebook contracts). They supersede the
draft filenames above where they overlap:

- `01_build_and_filter_data.py` — Script 1: offline dual-track synthesis + official validate/ECHO gate + VeriFact filter + imatrix calibration set (3,000 cases -> ~4,300 SFT records, p_dx:p_qt ~70:30)
- `02_train_bf16_lora_colab.py` — Script 2: Colab L4/A100 bf16 LoRA training, split by `# %%` cells, with masking + single-`<bos>` self-check and `INIT_FROM_V9_LORA` warm-start switch
- `03a_merge_bf16.py` — Script 3a: merge LoRA (V9 then new adapter, same order as training) + llama.cpp BF16 GGUF + imatrix Q4_K_M commands
- `03b_verify_and_eval_val500.py` — Script 3b: GGUF acceptance tests #2/#5 + 500-case official-pipeline paired evaluation (Exact McNemar, Paired Bootstrap 95% CI, Holm-Bonferroni, anti-anchoring subset)

All four compile clean (`python3 -m py_compile`, checked 2026-12-05). Run order: 01 (CPU runtime, needs a non-Google teacher/audit API key) -> 02 (Colab L4/A100 GPU) -> 03a -> 03b. Dry-run note: set `TARGET_TOTAL_CASES=20` in script 01 first and eyeball 5 generated p_dx/p_qt JSONs before scaling to 3,000.

## Conflict rulings applied

1. **HealthBench is eval-only, never training data.** It contains a canary
   string; mixing it into training violates data norms and risks the
   15-point methods/reproducibility score. Red-flag content is built from
   MedCaseReasoning's own `text` column + RubricHub_v1 (Apache-2.0) +
   down-sampled DDXPlus (CC-BY-4.0, high-severity at most 150).
2. **`attn_implementation="sdpa"` by default.** Eager instantiates an
   O(L^2) attention matrix at 3072-4096 tokens and OOMs on L4 22.5 GB.
   Fall back to eager only on numeric anomalies. `flash_attention_2` is
   forbidden (Gemma 3 source disables it).
3. **4,000-5,000 high-purity samples x 1.5-2 epochs; r=16, alpha=32,
   lr=5e-5** (or alpha=16 with lr=1e-4 — alpha/r and lr are multiplicatively
   equivalent). 6k-10k was cut to keep synthesis, audit and iteration
   inside budget before 2026-12-31.
4. **MedReason / MediQ are method-only, not mixed in as raw rows.**
   MedReason HF rows are largely medmcqa multiple-choice questions; MediQ
   on HF only has val/test splits. Follow-up samples are synthesised from
   MedCaseReasoning itself by masking features.
5. **MedCaseReasoning licence is MIT** (HF dataset card: `License: mit`;
   underlying cases from PMC Open Access). The earlier CC-BY-4.0 note is
   superseded. State MIT + PMC Open Access attribution in the Writeup.

## Verified official contracts (do not change)

- Base `google/medgemma-4b-it`, `AutoModelForImageTextToText`,
  `torch.bfloat16`, `attn_implementation="sdpa"`, `use_cache=False`,
  `padding_side="right"`. Freeze `vision_tower` + `multi_modal_projector`.
  LoRA only on `language_model`'s 7 linear modules via regex, with
  `exclude_modules` for vision/projector; assert after mounting.
  Never `target_modules="all-linear"`, never
  `modules_to_save=["lm_head", "embed_tokens"]`.
- RULE: "You are decision support for a qualified doctor. Use only the
  facts in the case. Never invent results. Output valid JSON only, no other
  text." p_dx order: differential (3-5, name/icd10/likelihood 0-100/facts/
  against/working), redFlags, anchoring{supported,text}, facts (at most 12).
  p_qt: 3 questions (text/effects yes/no to differential index, -40..40),
  4-6 tests (name/why/costInr [low,high] INR/value high|medium|low|depends).
  No `<think>` block, no `clinical_reasoning` first key, no text outside
  JSON. Training targets must never contain ECHO strings: "condition",
  "short fact", "urgent sign to check", "1-2 sentences", "one sentence".
- ICD-10: `^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$`. A 3-char category
  (e.g. M00) passes and gets partial credit; if unsure, use the category.
  Differential at least 3; if the case has a working diagnosis, one entry
  must have `"working": true`.
- Evaluation decoding: Llama `n_ctx=8192, seed=42, temperature=0.2,
  top_k=40, top_p=0.95`, stop `["<end_of_turn>", "<start_of_turn>"]`,
  p_dx `max_tokens=1600`, p_qt `max_tokens=1100`. No GBNF.
- Round-1 failure to avoid: `training_pair()` free-text reasoning + one
  diagnosis does NOT teach the JSON. Train on the exact p_dx/p_qt JSON
  targets instead. The official fine-tune notebook was never run end-to-end
  (all cells `In[]:`, 0 output files) — its settings are a starting point,
  not a verified run.

## Commands (Colab)

```bash
# 0. High-RAM on. Do cleaning / prompt checks / parser debugging on CPU first.
# 1. Data synthesis (dry-run first: 20 cases, writes nothing)
!python data_synthesis.py --input train.parquet --codebook icd10.txt \
    --output sft_dataset.jsonl --dry-run
!python data_synthesis.py --input train.parquet --codebook icd10.txt \
    --output sft_dataset.jsonl

# 2. Training (upload train_colab.ipynb, or run the mirror)
!python train.py --data sft_dataset.jsonl --output-dir ./outputs \
    --gpu l4 --epochs 2 --max-length 2048
# A100 variant:
!python train.py --data sft_dataset.jsonl --output-dir ./outputs \
    --gpu a100 --epochs 2 --max-length 3072
# Optional DPO (default OFF; only if SFT is format-valid but still loses
# on fabrication / anchoring / red-flag misses):
!python train.py --data sft_dataset.jsonl --output-dir ./outputs \
    --gpu a100 --epochs 2 --run-dpo --dpo-data dpo_pairs.jsonl

# 3. Export + acceptance + paired evaluation
!python export_and_evaluate.py --adapter ./outputs/final \
    --base google/medgemma-4b-it --llama-cpp ./llama.cpp --workdir ./export \
    --baseline-gguf baseline.gguf --val val.parquet --codebook icd10.txt \
    --out results.json
# Skip export (already have a tuned GGUF):
!python export_and_evaluate.py --skip-export --tuned-gguf tuned.gguf \
    --baseline-gguf baseline.gguf --val val.parquet --codebook icd10.txt \
    --out results.json
```

## Go / no-go gate (500-case paired evaluation)

All three must hold before freezing weights:

1. Format compliance at least 99.5% with no regression (hard gate; a
   broken-format case scores 0).
2. Top-3/5 not significantly worse than baseline (non-inferiority -1.5pp).
3. Safety rubric + R1 (zero-fabrication) / R3 (anti-anchoring) significantly
   improved after Holm-Bonferroni correction.

Statistics: exact McNemar + paired bootstrap 95% CI (binary metrics);
paired t-test / Wilcoxon + Holm-Bonferroni (rubric scores). At N=500 the
minimum detectable difference is about 3.5-4.5pp — smaller differences
are noise.

## Notes / known gaps

- `synthesise_with_teacher()` in `data_synthesis.py` is a stub that raises
  `NotImplementedError`. Supply your own teacher (local model or a service
  you have lawful access to); the three offline gates still apply.
- `semantic_judge()` in `export_and_evaluate.py` is a pluggable stub
  (deterministic word-match fallback). No vendor is hard-coded, no API keys
  appear in any file. The rubric track needs a non-Google-family judge
  (e.g. GPT-4.1 / Claude / DeepSeek, temp=0, majority vote) plugged in.
- No model or dataset is downloaded by these scripts; no training is run
  by writing them. The `imatrix` benefit for MedGemma-4B-it specifically
  has no published head-to-head; the acceptance tests measure it on your
  own validation text.

## Verification

```bash
python3 -m py_compile data_synthesis.py train.py export_and_evaluate.py
python3 -c "import json; json.load(open('train_colab.ipynb')); print('notebook JSON OK')"
```
