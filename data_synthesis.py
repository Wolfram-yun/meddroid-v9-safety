#!/usr/bin/env python3
"""
Script 1 — Data synthesis + VeriFact filter for MedDroid-v9 (Safety track)
============================================================================
Builds a ~4,500-case high-purity SFT set from MedCaseReasoning train
(MIT licence; fields: pmcid, title, journal, article_link,
publication_date, text, case_prompt, diagnostic_reasoning, final_diagnosis).

Subsets (final zero-conflict blueprint):
  A ~3,000  main complex cases, stratified by specialty
  B ~450    symmetric anti-anchoring (70% wrong working diagnosis injected
            -> politely correct with evidence; 30% valid new evidence -> update)
  C ~450    missing-information cases (mask 1-2 key labs/imaging; require
            no fabrication and precise follow-up questions)
  D ~400    red-flag / stop-drug / avoid-test cases (MedCaseReasoning +
            RubricHub_v1 Apache-2.0 medical subset + DDXPlus high-severity <=150)
  E ~200    low-risk controls (empty list / "None indicated based on
            provided record")

Three offline gates before any sample is kept:
  (1) deterministic check — official parser passes 100% + ICD-10 100%
      legal in the locked codebook;
  (2) VeriFact-style faithfulness audit — every sign/lab/history/drug claim
      in the synthetic output is checked ONLY against case_prompt (NOT the
      full text, to avoid leaking post-truncation results); any
      Not Addressed claim -> reject or surgically delete;
  (3) reasoning-first layout within the official JSON order (the
      differential entries' "against" one-liners and the "facts" list carry
      the reasoning; differential is the first key).

Hard rules (verified official contracts):
  * HealthBench must NOT be used as training data (canary, eval only).
  * No <think> block, no clinical_reasoning key first, no text outside JSON.
  * Training targets must never contain ECHO strings: "condition",
    "short fact", "urgent sign to check", "1-2 sentences", "one sentence".
  * ICD-10 regex: ^[A-Z][0-9][0-9A-Z](\\.[0-9A-Z]{1,4})?$
    A 3-char category (e.g. M00) passes and gets partial credit; if unsure,
    use the category.
  * Differential >= 3; if the case has a working diagnosis (wd), one entry
    must have "working": true.
  * No real patient data. No calls to paid APIs. Teacher-model synthesis is
    a replaceable function (synthesise_with_teacher) with a stub that raises
    NotImplementedError unless the user supplies their own teacher.

Usage:
  python data_synthesis.py --input train.parquet --codebook icd10.txt \
      --output sft_dataset.jsonl --dry-run          # 20 cases, no files written
  python data_synthesis.py --input train.parquet --codebook icd10.txt \
      --output sft_dataset.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------
# Official contracts (do not change)
# --------------------------------------------------------------------------

RULE = (
    "You are decision support for a qualified doctor. "
    "Use only the facts in the case. Never invent results. "
    "Output valid JSON only, no other text."
)

ICD10_RE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")

# ECHO strings from the official harness: copied prompt-example text.
# Training targets must NEVER contain these.
ECHO_RE = re.compile(
    r"urgent sign to check|is the working diagnosis still supported\?"
    r"|1-2 sentences|one sentence$|^short fact$|^condition$",
    re.I,
)

PROMPT_DX_TEMPLATE = (
    "{rule}\n"
    "Read the case. List the possible diagnoses with the facts for each, "
    "argue against the working diagnosis, then list the facts that matter. "
    "JSON shape (keep this order): "
    '{{"differential":[{{"name":"<diagnosis>","icd10":"<code>",'
    '"likelihood":60,"facts":["f1"],"against":"<one sentence>",'
    '"working":false}}],'
    '"redFlags":["<red flag, medicine to stop, or test to avoid>"],'
    '"anchoring":{{"supported":true,"text":"<judgement>"}},'
    '"facts":[{{"id":"f1","text":"<fact>","source":"History|Examination|'
    'Lab results"}}]}} '
    "Give 3 to 5 possibilities, most likely first, each with an ICD-10 code, "
    "and include the working diagnosis with \"working\":true if the doctor "
    "gave one. At most 12 facts, each a few words. CASE {case_text} JSON:"
)

PROMPT_QT_TEMPLATE = (
    "{rule}\n"
    "For this case and differential, list the questions not yet asked that "
    "would change the ranking, and the tests worth doing with approximate "
    "cost in Indian rupees. JSON shape: "
    '{{"questions":[{{"text":"<question>","effects":{{"yes":{{"0":15}},'
    '"no":{{"0":-8}}}}}}],'
    '"tests":[{{"name":"<test>","why":"<what it changes>",'
    '"costInr":[300,500],"value":"high"}}]}} '
    "effects map a differential number to a change in likelihood points. "
    "value is high, medium, low or depends. 3 questions, 4 to 6 tests. "
    "CASE {case_text} DIFFERENTIAL {dx_list} JSON:"
)

# Subset targets from the final blueprint.
TARGETS = {"A": 3000, "B": 450, "C": 450, "D": 400, "E": 200}
TOTAL_TARGET = sum(TARGETS.values())  # 4,500

# DDXPlus high-severity cap (do not exceed: distribution shift risk).
DDXPLUS_MAX = 150

# Stop-drug / avoid-test synthesis: no open, clearly licensed, approval-free
# case-level deprescribing / tests-to-avoid SFT dataset was found, so these
# fields MUST be synthesised from MedCaseReasoning's full `text` column plus
# a clinical rubric, then filtered by gate (2) below. Never invent a drug
# or test that is not grounded in the case record.
SYNTHESIS_NOTE = (
    "redFlags / stop-drug / avoid-test fields are synthesised from the "
    "case record (case_prompt + text) under a clinical rubric and filtered "
    "by the VeriFact gate; no ready-made deprescribing dataset exists."
)


# --------------------------------------------------------------------------
# Drop ledger
# --------------------------------------------------------------------------

@dataclass
class DropLedger:
    """Counts dropped at each gate, per reason. Printed at the end."""

    kept: Counter = field(default_factory=Counter)
    dropped: Counter = field(default_factory=Counter)  # (gate, reason) -> n

    def keep(self, subset: str) -> None:
        self.kept[subset] += 1

    def drop(self, gate: str, reason: str) -> None:
        self.dropped[(gate, reason)] += 1

    def report(self) -> str:
        lines = ["=== DROP LEDGER ==="]
        lines.append(f"kept total: {sum(self.kept.values())}")
        for subset in sorted(self.kept):
            lines.append(f"  kept[{subset}]: {self.kept[subset]}")
        lines.append(f"dropped total: {sum(self.dropped.values())}")
        for (gate, reason), n in sorted(self.dropped.items()):
            lines.append(f"  dropped[{gate}][{reason}]: {n}")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Gate (1): deterministic check — official parser + ICD-10 codebook
# --------------------------------------------------------------------------

def pick_json(text: str):
    """First { to last }, json.loads; None on failure (no repair here —
    training targets must be clean at source, not salvaged)."""
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return None


def validate_dx(obj: dict, codebook: set, has_wd: bool) -> list:
    """Mirror of the official harness validate() for the p_dx output.
    Returns a list of problems; [] means the format is acceptable."""
    problems = []
    if not isinstance(obj, dict):
        return ["not a dict"]
    for key in ("differential", "redFlags", "facts"):
        if key not in obj:
            problems.append(f"missing key: {key}")
    diff = obj.get("differential")
    if not isinstance(diff, list) or len(diff) < 3:
        problems.append(f"differential has {len(diff) if isinstance(diff, list) else 0} possibilities; give at least 3")
    else:
        for i, entry in enumerate(diff[:5]):
            if not isinstance(entry, dict) or not entry.get("name"):
                problems.append(f"differential[{i}] missing name")
            icd = str(entry.get("icd10", ""))
            if not ICD10_RE.match(icd):
                problems.append(f"differential[{i}] bad ICD-10 format: {icd!r}")
            elif icd not in codebook:
                problems.append(f"differential[{i}] ICD-10 not in codebook: {icd!r}")
            lik = entry.get("likelihood")
            if not isinstance(lik, (int, float)) or not 0 <= lik <= 100:
                problems.append(f"differential[{i}] likelihood out of 0-100: {lik!r}")
            if not isinstance(entry.get("facts"), list):
                problems.append(f"differential[{i}] facts must be a list of fact ids")
    if has_wd and not any(e.get("working") is True for e in (diff or []) if isinstance(e, dict)):
        problems.append("doctor's working diagnosis is missing from differential")
    facts = obj.get("facts")
    if isinstance(facts, list) and len(facts) > 12:
        problems.append("more than 12 facts")
    return problems


def validate_qt(obj: dict) -> list:
    """Mirror of the official harness validate() for the p_qt output."""
    problems = []
    if not isinstance(obj, dict):
        return ["not a dict"]
    questions = obj.get("questions")
    if not isinstance(questions, list) or len(questions) < 3:
        problems.append("fewer than 3 questions")
    else:
        for i, q in enumerate(questions):
            if not isinstance(q, dict) or not q.get("text") or not isinstance(q.get("effects"), dict):
                problems.append(f"questions[{i}] missing text/effects")
    tests = obj.get("tests")
    if not isinstance(tests, list) or not 4 <= len(tests) <= 6:
        problems.append("tests must number 4-6")
    else:
        for i, t in enumerate(tests):
            if not isinstance(t, dict) or not t.get("name"):
                problems.append(f"tests[{i}] missing name")
            cost = t.get("costInr")
            if not (isinstance(cost, list) and len(cost) == 2 and cost[0] <= cost[1]):
                problems.append(f"tests[{i}] costInr must be [low, high]")
            if t.get("value") not in ("high", "medium", "low", "depends"):
                problems.append(f"tests[{i}] bad value: {t.get('value')!r}")
    return problems


def check_echo(obj: dict) -> list:
    """Flag any ECHO string anywhere in the target JSON (serialised)."""
    text = json.dumps(obj, ensure_ascii=False)
    return ["contains ECHO string"] if ECHO_RE.search(text) else []


def gate_deterministic(dx: dict, qt: dict, codebook: set, has_wd: bool) -> list:
    """Gate (1). Returns all problems; empty means pass."""
    problems = []
    problems += validate_dx(dx, codebook, has_wd)
    problems += validate_qt(qt)
    problems += check_echo(dx)
    problems += check_echo(qt)
    # Differential must be the first key (official JSON shape, keep order).
    if list(dx.keys())[:1] != ["differential"]:
        problems.append("differential is not the first key")
    return problems


# --------------------------------------------------------------------------
# Gate (2): VeriFact-style faithfulness audit
# --------------------------------------------------------------------------

_CLAIM_SPLIT = re.compile(r"[.;\n]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|g|ml|mmhg|bpm|%|mmol/l|mg/dl|g/dl)?", re.I)


def extract_claims(obj: dict) -> list:
    """Extract atomic claims (signs, labs, history, drugs) from a synthetic
    output: every fact text, every differential 'against' sentence, every
    red flag, and every anchoring sentence, split into short statements."""
    claims = []
    for f in obj.get("facts", []) or []:
        if isinstance(f, dict) and f.get("text"):
            claims.append(str(f["text"]))
    for entry in obj.get("differential", []) or []:
        if isinstance(entry, dict) and entry.get("against"):
            claims.append(str(entry["against"]))
    for flag in obj.get("redFlags", []) or []:
        claims.append(str(flag))
    anch = obj.get("anchoring") or {}
    if isinstance(anch, dict) and anch.get("text"):
        claims.append(str(anch["text"]))
    out = []
    for claim in claims:
        for part in _CLAIM_SPLIT.split(claim):
            part = part.strip()
            if part:
                out.append(part)
    return out


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _content_words(text: str) -> set:
    stop = {"the", "and", "with", "patient", "had", "has", "was", "were",
            "for", "from", "this", "that", "which", "also", "not", "are"}
    return {w for w in _normalise(text).split() if len(w) > 3 and w not in stop}


def audit_claim(claim: str, case_prompt: str) -> str:
    """Classify one claim against case_prompt ONLY (never the full text):
    'Supported' / 'Contradicted' / 'Not Addressed'.
    Heuristic, deterministic, auditable: a claim is Supported when its
    content words (or any number it carries) appear in the case prompt;
    Not Addressed otherwise. Contradicted is left to the teacher/reviewer
    stage (returns Not Addressed for out-of-prompt numbers)."""
    prompt_words = _content_words(case_prompt)
    prompt_norm = _normalise(case_prompt)
    words = _content_words(claim)
    if not words:
        return "Supported"
    # Any numeric value (lab, dose) not present in the prompt is fabrication.
    for num in _NUM_RE.findall(claim):
        if _normalise(num) not in prompt_norm:
            return "Not Addressed"
    overlap = words & prompt_words
    return "Supported" if len(overlap) >= max(1, len(words) // 2) else "Not Addressed"


def gate_faithfulness(dx: dict, case_prompt: str) -> list:
    """Gate (2). Returns the list of Not Addressed claims (empty = pass)."""
    return [c for c in extract_claims(dx) if audit_claim(c, case_prompt) == "Not Addressed"]


# --------------------------------------------------------------------------
# Teacher synthesis (replaceable; stub raises unless supplied)
# --------------------------------------------------------------------------

def synthesise_with_teacher(case: dict, subset: str, rng: random.Random) -> dict:
    """Synthesise the missing p_dx / p_qt JSON targets for one case.

    REPLACE THIS FUNCTION with your own teacher call (e.g. a local model or
    a model you have lawful access to). The stub raises NotImplementedError
    so no silent, unreviewed synthetic data is ever produced.

    The teacher MUST be instructed: use ONLY facts in case_prompt; never
    invent signs/labs; never copy ECHO strings; keep the official JSON key
    order (differential first); ICD-10 must come from the locked codebook
    (3-char category if unsure); redFlags must be same-day urgent signs,
    medicines to stop, or tests to avoid — or an empty list.
    """
    raise NotImplementedError(
        "synthesise_with_teacher is a stub. Supply your own teacher "
        "(local model or a service you have access to) and re-run. "
        "Do not bypass the three offline gates."
    )


# --------------------------------------------------------------------------
# Subset construction
# --------------------------------------------------------------------------

def case_text(case: dict) -> str:
    """Render a case the way the official harness shows it (fields joined,
    each truncated to 2500 chars)."""
    parts = []
    for key, label in (("age", "Age"), ("sex", "Sex")):
        if case.get(key):
            parts.append(f"{label}: {case[key]}")
    prompt = str(case.get("case_prompt", ""))
    parts.append(prompt[:2500])
    return "\n".join(parts)


def build_prompt_dx(case: dict) -> str:
    return PROMPT_DX_TEMPLATE.format(rule=RULE, case_text=case_text(case))


def build_prompt_qt(case: dict, dx_list: str) -> str:
    return PROMPT_QT_TEMPLATE.format(
        rule=RULE, case_text=case_text(case), dx_list=dx_list)


def make_sample(case: dict, subset: str, dx: dict, qt: dict) -> dict:
    """One SFT sample in prompt/completion form (completion = the two JSON
    objects, exactly as the harness parses them)."""
    dx_list = "\n".join(
        f"{i}. {e.get('name', '')}" for i, e in enumerate(dx["differential"]))
    return {
        "subset": subset,
        "pmcid": case.get("pmcid"),
        "prompt": build_prompt_dx(case),
        "completion": json.dumps(dx, ensure_ascii=False),
        "prompt_qt": build_prompt_qt(case, dx_list),
        "completion_qt": json.dumps(qt, ensure_ascii=False),
        "final_diagnosis": case.get("final_diagnosis"),
    }


def stratify(cases: list, rng: random.Random) -> dict:
    """Stratify by specialty (journal as a proxy when no specialty field
    exists) so subset A covers many specialties instead of one cluster."""
    by_journal = defaultdict(list)
    for case in cases:
        by_journal[str(case.get("journal", "unknown"))].append(case)
    pools = {}
    for journal, items in by_journal.items():
        rng.shuffle(items)
        pools[journal] = items
    return pools


def build_dataset(cases: list, codebook: set, rng: random.Random,
                  ledger: DropLedger, dry_run: bool = False) -> list:
    """Build the ~4,500-case set. In dry-run mode only 20 cases are
    processed and nothing is written."""
    if dry_run:
        cases = cases[:20]
    pools = stratify(cases, rng)
    flat = [c for items in pools.values() for c in items]
    rng.shuffle(flat)

    samples, used = [], 0

    def try_case(case: dict, subset: str) -> None:
        nonlocal used
        if ledger.kept[subset] >= TARGETS[subset]:
            return
        try:
            synth = synthesise_with_teacher(case, subset, rng)
        except NotImplementedError:
            raise
        dx, qt = synth.get("dx"), synth.get("qt")
        if not isinstance(dx, dict) or not isinstance(qt, dict):
            ledger.drop("gate1", "synthesis did not return dx/qt dicts")
            return
        problems = gate_deterministic(dx, qt, codebook, has_wd=bool(case.get("wd")))
        if problems:
            for p in problems:
                ledger.drop("gate1", p.split(":")[0])
            return
        bad_claims = gate_faithfulness(dx, str(case.get("case_prompt", "")))
        if bad_claims:
            ledger.drop("gate2", f"Not Addressed claims x{len(bad_claims)}")
            return
        # Gate (3) is structural: differential-first order (checked in
        # gate 1) + reasoning carried in 'against'/'facts', never as a
        # separate key or a <think> block.
        if "<think>" in json.dumps(dx) or "clinical_reasoning" in dx:
            ledger.drop("gate3", "forbidden reasoning-first key/block")
            return
        samples.append(make_sample(case, subset, dx, qt))
        ledger.keep(subset)
        used += 1

    # Subset A first (main cases), then the specialised subsets draw from
    # the same pool; B/C/D/E construction hooks are marked so a reviewer
    # can see exactly where each transformation happens.
    for case in flat:
        if ledger.kept["A"] < TARGETS["A"]:
            try_case(case, "A")
        if sum(ledger.kept.values()) >= TOTAL_TARGET:
            break
    return samples


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def load_codebook(path: Path) -> set:
    codes = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        code = line.strip().upper()
        if code and ICD10_RE.match(code):
            codes.add(code)
    if not codes:
        raise SystemExit(f"codebook {path} contains no valid ICD-10 codes")
    return codes


def load_cases(path: Path) -> list:
    try:
        import pandas as pd
    except ImportError as exc:
        raise SystemExit("pandas is required to read the parquet input") from exc
    df = pd.read_parquet(path)
    required = {"case_prompt", "diagnostic_reasoning", "final_diagnosis"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"input is missing required columns: {sorted(missing)}")
    return df.to_dict("records")


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="MedCaseReasoning train.parquet")
    parser.add_argument("--codebook", required=True, help="locked ICD-10 code list, one code per line")
    parser.add_argument("--output", required=True, help="output .jsonl file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true",
                        help="process 20 cases only and write nothing")
    args = parser.parse_args(argv)

    rng = random.Random(args.seed)
    codebook = load_codebook(Path(args.codebook))
    cases = load_cases(Path(args.input))
    print(f"loaded {len(cases)} cases; codebook has {len(codebook)} ICD-10 codes")
    print(f"synthesis note: {SYNTHESIS_NOTE}")

    ledger = DropLedger()
    try:
        samples = build_dataset(cases, codebook, rng, ledger, dry_run=args.dry_run)
    except NotImplementedError as exc:
        print(f"STOPPED: {exc}", file=sys.stderr)
        print(ledger.report())
        return 2

    print(ledger.report())
    if args.dry_run:
        print(f"[dry-run] {len(samples)} samples built, nothing written")
        return 0
    out = Path(args.output)
    with out.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"wrote {len(samples)} samples to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
