"""Diagnose the 12 dropped cases from the clean Gemini dry run #2.

Re-runs exactly the 12 dropped idx (0,1,2,3,4,7,9,10,11,16,18,19) through
s01.synthesize_one_case with instrumented wrappers that log every stage:
teacher parse, validate_dx, repair, verifact audit. Single key
(custom.gemini), sequential, 15s pacing via gemini_api -- no rotation.

Outputs data_diagnose_gemini/diag_report.json (per-case stage traces) and
prints a summary: terminal-stage counts, validator-reason distribution,
auditor unsupported_claims grouped into absence-type vs other.

Note: temperature 0.2 is nondeterministic, so a few cases may flip to kept
on re-run; the stage pattern across the 12 is what matters, not any single
case's outcome.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gemini_api import chat_completion  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "s01", str(Path(__file__).resolve().parent / "01_build_and_filter_data.py")
)
s01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s01)

MODEL = "gemini-3.5-flash-lite"
OUT_DIR = Path(__file__).resolve().parent / "data_diagnose_gemini"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DROPPED = {0, 1, 2, 3, 4, 7, 9, 10, 11, 16, 18, 19}

CUR = {"idx": None, "trace": []}


def _log(stage, **kw):
    entry = {"stage": stage}
    entry.update(kw)
    CUR["trace"].append(entry)


# ---- instrumented wrappers (identical behavior, plus logging) ----
_orig_validate = s01.validate_dx
_orig_audit = s01.verifact_audit_dx
_orig_repair = s01.repair_dx_json
_orig_extract = s01.extract_json_strict


def validate_dx_logged(data, has_working_dx=False, icd_codebook=None):
    ok, reason = _orig_validate(data, has_working_dx, icd_codebook)
    _log("validate_dx", ok=ok, reason=reason)
    return ok, reason


def audit_logged(audit_client, case_prompt, dx_json):
    ok, reason = _orig_audit(audit_client, case_prompt, dx_json)
    _log("verifact_audit", ok=ok, reason=reason[:600])
    return ok, reason


def repair_logged(synth_client, case_prompt, dx_json, problems):
    fixed = _orig_repair(synth_client, case_prompt, dx_json, problems)
    _log("repair", problems=problems[:300], returned="fixed" if fixed is not None else "None")
    return fixed


def extract_logged(text):
    out = _orig_extract(text)
    if out is None:
        _log("extract_json", ok=False, head=(text or "")[:200])
    else:
        _log("extract_json", ok=True, keys=list(out.keys()))
    return out


s01.validate_dx = validate_dx_logged
s01.verifact_audit_dx = audit_logged
s01.repair_dx_json = repair_logged
s01.extract_json_strict = extract_logged


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Resp:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self, model):
        self.model = model

    def create(self, model=None, temperature=0.2, response_format=None, messages=None):
        text, _payload = chat_completion(
            self.model,
            messages,
            temperature=temperature,
            json_object=bool(response_format and response_format.get("type") == "json_object"),
        )
        sys_msg = (messages[0].get("content") or "") if messages else ""
        if "VeriFact" in sys_msg:
            kind = "auditor"
        elif "fixing a clinical differential" in sys_msg:
            kind = "repair_call"
        else:
            kind = "teacher"
        _log("llm_call", kind=kind, out_len=len(text or ""), head=(text or "")[:150])
        return _Resp(text)


class _Chat:
    def __init__(self, model):
        self.completions = _Completions(model)


class ShimClient:
    def __init__(self, model):
        self.chat = _Chat(model)


def terminal_stage(trace):
    """Last decisive stage before the case ended."""
    for e in reversed(trace):
        if e["stage"] == "validate_dx" and not e["ok"]:
            return "validate_dx"
        if e["stage"] == "verifact_audit" and not e["ok"]:
            return "verifact_audit"
        if e["stage"] == "extract_json" and not e["ok"]:
            return "teacher_parse"
    return "unknown"


def main():
    from datasets import load_dataset

    rng = random.Random(42)
    ds = load_dataset("zou-lab/MedCaseReasoning", split="train")
    valid_rows = [
        r for r in ds
        if r.get("case_prompt") and r.get("final_diagnosis") and r.get("diagnostic_reasoning")
    ]
    rng.shuffle(valid_rows)
    selected = valid_rows[:20]
    modes = (["core"] * 13 + ["anti_anchor_wrong_wd"] * 2 + ["anti_anchor_right_wd"]
             + ["missing_info_calib"] * 2 + ["low_risk_control"] * 2)
    rng.shuffle(modes)

    synth_client = ShimClient(MODEL)
    audit_client = ShimClient(MODEL)

    report = []
    for idx, (row, mode) in enumerate(zip(selected, modes)):
        if idx not in DROPPED:
            continue
        include_qt = (idx % 10) < 4
        CUR["idx"] = idx
        CUR["trace"] = []
        try:
            out = s01.synthesize_one_case(synth_client, audit_client, row, mode, None, include_qt)
        except Exception as e:  # noqa: BLE001
            out = None
            _log("error", error=repr(e))
        kept = bool(out)
        stage = "kept" if kept else terminal_stage(CUR["trace"])
        report.append({
            "idx": idx, "pmcid": row.get("pmcid", ""), "mode": mode,
            "include_qt": include_qt, "kept": kept,
            "terminal_stage": stage, "trace": list(CUR["trace"]),
        })
        print(f"idx {idx} ({mode}): {'KEPT' if kept else 'DROP @ ' + stage}", flush=True)

    path = OUT_DIR / "diag_report.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    n_kept = sum(1 for r in report if r["kept"])
    from collections import Counter
    stages = Counter(r["terminal_stage"] for r in report)
    print(f"\nDIAG DONE: {n_kept}/12 flipped to kept on re-run; terminal stages: {dict(stages)}")
    print(f"report -> {path}")


if __name__ == "__main__":
    main()
