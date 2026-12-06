"""Full 3,000-case synthesis run, Gemini teacher edition.

Mirrors full_run_3000.py exactly for the parts that must not change
(SEED=42, 3,200 rows, SUBSET_RATIOS modes, include_qt=(idx%10)<4,
8 workers, same script-01 synthesize/audit/repair path) but swaps the
Bailian teacher/auditor for Gemini gemini-3.5-flash-lite via gemini_api.py.

Resume: reads the SAME state.jsonl / sft_train_prompt_completion.jsonl
in data_meddroid_v9 that the Bailian run left behind (2,050 attempted,
1,448 kept, 2,002 records when Bailian balance ran out ~01:35 CST
2026-12-06). Kept/dropped cases are skipped; only 'error' cases are
retried. No Bailian case is redone.

Free-tier quota handling (per-account RPD is not a fixed public number,
so nothing is assumed):
- Every API request is counted in gemini_daily_count.json (local date).
  Set GEMINI_DAILY_REQUEST_LIMIT to hard-stop at N requests/day; unset
  means no cap, the count is only logged.
- On HTTP 429 the case is recorded as 'error' (retryable on resume).
  After 3 consecutive 429s the run stops submitting new cases, lets
  in-flight work finish, and exits -- resume tomorrow with the same
  command; state is flushed per case, so nothing is lost.
- Each case costs ~5 API calls (synthesis + audit + possible repair),
  so the request count runs ~5x the case count.

Teacher switch (for the Writeup): at startup the script writes
teacher_provenance.json in data_meddroid_v9 with the Bailian kept-case /
record counts at the switch and the Gemini model + start time.

Gate: run ONLY after the 1-call test (gemini_api.py --prompt "Say hi")
and the 20-case Gemini dry run (dry_run_20_gemini.py, Bailian baseline
17/20 kept) both pass.
"""

import json
import os
import random
import sys
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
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
OUT_DIR = Path(__file__).resolve().parent / "data_meddroid_v9"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_PATH = OUT_DIR / "sft_train_prompt_completion.jsonl"
STATE_PATH = OUT_DIR / "state.jsonl"
CALIB_PATH = OUT_DIR / "clinical_calib_150.txt"
COUNT_PATH = Path(__file__).resolve().parent / "gemini_daily_count.json"
PROVENANCE_PATH = OUT_DIR / "teacher_provenance.json"

LOCK = threading.Lock()
T0 = time.time()
STOP_EVENT = threading.Event()
CONSEC_429 = {"n": 0}
DAILY_LIMIT = int(os.environ["GEMINI_DAILY_REQUEST_LIMIT"]) if os.environ.get("GEMINI_DAILY_REQUEST_LIMIT") else None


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
        # Count every request (synthesis + audit + repair) for the daily quota log.
        _bump_daily_count()
        if STOP_EVENT.is_set():
            raise RuntimeError("stopped: daily quota guard tripped, resume tomorrow")
        # NOTE: script 01 passes SYNTH_MODEL/AUDIT_MODEL env defaults ("gpt-4.1"/"gpt-4.1-mini");
        # force our Gemini model instead -- the passed value is ignored on purpose.
        text, _payload = chat_completion(
            self.model,
            messages,
            temperature=temperature,
            json_object=bool(response_format and response_format.get("type") == "json_object"),
        )
        return _Resp(text)


class _Chat:
    def __init__(self, model):
        self.completions = _Completions(model)


class ShimClient:
    """Minimal stand-in for openai.OpenAI with the same call shape script 01 uses."""

    def __init__(self, model):
        self.chat = _Chat(model)


def _bump_daily_count():
    today = datetime.now().strftime("%Y-%m-%d")
    with LOCK:
        data = {"date": today, "requests": 0}
        if COUNT_PATH.exists():
            try:
                data = json.loads(COUNT_PATH.read_text(encoding="utf-8"))
                if data.get("date") != today:
                    data = {"date": today, "requests": 0}
            except Exception:
                data = {"date": today, "requests": 0}
        data["requests"] = int(data.get("requests", 0)) + 1
        COUNT_PATH.write_text(json.dumps(data), encoding="utf-8")
        if DAILY_LIMIT is not None and data["requests"] >= DAILY_LIMIT:
            STOP_EVENT.set()
            print(f"QUOTA_STOP: daily request limit reached ({data['requests']}/{DAILY_LIMIT})", flush=True)


def main():
    from datasets import load_dataset

    rng = random.Random(s01.SEED)
    ds = load_dataset("zou-lab/MedCaseReasoning", split="train")
    valid_rows = [
        r for r in ds
        if r.get("case_prompt") and r.get("final_diagnosis") and r.get("diagnostic_reasoning")
    ]
    rng.shuffle(valid_rows)
    selected = valid_rows[: s01.TARGET_TOTAL_CASES + 200]

    modes = []
    for m, ratio in s01.SUBSET_RATIOS.items():
        modes.extend([m] * int(len(selected) * ratio))
    while len(modes) < len(selected):
        modes.append("core")
    rng.shuffle(modes)

    # Resume state: selection idx -> outcome ('kept' / 'dropped' / 'error').
    # Keyed by idx (selection order is deterministic under SEED=42), not pmcid,
    # because two rows can share one pmcid.
    done = {}
    if STATE_PATH.exists():
        for line in STATE_PATH.read_text(encoding="utf-8").splitlines():
            try:
                s = json.loads(line)
                done[s["idx"]] = s["outcome"]
            except Exception:
                continue
    n_prev_kept = sum(1 for v in done.values() if v == "kept")
    n_prev_records = 0
    if TRAIN_PATH.exists():
        n_prev_records = sum(1 for _ in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if _.strip())
    n_prev_err = sum(1 for v in done.values() if v == "error")
    print(f"RESUME: {len(done)} cases already attempted ({n_prev_kept} kept, "
          f"{n_prev_records} records), {len(selected) - len(done)} never attempted "
          f"+ {n_prev_err} error to retry = "
          f"{len(selected) - len(done) + n_prev_err} attempts remaining", flush=True)

    # Teacher provenance for the Writeup: Bailian portion is whatever the
    # existing files hold at this switch; Gemini portion starts now.
    with PROVENANCE_PATH.open("w", encoding="utf-8") as f:
        json.dump({
            "bailian": {
                "model": "deepseek-v4.1-flash-1017",
                "kept_cases_at_switch": n_prev_kept,
                "records_at_switch": n_prev_records,
                "note": "Run stopped when Bailian balance ran out (~01:35 CST 2026-12-06); "
                        "see fullrun_3000.log tail (HTTP 400).",
            },
            "gemini": {
                "model": MODEL,
                "resume_started_at": datetime.now().isoformat(timespec="seconds"),
            },
        }, f, ensure_ascii=False, indent=2)
    print(f"Teacher provenance -> {PROVENANCE_PATH}", flush=True)

    synth_client = ShimClient(MODEL)
    audit_client = ShimClient(MODEL)

    train_f = TRAIN_PATH.open("a", encoding="utf-8")
    state_f = STATE_PATH.open("a", encoding="utf-8")

    def record_state(idx, pmcid, mode, outcome, n_records=0):
        with LOCK:
            state_f.write(json.dumps(
                {"idx": idx, "pmcid": pmcid, "mode": mode, "outcome": outcome,
                 "n_records": n_records}, ensure_ascii=False) + "\n")
            state_f.flush()

    def record_kept(records):
        with LOCK:
            for rec in records:
                train_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            train_f.flush()

    todo = []
    for idx, (row, mode) in enumerate(zip(selected, modes)):
        pmcid = row.get("pmcid", "")
        prev = done.get(idx)
        if prev in ("kept", "dropped"):
            continue
        include_qt = (idx % 10) < 4
        todo.append((idx, row, mode, include_qt))

    print(f"TODO: {len(todo)} cases to attempt", flush=True)
    counters = {"done": len(done), "kept": n_prev_kept, "records": n_prev_records}

    def run_one(item):
        idx, row, mode, include_qt = item
        pmcid = row.get("pmcid", "")
        if STOP_EVENT.is_set():
            return None  # skipped: stays pending, retried on next resume
        try:
            out = s01.synthesize_one_case(synth_client, audit_client, row, mode, None, include_qt)
        except urllib.error.HTTPError as e:
            if getattr(e, "code", None) == 429:
                with LOCK:
                    CONSEC_429["n"] += 1
                    n429 = CONSEC_429["n"]
                record_state(idx, pmcid, mode, "error")
                print(f"[{idx}] {pmcid} ERROR 429 (consecutive {n429}/3)", flush=True)
                if n429 >= 3:
                    STOP_EVENT.set()
                    print("QUOTA_STOP: 3 consecutive 429s -- stopping new cases, "
                          "resume tomorrow with the same command.", flush=True)
                return False
            record_state(idx, pmcid, mode, "error")
            print(f"[{idx}] {pmcid} ERROR {e!r}", flush=True)
            return False
        except Exception as e:  # noqa: BLE001 - transient; retry on resume
            record_state(idx, pmcid, mode, "error")
            print(f"[{idx}] {pmcid} ERROR {e!r}", flush=True)
            return False
        with LOCK:
            CONSEC_429["n"] = 0
        if out:
            record_kept(out["records"])
            record_state(idx, pmcid, mode, "kept", len(out["records"]))
            return True
        record_state(idx, pmcid, mode, "dropped")
        return False

    with ThreadPoolExecutor(max_workers=s01.MAX_WORKERS) as ex:
        futures = {ex.submit(run_one, item): item for item in todo}
        for fut in as_completed(futures):
            try:
                kept = fut.result()
            except Exception:  # noqa: BLE001 - should not happen; run_one catches
                kept = False
            if kept is None:
                continue  # skipped after quota stop; not counted as attempted
            with LOCK:
                counters["done"] += 1
                counters["kept"] += bool(kept)
            if counters["done"] % 50 == 0:
                el = time.time() - T0
                print(f"PROGRESS {counters['done']}/{len(selected)} attempted, "
                      f"{counters['kept']} kept, elapsed {el/60:.1f} min", flush=True)

    # Final: count records + write imatrix calibration file from first 150 records
    recs = [json.loads(l) for l in TRAIN_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"DONE. {len(recs)} records from {counters['kept']} kept cases "
          f"out of {counters['done']} attempted.", flush=True)
    if STOP_EVENT.is_set():
        print("NOTE: run stopped early on the quota guard -- resume tomorrow with the "
              "same command; kept/dropped cases are skipped automatically.", flush=True)
    with CALIB_PATH.open("w", encoding="utf-8") as f:
        for rec in recs[:150]:
            u = rec["prompt"][0]["content"]
            a = rec["completion"][0]["content"]
            f.write(f"<start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n{a}<end_of_turn>\n\n")
    print(f"Saved 150 imatrix calibration samples -> {CALIB_PATH}", flush=True)
    train_f.close()
    state_f.close()


if __name__ == "__main__":
    main()
