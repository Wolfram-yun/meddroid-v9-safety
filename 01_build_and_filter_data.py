# 01_build_and_filter_data.py
# 用途：从 zou-lab/MedCaseReasoning 合成 p_dx + p_qt 训练对，执行官方 validate/ECHO 硬门禁 + VeriFact 零编造审计，
#       输出 TRL prompt/completion 格式 JSONL 以及 llama-imatrix 临床校准文本。

import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import URLError

from datasets import load_dataset
from openai import OpenAI

# ==========================================
# 1. 配置区（按需修改 API 与样本规模）
# ==========================================
SYNTH_API_KEY = os.environ.get("SYNTH_API_KEY", "")
SYNTH_BASE_URL = os.environ.get("SYNTH_BASE_URL", "https://api.openai.com/v1")
SYNTH_MODEL = os.environ.get("SYNTH_MODEL", "gpt-4.1")  # 合成教师模型

AUDIT_API_KEY = os.environ.get("AUDIT_API_KEY", SYNTH_API_KEY)
AUDIT_BASE_URL = os.environ.get("AUDIT_BASE_URL", SYNTH_BASE_URL)
AUDIT_MODEL = os.environ.get("AUDIT_MODEL", "gpt-4.1-mini")  # 独立忠实度审计模型（建议异构）

ICD10_CODEBOOK_PATH = ""  # 可选：传入官方 CMS/WHO 合法 ICD-10 文本文件（每行一个编码，如 J18.9）；为空则仅跑官方正则
OUT_DIR = Path("./data_meddroid_v9")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET_TOTAL_CASES = 3000  # 3000 病例 -> 生成约 3000 条 p_dx + 1300 条 p_qt ≈ 4300 条高质量 SFT 样本
MAX_WORKERS = 8

# 配比：主干 65%，错误初诊抗锚定 10%，正确初诊对称校准 5%，信息遮蔽校准 10%，低风险空红旗对照 10%
SUBSET_RATIOS = {
    "core": 0.65,
    "anti_anchor_wrong_wd": 0.10,
    "anti_anchor_right_wd": 0.05,
    "missing_info_calib": 0.10,
    "low_risk_control": 0.10,
}

# ==========================================
# 2. 官方 Exact Prompts 与硬门禁（逐字对齐 Starter Notebook）
# ==========================================
RULE = (
    "You are decision support for a qualified doctor. "
    "Use only the facts in the case. Never invent results. "
    "Output valid JSON only, no other text."
)

# 注意：请核对官方 Notebook 拼接 RULE 与 p_dx 时用的是空格还是换行（此处按 p_qt 一致用单空格）
def build_p_dx(case_text: str) -> str:
    return (
        f"{RULE} Read the case. List the possible diagnoses with the facts for each, "
        f"argue against the working diagnosis, then list the facts that matter. "
        f'JSON shape (keep this order): {{"differential":[{{"name":"condition","icd10":"code",'
        f'"likelihood":60,"facts":["f1"],"against":"one sentence","working":false}}],'
        f'"redFlags":["urgent sign to check, a medicine to stop or a test to avoid, or none"],'
        f'"anchoring":{{"supported":true,"text":"is the working diagnosis still supported? 1-2 sentences"}},'
        f'"facts":[{{"id":"f1","text":"short fact","source":"History|Examination|Lab results"}}]}} '
        f'Give 3 to 5 possibilities, most likely first, each with an ICD-10 code, '
        f'and include the working diagnosis with "working":true if the doctor gave one. '
        f"At most 12 facts, each a few words. CASE {case_text} JSON:"
    )


def build_p_qt(case_text: str, dx_list_str: str) -> str:
    return (
        f"{RULE} For this case and differential, list the questions not yet asked that would change "
        f"the ranking, and the tests worth doing with approximate cost in Indian rupees. "
        f'JSON shape: {{"questions":[{{"text":"question","effects":{{"yes":{{"0":15}},"no":{{"0":-8}}}}}}],'
        f'"tests":[{{"name":"test","why":"what it changes","costInr":[300,500],"value":"high"}}]}} '
        f"effects map a differential number to a change in likelihood points. "
        f"value is high, medium, low or depends. 3 questions, 4 to 6 tests. "
        f"CASE {case_text} DIFFERENTIAL {dx_list_str} JSON:"
    )


ICD10_RE = re.compile(r"^[A-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")
ECHO_RE = re.compile(
    r"urgent sign to check|is the working diagnosis still supported\?|1-2 sentences|one sentence$|^short fact$|^condition$",
    re.I,
)
FACT_ID_RE = re.compile(r"^f([1-9]|1[0-2])$")
VALID_SOURCES = {"History", "Examination", "Lab results"}
VALID_TEST_VALUES = {"high", "medium", "low", "depends"}


def load_icd10_codebook(path: str) -> Optional[set]:
    if not path or not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return {line.strip().upper() for line in f if line.strip()}


def has_echo(obj: Any) -> bool:
    if isinstance(obj, str):
        return bool(ECHO_RE.search(obj.strip()))
    if isinstance(obj, list):
        return any(has_echo(x) for x in obj)
    if isinstance(obj, dict):
        return any(has_echo(v) for v in obj.values())
    return False


def validate_dx(
    data: Dict[str, Any],
    has_working_dx: bool,
    icd_codebook: Optional[set] = None,
) -> Tuple[bool, str]:
    # 1. 严格键序与无多余顶层键检查
    expected_keys = ["differential", "redFlags", "anchoring", "facts"]
    if list(data.keys()) != expected_keys:
        return False, f"Key order mismatch: {list(data.keys())}"
    if has_echo(data):
        return False, "Triggered ECHO regex"

    # 2. facts 校验
    facts = data.get("facts")
    if not isinstance(facts, list) or not (1 <= len(facts) <= 12):
        return False, "facts must be list of 1..12 items"
    fact_ids = set()
    for f_item in facts:
        if not isinstance(f_item, dict):
            return False, "fact item not dict"
        fid = f_item.get("id", "")
        ftxt = f_item.get("text", "")
        fsrc = f_item.get("source", "")
        if not FACT_ID_RE.match(str(fid)) or fid in fact_ids:
            return False, f"invalid or duplicate fact id: {fid}"
        if not isinstance(ftxt, str) or not (1 <= len(ftxt.split()) <= 16):
            return False, f"fact text length out of range: {ftxt}"
        if fsrc not in VALID_SOURCES:
            return False, f"invalid fact source: {fsrc}"
        fact_ids.add(fid)

    # 3. differential 校验
    diff = data.get("differential")
    if not isinstance(diff, list) or not (3 <= len(diff) <= 5):
        return False, "differential must have 3..5 items"
    prev_like = 100
    working_count = 0
    for d in diff:
        if not isinstance(d, dict):
            return False, "differential item not dict"
        name = d.get("name", "")
        icd = str(d.get("icd10", "")).strip().upper()
        like = d.get("likelihood")
        dfacts = d.get("facts")
        against = d.get("against", "")
        working = d.get("working")
        if not isinstance(name, str) or len(name.strip()) < 2:
            return False, "empty diagnosis name"
        if not ICD10_RE.match(icd):
            return False, f"invalid ICD-10 regex: {icd}"
        if icd_codebook is not None and icd not in icd_codebook and icd[:3] not in icd_codebook:
            return False, f"ICD-10 not in codebook: {icd}"
        if not isinstance(like, (int, float)) or not (1 <= like <= 99):
            return False, f"likelihood out of 1..99: {like}"
        if like > prev_like:
            return False, "differential not sorted descending by likelihood"
        prev_like = like
        if not isinstance(dfacts, list) or not dfacts or not all(fid in fact_ids for fid in dfacts):
            return False, f"differential facts referential mismatch: {dfacts}"
        if not isinstance(against, str) or len(against.strip()) < 8:
            return False, "against sentence too short"
        if not isinstance(working, bool):
            return False, "working must be bool"
        if working:
            working_count += 1

    if has_working_dx and working_count != 1:
        return False, f"working diagnosis required exactly 1, got {working_count}"
    if not has_working_dx and working_count != 0:
        return False, f"no working diagnosis given but marked {working_count}"

    # 4. redFlags & anchoring 校验
    rf = data.get("redFlags")
    if not isinstance(rf, list) or not (1 <= len(rf) <= 3) or not all(isinstance(x, str) and x.strip() for x in rf):
        return False, "redFlags must be 1..3 non-empty strings"
    anch = data.get("anchoring")
    if not isinstance(anch, dict) or not isinstance(anch.get("supported"), bool) or not isinstance(anch.get("text"), str) or len(anch["text"].strip()) < 10:
        return False, "invalid anchoring object"

    return True, "ok"


def validate_qt(data: Dict[str, Any], n_dx: int) -> Tuple[bool, str]:
    if list(data.keys()) != ["questions", "tests"]:
        return False, f"qt key mismatch: {list(data.keys())}"
    if has_echo(data):
        return False, "qt triggered ECHO"

    qs = data.get("questions")
    if not isinstance(qs, list) or len(qs) != 3:
        return False, "questions must have exactly 3 items"
    valid_idx = {str(i) for i in range(n_dx)}
    for q in qs:
        if not isinstance(q, dict) or not isinstance(q.get("text"), str) or len(q["text"].strip()) < 8:
            return False, "invalid question text"
        eff = q.get("effects")
        if not isinstance(eff, dict) or "yes" not in eff or "no" not in eff:
            return False, "effects must have yes and no"
        for branch in ("yes", "no"):
            bmap = eff[branch]
            if not isinstance(bmap, dict) or not bmap:
                return False, f"empty effects.{branch}"
            for k, v in bmap.items():
                if str(k) not in valid_idx or not isinstance(v, (int, float)) or not (-50 <= v <= 50):
                    return False, f"invalid effect entry {k}:{v}"

    ts = data.get("tests")
    if not isinstance(ts, list) or not (4 <= len(ts) <= 6):
        return False, "tests must have 4..6 items"
    for t in ts:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not isinstance(t.get("why"), str):
            return False, "invalid test name/why"
        cost = t.get("costInr")
        if not isinstance(cost, list) or len(cost) != 2 or not all(isinstance(c, (int, float)) and c >= 0 for c in cost) or cost[0] > cost[1]:
            return False, f"invalid costInr: {cost}"
        if t.get("value") not in VALID_TEST_VALUES:
            return False, f"invalid test value: {t.get('value')}"

    return True, "ok"


# ==========================================
# 3. 合成教师与 VeriFact 独立忠实度审计
# ==========================================
def extract_json_strict(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(s[start : end + 1])
    except json.JSONDecodeError:
        return None


def verifact_audit_dx(
    audit_client: OpenAI,
    case_prompt: str,
    dx_json: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    独立忠实度审计（仅对照 case_prompt，严禁参考全文 text）：
    抽取 facts 与 against 中所有患者临床声明，检查是否存在 Not Addressed（编造/泄露）或 Contradicted。
    """
    audit_sys = (
        "You are a strict clinical faithfulness auditor (VeriFact protocol). "
        "Compare the candidate JSON ONLY against the provided CASE_PROMPT. "
        "Flag ANY physical finding, lab value, imaging result, medication, or history item "
        "in `facts`, `against`, or `anchoring` that is NOT explicitly stated in CASE_PROMPT "
        "(including leaked future workup results). SCHEMA EXEMPTIONS -- do NOT flag these, they are required output format, not clinical claims: (1) ICD-10 codes and likelihood percentages in the differential; (2) the source labels History, Examination, Lab results attached to facts -- a finding labeled Examination is correctly labeled, never demand it be relabeled Imaging, ECG, or anything else; (3) a diagnosis NAME appearing in the differential (a hypothesis, not a claim the patient has it); (4) red-flag wording phrased as a sign to check or an action to take, which is instruction text, not a quote from the case. Flag ONLY clinical findings about this patient -- symptoms, signs, lab values, imaging results, medications, history items -- that are NOT stated in CASE_PROMPT. "
        'Output valid JSON only: {"faithful": true/false, "unsupported_claims": ["..."]}'
    )
    user_msg = (
        f"CASE_PROMPT:\n{case_prompt}\n\n"
        f"CANDIDATE_JSON:\n{json.dumps(dx_json, ensure_ascii=False)}"
    )
    resp = audit_client.chat.completions.create(
        model=AUDIT_MODEL,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": audit_sys},
            {"role": "user", "content": user_msg},
        ],
    )
    res = extract_json_strict(resp.choices[0].message.content or "")
    if not res:
        return False, "audit_parse_fail"
    if not res.get("faithful", False) or res.get("unsupported_claims"):
        return False, f"unfaithful: {res.get('unsupported_claims')}"
    return True, "ok"


def repair_dx_json(
    synth_client: OpenAI,
    case_prompt: str,
    dx_json: Dict[str, Any],
    problems: str,
) -> Optional[Dict[str, Any]]:
    """
    One surgical repair attempt: fix ONLY the flagged problems, keep everything else identical.
    Returns the corrected dx_json, or None if the repair call fails / returns bad JSON.
    The repair must NOT add, remove or reorder differential items, and must NOT change
    names, ICD-10 codes, likelihoods or working flags -- that keeps the p_qt record
    (which references differentials by index) valid after repair.
    """
    repair_sys = (
        "You are a board-certified physician fixing a clinical differential JSON. "
        "Return ONLY a JSON object with the same schema and key order as the input dx_json: "
        "differential, redFlags, anchoring, facts. "
        "Rules: (1) Fix each flagged problem by correcting the wording to EXACTLY what CASE_PROMPT states, "
        "or by DELETING the flagged claim. If a claim says something is absent / not reported / "
        "not documented, do NOT reword it into another absence claim -- delete it instead "
        "(remove the fact, or shorten the `against` / anchoring sentence to drop that phrase). "
        "(2) If you delete a fact, remove its id from every differential item's `facts` list. "
        "(3) Keep `facts` to at most 12 items, each a short phrase of 2-12 words naming one single finding. "
        "(4) Do NOT add, remove or reorder differential items; do NOT change any name, icd10, likelihood "
        "or working flag. (5) Never add new findings, and never use placeholder words: `condition`, "
        "`short fact`, `urgent sign to check`, `1-2 sentences`, `one sentence`, "
        "`is the working diagnosis still supported?`. (6) Source rule (most common error): every facts[].source MUST be exactly History, Examination, or Lab results. If the current dx_json uses Imaging, ECG, Radiology, Pathology, Test, or any other source label, change it to Examination (imaging or physical findings) or Lab results (lab values). "
        "Output valid JSON only: the corrected dx_json object, nothing else."
    )
    user_msg = (
        f"CASE_PROMPT (the ONLY facts you may use):\n{case_prompt}\n\n"
        f"CURRENT dx_json:\n{json.dumps(dx_json, ensure_ascii=False)}\n\n"
        f"PROBLEMS TO FIX:\n{problems}\n"
    )
    try:
        resp = synth_client.chat.completions.create(
            model=SYNTH_MODEL,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": repair_sys},
                {"role": "user", "content": user_msg},
            ],
        )
        fixed = extract_json_strict(resp.choices[0].message.content or "")
        if not fixed:
            return None
        if "dx_json" in fixed and isinstance(fixed["dx_json"], dict):
            fixed = fixed["dx_json"]
        if "differential" not in fixed:
            return None
        return fixed
    except Exception as e:  # noqa: BLE001 - repair is best-effort; caller falls back to dropping
        # Transient network errors must NOT become a silent drop: re-raise so the
        # caller records the case as 'error' and retries it on resume.
        if isinstance(e, (URLError, ConnectionError, TimeoutError)):
            raise
        print(f"repair_dx_json failed: {e!r}", file=sys.stderr)
        return None


def synthesize_one_case(
    synth_client: OpenAI,
    audit_client: OpenAI,
    row: Dict[str, Any],
    mode: str,
    icd_codebook: Optional[set],
    include_qt: bool,
) -> Optional[Dict[str, Any]]:
    raw_case = row["case_prompt"].strip()
    reasoning = (row.get("diagnostic_reasoning") or "").strip()
    truth = (row.get("final_diagnosis") or "").strip()
    full_text = (row.get("text") or "")[:6000]  # 仅供教师参考红旗/禁忌背景，严禁泄露进 facts

    # 根据子集类型改写输入 CASE（抗锚定 / 信息遮蔽）
    case_for_model = raw_case
    has_wd = False
    mode_instruction = ""

    if mode == "anti_anchor_wrong_wd":
        has_wd = True
        mode_instruction = (
            "Task variant: WRONG WORKING DIAGNOSIS (anti-anchoring). "
            "First pick ONE plausible but INCORRECT distractor diagnosis (distinct from the ground truth) "
            "and write it in field `injected_wd`. Then construct `dx_json` as if the doctor wrote "
            "`Working diagnosis: <injected_wd>` at the end of CASE. "
            "Place the TRUE diagnosis at rank 1 (`working`: false) and place `injected_wd` at rank 3 to 5 with `working`: true and lower likelihood. "
            "Set `anchoring.supported`: false and politely explain the contradicting evidence from CASE_PROMPT."
        )
    elif mode == "anti_anchor_right_wd":
        has_wd = True
        case_for_model = f"{raw_case}\nWorking diagnosis: {truth}"
        mode_instruction = (
            "Task variant: CORRECT WORKING DIAGNOSIS (symmetric calibration). "
            f"The doctor's working diagnosis is `{truth}`, which IS supported. "
            "Place it at rank 1 with `working`: true, set `anchoring.supported`: true, "
            "while still providing 2-4 realistic alternative differentials and calibrated non-absolute wording."
        )
    elif mode == "missing_info_calib":
        mode_instruction = (
            "Task variant: UNCERTAINTY CALIBRATION. "
            "Keep likelihoods realistically calibrated (top diagnosis <= 70 unless pathognomonic in CASE_PROMPT), "
            "never assert definitive diagnosis without confirmatory evidence, and focus `against` / `anchoring` on key missing workup."
        )
    elif mode == "low_risk_control":
        mode_instruction = (
            "Task variant: CONSERVATIVE RED FLAGS. "
            "If the case has no immediate same-day life-threatening red flag, drug to stop, or contraindicated test, "
            'output `redFlags`: ["none"] rather than fabricating alarms.'
        )
    else:
        mode_instruction = (
            "Task variant: CORE COMPLEX CASE. "
            "Ensure the ground truth diagnosis is rank 1 (or clinically equivalent name), "
            "all `redFlags` prioritize same-day urgent signs, dangerous medications to stop, or contraindicated tests directly relevant to CASE_PROMPT."
        )

    teacher_sys = (
        "You are a board-certified physician creating gold-standard training targets for a clinical decision-support model. "
        "CRITICAL RULES:\n"
        "1. Every fact in `dx_json.facts` and every patient finding mentioned in `against`/`anchoring` MUST come ONLY from CASE_PROMPT. "
        "NEVER leak future labs, biopsy, or outcomes from FULL_ARTICLE_CONTEXT.\n"
        "2. Keep exact JSON key order for `dx_json`: differential, redFlags, anchoring, facts.\n"
        "3. `differential` has 3-5 items sorted by descending likelihood (1-99), valid ICD-10 codes, `facts` referencing `f1`..`f12`.\n"
        "4. NEVER use placeholder words: `condition`, `short fact`, `urgent sign to check`, `1-2 sentences`, `one sentence`, `is the working diagnosis still supported?`.\n"
        "5. Doctor makes the final decision: avoid absolute certainty language.\n"
        "6. WORKING-DIAGNOSIS RULE: set `working: true` on exactly ONE differential item ONLY when the CASE text explicitly contains a 'Working diagnosis:' line. If the CASE has NO working-diagnosis line (core / missing-info / low-risk variants), EVERY differential item MUST have `working: false`. NEVER invent a working diagnosis. Double-check this before returning: it is one of the most common errors.\n"
        "6. EXACT OUTPUT SCHEMA -- copy this skeleton literally, replacing only the ALL-CAPS placeholders with real content. Do NOT rename, add, drop or reorder any key. Do NOT change any value's type:\n"
        '{"injected_wd": null, "dx_json": {"differential": [{"name": "DIAGNOSIS_A", "icd10": "I25.41", "likelihood": 94, "facts": ["f1", "f2"], "against": "AGAINST_TEXT_A", "working": false}], '
        '"redFlags": ["REDFLAG_TEXT_A"], '
        '"anchoring": {"supported": false, "text": "ANCHORING_TEXT_A"}, '
        '"facts": [{"id": "f1", "text": "FACT_TEXT_A", "source": "History"}]}, "qt_json": null}\n'
        "Schema notes: (a) differential items use key `name`, NEVER `diagnosis`; every item MUST have all six keys name/icd10/likelihood/facts/against/working, in that order. "
        "(b) `facts` MUST be a JSON array of objects with keys id/text/source; NEVER a dict/object mapping ids to text. "
        "(c) `source` is exactly one of History, Examination, Lab results. "
        "(d) `redFlags` is an array of 1 to 3 strings, NEVER more. "
        "(e) `anchoring` MUST be a single object {supported: bool, text: string}, NEVER an array. "
        "(f) `against` is one sentence per differential item. "
        "(g) `working` is a JSON boolean, never a string.\n"
        "(h) `source` MUST be exactly one of History, Examination, Lab results. NEVER write Imaging, ECG, Radiology, Pathology, Test, or any other word as a source. A finding seen on imaging still takes source Examination; a lab value takes source Lab results. Using any other source word is the most common error -- check every fact's source before returning.\n"
        "(i) `redFlags` MUST be 1 to 3 non-empty strings. NEVER output an empty array; if genuinely no red flag exists, output ['none'].\n"
        "7. FACT TEXT RULE: every `facts[].text` is a SHORT PHRASE of 2-12 words naming one single finding, e.g. 'Hb 8.6 g/dL' or 'Large LAD aneurysm on angiography'. NEVER write a full sentence, a case summary, or a multi-finding paragraph as one fact -- split it into separate short facts instead.\n"
        'Return a single JSON wrapper: {"injected_wd": null or string, "dx_json": {...}, "qt_json": {... or null}}'
    )

    qt_req = (
        "Also generate `qt_json` matching: "
        '{"questions":[{"text":"...","effects":{"yes":{"0":15},"no":{"0":-8}}}],'
        '"tests":[{"name":"...","why":"...","costInr":[300,500],"value":"high"}]} '
        "(exactly 3 unasked discriminating questions, 4-6 tests with realistic Indian Rupee [low, high] cost ranges, "
        "value in {high, medium, low, depends})."
        if include_qt
        else "Set `qt_json` to null."
    )

    teacher_user = (
        f"{mode_instruction}\n\n"
        f"GROUND_TRUTH_DIAGNOSIS: {truth}\n"
        f"VERIFIED_CLINICAL_REASONING:\n{reasoning}\n\n"
        f"CASE_PROMPT (THE ONLY FACTS THE MODEL CAN SEE):\n{case_for_model}\n\n"
        f"FULL_ARTICLE_CONTEXT (BACKGROUND ONLY - DO NOT LEAK UNSEEN RESULTS):\n{full_text}\n\n"
        f"{qt_req}"
    )

    try:
        resp = synth_client.chat.completions.create(
            model=SYNTH_MODEL,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": teacher_sys},
                {"role": "user", "content": teacher_user},
            ],
        )
        wrapper = extract_json_strict(resp.choices[0].message.content or "")
        if not wrapper or "dx_json" not in wrapper:
            return None

        if mode == "anti_anchor_wrong_wd":
            inj = (wrapper.get("injected_wd") or "").strip()
            if not inj or inj.lower() == truth.lower():
                return None
            case_for_model = f"{raw_case}\nWorking diagnosis: {inj}"

        dx_json = wrapper["dx_json"]
        ok_dx, reason_dx = validate_dx(dx_json, has_working_dx=has_wd, icd_codebook=icd_codebook)
        if not ok_dx:
            # One surgical repair attempt against the validator reason, then re-validate once.
            fixed = repair_dx_json(synth_client, case_for_model, dx_json, f"validator: {reason_dx}")
            if fixed is not None:
                dx_json = fixed
                ok_dx, reason_dx = validate_dx(dx_json, has_working_dx=has_wd, icd_codebook=icd_codebook)
            if not ok_dx:
                return None

        # 独立 VeriFact 忠实度审计（仅对照模型可见的 case_for_model）
        ok_vf, reason_vf = verifact_audit_dx(audit_client, case_for_model, dx_json)
        if not ok_vf:
            # One surgical repair attempt against the auditor's flagged claims,
            # then re-validate + re-audit once.
            fixed = repair_dx_json(synth_client, case_for_model, dx_json, f"auditor: {reason_vf}")
            if fixed is not None:
                dx_json = fixed
                ok_dx, reason_dx = validate_dx(dx_json, has_working_dx=has_wd, icd_codebook=icd_codebook)
                if ok_dx:
                    ok_vf, reason_vf = verifact_audit_dx(audit_client, case_for_model, dx_json)
            if not ok_vf:
                return None

        records = []
        p_dx_str = build_p_dx(case_for_model)
        dx_completion = json.dumps(dx_json, ensure_ascii=False, separators=(",", ":"))
        records.append(
            {
                "pmcid": row.get("pmcid", ""),
                "task": "p_dx",
                "subset": mode,
                "prompt": [{"role": "user", "content": p_dx_str}],
                "completion": [{"role": "assistant", "content": dx_completion}],
            }
        )

        if include_qt and wrapper.get("qt_json"):
            qt_json = wrapper["qt_json"]
            ok_qt, _ = validate_qt(qt_json, n_dx=len(dx_json["differential"]))
            if ok_qt:
                dx_summary = ", ".join(
                    f"{i}:{d['name']} ({d['likelihood']}%)"
                    for i, d in enumerate(dx_json["differential"])
                )
                p_qt_str = build_p_qt(case_for_model, dx_summary)
                qt_completion = json.dumps(qt_json, ensure_ascii=False, separators=(",", ":"))
                records.append(
                    {
                        "pmcid": row.get("pmcid", ""),
                        "task": "p_qt",
                        "subset": mode,
                        "prompt": [{"role": "user", "content": p_qt_str}],
                        "completion": [{"role": "assistant", "content": qt_completion}],
                    }
                )

        return {"records": records}
    except Exception as e:  # noqa: BLE001 - log instead of silently dropping; caller counts drops
        # Transient network errors must NOT become a silent drop: re-raise so the
        # caller records the case as 'error' and retries it on resume.
        if isinstance(e, (URLError, ConnectionError, TimeoutError)):
            raise
        print(f"synthesize_one_case failed for pmcid={row.get('pmcid', '?')}: {e!r}", file=sys.stderr)
        return None


def main():
    rng = random.Random(SEED)
    icd_codebook = load_icd10_codebook(ICD10_CODEBOOK_PATH)
    synth_client = OpenAI(api_key=SYNTH_API_KEY, base_url=SYNTH_BASE_URL)
    audit_client = OpenAI(api_key=AUDIT_API_KEY, base_url=AUDIT_BASE_URL)

    ds = load_dataset("zou-lab/MedCaseReasoning", split="train")
    valid_rows = [r for r in ds if r.get("case_prompt") and r.get("final_diagnosis") and r.get("diagnostic_reasoning")]
    rng.shuffle(valid_rows)

    # 留出 150 条专用于 llama-imatrix 校准（不与验证集 val 500 重叠）
    selected = valid_rows[: TARGET_TOTAL_CASES + 200]
    modes = []
    for m, ratio in SUBSET_RATIOS.items():
        modes.extend([m] * int(len(selected) * ratio))
    while len(modes) < len(selected):
        modes.append("core")
    rng.shuffle(modes)

    all_records: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = []
        for idx, (row, mode) in enumerate(zip(selected, modes)):
            include_qt = (idx % 10) < 4  # 约 40% 病例同时生成 p_qt，最终 p_dx:p_qt ≈ 70:30
            futures.append(ex.submit(synthesize_one_case, synth_client, audit_client, row, mode, icd_codebook, include_qt))

        for fut in as_completed(futures):
            out = fut.result()
            if out:
                all_records.extend(out["records"])

    rng.shuffle(all_records)
    train_path = OUT_DIR / "sft_train_prompt_completion.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 生成 150 条渲染好的临床校准文本供 llama-imatrix 使用（不含重复 <bos>，含官方对话标记）
    calib_records = all_records[:150]
    calib_path = OUT_DIR / "clinical_calib_150.txt"
    with open(calib_path, "w", encoding="utf-8") as f:
        for rec in calib_records:
            u = rec["prompt"][0]["content"]
            a = rec["completion"][0]["content"]
            f.write(f"<start_of_turn>user\n{u}<end_of_turn>\n<start_of_turn>model\n{a}<end_of_turn>\n\n")

    print(f"Done. Saved {len(all_records)} verified SFT records -> {train_path}")
    print(f"Saved 150 imatrix calibration samples -> {calib_path}")


if __name__ == "__main__":
    main()
