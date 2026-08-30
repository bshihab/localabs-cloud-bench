#!/usr/bin/env python3
"""
localabs-cloud-bench - benchmark Cohere's Chat API (structured JSON output) on
the localabs task: raw lab-report text -> five plain-language sections for a patient.

    export CO_API_KEY=...                     # never hardcode the key
    python benchmark.py                       # every reports/*.txt, 3 runs each
    python benchmark.py reports/01_cbc.txt    # one file = quick smoke test
Writes results.json (every call, model output included); prints a markdown table.
"""
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cohere  # official SDK - the only third-party dependency

# --- Configuration: everything you might want to tweak lives here -------------
# Cohere's current flagship per docs.cohere.com/docs/models (checked 2026-08-29).
# Override without editing:  CO_MODEL=command-a-03-2025 python benchmark.py
MODEL = os.environ.get("CO_MODEL", "command-a-plus-05-2026")
RUNS_PER_REPORT = 3           # repeat so we report a median, not a single fluke
SLEEP_BETWEEN_CALLS_S = 4.0   # trial keys allow 20 req/min; 4 s keeps us at 15
TEMPERATURE = 0.3             # low but not greedy - closer to how the app samples
# Command A+ reasons ("thinks") before answering. Turning it off together with a
# JSON schema fails server-side (422 INVALID_TOOL_GENERATION, observed 2026-08-29),
# so thinking stays on with a cap. Non-reasoning models (command-a-03-2025) must
# not receive the parameter at all, hence None.
REASONING_MODEL = "plus" in MODEL or "reasoning" in MODEL
THINKING = {"type": "enabled", "token_budget": 1024} if REASONING_MODEL else None
MAX_OUTPUT_TOKENS = 4000      # must cover the thinking budget + the answer (~500-900)
HERE = Path(__file__).resolve().parent
REPORTS_DIR, RESULTS_PATH = HERE / "reports", HERE / "results.json"

# The five localabs sections as a JSON Schema. Cohere's json_object + json_schema
# mode uses constrained decoding: the model cannot emit a key that isn't listed or
# omit a `required` one. (localabs gets the same five sections from MedGemma as
# headed markdown and splits them with a regex parser.)
STR = {"type": "string"}
GLOSSARY_ITEM = {"type": "object", "properties": {"term": STR, "plain_language": STR},
                 "required": ["term", "plain_language"]}
MEDICATION_ITEM = {"type": "object", "properties": {"name": STR, "note": STR},
                   "required": ["name", "note"]}
REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": STR,
        "glossary": {"type": "array", "items": GLOSSARY_ITEM},
        "diet": {"type": "array", "items": STR},
        "questions_for_doctor": {"type": "array", "items": STR},
        "medications": {"type": "array", "items": MEDICATION_ITEM},
    },
    "required": ["summary", "glossary", "diet", "questions_for_doctor", "medications"],
}
# Python-side check used to score "structure validity" (presence + type).
FIELD_TYPES = {"summary": str, "glossary": list, "diet": list, "questions_for_doctor": list, "medications": list}

SYSTEM_PROMPT = """You translate a patient's lab report into plain language so they can understand it.

Grounding rules:
- Use ONLY the report text the user provides. Every test name, value, unit, flag and reference range you mention must appear in that text. Never invent, estimate, or recall results from anywhere else.
- Do NOT diagnose, do NOT name a condition the report itself does not name, and do NOT give treatment advice. Never tell the patient to start, stop, or change a medication or supplement.
- If the text is unreadable or contains no lab results, say so in `summary` and leave every array empty.

Fill the five fields like this:
- summary: 3-5 short sentences for a phone screen: what was tested, which values are flagged outside their printed reference range (cite value and units), and what is within range.
- glossary: the medical terms and abbreviations that appear in the report, each with a one-sentence plain-language meaning.
- diet: general, non-prescriptive food and habit topics related to the flagged values that the patient may want to raise with their clinician.
- questions_for_doctor: 3-5 specific questions the patient could ask at their next visit, based on this report.
- medications: ONLY medications explicitly written in the report (for example a "current medications" list). The `note` says where it appears and, only if the report itself says so, how it relates to a result. If no medication is listed, return an empty array.

Write at roughly an 8th-grade reading level. Output only the JSON object."""


def build_client() -> cohere.ClientV2:
    """Create the v2 client from the CO_API_KEY environment variable."""
    key = os.environ.get("CO_API_KEY")
    if not key:
        sys.exit("error: CO_API_KEY is not set. Create one at "
                 "https://dashboard.cohere.com/api-keys, then: export CO_API_KEY=your_key_here")
    return cohere.ClientV2(api_key=key)


def validate(text: str):
    """(parsed, valid). Valid = parses as JSON AND all five fields exist with the right type."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, False
    ok = isinstance(obj, dict) and all(isinstance(obj.get(k), t) for k, t in FIELD_TYPES.items())
    return obj, ok


def usage_count(usage, group: str, name: str):
    """int(usage.<group>.<name>) or None - the SDK types these as Optional[float]."""
    val = getattr(getattr(usage, group, None), name, None)
    return None if val is None else int(val)


def call_once(co: cohere.ClientV2, report_text: str) -> dict:
    """One Chat API call. Latency is wall-clock around the request (network +
    queueing + generation). Any exception (network, 429, 5xx) becomes an invalid run."""
    t0 = time.perf_counter()
    try:
        res = co.chat(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": "LAB REPORT TEXT:\n\n" + report_text}],
            response_format={"type": "json_object", "json_schema": REPORT_SCHEMA},
            temperature=TEMPERATURE,
            max_tokens=MAX_OUTPUT_TOKENS,
            **({"thinking": THINKING} if THINKING else {}),  # omitted for non-reasoning models
        )
    except Exception as exc:  # noqa: BLE001 - every failure type should be recorded
        detail = getattr(exc, "body", None) or str(exc)  # SDK ApiError: the API's own message
        return {"latency_s": round(time.perf_counter() - t0, 3), "valid": False,
                "error": f"{type(exc).__name__} {getattr(exc, 'status_code', '')}: {str(detail)[:300]}"}
    latency = time.perf_counter() - t0
    # Reasoning models return a 'thinking' item before the 'text' item; keep only text.
    text = "".join(c.text for c in res.message.content if c.type == "text")
    parsed, valid = validate(text)
    return {
        "latency_s": round(latency, 3),
        "input_tokens": usage_count(res.usage, "tokens", "input_tokens"),   # raw counts
        "output_tokens": usage_count(res.usage, "tokens", "output_tokens"),  # includes reasoning
        "reasoning_tokens": usage_count(res.usage, "tokens", "reasoning_tokens"),  # None if no thinking
        "billed_input_tokens": usage_count(res.usage, "billed_units", "input_tokens"),   # what
        "billed_output_tokens": usage_count(res.usage, "billed_units", "output_tokens"), # you pay
        "finish_reason": getattr(res, "finish_reason", None),  # MAX_TOKENS = answer got truncated
        "valid": valid,
        "output": parsed if valid else text,  # keep the raw text when validation failed
    }


def summarize(runs: list) -> dict:
    """Medians over runs that got a response; validity rate over ALL runs."""
    def median_of(key):
        vals = [r[key] for r in runs if "error" not in r and r.get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None
    return {"median_latency_s": median_of("latency_s"),
            "median_input_tokens": median_of("input_tokens"),
            "median_output_tokens": median_of("output_tokens"),
            "median_reasoning_tokens": median_of("reasoning_tokens"),
            "validity_rate": sum(r["valid"] for r in runs) / len(runs) if runs else 0.0}


def bench_report(co: cohere.ClientV2, path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    runs = []
    for i in range(RUNS_PER_REPORT):
        run = call_once(co, text)
        runs.append(run)
        print(f"  run {i + 1}/{RUNS_PER_REPORT}: {'ok ' if run['valid'] else 'BAD'} "
              f"{run['latency_s']:6.2f}s  in={run.get('input_tokens')} out={run.get('output_tokens')} "
              f"(reasoning={run.get('reasoning_tokens')})  {run.get('error', '')}", flush=True)
        time.sleep(SLEEP_BETWEEN_CALLS_S)
    return {"report": path.name, "chars": len(text), **summarize(runs), "runs": runs}


def fmt(v, decimals: int) -> str:
    return "n/a" if v is None else f"{v:.{decimals}f}"


def print_table(results: list, overall: dict) -> None:
    print("\n| Report | Median latency (s) | Tokens in | Tokens out | of which reasoning | Valid |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in results + [{"report": "**overall (all calls)**", **overall}]:
        print(f"| {r['report']} | {fmt(r['median_latency_s'], 2)} | {fmt(r['median_input_tokens'], 0)} "
              f"| {fmt(r['median_output_tokens'], 0)} | {fmt(r['median_reasoning_tokens'], 0)} "
              f"| {r['validity_rate']:.0%} |")


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(REPORTS_DIR.glob("*.txt"))
    if not paths:
        sys.exit(f"error: no .txt files found in {REPORTS_DIR}")
    co = build_client()
    print(f"model={MODEL}  thinking={THINKING}  reports={len(paths)}  runs/report={RUNS_PER_REPORT}")
    results = []
    for path in paths:
        print(f"\n{path.name}")
        results.append(bench_report(co, path))
    overall = summarize([run for r in results for run in r["runs"]])
    payload = {"model": MODEL, "thinking": THINKING,
               "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "runs_per_report": RUNS_PER_REPORT, "temperature": TEMPERATURE,
               "max_output_tokens": MAX_OUTPUT_TOKENS, "system_prompt": SYSTEM_PROMPT,
               "schema": REPORT_SCHEMA, "overall": overall, "reports": results}
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_table(results, overall)
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
