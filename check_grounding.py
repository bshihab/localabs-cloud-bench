#!/usr/bin/env python3
"""
Sanity-check a results file for invented values.

For every call in results.json (or the file given as argv[1]), every number the
model wrote in ANY field must appear verbatim in the source report, and every
medication it listed must be named there. This is a necessary condition for
faithfulness, not a sufficient one: it catches fabricated values, not wrong
explanations. Single-digit integers are ignored (they occur in ordinary prose
such as "3 to 5 questions").

    python check_grounding.py                       # checks results.json
    python check_grounding.py results_trial_2026-08-29.json
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NUMBER = re.compile(r"\d+\.\d+|\d{2,}")  # decimals, or integers of 2+ digits


def strings_in(output: dict) -> list:
    """Every free-text string in one model output, across all five fields."""
    return ([output["summary"]] + output["diet"] + output["questions_for_doctor"]
            + [f"{g['term']} {g['plain_language']}" for g in output["glossary"]]
            + [f"{m['name']} {m['note']}" for m in output["medications"]])


def main() -> None:
    results = json.loads((HERE / (sys.argv[1] if len(sys.argv) > 1 else "results.json")).read_text())
    violations, outputs = [], 0
    for report in results["reports"]:
        source = (HERE / "reports" / report["report"]).read_text()
        for run_no, run in enumerate(report["runs"], start=1):
            if not run["valid"]:
                continue  # nothing to check; benchmark.py already scored it invalid
            outputs += 1
            for text in strings_in(run["output"]):
                for number in set(NUMBER.findall(text)):
                    if number not in source:
                        violations.append((report["report"], run_no, f"number {number!r}", text[:80]))
            for med in run["output"]["medications"]:
                if med["name"].lower() not in source.lower():
                    violations.append((report["report"], run_no, f"medication {med['name']!r}", ""))
    for v in violations:
        print("VIOLATION:", *v)
    print(f"{len(violations)} violations in {outputs} outputs ({results['model']})")
    sys.exit(1 if violations else 0)


if __name__ == "__main__":
    main()
