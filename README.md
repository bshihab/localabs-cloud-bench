# localabs-cloud-bench

[Localabs](https://github.com/bshihab/localabs) is an iPhone app I built that
turns a photo of a lab report into a plain-language explanation for the
patient. It runs MedGemma 4B, a 4-billion-parameter medical language model,
entirely on the phone, so the report never leaves the device. It produces
five sections: a summary, a glossary of the medical terms, diet topics,
questions for the doctor, and the medications the report lists.

This repository measures how a cloud model handles the same task. It sends
8 synthetic lab reports to **Cohere's Command A+ through the Chat API with
structured JSON output** and records latency, token usage (from which cost
is estimated), whether each response contains all five sections in the
required JSON format, and whether every number in the output appears in the
source report.

The goal is a fair, reproducible cloud reference point next to the on-device
baseline - not a claim that either approach "wins". Everything here is
synthetic; no real patient data is involved.

**Headline (two full runs, 48 calls, `command-a-plus-05-2026`):**

- 100% structurally valid output - every call returned JSON with all five fields
- 7.1 s median latency per report over home Wi-Fi, vs. ~12 s for MedGemma 4B on an iPhone 17
- about $0.02 per report at Command A tier pricing; roughly half of that is reasoning tokens
- zero ungrounded numbers across all 48 outputs (`check_grounding.py`)
- Command A+ cannot combine `thinking: disabled` with a JSON schema (422); thinking stays on with a 1,024-token budget

## What it measures

For every report, every run:

| Metric | How it is measured |
|---|---|
| **Latency** | Wall-clock seconds around the `co.chat()` call. Includes DNS/TLS, network round trip, server queueing, schema-constrained generation and response download. |
| **Tokens in / out** | `usage.tokens.input_tokens` / `output_tokens` from the API response (Cohere's tokenizer). `usage.tokens.reasoning_tokens` - the thinking portion of the output - and `usage.billed_units.*` (what you actually pay for) are recorded too. |
| **Structure validity** | Response parses as JSON **and** all five fields are present with the right type (`summary` string, the other four arrays). |

Per-report and overall **medians** are reported (3 runs each), because a
single cloud call can be an outlier in either direction.

## Methodology

**Data.** `reports/` holds 8 synthetic lab reports written to look like OCR'd
printouts - fake demographics, accession numbers, test names, values, units,
reference ranges, H/L flags, lab footnotes and (on some) a "current
medications" list:

| File | Panel | Notable |
|---|---|---|
| `01_cbc.txt` | Complete blood count with differential | microcytic anemia pattern, no medications |
| `02_cmp.txt` | Comprehensive metabolic panel | high glucose, AST/ALT |
| `03_lipid.txt` | Lipid panel | several H flags, one medication listed |
| `04_thyroid.txt` | Thyroid panel with antibodies | high TSH/TPO, a `<1.0` below-detection value |
| `05_hba1c.txt` | HbA1c + fasting glucose/insulin | prediabetes-range A1c, one medication |
| `06_urinalysis.txt` | Urinalysis with microscopy | non-numeric results (Trace, 2+, Many) |
| `07_vitamin.txt` | Vitamin / nutritional panel | low vitamin D and zinc, borderline B12 |
| `08_mixed_abnormal.txt` | BMP + magnesium + BNP + CBC, two pages | many flags, five medications, page markers |

**Prompt.** One system prompt (see `SYSTEM_PROMPT` in `benchmark.py`)
mirrors the localabs rules: plain language for a patient, grounded only in
the provided text, no diagnosis, no treatment advice, medications only if the
report names them. The user message is the raw report text.

**Schema.** `response_format = {"type": "json_object", "json_schema": ...}`
with exactly five required fields, matching the five localabs sections:

```json
{
  "summary": "string",
  "glossary": [{"term": "string", "plain_language": "string"}],
  "diet": ["string"],
  "questions_for_doctor": ["string"],
  "medications": [{"name": "string", "note": "string"}]
}
```

Cohere enforces the schema with constrained decoding, so a structurally
invalid answer should be rare; the validity check is still performed in
Python so the number is measured, not assumed.

**Procedure.** For each report: 3 calls at `temperature=0.3` and
`max_tokens=4000`, thinking on with a 1,024-token budget (see below), and a
4 s sleep between calls to stay inside the 20 requests/min limit that applies
to trial keys and to Command A+ on production keys (a full run is 24 of the
1,000 calls/month allowance). Failed calls (network, rate limit, 5xx) are
recorded as invalid runs rather than aborting. Model: `command-a-plus-05-2026`,
Cohere's current flagship as of 2026-08-29; override with `CO_MODEL=...`.

**Thinking.** Command A+ is a reasoning model: it "thinks" before
answering and returns a `thinking` content item ahead of the `text` item.
The obvious fair-comparison move - `thinking={"type": "disabled"}`, since
the on-device model does not reason - **does not work with a JSON schema on
this model**: every such call returned `422 INVALID_TOOL_GENERATION`
(observed 2026-08-29, 5/5 attempts across two reports). Left at its default,
thinking ran to ~1,100 tokens and the answer was truncated at
`max_tokens=1500`. So the benchmark keeps thinking on with
`token_budget=1024` and `max_tokens=4000`, and records `reasoning_tokens` for
every call so the overhead is visible rather than hidden inside "tokens
out". For a non-reasoning comparison use `CO_MODEL=command-a-03-2025`; the
script then omits the `thinking` parameter (which that model rejects).

## How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export CO_API_KEY=your_key_here        # from https://dashboard.cohere.com/api-keys
python benchmark.py                    # all 8 reports x 3 runs, ~3-5 min with sleeps
python benchmark.py reports/01_cbc.txt # smoke test on one report (3 calls)
python check_grounding.py              # numbers/medications in outputs vs. source reports
```

Output: a markdown table on stdout and `results.json` containing every call
(latency, tokens, validity, the parsed model output, and the exact prompt +
schema used). The key is read from the environment only; nothing writes it
to disk.

## Results

Two full runs were made a day apart with identical configuration. The table
is the 2026-08-30 run (`results.json`); the 2026-08-29 run is archived in
`results_trial_2026-08-29.json` and had a median latency within 2% of it (7.24 s vs 7.11 s) and a
higher median output (1,950 tokens vs 1,729).

- Date: 2026-08-30, all 24 calls `finish_reason: COMPLETE`
- Model: `command-a-plus-05-2026`, thinking on, `token_budget=1024`
- Key type: trial (free; the API behaves identically to a production key,
  which would have billed about $0.46 for the run at the assumed rate)
- Network: home Wi-Fi, Austin TX, from a Mac
- Latency spread across all 24 calls: 4.06 to 11.04 s
- 13 of 24 calls used the full 1,024-token thinking budget; the answer
  still completed and validated every time

| Report | Median latency (s) | Tokens in | Tokens out | of which reasoning | Valid |
|---|---:|---:|---:|---:|---:|
| 01_cbc.txt | 7.89 | 1129 | 2079 | 1024 | 100% |
| 02_cmp.txt | 7.02 | 1123 | 1887 | 959 | 100% |
| 03_lipid.txt | 6.34 | 1003 | 1717 | 1024 | 100% |
| 04_thyroid.txt | 7.20 | 1000 | 1553 | 772 | 100% |
| 05_hba1c.txt | 7.25 | 1026 | 1615 | 1023 | 100% |
| 06_urinalysis.txt | 7.84 | 1037 | 2088 | 1024 | 100% |
| 07_vitamin.txt | 6.20 | 1047 | 1297 | 517 | 100% |
| 08_mixed_abnormal.txt | 8.72 | 1347 | 2239 | 1024 | 100% |
| **overall (all calls)** | 7.11 | 1042 | 1729 | 1024 | 100% |

## Comparison with the on-device baseline (localabs)

| | Cloud - Cohere Command A+ | On-device - localabs |
|---|---|---|
| Model | `command-a-plus-05-2026`, Cohere's mixture-of-experts flagship (128k context), thinking on (1,024-token budget) | MedGemma 4B, Q4 quantized, ~2.5 GB |
| Runs on | Cohere's servers | iPhone 17 GPU via llama.cpp (Metal) |
| Latency per report | 7.1 s median (includes network; 4.1-11.0 s range) | ~12 s |
| Marginal cost per report | about $0.02 at Command A tier pricing, roughly half of it reasoning tokens (see below) | $0 |
| Fixed cost | none | one-time ~2.5 GB model download, battery/thermal load |
| Works offline | no | yes |
| Report text leaves the device | yes - sent to a third party | never |
| Structured output | schema-enforced JSON | headed markdown split by a regex parser |
| Quality ceiling | large frontier model | 4B model, medically tuned |

**Estimated cost per report.** Cohere's public pricing page lists only
legacy models as of 2026-08-29; the Command A tier (and Command A+ per
third-party trackers) is billed at **$2.50 per 1M input tokens and $10.00
per 1M output tokens** - the same rate the pricing page shows for
Command R+ 08-2024. Verify on <https://cohere.com/pricing> before relying on
it. Using the medians from `results.json`:

```
cost_per_report = billed_in x 2.50 / 1e6 + billed_out x 10.00 / 1e6
this run's medians: 841 in + 1725 out (~1024 of it reasoning)
                  -> $0.0021 + $0.0173 = $0.019
```

So about two cents per report, or about $19 per 1,000 - and roughly half of
it is thinking tokens the patient never sees. The whole 24-call run would have
billed about $0.46 on a production key. Trial keys are free but rate-limited
and not licensed for production use.

### Caveats - read before quoting numbers

- **Cloud latency includes the network.** DNS, TLS, geographic distance to
  Cohere's servers, and server-side queueing all land inside the number.
  Run at different times of day; the spread matters as much as the median.
- **The models are not the same size or class.** Command A+ is a large
  mixture-of-experts model running in a datacenter; MedGemma 4B Q4 is a
  ~2.5 GB model running on a phone. Faster or better output from the cloud
  is expected; the question is whether the delta is worth the trade-offs.
- **Reasoning tokens are inside the cloud numbers.** Command A+ cannot run
  schema-constrained output with thinking off, so latency and cost include
  up to 1,024 reasoning tokens per call. The "of which reasoning" column
  shows how much; `results.json` also stores `finish_reason` - a
  `MAX_TOKENS` there means the answer was cut off, not the model's fault.
- **Schema warm-up.** Cohere notes that a new JSON schema adds latency on
  the first few requests while it is processed. The medians dampen this, but
  run 1 of the first report may be noticeably slower.
- **Token counts are not comparable across tokenizers.** Cohere's counts
  are only meaningful for Cohere's pricing; do not compare them to
  llama.cpp token counts for MedGemma.
- **The on-device figure is one device, one prompt.** ~12 s/report is
  generation time on an iPhone 17 with the localabs prompt, which is longer
  and richer than the one used here (it also carries profile/Apple Health
  context). OCR time is excluded on both sides.
- **Synthetic input is cleaner than real OCR.** The reports mimic OCR
  layout but have no character-level OCR errors; real scans will be worse
  for both approaches.
- **This measures structure, speed and cost - not clinical quality.**
  `check_grounding.py` verifies one necessary condition: every number the
  model wrote (in any field) appears verbatim in the source report, and every
  medication it lists is named there. Both runs pass with zero violations
  across 48 outputs. That rules out invented values, not wrong explanations;
  read the outputs in `results.json` before drawing conclusions about accuracy.
- **Privacy is the real trade-off.** Every cloud call sends the full report
  text - which in real life is PHI - to a third party. Using a cloud model
  with real patient data means reviewing Cohere's data-usage and retention
  terms and, in the US, a HIPAA business associate agreement. Trial keys
  are explicitly not for production. localabs' on-device design sidesteps
  all of this: the report never leaves the phone, and there is no per-call
  cost, account, or network dependency. That is the property this
  benchmark is meant to price, not to argue away.

## Project layout

```
benchmark.py                    single-file benchmark (commented; under 200 lines)
check_grounding.py              are the model's numbers and medications in the source?
reports/                        8 synthetic lab reports (.txt)
results.json                    latest run, written by benchmark.py
results_trial_2026-08-29.json   first run, same configuration
requirements.txt                cohere SDK only
```

## Disclaimer

All reports are fabricated for testing. Nothing in this repository is
medical advice, and model outputs on these reports should not be read as
such.

