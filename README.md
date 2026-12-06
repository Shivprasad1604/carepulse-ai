# CarePulse AI

Upload a pathology lab report as a PDF. CarePulse reads every test value out of
it, estimates risk across 25 conditions with a trained model, and matches health
insurance policies to the risks that actually showed up.

Built as a single Python stack — FastAPI, scikit-learn, Streamlit. No Node, no
npm, no build step.

---

## Why this exists

Diagnostic labs hand patients a PDF full of numbers — HbA1c, LDL, creatinine,
ferritin — and no explanation. A doctor reads it in ten seconds. A patient
cannot. Two problems follow:

1. **They don't know what the numbers mean.** Is a ferritin of 18 fine?
2. **They buy insurance blind.** People pick a plan on price or brand, with no
   connection to the conditions their own body is already signalling.

The insight: those are the same problem. The lab report already contains what
you'd need to choose insurance intelligently. Nobody was joining the two.

---

## Architecture

```
┌──────────────────┐              ┌─────────────────────────┐
│  Streamlit UI    │  ──────────▶ │  FastAPI  (app/)        │
│  ui/app.py       │   HTTP/JSON  │  validation · flow      │
└──────────────────┘              └───────────┬─────────────┘
                                              │ direct import
                                              ▼
                                  ┌─────────────────────────┐
                                  │  ML layer  (ml/)        │
                                  │  agent · model · rules  │
                                  └───────────┬─────────────┘
                                              ▼
                                  ┌─────────────────────────┐
                                  │  MongoDB or JSON store  │
                                  └─────────────────────────┘
```

| Layer | Job | Owns |
|---|---|---|
| **Streamlit** (`ui/`) | What the user sees | Presentation only |
| **FastAPI** (`app/`) | The flow of the application | Validation, orchestration, cleanup |
| **ML layer** (`ml/`) | The intelligence | Extraction agent, risk model |
| **Rules** (`app/services/`) | Every user-facing decision | Eligibility, ranking, narration limits |
| **Store** | The knowledge | Policies, treatment costs |

### The design principle

> **The model estimates. Deterministic rules decide. The LLM only narrates.**

The Random Forest produces a *probability*. What happens with that probability —
which plans show, which get flagged — is decided by six numbered, versioned rules
in `app/services/eligibility_rules.py`. The LLM writes the explanation in plain
English; it never sees a lab value or a model probability, and it cannot change a
verdict.

Exactly one constant lets a model probability cross into the decision layer:

```python
PRE_EXISTING_THRESHOLD = 0.55
```

Everything downstream of it is deterministic and auditable.

### Why one language

An earlier version ran Node/Express calling Python through `subprocess.spawn()`.
That cost ~200ms of interpreter startup per request, reloaded the 50MB model from
disk on **every** prediction, serialised data across a process boundary, and
required inferring failures from exit codes.

Moving the web layer to Python removed all of it. The API imports the model
directly; artefacts load **once at startup (2.1s)** and stay in memory. Measured
end to end, upload to full response: **1.7s**.

---

## Setup

```bash
pip install -r requirements.txt

# only needed to read scanned/photographed reports (the OCR strategies)
sudo apt install tesseract-ocr        # macOS: brew install tesseract
```

That's the whole installation. MongoDB and a Gemini key are both **optional** —
without them the project uses a bundled JSON store and deterministic template
narration, and every feature still works.

### Build the model (once)

```bash
cd ml
python generate_dataset.py      # 5,000 synthetic patients -> data/
python train_model.py           # trains and saves models/*.pkl
python make_sample_report.py    # test PDFs in sample_reports/
```

### Verify it

```bash
python evaluate_extraction.py   # extraction accuracy vs ground truth
python test_agent.py            # agent retry + escalation behaviour
python compare_baseline.py      # rules baseline vs the model
```

### Run it

```bash
uvicorn app.main:app --reload   # API -> http://localhost:8000/docs
streamlit run ui/app.py         # UI  -> http://localhost:8501
```

The Streamlit UI calls the ML layer directly, so it runs standalone. The API is
there for programmatic access and the interactive docs.

### Run the tests

```bash
pip install -r requirements-dev.txt
pytest -v        # extraction must stay at 100%, plus the API contract
```

---

## Deployment

One container serves everything on a single port:

```
                 ┌──────────── container :7860 ─────────────┐
 browser ──────▶ │ nginx ──  /             ─▶ Streamlit UI  │
                 │       ──  /api  /docs   ─▶ FastAPI       │
                 └──────────────────────────────────────────┘
```

The model is **trained inside the image build**, so the pickles are always
loaded by the exact scikit-learn version that produced them. No `.pkl` is ever
committed.

### Locally with Docker

```bash
docker compose up --build        # -> http://localhost:7860
```

| URL | What |
|---|---|
| `http://localhost:7860/` | Streamlit UI |
| `http://localhost:7860/docs` | Interactive API docs |
| `http://localhost:7860/api/health` | Health check |

Run the UI on its own with `streamlit run ui/app.py`. It then loads the model
in-process. With `CAREPULSE_API_URL` set, it calls that API instead.

### Live deployment

**https://carepulse-ai-q044.onrender.com** (UI) ·
[`/docs`](https://carepulse-ai-q044.onrender.com/docs) (API) ·
[`/api/health`](https://carepulse-ai-q044.onrender.com/api/health)

Hosted on Render's free tier (Docker, 512MB RAM, 0.1 CPU), which redeploys on
every push to `main`. A free instance sleeps after 15 minutes idle, so the
first request after that takes about a minute.

**Fitting in 512MB.** The UI is a thin client of the API inside the container
(`CAREPULSE_API_URL`), so the forest is loaded once, in one process, and
cached (`lru_cache` on `load_artifacts`). OCR wraps the rendered pixels
directly rather than round-tripping through PNG, and the 600 DPI pass renders
greyscale up front, which is pixel-identical after binarisation. Measured
under a hard 512MB limit with swap off: about 320MB idle and a 457MB API peak
on the OCR path. CI runs the container under that same limit.

### Continuous integration

| Workflow | Trigger | Does |
|---|---|---|
| `CI` | every push and PR | trains the model (cached), runs `pytest`, builds the Docker image, starts it under a 512MB limit and sends real PDFs, including the OCR path, through the proxy |
| `Deploy to Hugging Face Spaces` | manual | optional second host. Free HF accounts currently get no Spaces CPU quota, so it needs a PRO account plus an `HF_TOKEN` secret and `HF_SPACE` variable |

The same image runs unchanged on any host that sets `$PORT` (Render, Railway,
Fly.io, Cloud Run, Hugging Face).

---|---|---|
| `CI` | every push and PR | trains the model (cached), runs `pytest`, builds the Docker image, starts it and analyses a real PDF through the proxy |
| `Deploy` | CI green on `main` | pushes a snapshot to a Hugging Face Space (Docker SDK, free CPU tier) |

To enable deploys, add to the GitHub repo under
*Settings → Secrets and variables → Actions*:

- secret `HF_TOKEN`: a Hugging Face access token with **write** scope
- variable `HF_SPACE`: for example `your-hf-username/carepulse-ai`

The Space is created on the first run if it doesn't exist. The same image runs
unchanged on any host that sets `$PORT` (Render, Railway, Fly.io, Cloud Run).

---

## How a report is processed

```
PDF uploaded
    ↓
VALIDATE FILE          extension · MIME · magic bytes %PDF- · 10MB cap · random filename
    ↓
┌─────────────── THE AGENT LOOP ───────────────┐
│  EXTRACT with current strategy                │
│      ↓                                        │
│  VALIDATE  1. value possible?                 │
│            2. agrees with other values?       │
│            3. confident match?                │
│      ↓                                        │
│  all fields OK? ── yes ──▶ ACCEPT             │
│      │ no                                     │
│  strategies left? ── yes ──▶ loop ────────────┘
│      │ no
│      ▼
│  ESCALATE TO HUMAN  + audit trail, no risk score
└───────────────────────────────────────────────
    ↓ (accepted)
RISK MODEL             26 forests × 200 trees
    ↓
RULES ENGINE           ELIG-01 … ELIG-06 decide eligibility
    ↓
LLM NARRATOR           writes the explanation only
    ↓
RESPONSE               PDF deleted in a finally block
```

### The five extraction strategies, cheapest first

| | Strategy | Fixes |
|---|---|---|
| S1 | Text layer, line by line | The normal case |
| S2 | Rebuild rows from word coordinates | Multi-column layouts |
| S3 | Relaxed regex, 3-line window | Values wrapped onto the next line |
| S4 | OCR at 300 DPI | Scanned documents |
| S5 | OCR at 600 DPI + binarisation | Poor-quality photos |

From attempt three onward, strategies target **only the unresolved fields**.

### Three levels of validation

**Range** — is the value physiologically possible?

**Cross-field** — do the values agree with each other? Blood chemistry is
internally constrained:

| Check | Relationship |
|---|---|
| Rule of three | Hematocrit ≈ 3 × Hemoglobin |
| MCHC identity | MCHC = (Hb / Hct) × 100 |
| MCV identity | MCV = (Hct / RBC) × 10 |
| Differential | Neutrophils + Lymphocytes + Eosinophils ≤ 100% |
| Glycemic coherence | Est. avg glucose = 28.7 × HbA1c − 46.7 |
| Lipid logic | LDL cannot exceed total cholesterol |

This catches what a range check cannot. Hemoglobin 14.8 with hematocrit 22.0 —
both individually normal, but they can't both be true.

**Confidence** — a long specific pattern match scores higher than `\bhb\b`; a
unit on the same line raises confidence; a value that is *exactly* a round
reference bound (100, 140, 200) **lowers** it, because that's the signature of
having grabbed the reference range instead of the result.

---

## The model

**26 Random Forests** (25 conditions + "Healthy"), one per label, wrapped in
`MultiOutputClassifier`. 200 trees each — 5,200 trees total.

```python
MultiOutputClassifier(
    RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
)
```

The wrapper is not cosmetic. Passing `class_weight='balanced'` to a forest with a
2-D target makes scikit-learn **multiply** weights across all 26 label columns,
so patients with several rare diseases dominate training. Measured: micro-recall
**65% → 87%** with the wrapper. Same data, same hyperparameters.

### Why Random Forest

Interpretability — feature importances per disease, so a user can be told which
lab values drove their result. Native multi-label handling through the wrapper.
And at 5,000 rows of tabular data, tree ensembles beat neural networks while
training in seconds and explaining far more.

---

## The data

**5,000 synthetic patients · 38 lab parameters · 25 diseases · 1.77 labels/patient**

Real patient records can't be shared, so the dataset is generated — but the
**disease is picked first and the lab values generated from it**. Random labs
with labels attached afterward would be noise that nothing could learn from.
This also matches the direction causation runs: the disease causes the abnormal
value.

Co-morbidities are built in (35% of diabetics also get hypertension, 70% of
iron-deficient patients are also anemic), along with deliberate data-quality
problems: missing values, numbers stored as text, junk strings, impossible
outliers, duplicate rows.

**Class imbalance: Heart Disease 376 vs Thalassemia 27 — 14:1.** That single fact
drives the class weighting and the choice to report F1 and recall rather than
accuracy.

The 38 parameters: CBC (13), glycemic (3), lipid (4), renal (4), hepatic (5),
thyroid (3), vitamins and inflammation (4), vitals (2) — the contents of a
standard health checkup package.

---

## Results

### Extraction

| Metric | Value |
|---|---|
| Field-level accuracy, digital PDFs | **100%** (97/97 fields, 3 layouts) |
| Scanned PDF, OCR path | **35/36 fields at 93% confidence** |

Measured against ground truth by `evaluate_extraction.py`.

### Risk model — 1,000 held-out patients

| Metric | Value |
|---|---|
| **Micro F1** | **0.896** |
| Precision (micro) | 92.5% |
| Recall (micro) | 87.0% |
| Label-wise accuracy (1 − Hamming loss) | 98.6% |
| Exact-match accuracy (all 26 labels) | 73.2% |
| Macro F1 | 0.860 |
| 5-fold CV F1 | **0.888 ± 0.006** |

Measured on scikit-learn 1.8.0. **The exact figure is version-sensitive**: the
same code, same data and same `random_state=42` on scikit-learn 1.9.1 gives
micro-F1 **0.911** (precision 89.9%, recall 92.2%, CV 0.909 ± 0.004), because
RandomForest and KNNImputer internals change between releases. The rules
baseline is unaffected at 0.676 either way, since it does no learning. The
conservative 0.896 is quoted throughout.

Two accuracy figures are reported deliberately. Exact-match requires all 26
predictions correct simultaneously. Label-wise measures per-label correctness.
Quoting only the second would be misleading.

### Was ML necessary? (measured, not assumed)

`baseline_rules.py` implements the published clinical thresholds — ADA for
diabetes, WHO for anemia, KDIGO for kidney disease, Mentzer index for
thalassemia. No learning. `compare_baseline.py` runs it against the model on the
same held-out split, with no threshold tuned on training data.

| Metric | Rules | Model | Δ |
|---|---|---|---|
| Precision (micro) | **57.6%** | 92.5% | +34.9 |
| Recall (micro) | 81.8% | 87.0% | +5.2 |
| **F1 (micro)** | **0.676** | **0.896** | **+0.220** |

Per-disease: **model wins 19, rules win 2, 5 tie.** (On scikit-learn 1.9.1 the
same comparison gives 0.676 vs 0.911, model wins 21, rules win 1, 4 tie — the
rules side is identical, only the model moves.)

The gap is almost entirely precision — **the rules over-fire**. A fixed threshold
has no notion of how far past the line a value sits or whether the rest of the
panel agrees. Someone with uric acid at 7.1 gets flagged for gout regardless of
everything else on the report.

**Where rules still win:** Pancreatitis Risk (95.7 vs 58.8) and Gout (40.0 vs
33.3). Both are defined by a single threshold on a single analyte. When a disease
genuinely *is* one threshold, a rule beats a model trained on 43 examples.

---

## API

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/api/health` | Liveness, model and store status |
| `POST` | `/api/reports/analyse` | PDF upload → extraction + risk + policies |
| `POST` | `/api/reports/predict` | JSON lab values → risk + policies (no PDF) |
| `GET` | `/api/insurance/policies` | Browse policies, optional `?disease=` filter |
| `GET` | `/api/insurance/treatment-costs` | Treatment cost reference table |
| `GET` | `/api/rules` | The eligibility rule table itself |
| `GET` | `/docs` | Interactive API documentation |

`/api/rules` exists on purpose: if a decision has to be auditable, the rules that
produced it have to be inspectable.

An escalated report returns **HTTP 202** with the audit trail and **no risk
score** — the report is valid and queued for review, not failed.

---

## The insurance layer

Policies are scored out of 100: coverage match 40, waiting period 25, claim
settlement ratio 15, sum insured adequacy 10, co-pay burden 10, minus 30 per
explicitly excluded condition.

**The waiting period carries 25 points for a reason.** Insurance covers
*unexpected* events. A condition you already show markers for is subject to a
pre-existing-disease waiting period, typically 24–48 months. So recommending the
plan with the "best diabetes coverage" to someone already showing diabetic
markers is actively bad advice if that plan has a 48-month wait.

Six deterministic eligibility rules run before scoring, and ineligible policies
sort below every eligible one **regardless of score** — a rule outranks a learned
score by design.

---

## Privacy

Uploaded PDFs are written to a randomised filename, processed, and deleted in a
`finally` block so they're removed on both the success and failure paths. Only
extracted values and predictions are persisted — never the document.

---

## Honest limitations

- **The training data is synthetic.** Real patient records can't be shared, so
  the dataset is generated from clinical rules. The model therefore partly
  learned rules that were encoded, and the metrics are optimistic. On real lab
  data the gap between the rules baseline and the model would likely narrow.
- **This is screening, not diagnosis.** No imaging, symptoms, family history or
  medication history.
- **Two labels are genuinely weak.** Obesity Risk gets 30% recall because the
  dataset has no BMI — the model infers body composition from metabolic proxies.
  That's a data-collection fix, not a modelling one.
- **Reference ranges are not age- or sex-adjusted** beyond hemoglobin.
- **Insurance policies in the seed data are illustrative**, modelled on the
  structure of real Indian health plans but not tied to any actual insurer.
- **The recommendation engine is rule-based**, because there's no purchase data
  to train a ranker on — and because financial advice should be explainable line
  by line.

---

## Project layout

```
carepulse-ai/
├── app/
│   ├── main.py                     FastAPI application
│   ├── data/                       policies.json, treatment_costs.json
│   └── services/
│       ├── eligibility_rules.py    ELIG-01 … ELIG-06, risk bands
│       ├── recommendation.py       100-point scorecard
│       ├── narrator.py             LLM narration + guardrails
│       └── store.py                MongoDB or JSON, one interface
├── ml/
│   ├── generate_dataset.py         5,000 synthetic patients
│   ├── train_model.py              13-step training pipeline
│   ├── extract_report.py           regex/NLP extraction
│   ├── extraction_agent.py         the self-correcting agent loop
│   ├── predict.py                  inference + rules cross-check
│   ├── baseline_rules.py           clinical thresholds, no learning
│   ├── compare_baseline.py         rules vs model, same test set
│   ├── evaluate_extraction.py      extraction accuracy benchmark
│   ├── test_agent.py               retry + escalation test cases
│   └── structure_insurance.py      Gemini policy-document parsing
├── ui/app.py                       Streamlit interface
├── tests/                          pytest: extraction accuracy + API contract
├── deploy/                         nginx.conf, start.sh (container entrypoint)
├── .github/workflows/              ci.yml, deploy.yml
├── Dockerfile                      multi-stage: trains model, then serves
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

### A note on the trained model

The trained `models/*.pkl` files (~50MB) are not committed. They're fully
reproducible: `python train_model.py` regenerates them with identical results
for a given scikit-learn version, because `random_state=42` is fixed throughout.
The Docker build and CI both train them from scratch. `models/metadata.json` is included
so the feature order and metrics can be inspected without retraining.
