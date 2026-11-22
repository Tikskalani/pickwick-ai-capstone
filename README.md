# Pickwick AI: emergency triage for phone calls

**ITAI 2277 AI Capstone · Houston Community College · Fall 2026**
Trilok Kalani · Instructor: Prof. Anna Devarakonda

Pickwick AI is an AI phone receptionist for small service businesses, live at
[pickwick.ai](https://pickwick.ai). It answers the phone, tells callers it is automated, writes
the job down and asks the owner before it books anything. When a caller reports gas, carbon
monoxide, smoke or fire, a fixed safety rule tells them to hang up and call 911.

**This repository is the part you can download, install and test:** the emergency-triage
model built for the course. It reads one caller sentence, in English or Spanish, and decides:

| Tier | Meaning |
|---|---|
| **EMERGENCY** | The safety rule found a named hazard |
| **CHECK** | Only the trained model fired: the receptionist would ask one safety question |
| **ROUTINE** | Neither fired |

The rule is predictable but misses new wordings ("it reeks like a gas station"). The model
catches many of them. Together they raise recall on 92 unseen sentences from 60.5% to 95.3%.

![The web demo classifying a sentence the rule misses](docs/images/web-demo.png)

> A research demo, not a safety device. In a real emergency, call 911.

---

## Try the live product (no install)

- Call the AI receptionist on Pickwick's public demo line: **(713) 581-2403**. Calls are
  recorded, and the caller is told so first.
- Open the owner dashboard with invented demo data: **[pickwick.ai/try](https://pickwick.ai/try)**.

The receptionist's source code is a private commercial product, so it is not in this
repository. Its architecture, testing and deployment are documented in
[docs/](docs/).

---

## Install

You need **Python 3.10 or newer** and git. Everything runs on a normal laptop CPU.

```bash
git clone https://github.com/Tikskalani/pickwick-ai-capstone.git
cd pickwick-ai-capstone
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate
```

Install (light mode: about 350 MB of Python packages, a few minutes):

```bash
pip install -e ".[dev]"
```

Optional **full mode** adds the multilingual sentence encoder for new sentences
(about 700 MB more, including PyTorch; the encoder downloads on first use):

```bash
pip install -e ".[full,dev]"
```

## Run

```bash
pickwick-triage train                                   # train the models (a few seconds, no internet)
pickwick-triage classify "It smells like rotten eggs in the basement" "My AC stopped cooling"
pickwick-triage serve                                   # web page at http://127.0.0.1:8000
pickwick-triage evaluate                                # reproduce the results table below
```

Example output (light mode):

```
EMERGENCY  p=0.97  rule=gas               It smells like rotten eggs in the basement
           words: smells +0.64, basement +0.57, like +0.48
CHECK      p=0.90  rule=none              The whole hallway reeks like a gas station
           words: like +0.61, hallway +0.56, gas +0.40
ROUTINE    p=0.18  rule=none              My AC stopped cooling
           words: cooling -1.25, ac -0.95, stopped +0.22
```

`words` lists the words that pushed the word model most, with their weight. The model learned
some quirks from a small dataset ("hallway" and "like" lean toward emergency), which is one
more reason it only ever adds a safety question.

`classify` takes `--mode light|full` and `--json`. Without `--mode` it uses full mode when the
encoder is installed and light mode otherwise. The web page also has a JSON API:
`POST /api/classify` with `{"text": "..."}`, and `GET /api/health`.

## Test

```bash
python -m pytest
```

The 27 tests cover the rule, the model tiers, the web API, and a check that the published
Weeks 7-10 results are reproduced exactly. They run in light mode, with no internet and no GPU.
GitHub Actions runs them on Windows and Linux with Python 3.10 and 3.12 on every push.

---

## Results

`pickwick-triage evaluate`, challenge set of 92 new sentences (43 emergencies), never used for
training or tuning:

| System | Recall | Precision | Emergencies missed | False alarms |
|---|---|---|---|---|
| Production rule alone | 60.5% | 83.9% | 17 | 5 |
| Model (full) | 95.3% | 64.1% | 2 | 23 |
| **Production rule OR model (published system)** | **95.3%** | **63.1%** | **2** | **24** |
| Model (light, word model only) | 90.7% | 63.9% | 4 | 22 |

The model trades precision for recall on purpose: a false alarm costs one extra question,
while a missed emergency could cost a life. The threshold is the highest value that keeps
validation recall at 95% or above.

The system still misses 2 sentences, including *"My daughter can't breathe and the heater has
been on all night"*. That is why the model is **not in production yet**. The plan is to run it
in shadow mode first: it logs a verdict next to the rule's on real calls, people review the
disagreements every week, and only then does a model-only flag change what the caller hears.

### The two rules

- **Production rule:** the rule inside the live receptionist. It is private, so this
  repository stores its verdict on every evaluation sentence (column `rule` in `data/`). That
  is enough to reproduce its published numbers without its code.
- **Demo rule** (`src/pickwick_triage/rule.py`): a simpler, public rule written for this
  repository, used by `classify` and the web page. It catches fewer wordings (32.6% recall on
  the challenge set), which makes the model's job easier to see.

## How it works

```
caller sentence ──► demo/production rule ──► named hazard? ──yes──► EMERGENCY
        │
        └──► word model (TF-IDF 1-2 grams, function words removed, logistic regression) ─┐
        └──► embedding model (multilingual MiniLM-L12 + logistic regression) ────────────┤ mean
                                                                                          ▼
                                                        probability ≥ threshold? ─yes─► CHECK
                                                                                 └─no──► ROUTINE
```

In the Weeks 7-10 study, seven model types were compared with 5-fold cross-validation and
precision-recall AUC: TF-IDF with logistic regression, linear SVM and naive Bayes; sentence
embeddings with logistic regression; an ensemble; and two rule-plus-model hybrids. Every
configuration tried is logged in [results/experiments.csv](results/experiments.csv).

## Repository map

| Path | What it is |
|---|---|
| `src/pickwick_triage/rule.py` | The public demo safety rule (English and Spanish) |
| `src/pickwick_triage/model.py` | Loads the models and classifies a sentence; light and full modes |
| `src/pickwick_triage/train.py` | Trains both models and sets the thresholds |
| `src/pickwick_triage/evaluate.py` | Scores every system on the test split and the challenge set |
| `src/pickwick_triage/web.py` | FastAPI web page and JSON API |
| `src/pickwick_triage/cli.py` | The `pickwick-triage` command |
| `data/dev_sentences.csv` | 357 labelled sentences with train / validation / test splits |
| `data/challenge_set.csv` | 92 new sentences for the final test |
| `data/embeddings.npz` | Pre-computed sentence embeddings, so light installs can evaluate full mode |
| `data/DATA_CARD.md` | Where the data came from and what it is not |
| `results/` | Experiment log, model selection and refinement from the Weeks 7-10 study; `evaluation.json` is what `evaluate` writes |
| `tests/` | The test suite |
| `docs/` | Final presentation and technical report (PDF), user guide for business owners, images |

## Data and ethics

- **No real caller data.** Every sentence was written for testing: the safety rule's test
  suite, the receptionist's scripted test callers, and a challenge set written for this study.
  No transcript, recording or phone number from a real call is in this repository. See
  [data/DATA_CARD.md](data/DATA_CARD.md).
- **The rule stays in charge.** The model can only add a safety question. It never lowers an
  emergency to routine.
- **English and Spanish only.** Accuracy in other languages is unknown.

## The wider project

| Course phase | What was delivered |
|---|---|
| Weeks 1-3 | Proposal: problem, requirements, technology choices |
| Weeks 4-6 | Data report and preprocessed dataset from 85 real calls (kept private) |
| Weeks 7-10 | This triage model and its evaluation |
| Weeks 11-13 | The integrated, deployed receptionist (documented in docs/) |
| Weeks 14-16 | Final fixes from real calls, 90% test coverage of the product, user guide, this repo |

Built with AI coding assistants (Claude Code) under my direction: I set the requirements, made
the decisions, ran the tests and approved every change.

## License

MIT. See [LICENSE](LICENSE).
