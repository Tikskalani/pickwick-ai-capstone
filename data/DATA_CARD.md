# Data card

## What is here

| File | Rows | Columns |
|---|---|---|
| `dev_sentences.csv` | 357 | `text`, `emergency` (1/0), `language` (en/es), `source`, `origin`, `rule` (production rule verdict, 1/0), `split` (train 249 / val 54 / test 54) |
| `challenge_set.csv` | 92 | `text`, `emergency`, `language`, `category`, `source`, `origin`, `rule` |
| `embeddings.npz` | 449 | `texts` and `vectors` (384 numbers each, multilingual MiniLM-L12, normalised) for every sentence above |

## Where it came from

- **344 sentences** (`source = rule_tests`) are test cases from the safety rule's automated test
  suite in the Pickwick receptionist: sentences a developer wrote to check what the rule must
  and must not flag. `origin` names the test file.
- **13 sentences** (`source = eval_openings`) are the opening lines of the receptionist's scripted
  test callers. `origin` names the scenario.
- **92 sentences** (`challenge_set.csv`) were written for this study, with AI assistance, to
  test wordings the rule had never seen: gas described as a smell, carbon monoxide symptoms,
  burning smells, Spanish, and hard negatives such as a smoke alarm that goes off while cooking.

Labels: `emergency = 1` means a life-safety hazard the receptionist must treat as urgent: gas,
carbon monoxide, smoke or fire, sparking, or symptoms that may mean carbon monoxide (headache,
dizziness, nausea with the heating on). Everything else is 0.

## What it is not

- **Not real calls.** No sentence was taken from a real caller. No names, phone numbers,
  addresses, transcripts or recordings are included. The Weeks 4-6 dataset built from real
  calls stays private.
- **Small.** 449 sentences in two languages. Results carry wide confidence intervals: the
  published system's recall on the challenge set has a bootstrap 95% interval of about 88-100%.
- **Written by people who knew the rule.** Real callers will phrase things in ways this data
  does not cover. That is why the model runs in shadow mode before it changes anything.
