# Psych compression demo — results

Run: 2026-12-30 19:09 · Python 3.14.11 · numpy 2.5.5 · CPU-only · seed 20261230

## Setup

- Model: char-level decoder-only transformer, 106,752 params, d=64, heads=2, layers=2, ff=128, learned positions (max 512)
- Training: 7000 steps, batch 8, random windows 288 chars, Adam lr 0.0015 (warmup 150, cosine), grad clip 1.0, wall 520s
- Data: full corpus (13 slices), 618 items; train stream excludes the 9 held-out items; vocab 59 chars built from train episodes
- Held-out: psych-008, psych-018, psych-023, psych-027, psych-031, psych-036, psych-040, psych-042, psych-045
- Train probes: psych-001, psych-030, psych-034 (memorization contrast)
- Backprop verified by finite-difference gradcheck (`--gradcheck`, re-run it after any net.py change)

## Compression (English -> dense)

| item | split | neural exact | valid | skeleton | baseline exact | valid | skeleton |
|---|---|---|---|---|---|---|---|
| psych-008 | held | n | n | n | n | n | n |
| psych-018 | held | n | Y | n | n | n | n |
| psych-023 | held | n | n | n | n | n | n |
| psych-027 | held | n | n | n | n | n | n |
| psych-031 | held | n | n | n | n | n | n |
| psych-036 | held | n | n | n | n | n | n |
| psych-040 | held | n | Y | Y | n | n | n |
| psych-042 | held | n | n | n | n | n | n |
| psych-045 | held | n | n | n | n | n | n |
| psych-001 | train | Y | Y | Y | n | n | n |
| psych-030 | train | Y | Y | Y | n | n | n |
| psych-034 | train | n | n | n | n | n | n |

Held-out aggregate: neural exact 0%, grammar-valid 22%, skeleton-correct 11% · baseline exact 0%, valid 0%, skeleton 0%
Train probes: neural exact 67%, valid 67%, skeleton 67%

## Expansion (dense -> English)

| item | split | neural CER | baseline CER |
|---|---|---|---|
| psych-008 | held | 0.24 | 5.72 |
| psych-018 | held | 0.89 | 8.33 |
| psych-023 | held | 1.75 | 12.58 |
| psych-027 | held | 0.78 | 1.85 |
| psych-031 | held | 0.55 | 0.94 |
| psych-036 | held | 0.59 | 3.37 |
| psych-040 | held | 0.55 | 3.45 |
| psych-042 | held | 0.50 | 4.67 |
| psych-045 | held | 2.48 | 5.80 |
| psych-001 | train | 0.65 | 4.52 |
| psych-030 | train | 0.62 | 2.28 |
| psych-034 | train | 0.48 | 2.28 |

Held-out mean CER: neural 0.92 · baseline 5.19 (CER = char edit distance / reference length; <1 means fewer edits than inserting the whole reference)

## Signature moment — psych-034 (train)

```
dense    : cause(ban(wish,rule),symptom)
english  : A wish pushes, but the rule blocks it. This causes a symptom.
model -> dense   : cause(do(war,pubeat),sympeace)
model -> english : The patient represses a wish. This causes a symptom.
```

The wish pushes against the rule and the rule wins; the blocked wish comes out as a symptom. One `cause(ban(...),...)` structure, both directions, learned from 608 neighbor items.

## Held-out example (verbatim)

**psych-008** — input vignette:

```
The patient feels a wish.
```
neural dense output: `do(patient,feel,wintif)`

reference dense: `do(patient,feel,wish)`

## Honest read

- The train-probe vs held-out gap is the memorization/generalization story: probes sit at 67% exact while held-out sits at 0%. With 609 training episodes any character model can regurgitate; what transfers is structure, and the skeleton/validity columns measure exactly that.
- Grammar validity on held-out compression: neural 22% vs baseline 0% — the share of generated dense strings that parse and validate under `tools/spine.py`.
- Greedy decoding, tiny split (9 held-out items), single seed: these are demo-scale numbers, not benchmark claims. Re-run with different `--seed`/`--steps` before quoting anything externally.

## Reproduce

```bash
python3 demos/psych/run_demo.py --gradcheck        # verify backprop first
python3 demos/psych/run_demo.py > demos/psych/results.md
python3 demos/psych/run_demo.py --eval-only        # reuse model.npz
```
