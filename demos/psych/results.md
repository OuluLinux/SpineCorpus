# Psych compression demo — results

Run: 2026-12-30 18:41 · Python 3.14.11 · numpy 2.5.5 · CPU-only · seed 20261230

## Setup

- Model: char-level decoder-only transformer, 104,832 params, d=64, heads=2, layers=2, ff=128, learned positions (max 512)
- Training: 2500 steps, batch 8, random windows 288 chars, Adam lr 0.0015 (warmup 150, cosine), grad clip 1.0, wall 0s
- Data: psych slice, 57 items; train stream excludes the 9 held-out items; vocab 44 chars built from train episodes
- Held-out: psych-008, psych-018, psych-023, psych-027, psych-031, psych-036, psych-040, psych-042, psych-045
- Train probes: psych-001, psych-030, psych-034 (memorization contrast)
- Backprop verified by finite-difference gradcheck (`--gradcheck`, re-run it after any net.py change)

## Compression (English -> dense)

| item | split | neural exact | valid | skeleton | baseline exact | valid | skeleton |
|---|---|---|---|---|---|---|---|
| psych-008 | held | n | Y | n | n | n | n |
| psych-018 | held | n | Y | Y | n | n | n |
| psych-023 | held | n | Y | Y | n | n | n |
| psych-027 | held | n | Y | Y | n | n | n |
| psych-031 | held | n | Y | n | n | n | n |
| psych-036 | held | n | Y | n | n | n | n |
| psych-040 | held | n | Y | Y | n | n | n |
| psych-042 | held | n | Y | Y | n | n | n |
| psych-045 | held | n | Y | n | n | n | n |
| psych-001 | train | Y | Y | Y | n | n | n |
| psych-030 | train | Y | Y | Y | n | n | n |
| psych-034 | train | Y | Y | Y | n | n | n |

Held-out aggregate: neural exact 0%, grammar-valid 100%, skeleton-correct 56% · baseline exact 0%, valid 0%, skeleton 0%
Train probes: neural exact 100%, valid 100%, skeleton 100%

## Expansion (dense -> English)

| item | split | neural CER | baseline CER |
|---|---|---|---|
| psych-008 | held | 0.32 | 5.52 |
| psych-018 | held | 0.89 | 8.11 |
| psych-023 | held | 1.92 | 12.67 |
| psych-027 | held | 0.65 | 1.76 |
| psych-031 | held | 0.65 | 0.84 |
| psych-036 | held | 0.59 | 3.27 |
| psych-040 | held | 1.43 | 3.40 |
| psych-042 | held | 0.40 | 4.43 |
| psych-045 | held | 0.76 | 5.72 |
| psych-001 | train | 0.32 | 4.39 |
| psych-030 | train | 0.43 | 2.10 |
| psych-034 | train | 0.48 | 2.15 |

Held-out mean CER: neural 0.84 · baseline 5.08 (CER = char edit distance / reference length; <1 means fewer edits than inserting the whole reference)

## Signature moment — psych-034 (train)

```
dense    : cause(ban(wish,rule),symptom)
english  : A wish pushes, but the rule blocks it. This causes a symptom.
model -> dense   : cause(ban(wish,rule),symptom)
model -> english : The patient represses a wish. This causes a symptom.
```

The wish pushes against the rule and the rule wins; the blocked wish comes out as a symptom. One `cause(ban(...),...)` structure, both directions, learned from 47 neighbor items.

## Held-out example (verbatim)

**psych-008** — input vignette:

```
The patient feels a wish.
```
neural dense output: `seq(set(link,wish),do(patient,repress,wish))`

reference dense: `do(patient,feel,wish)`

## Honest read

- The train-probe vs held-out gap is the memorization/generalization story: probes sit at 100% exact while held-out sits at 0%. With 36 training episodes any character model can regurgitate; what transfers is structure, and the skeleton/validity columns measure exactly that.
- Grammar validity on held-out compression: neural 100% vs baseline 0% — the share of generated dense strings that parse and validate under `tools/spine.py`.
- Greedy decoding, tiny split (9 held-out items), single seed: these are demo-scale numbers, not benchmark claims. Re-run with different `--seed`/`--steps` before quoting anything externally.

## Reproduce

```bash
python3 demos/psych/run_demo.py --gradcheck        # verify backprop first
python3 demos/psych/run_demo.py > demos/psych/results.md
python3 demos/psych/run_demo.py --eval-only        # reuse model.npz
```
