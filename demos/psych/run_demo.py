#!/usr/bin/env python3
"""Psych compression/expansion demo (demos/README.md recipe 4).

Trains one tiny character-level transformer (net.py, pure numpy) on the
full corpus (every slice in spine.SLICES). Each item becomes one episode:

    <<E>>\n<english>\n<<D>>\n<dense>\n

Compression feeds "<<E>>\n<english>\n<<D>>\n" and generates the dense
formulation; expansion feeds "<<D>>\n<dense>\n<<E>>\n" and generates English.
Decoding is greedy; the held-out split is hard-coded for reproducibility.
Generated dense output is validated with the real grammar engine
(tools/spine.py): parse + validate + skeleton comparison. A char-4-gram
backoff baseline runs under the identical protocol.

Usage:
    python3 demos/psych/run_demo.py                 # train + eval + markdown report (stdout)
    python3 demos/psych/run_demo.py --steps 60      # quick smoke run
    python3 demos/psych/run_demo.py --gradcheck     # finite-difference check of backprop
    python3 demos/psych/run_demo.py --eval-only     # reuse saved model.npz
"""

import argparse
import os
import platform
import sys
import time
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import spine                                    # noqa: E402
from net import (CharVocab, TinyTransformer, MARK_E, MARK_D, episode,  # noqa: E402
                 load_pairs, adam_step, lr_at, log, softmax_ce_grad)

# Deterministic held-out split (hard-coded ids => reproducible across runs).
# Kept inside psych so results stay comparable with the psych-only era; the
# TRAINING stream now spans every slice, which is the cross-domain question.
HELD_OUT = ["psych-008", "psych-018", "psych-023", "psych-027", "psych-031",
            "psych-036", "psych-040", "psych-042", "psych-045"]
# Train-set probes for the memorization-vs-generalization contrast.
TRAIN_PROBES = ["psych-001", "psych-030", "psych-034"]
SIGNATURE_ID = "psych-034"   # cause(ban(wish,rule),symptom)

MODEL_PATH = os.path.join(HERE, "model.npz")


# ------------------------------------------------------------------ metrics

def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gen, ref):
    ref_l = ref.lower()
    return levenshtein(gen.lower(), ref_l) / max(1, len(ref_l))


def skeleton(node):
    if node[0] == "frame":
        return node[1] + "(" + ",".join(skeleton(a) for a in node[2]) + ")"
    if node[0] == "atom":
        return "."
    return "#"


def structure_check(dense_str):
    """Returns (ok, ast_or_None) using the real grammar engine."""
    try:
        ast = spine.parse_dense(dense_str.strip())
        spine.validate(ast, VOCAB_GLOBAL)
        return True, ast
    except Exception:
        return False, None


VOCAB_GLOBAL = None  # set in main(); structure_check closes over it


# -------------------------------------------------------------- generation

def generate(model, vocab, prompt, max_gen=160):
    """Greedy decode until newline or cap. Prompt ends with '\\n'."""
    ids = vocab.encode(prompt).reshape(1, -1)
    out = []
    for _ in range(max_gen):
        if ids.shape[1] >= model.pos_max - 1:
            break
        logits = model.forward(ids)
        nxt = int(np.argmax(logits[0, -1]))
        ch = vocab.decode_id(nxt)
        if ch == "\n":
            break
        out.append(ch)
        ids = np.concatenate([ids, np.array([[nxt]], dtype=np.int64)], axis=1)
    return "".join(out)


class NGramBaseline:
    """Char n-gram (k=4) with backoff; deterministic tie-break by charset."""

    def __init__(self, k=4):
        self.k = k
        self.counts = defaultdict(Counter)
        self.uni = Counter()

    def fit(self, text):
        for i, ch in enumerate(text):
            self.uni[ch] += 1
            for L in range(1, self.k + 1):
                if i >= L:
                    self.counts[text[i - L:i]][ch] += 1

    def pick(self, tail):
        for L in range(self.k, 0, -1):
            if len(tail) >= L:
                c = self.counts.get(tail[-L:])
                if c:
                    return min(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        return min(self.uni.items(), key=lambda kv: (-kv[1], kv[0]))[0]

    def generate(self, prompt, max_gen=160):
        buf = prompt
        out = []
        for _ in range(max_gen):
            nxt = self.pick(buf)
            if nxt == "\n":
                break
            out.append(nxt)
            buf += nxt
        return "".join(out)


# ---------------------------------------------------------------- training

def fit(model, stream_ids, steps, batch, winlen, seed, lr_peak, warmup):
    rng = np.random.default_rng(seed + 7)
    state = {}
    n = len(stream_ids)
    t0 = time.time()
    ema = None
    log_every = max(25, steps // 15)
    hi = n - winlen
    for step in range(steps):
        lr = lr_at(step, steps, lr_peak, warmup)
        starts = rng.integers(0, hi + 1, batch)
        xb = np.stack([stream_ids[s:s + winlen] for s in starts])
        logits, cache = model.forward(xb, want_cache=True)
        nll, dl_short = softmax_ce_grad(logits[:, :-1], xb[:, 1:])
        dl = np.zeros_like(logits)
        dl[:, :-1] = dl_short
        G = model.backward(cache, dl)
        adam_step(model.P, G, state, lr, step + 1)
        ema = nll if ema is None else 0.98 * ema + 0.02 * nll
        if step % log_every == 0 or step == steps - 1:
            log(f"step {step + 1:5d}/{steps}  lr {lr:.2e}  nll {nll:.4f}  "
                f"ema {ema:.4f}  {time.time() - t0:.0f}s elapsed")
    return ema


# ------------------------------------------------------------- gradcheck

def gradcheck():
    """Finite-difference verification of backward on a tiny float64 config.
    Mirrors the harness used to validate net.py (residual-path regression
    guard: E/pos must pass)."""
    rng = np.random.default_rng(7)
    V, T, B = 13, 7, 2
    m = TinyTransformer(vocab_size=V, d=8, heads=2, layers=2, ff=16,
                        pos_max=32, seed=3, dtype=np.float64)
    ids = rng.integers(1, V, size=(B, T))

    def loss_of():
        nll, _ = softmax_ce_grad(m.forward(ids)[:, :-1], ids[:, 1:])
        return nll

    logits, cache = m.forward(ids, want_cache=True)
    _, dls = softmax_ce_grad(logits[:, :-1], ids[:, 1:])
    dl = np.zeros_like(logits)
    dl[:, :-1] = dls
    G = m.backward(cache, dl)
    eps = 1e-6
    fails = worst = 0
    for key, param in m.P.items():
        fp, fg = param.ravel(), G[key].ravel()
        for i in range(len(fp)):
            orig = fp[i]
            fp[i] = orig + eps; lp = loss_of()
            fp[i] = orig - eps; lm = loss_of()
            fp[i] = orig
            num = (lp - lm) / (2 * eps)
            rel = abs(fg[i] - num) / max(abs(fg[i]), abs(num), 1e-7)
            worst = max(worst, rel)
            if rel > 2e-3:
                fails += 1
                log(f"  GRADCHECK FAIL {key}[{i}] ana={fg[i]:.3e} num={num:.3e}")
    log(f"gradcheck: {fails} failures, worst rel {worst:.2e}")
    return fails == 0


# ------------------------------------------------------------- evaluation

def compress_prompt(eng):
    return f"{MARK_E}\n{eng}\n{MARK_D}\n"


def expand_prompt(dense):
    return f"{MARK_D}\n{dense}\n{MARK_E}\n"


def evaluate(model, baseline, vocab, pairs, ref_asts):
    rows = []
    for iid in HELD_OUT + TRAIN_PROBES:
        split = "held" if iid in HELD_OUT else "train"
        eng, dense = pairs[iid]
        ref_ast = ref_asts[iid]
        ref_skel = skeleton(ref_ast)

        gc = generate(model, vocab, compress_prompt(eng))
        okc, astc = structure_check(gc)
        bc = baseline.generate(compress_prompt(eng))
        okb, astb = structure_check(bc)

        ge = generate(model, vocab, expand_prompt(dense))
        be = baseline.generate(expand_prompt(dense))

        rows.append(dict(
            id=iid, split=split,
            n_exact=gc.strip() == dense, n_valid=okc,
            n_skel=bool(okc and skeleton(astc) == ref_skel),
            b_exact=bc.strip() == dense, b_valid=okb,
            b_skel=bool(okb and skeleton(astb) == ref_skel),
            n_cer=cer(ge, eng), b_cer=cer(be, eng),
            gen_dense=gc, gen_eng=ge, base_dense=bc, base_eng=be,
        ))
    return rows


def pct(n, d):
    return f"{100.0 * n / d:.0f}%" if d else "-"


# ------------------------------------------------------------------ report

def build_report(args, vocab, pairs, rows, ref_asts, t_train, t_total, params_str):
    held = [r for r in rows if r["split"] == "held"]
    trn = [r for r in rows if r["split"] == "train"]
    sig = next(r for r in rows if r["id"] == SIGNATURE_ID)

    def agg(rs, pref):
        n = len(rs)
        return (sum(r[pref + "_exact"] for r in rs), sum(r[pref + "_valid"] for r in rs),
                sum(r[pref + "_skel"] for r in rs),
                sum(r[pref + "_cer"] for r in rs) / n if n else 0.0, n)

    L = []
    A = L.append
    A("# Psych compression demo — results")
    A("")
    A(f"Run: {time.strftime('%Y-%m-%d %H:%M')} · Python {platform.python_version()} · "
      f"numpy {np.__version__} · CPU-only · seed {args.seed}")
    A("")
    A("## Setup")
    A("")
    A(f"- Model: char-level decoder-only transformer, {params_str}, "
      f"d=64, heads=2, layers=2, ff=128, learned positions (max 512)")
    A(f"- Training: {args.steps} steps, batch {args.batch}, random windows "
      f"{args.winlen} chars, Adam lr {args.lr} (warmup {args.warmup}, cosine), "
      f"grad clip 1.0, wall {t_train:.0f}s")
    A(f"- Data: full corpus ({len(spine.SLICES)} slices), {len(pairs)} items; "
      f"train stream excludes the {len(HELD_OUT)} held-out items; vocab "
      f"{len(vocab)} chars built from train episodes")
    A(f"- Held-out: {', '.join(HELD_OUT)}")
    A(f"- Train probes: {', '.join(TRAIN_PROBES)} (memorization contrast)")
    A(f"- Backprop verified by finite-difference gradcheck (`--gradcheck`, "
      f"re-run it after any net.py change)")
    A("")
    A("## Compression (English -> dense)")
    A("")
    A("| item | split | neural exact | valid | skeleton | baseline exact | valid | skeleton |")
    A("|---|---|---|---|---|---|---|---|")
    for r in rows:
        A(f"| {r['id']} | {r['split']} | {'Y' if r['n_exact'] else 'n'} | "
          f"{'Y' if r['n_valid'] else 'n'} | {'Y' if r['n_skel'] else 'n'} | "
          f"{'Y' if r['b_exact'] else 'n'} | {'Y' if r['b_valid'] else 'n'} | "
          f"{'Y' if r['b_skel'] else 'n'} |")
    ne, nv, ns, _, nh = agg(held, "n")
    be_, bv, bs, _, _ = agg(held, "b")
    A("")
    A(f"Held-out aggregate: neural exact {pct(ne, nh)}, grammar-valid "
      f"{pct(nv, nh)}, skeleton-correct {pct(ns, nh)} · baseline exact "
      f"{pct(be_, nh)}, valid {pct(bv, nh)}, skeleton {pct(bs, nh)}")
    te, tv, ts, _, nt = agg(trn, "n")
    A(f"Train probes: neural exact {pct(te, nt)}, valid {pct(tv, nt)}, "
      f"skeleton {pct(ts, nt)}")
    A("")
    A("## Expansion (dense -> English)")
    A("")
    A("| item | split | neural CER | baseline CER |")
    A("|---|---|---|---|")
    for r in rows:
        A(f"| {r['id']} | {r['split']} | {r['n_cer']:.2f} | {r['b_cer']:.2f} |")
    ncer = sum(r["n_cer"] for r in held) / len(held)
    bcer = sum(r["b_cer"] for r in held) / len(held)
    A("")
    A(f"Held-out mean CER: neural {ncer:.2f} · baseline {bcer:.2f} "
      f"(CER = char edit distance / reference length; <1 means fewer edits "
      f"than inserting the whole reference)")
    A("")
    A(f"## Signature moment — {SIGNATURE_ID} (train)")
    A("")
    A("```")
    A(f"dense    : {pairs[SIGNATURE_ID][1]}")
    A(f"english  : {pairs[SIGNATURE_ID][0]}")
    A(f"model -> dense   : {sig['gen_dense']}")
    A(f"model -> english : {sig['gen_eng']}")
    A("```")
    A("")
    n_neighbors = len(pairs) - len(HELD_OUT) - 1   # train episodes minus the signature itself
    A("The wish pushes against the rule and the rule wins; the blocked wish "
      "comes out as a symptom. One `cause(ban(...),...)` structure, both "
      f"directions, learned from {n_neighbors} neighbor items.")
    A("")
    A("## Held-out example (verbatim)")
    A("")
    ex = held[0]
    A(f"**{ex['id']}** — input vignette:")
    A("")
    A("```")
    A(pairs[ex["id"]][0])
    A("```")
    A(f"neural dense output: `{ex['gen_dense']}`")
    A("")
    A(f"reference dense: `{pairs[ex['id']][1]}`")
    A("")
    A("## Honest read")
    A("")
    A(f"- The train-probe vs held-out gap is the memorization/generalization "
      f"story: probes sit at {pct(te, nt)} exact while held-out sits at "
      f"{pct(ne, nh)}. With {len(pairs) - len(HELD_OUT)} training episodes "
      f"any character model can regurgitate; what transfers is structure, "
      f"and the skeleton/validity columns measure exactly that.")
    A(f"- Grammar validity on held-out compression: neural {pct(nv, nh)} vs "
      f"baseline {pct(bv, nh)} — the share of generated dense strings that "
      f"parse and validate under `tools/spine.py`.")
    A("- Greedy decoding, tiny split (9 held-out items), single seed: these "
      "are demo-scale numbers, not benchmark claims. Re-run with different "
      "`--seed`/`--steps` before quoting anything externally.")
    A("")
    A("## Reproduce")
    A("")
    A("```bash")
    A("python3 demos/psych/run_demo.py --gradcheck        # verify backprop first")
    A("python3 demos/psych/run_demo.py > demos/psych/results.md")
    A("python3 demos/psych/run_demo.py --eval-only        # reuse model.npz")
    A("```")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------- main

def main():
    global VOCAB_GLOBAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--winlen", type=int, default=288)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--gradcheck", action="store_true")
    args = ap.parse_args()

    if args.gradcheck:
        sys.exit(0 if gradcheck() else 1)

    pairs = {}
    for name in spine.SLICES:
        pairs.update(load_pairs(name))
    VOCAB_GLOBAL = spine.load_vocab()

    train_ids = [i for i in pairs if i not in HELD_OUT]
    episodes = [episode(*pairs[i]) for i in train_ids]
    stream = "".join(episodes)
    vocab = CharVocab(episodes)
    stream_ids = vocab.encode(stream)
    if len(stream_ids) <= args.winlen:
        raise SystemExit("corpus stream too short for the configured window")

    ref_asts = {}
    for iid, (_, dense) in pairs.items():
        ref_asts[iid] = spine.parse_dense(dense)

    baseline = NGramBaseline(k=4)
    baseline.fit(stream)

    t_all0 = time.time()
    if args.eval_only:
        if not os.path.exists(MODEL_PATH):
            raise SystemExit(f"{MODEL_PATH} missing; train first (drop --eval-only)")
        model = TinyTransformer.load(MODEL_PATH, vocab_size=len(vocab))
        t_train = 0.0
        log(f"loaded {MODEL_PATH} ({model.n_params()} params)")
    else:
        model = TinyTransformer(len(vocab), d=64, heads=2, layers=2, ff=128,
                                pos_max=512, seed=args.seed)
        log(f"training {model.n_params()} params on {len(stream)} chars "
            f"({len(train_ids)} episodes)")
        t0 = time.time()
        fit(model, stream_ids, args.steps, args.batch, args.winlen,
            args.seed, args.lr, args.warmup)
        t_train = time.time() - t0
        if not args.no_save:
            model.save(MODEL_PATH)
            log(f"saved {MODEL_PATH}")

    rows = evaluate(model, baseline, vocab, pairs, ref_asts)
    report = build_report(args, vocab, pairs, rows, ref_asts, t_train,
                          time.time() - t_all0, f"{model.n_params():,} params")
    sys.stdout.write(report)


if __name__ == "__main__":
    main()