# Demo recipes — the magic tricks

These are staged demonstrations for normal people: small models, big "whoa".
Each recipe names the trick, the data it consumes, and what success looks
like on stage. Recipe 4 has been run end-to-end (`demos/psych/results.md`);
the rest are specs until staged.

Ground rule: feed the model `slices/<domain>/english.txt` (or the dense
strings directly). At skeleton scale (tens of KB) even a character-level
model trains in minutes on a laptop — which is itself part of the show
("this fits in your pocket").

## 1. Math — the counter that counts

- **Trick:** next-step prediction on numeric narratives.
- **Data:** `slices/math/english.txt`.
- **Show:** model completes `First, three terms. Then, ...` plausibly, and
  extends `set` → `double` chains (math-031 doubles twice; the model learns
  the rhythm of doubling). Success = coherent continuations in the canonical
  style, zero invented grammar.

## 2. Code — the program that finishes its sentence

- **Trick:** procedure-step completion from `seq` traces.
- **Data:** `slices/code/english.txt`.
- **Show:** given `First, set i to zero.` the model predicts a checking step
  and a print step (code-024/025 patterns). Bonus: show `cause(set(i,9),limit)`
  — the off-by-one that *causes* the boundary — as "the model learned where
  programs break."

## 3. Music — the ensemble that keeps playing

- **Trick:** motif extension and voicing completion.
- **Data:** `slices/music/english.txt`.
- **Show:** truncate music-035 (four-member ensemble build-up) mid-sequence;
  the model finishes it. Then the chords trick: point at every `par` line and
  reveal that chords, concurrency, and equation systems are literally the
  same frame — "one structure, three notations."

## 4. Psych — the case that compresses and expands

- **Trick:** bidirectional narrative↔formulation mapping (the strongest lay
  crowd-pleaser: input is recognizable pop-clinical prose).
- **Data:** every slice's `english.txt` paired 1:1 with dense forms — since
  the 2026-12-30 retrain the trainer reads the full corpus (`spine.SLICES`),
  held-out stays inside psych for comparability with the earlier runs.
- **Show:** train two tiny mappings — English vignette → dense formulation
  (compression: "the rambling session becomes a diagram") and dense →
  vignette (expansion). The signature structure `cause(ban(wish,rule),symptom)`
  — *the wish pushes, but the rule blocks it; this causes a symptom* — lands
  instantly with normal people.

## 5. Cross-domain — the glue reveal

- **Trick:** one trained model, all eighteen slices, plus a domain-guess head
  (mirrors the gate heads in ConvNetCpp `datasets/basic1`).
- **Show:** fused items (330 across the corpus) route correctly because they
  carry both signatures; the domain head guesses right on held-out fusion
  items. This is the mixture-of-experts picture in miniature: shared trunk,
  per-expert heads, curated router signal.

## Wiring notes

- Character-level RNN/transformer or a small ConvNet char-CNN both work at
  this scale; ConvNetCpp can serve the tensors, plain Python/torch is fine
  for the trainer.
- Vocabulary is closed (506 roots + frames): the model's effective output
  space is tiny, which is exactly why coherence looks impressive.
- Always run `tools/render.py --check && tools/roundtrip.py` before a demo —
  the corpus you present is the corpus that was verified.