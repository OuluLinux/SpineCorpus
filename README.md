# SpineCorpus

A dense core dataset for small, toy-scale AI demonstrations — built so that a
tiny model can look *seriously smart* on stage.

The idea: natural language like English is information-dense per syllable but
wasteful for machines (ambiguity, function words, irregular morphology). So we
synthesized a **shared spine grammar** — twenty-five universal frames over a
closed vocabulary — and instantiated it in nineteen **domain-native
vocabularies**:
math, code, music, psychoanalysis, history, computer science, sailing,
particle physics, political commentary, dependencies, parallels, times, meta
(the prep stage to C++ — substitution levels, derivation rules,
composition/weaving), religion (shallow surface belief read through
psychoanalysis — god as father-imago, prayer as wished, ritual as habit),
nature & seasons, body & food, law & court, space & sky, and world-hierarchy
(whose media insult reviewers but not writers).
Every item exists twice: once as
compact dense notation (source of truth), once as mechanically rendered
canonical English (`tools/render.py` generates it; nothing is hand-written
prose). The renderer doubles as the executable specification of the grammar,
and `tools/roundtrip.py` proves the pairing both ways.

```
seq(do(patient,recall,memory), do(patient,avoid,fear), do(patient,repeat,habit))
```
→ *"First, the patient recalls the memory. Then, the patient avoids the fear.
Finally, the patient repeats the habit."*

Chords, concurrency, and equation systems are all the same `par` frame wearing
different domain vocabularies. That shared composition rule is the glue.
Relations ride the same rails — `need(machine,engine)`, `later(famine,winter)`,
`correlate(tax,debt)`, `same(ruler,ruled)` render as plain canonical English
and reparse identically. Even dates fit: `set(war,1939)` → *Set war to 1939.*
Logic and arithmetic ride the same rails: `not(same(immature,mature))`,
`if(A,B,C)` → *If A, then B, otherwise C.*, `and`/`or` join propositions,
and `plus(3,4)` renders as *Three plus four is seven.* — the engine computes
the answer and checks it. Questions close their own block:
`ask(have(thief,guilty))` → *Is the thief guilty?*, and slot questions
interrogate one argument at a time: `who(do(_,arrest,thief))` → *Who arrests
the thief?* / `what(do(media,notice,_))` → *What does media notice?*

## Layout

```
spine/vocab.tsv        closed vocabulary (root, domain, type, det, plural, gloss)
spine/antonyms.tsv     antonym registry (pair + binary/scalar class) for the not-lint
slices/<domain>/       items.jsonl (dense source of truth) + english.txt (generated)
tools/spine.py         grammar engine: parser, validator, canonicalizer, renderer
tools/render.py        dense -> English expansion (--check verifies committed output)
tools/roundtrip.py     English -> dense reparse; canonical diff vs. source
tools/stats.py         coverage / frame-use / glue-matrix measurements
tools/notlint.py       negation census: FLIP/SCALAR/GAP per not(...) occurrence
demos/                 per-slice demonstration recipes
```

## Quickstart

```bash
python3 tools/render.py          # regenerate slices/*/english.txt
python3 tools/render.py --check  # verify committed english.txt matches (CI-style)
python3 tools/roundtrip.py       # prove dense <-> English integrity (-v for detail)
python3 tools/stats.py           # measure the corpus before trusting any claim about it
python3 tools/notlint.py         # census of negations; flags vocabulary gaps
```

## Skeleton status (measured 2026-12-30)

- 931 items across nineteen slices: math 50, code 44, music 45, psych 73,
  history 45, cs 45, sailing 46, physics 45, politics 52, deps 45,
  parallels 45, times 45, meta 59, religion 78, nature 50, body 46,
  law 49, space 47, world-hierarchy 22
- 534 vocabulary roots (hyphenated compounds allowed); 98.9% used anywhere
  (6 dormant reserved roots)
- Round-trip: 931/931 passed, 0 invalid, 0 render failures
- meta was the first slice using all twelve frames; religion now spans all
  fifteen (it carries `prefer`, `view` and `not`: "From the immature, the
  god appears as the father. At the same time, from the mature, the god
  appears as collective-illusion."; "Demagogy is not the same as
  psychoanalysis.");
  the meta↔psych bridge runs both ways: analyst↔machine,
  reference↔symptom, wish↔substitution, repress→error on the meta side;
  dream↔literal, symptom↔definition, recall→actual on the psych side
- 330 fusion-tagged items (cross-domain glue); the original four slices still
  cover every pair among themselves, the extension slices glue where content
  calls for it — e.g. `same(sauna,church)` (body↔religion),
  `need(verdict,evidence)`+`do(astronomer,check,telescope)` chains
  (law↔space), frost↔ice parity (nature) (full matrix in `tools/stats.py`
  output)

## Grammar restrictions (skeleton v0)

Deliberately narrow, because unambiguous beats expressive at toy scale:

- top level is a single frame
- `seq`/`par`/`and`/`or` are associative: same-kind nesting collapses
  automatically (`seq(seq(a,b),c)` **is** `seq(a,b,c)`); cross-kind nesting
  stays out because flat prose cannot disambiguate it
- `cause` sources are leaf frames only — otherwise
  `seq(A, cause(B,R))` and `cause(seq(A,B), R)` would render identically
- `do` agents/targets are noun atoms; numerals render as words up to twenty
- `not` negates only `do`/`have`/`same` operands; questions stand alone or
  open a sequence step but never feed `cause`/`if`/`and`/`or`; wh-questions
  blank exactly one slot of a `do` frame (`who(do(_,V,Y))` /
  `what(do(X,V,_))`); no nested arithmetic values yet

Full specification with the ambiguity argument: [spine/grammar.md](spine/grammar.md).

## Roadmap

- Recursive `loop`/`repeat` frames; further question words as their frames
  grow clean surfaces
- Plural-agreement rendering; richer nesting once the round-tripper scales
- More slices (the schema generalizes); deeper fusion census per the
  measure-don't-assume rule
- Wire slices into tiny-model demos (see [demos/](demos/))

## License

MIT — see [LICENSE](LICENSE).