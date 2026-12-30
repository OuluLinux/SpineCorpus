# Spine grammar specification (skeleton v0)

## Notation

Dense form is positional and typed: each frame declares its roles by fixed
position, so no role keywords are needed and parses are deterministic.

```
value   := atom | int | frame
frame   := name '(' value (',' value)* ')'
atom    := [a-z_][a-z0-9_]*        (must be a vocab root, except set-names;
                                    `_` is the wh-question hole marker)
int     := [0-9]+
```

Canonical form has no whitespace: `do(engineer,fix,server)`. The parser is
whitespace-tolerant; `canonical()` always emits the compact form. Stored
`items.jsonl` strings must be canonical (enforced by `render_dense`).

## Frames

| Frame | Roles (positional) | Type constraints | Canonical English |
|---|---|---|---|
| `do` | agent, action, target | agent/target: noun atoms; action: verb atom | `The X <verb>s the Y.` |
| `have` | entity, property | entity: noun; property: adj | `The X is P.` |
| `set` | name, value | name: identifier or noun atom; value: int/noun/adj/quant/arith | `Set N to V.` |
| `seq` | members ≥2 | each member: leaf frame | `First, M1. Then, M2. Finally, M3.` |
| `par` | members ≥2 | each member: leaf frame | `M1. At the same time, M2.` |
| `quant` | count, kind | count: int ≥1; kind: countable noun | `<numword> <plurals>.` |
| `cause` | source, result | source: leaf frame; result: noun atom | `<source>. This causes R.` |
| `ban` | force, rule | both: noun atoms | `F pushes, but R blocks it.` |
| `prefer` | a, b, c | all: noun atoms | `A prefers B over C.` |
| `view` | from, a, b | from/a: noun atoms; b: noun or adj atom | `From F, A appears as B.` |
| `not` | operand | operand: `do`/`have`/`same` frame | `X does not V Y.` / `X is not P.` / `A is not the same as B.` |
| `ask` | operand | operand: `do`/`have`/`same` frame; standalone or seq/par member | `Does X V Y?` / `Is X P?` / `Is A the same as B?` |
| `who` | operand | operand: `do` with `_` in the agent slot | `Who Vs the Y?` |
| `what` | operand | operand: `do` with `_` in the target slot | `What does X V?` |
| `if` | test, then, else | each operand: single-sentence leaf frame | `If A, then B, otherwise C.` |
| `and` / `or` | operands ≥2 | single-sentence leaf frames; same-kind nesting flattens | `A, and B[, and C...].` / `A, or B[, or C...].` |
| `plus`/`minus`/`times`/`divide` | a, b | both: int atoms | `A plus B is R.` … `A divided by B is R.` |
| `need` | a: dependent, b: needed | both: noun atoms | `The X needs the Y.` |
| `later` | a: later, b: earlier | both: noun atoms | `The X comes after the Y.` |
| `correlate` | a, b: paired factors | both: noun atoms | `The X correlates with the Y.` |
| `same` | a, b: equivalent kinds | both: noun atoms | `The X is the same as the Y.` |

The relation frames ride the same rails: `need`/`later`/`correlate`/`same` are
binary over noun atoms like `ban`; `prefer(A,B,C)` renders *"A prefers B over
C."*; `view(from,a,b)` renders *"From F, A appears as B."* — perspective-
relative predication tying a claim to a standpoint (an entity, a maturity
stage, a season, a position in space: `view(above,river,shallow)`), with `b`
allowed to be an adjective as well as a noun. All
six are full leaf citizens: legal `seq`/`par` members and legal `cause`
sources. Their canonical English surfaces contain no frame keyword collisions
with the older templates (verified against every committed `english.txt`).

`not(frame)` is the first logic frame: its operand must be a `do`, `have`, or
`same` frame — never another `not`, so double negation cannot arise. Like the
relation frames it is a leaf (legal `seq`/`par` member and `cause` source).

`if(test, then, else)` is the second: a conditional *operator* over
propositions — distinct from the ternary *relations* (`prefer`/`view`), which
assert facts between noun atoms. Its operands must be single-sentence leaf
frames; `cause` is excluded because its surface is two sentences
("... This causes R.") that cannot join into one comma-linked conditional,
and nested `if` is forbidden until recursion lifts. `if` is a legal
`seq`/`par` member but not a `cause` source.

`ask(frame)` interrogates a proposition with the same operand discipline as
`not` — *"Does X V Y?"* / *"Is X P?"* / *"Is A the same as B?"*. The sentence
splitter breaks on `.` **and** `?`, so an `ask` may stand alone or open a
sequence step (*"First, is the patient sick? Then, the doctor heals the
pain."*); it is never a `cause` source nor an `if`/`and`/`or` operand.

`who(frame)` and `what(frame)` interrogate *slots* rather than truth values:
the operand is a `do` frame carrying exactly one hole `_`, in the position the
question word names. `who(do(_,arrest,thief))` → *"Who arrests the thief?"*
(subject question: default third-singular agreement, no auxiliary);
`what(do(media,notice,_))` → *"What does media notice?"* (object question:
do-support, bare verb). The hole `_` is a syntactic marker, not a vocabulary
root: it is rejected everywhere except its named slot, and the type checks on
the other slots make a second hole impossible. Same leaf discipline as `ask`:
standalone or seq/par member, never a `cause` source nor an `if`/`and`/`or`
operand. Other question words await frames with clean surfaces for their
slots — where/when/why/how have no unambiguous rendering over the current
relations, and `what` over `have` ("What is X?") reads as identity, not
property.

`and(...)` and `or(...)` join two or more propositions with the same operand
discipline — *"A, and B, and C."* They are associative: same-kind nesting
flattens automatically (`and(and(a,b),c)` **is** `and(a,b,c)`), which keeps
the comma-chain surface unambiguous.

Arithmetic frames (`plus`/`minus`/`times`/`divide`) operate on integer
atoms: the dense form stays minimal (`plus(3,4)`), the renderer computes and
shows the result (*"Three plus four is seven."*), and validation enforces
exactness — nonzero divisor, no remainder in `divide`, and no negative
results yet (signed integers are roadmap). They double as `set` values:
`set(sum,plus(3,4))` → *"Set sum to three plus four."* Nested arithmetic
values await a recursive-descent parser.

Negation governance: an occurrence of `not` signals a property whose positive
term may be missing. `tools/notlint.py` censuses every negation against
`spine/antonyms.tsv` (pairs tagged `binary` = safely restatable, `scalar` =
opposing ends of a scale where flipping would be unsound) and reports GAPs —
register an antonym there or consciously keep the negative form.

Frames map onto the universal spine primitives:

| Primitive | Frame(s) | math | code | music | psych | history | cs | sailing | physics | politics | deps | parallels | times | meta | religion | nature | body | law | space | world-hierarchy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| process | `do` | operations | statements | playing | behaviors | campaigns & trades | computation | voyaging | interactions | governing & protesting | supply chains | recalling | record-editing | prep & derivation ops | worship & confession | foraging & fishing | eating, drinking & healing | accusation, arrest & defense | shining, reflecting & observing | insults, blaming & publishing |
| state | `have` | parity/size | flags | tempo/dynamics | moods | seasons & wealth | emptiness/correctness | weather & loneliness | charge & stability | corruption & weakness | broken/finite sources | lone self | modernity | potential↔actual declarations | sacredness & tension | ice, wetness & greenery | tiredness, sickness & health | guilt & innocence | brightness & darkness | — |
| reference | `set` | definitions | assignment | tuning/binding | association | bindings (capitals, foes) | seeds & limits | ports & destinations | settings | laws & terms | source wiring | identity | era anchors (ints) | level anchors (ints) | commandment anchors (ints) | — | — | — | year anchor (int) | — |
| order | `seq` | derivations | execution | phrase motion | narrative arcs | campaign arcs | algorithms | voyage legs | decay chains | escalations | dependency walks | equivalence arcs | technology chains | prepare→compile pipelines | confess→absolve→quiet arcs | harvest walks & season rotation | meal-to-coffee & sick-to-well arcs | witness→judge→verdict chains | diurnal sequences | — |
| simultaneity | `par` | equation systems | concurrency | chords | co-affect | parallel fronts | concurrent structures | simultaneous seams | concurrent decays | joint pressures | paired needs | twin recollections | write‖fabricate | compose‖weave | bless‖forgive | paired harvests | food‖drink & tired‖sore chords | prosecution‖defense pairings | day‖night brightness chords | selective license & create‖destroy chords |
| quantity | `quant` | counts | sizes | beats/bars | episode counts | hosts & tribute | bits & nodes | nights & harbors | particle counts | taxes & promises | chains & delays | citizens & thoughts | years & decades | stages & clauses | gods (three) | berries & stones | coffees & meals | witnesses | planets, stars & comets | — |
| causation | `cause` | — | error propagation | tension buildup | symptom formation | burn→fire, winter→famine | prune→error | greet→friend | collide→energy | raise-tax→protest | missing file→error | wage-need→anger | fabricate→illusion | unresolved name→error | blocked wish→guilt | cold snow→famine | salt→thirst | arrest→verdict | observation→evidence | story→hate, fencing→injustice |
| constraint | `ban` | limits | guards/type rules | harmony rules | inhibition | borders vs hordes | rules & limits | anchor vs current | conservation rules | law vs power | fuel limits | hunger vs rule | truth vs winner | imposition vs substitution | idol vs god; miracle vs rule | fisher vs ice, berry vs frost | sleep vs coffee | thief & crime vs right | moon vs sun; day vs clouds | justice vs country & internal-story |
| relation | `need`/`later`/`correlate`/`prefer`/`view` | operand dependence | imports & build order | motif–accompaniment pairing | sleep–dream coupling | winter→famine cycles | machine–engine demands | sail–wind reliance | reaction chains | tax–debt–protest arcs | everything | freedom↔woman | money–socialism, past→present | need chains, cpp-after-meta | prefer chords + perspective views | mushroom–rain coupling & season order | pain–symptom pairing & blood–heart ties | evidence–truth chains | orbit–gravity needs & dawn→dusk order | rival/country view pairs & media–interest tie |
| parity | `same` | — | type equivalence | motif ↔ inversion | — | ruler ↔ ruled | — | — | electron ↔ positron mirror | citizen ↔ voter | — | other ↔ self | — | composition ↔ weaving, meta ↔ self | god ↔ father, analyst ↔ priest | frost ↔ ice | hunger ↔ wish, sauna ↔ church | judge ↔ priest, court ↔ temple, thief ↔ sin | star ↔ sun | country ↔ victim |

## Morphology & numerals

- Compound roots may carry interior hyphens (`collective-illusion`): the
  hyphen is part of the root identifier in both dense notation and rendered
  English (one token on each side, so round-trip stays unambiguous); leading
  or trailing hyphens are not valid.
- Verb conjugation: `-es` after s/x/z/ss/ch/sh; consonant+y → `-ies`; else
  `-s`. Irregulars: go→goes, be→is, have→has, do→does.
- Noun plurals are stored explicitly in `vocab.tsv` (column `plural`);
  `--` marks uncountable (rejected by `quant`).
- Articles come from the vocab `det` column (`the`/`a`/`none`/`proper`);
  `none` nouns render bare (identifiers). `proper` nouns (e.g. `moscow`)
  render capitalized everywhere, carry no article, are never quantified, and
  parse back case-insensitively; sequence/parallel connectors never strip a
  leading proper-noun capital.
- Numerals render as words for 0–20, digits above. Same rule both directions.

## Restrictions and why

1. **Top level is a single frame.** Bare juxtaposition would need an implicit
   "also" connective — ambiguous surface, deferred.
2. **`seq`/`par` members flatten by kind.** `seq`/`par`/`and`/`or` are
   associative, so `parse_dense` normalizes same-kind nesting away
   (`seq(seq(a,b),c)` becomes `seq(a,b,c)`) — nesting buys nothing and costs
   ambiguity. Cross-kind nesting (e.g. `par` inside `seq`) stays forbidden:
   flat prose cannot say whether *"At the same time,"* belongs to the inner
   pair or resumes the outer sequence.
3. **`cause` sources are leaves.** Decisive: `seq(A, cause(B,R))` and
   `cause(seq(A,B), R)` render to the *identical* sentence
   `"First, A. Then, B. This causes R."` One reading had to go; we kept the
   nested-member reading (richer semantics) and forbade compound sources.
4. **`do` arguments are atoms, not quant frames.** Number agreement
   ("three notes count...") is deferred with recursion.

These are skeleton boundaries, not design dogma — each lifts independently
once the round-tripper grows corresponding patterns.

## Adding content

1. New roots → append rows to `spine/vocab.tsv` (6 tab-separated columns).
2. New items → append JSON lines to `slices/<domain>/items.jsonl`:
   `{"id": "<domain>-NNN", "domain": "<domain>", "dense": "...", "fusion": ["<other>"]}`
   (`fusion` optional; list other domains whose roots the item uses).
3. Run `tools/render.py`, then `tools/roundtrip.py` and `tools/stats.py`
   (plus `tools/notlint.py` when touching negations).
   Everything must stay green; measure before claiming any corpus property.

## Fusion policy

An item is fusion when it composes roots from another domain non-trivially
(e.g., rhythm arithmetic = music×math, algorithmic repetition = music×code,
symptom counting = psych×math, tax-hike→anger = politics×psych). Fusion tags
feed the glue matrix in `tools/stats.py`. The original four slices cover all
six mutual pairs; the extension slices (history, cs, sailing, physics,
politics, deps, parallels, times, meta, religion, nature, body, law, space,
world-hierarchy) glue into the core and each
other wherever content calls for it — e.g. `cause(and(fence-trio),injustice)`
(world-hierarchy↔politics) —
direction coverage is a measurement, not a claim (run `tools/stats.py`).