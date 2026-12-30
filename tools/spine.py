"""SpineCorpus spine grammar engine.

Dense notation: positional, typed frames over a closed vocabulary.

    frame(arg, arg, ...)      args are atoms, integers, or nested frames

Frames (skeleton v0):

    do(agent, action, target)     process applied to an entity
    have(entity, property)        state attribution
    set(name, value)              binding / reference
    seq(a, b, ...)                ordered composition   (>= 2 leaf members)
    par(a, b, ...)                simultaneous parts    (>= 2 leaf members)
    quant(count, kind)            quantity + kind
    cause(source, result)         causation / temporal depth
    ban(force, rule)              constraint / inhibition

Relation frames (args are noun atoms, like ban):

    need(a, b)                    a requires b
    later(a, b)                   a comes after b
    prefer(a, b, c)               a prefers b over c
    correlate(a, b)               a goes together with b
    same(a, b)                    a is equivalent to b
    view(from, a, b)              a appears as b from standpoint 'from'
                                  (from/a: noun atoms; b: noun or adj atom)

Logic frames:

    not(frame)                    negation; operand is a do/have/same frame
    ask(frame)                    yes/no question over the same do/have/same
                                  operands; stands ALONE at top level (the
                                  sentence splitter is period-based, and a
                                  question closes its block with "?")
    if(test, then, else)          conditional; operands are single-sentence
                                  leaf frames (never cause, never nested if)
    and(a, b) / or(a, b)          conjunction / disjunction over the same
                                  single-sentence leaf operands

Arithmetic frames (int atoms only; the renderer computes the result, the
validator enforces exactness -- results must be non-negative, divide is
exact with a nonzero divisor):

    plus(a, b)                    "A plus B is R."
    minus(a, b)                   "A minus B is R."
    times(a, b)                   "A times B is R."
    divide(a, b)                  "A divided by B is R."

Canonical dense form: no whitespace, e.g.  do(engineer,fix,server)
The parser is whitespace-tolerant; canonical() always emits the compact form.

Skeleton restrictions (see spine/grammar.md):
  * top level is a single frame (no bare juxtaposition lists)
  * seq/par members may nest their OWN kind -- normalize() collapses the
    associative chains, so seq(seq(a,b),c) is seq(a,b,c); cross-kind
    nesting (e.g. par inside seq) stays rejected: flat prose cannot
    disambiguate it
  * cause sources are leaf frames only (never seq/par, never ask/not/if)
    -- otherwise "First, A. Then, B. This causes R." would be ambiguous
    between seq(A, cause(B, R)) and cause(seq(A, B), R)
  * do agents/targets are noun atoms (no quant frames inside do)
  * questions may stand inside seq/par (the splitter breaks on '.' and '?')
    but never as cause sources or if/and/or operands
  * numerals render as words up to twenty, digits above
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VOCAB_PATH = os.path.join(ROOT, "spine", "vocab.tsv")

NUMWORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
    19: "nineteen", 20: "twenty",
}

IRREGULAR_VERBS = {"go": "goes", "be": "is", "have": "has", "do": "does"}

LEAF_FRAMES = ("do", "have", "set", "quant", "ban", "cause", "not", "if",
               "and", "or", "who", "what",
               "need", "later", "correlate", "same", "prefer", "view")
COMPOUND_FRAMES = ("seq", "par")
ARITH_FRAMES = ("plus", "minus", "times", "divide")

# frame name -> (min_args, max_args or None)
FRAME_ARITY = {
    "do": (3, 3),
    "have": (2, 2),
    "set": (2, 2),
    "seq": (2, None),
    "par": (2, None),
    "quant": (2, 2),
    "cause": (2, 2),
    "ban": (2, 2),
    "need": (2, 2),
    "later": (2, 2),
    "correlate": (2, 2),
    "same": (2, 2),
    "prefer": (3, 3),
    "view": (3, 3),
    "not": (1, 1),
    "ask": (1, 1),
    "who": (1, 1),
    "what": (1, 1),
    "if": (3, 3),
    "and": (2, None),
    "or": (2, None),
    "plus": (2, 2),
    "minus": (2, 2),
    "times": (2, 2),
    "divide": (2, 2),
}

# relation frames: arguments are noun atoms (like ban); view/b may also be an adj
RELATION_FRAMES = ("need", "later", "correlate", "same", "prefer", "view")

# frames whose operand `not`/`ask` may wrap
NEGATABLE_FRAMES = ("do", "have", "same")

# wh-questions: the operand is a `do` frame carrying exactly one hole `_`,
# in the slot the question word names. `who` blanks the agent ("Who fixes
# the server?"), `what` the target ("What does the engineer fix?"). Other
# question words (where/when/why/how) await frames with clean surfaces for
# their slots.
WH_FRAMES = ("who", "what")
HOLE = "_"

# frames usable as if()/and()/or() operands: single-sentence leaves only.
# `cause` is excluded because its surface is two sentences ("... This causes
# R.") which cannot join into one comma-linked statement; nested logic
# frames (if/and/or) are forbidden too.
IF_OPERAND_FRAMES = ("do", "have", "set", "quant", "ban", "not",
                     "need", "later", "correlate", "same", "prefer", "view")


class SpineError(Exception):
    pass


class VocabEntry:
    __slots__ = ("root", "domain", "type", "det", "plural", "gloss")

    def __init__(self, root, domain, type_, det, plural, gloss):
        self.root = root
        self.domain = domain
        self.type = type_          # noun | verb | adj
        self.det = det             # the | a | none
        self.plural = plural       # display plural, "--" if uncountable/na
        self.gloss = gloss

    @property
    def countable(self):
        return self.type == "noun" and self.plural != "--"


def load_vocab(path=None):
    path = path or VOCAB_PATH
    entries = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 6:
                raise SpineError(f"vocab.tsv:{lineno}: expected 6 tab-separated columns, got {len(parts)}")
            root, domain, type_, det, plural, gloss = parts
            if root in entries:
                raise SpineError(f"vocab.tsv:{lineno}: duplicate root '{root}'")
            entries[root] = VocabEntry(root, domain, type_, det, plural, gloss)
    if not entries:
        raise SpineError(f"vocab.tsv: no entries loaded from {path}")
    return entries


# --------------------------------------------------------------------------
# tokenizer + dense parser
# --------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*|[0-9]+|[(),]|\S")


def _tokenize(s):
    toks = []
    pos = 0
    while pos < len(s):
        if s[pos].isspace():
            pos += 1
            continue
        m = TOKEN_RE.match(s, pos)
        if not m:
            raise SpineError(f"unexpected character {s[pos]!r} at offset {pos}")
        toks.append(m.group(0))
        pos = m.end()
    return toks


def parse_dense(s):
    """Parse a dense string into an AST.

    AST nodes: ("int", n) | ("atom", word) | ("frame", name, [values])

    Compound trees are normalized on the way out: seq/par/and/or flatten
    same-kind nesting (they are associative, so seq(seq(a,b),c) and
    seq(a,b,c) denote the same structure), which keeps the canonical string
    -- and therefore the round-trip -- unambiguous.
    """
    toks = _tokenize(s)
    if not toks:
        raise SpineError("empty dense string")
    state = {"i": 0}
    ast = _parse_value(toks, state)
    if state["i"] != len(toks):
        raise SpineError(f"trailing tokens after frame: {toks[state['i']:]!r}")
    return normalize(ast)


ASSOC_FRAMES = ("seq", "par", "and", "or")


def normalize(ast):
    """Flatten same-kind compound nesting (associative collapse)."""
    if ast[0] != "frame":
        return ast
    name = ast[1]
    args = [normalize(a) for a in ast[2]]
    if name in ASSOC_FRAMES:
        flat = []
        for a in args:
            if a[0] == "frame" and a[1] == name:
                flat.extend(a[2])
            else:
                flat.append(a)
        args = flat
    return ("frame", name, args)


def _parse_value(toks, state):
    if state["i"] >= len(toks):
        raise SpineError("unexpected end of input")
    tok = toks[state["i"]]
    if tok.isdigit():
        state["i"] += 1
        return ("int", int(tok))
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", tok):
        # possibly a frame call
        if state["i"] + 1 < len(toks) and toks[state["i"] + 1] == "(":
            name = tok
            state["i"] += 2  # skip name and '('
            args = []
            if toks[state["i"]] != ")":
                while True:
                    args.append(_parse_value(toks, state))
                    if toks[state["i"]] == ",":
                        state["i"] += 1
                        continue
                    break
            if toks[state["i"]] != ")":
                raise SpineError(f"missing ',' or ')' in frame {name}(...)")
            state["i"] += 1  # skip ')'
            return ("frame", name, args)
        state["i"] += 1
        return ("atom", tok)
    raise SpineError(f"unexpected token {tok!r}")


def canonical(ast):
    kind = ast[0]
    if kind == "int":
        return str(ast[1])
    if kind == "atom":
        return ast[1]
    name, args = ast[1], ast[2]
    return name + "(" + ",".join(canonical(a) for a in args) + ")"


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

IDENT_RE = re.compile(r"^[a-z_][a-z0-9_-]*$")


def validate(ast, vocab, top=True):
    """Type-check an AST against the vocabulary. Raises SpineError."""
    _validate(ast, vocab, top, trail=())


def _validate(node, vocab, top, trail):
    kind = node[0]
    if kind == "int":
        return
    if kind == "atom":
        if node[1] not in vocab:
            raise SpineError(f"unknown root '{node[1]}' {'->'.join(trail) or '(top)'}")
        return
    name, args = node[1], node[2]
    where = "->".join(trail + (name,)) or "(top)"

    if name not in FRAME_ARITY:
        raise SpineError(f"unknown frame '{name}' at {where}")
    lo, hi = FRAME_ARITY[name]
    if len(args) < lo or (hi is not None and len(args) > hi):
        raise SpineError(f"frame {name} expects {lo}..{hi or 'inf'} args, got {len(args)} at {where}")

    if name == "do":
        agent, action, target = args
        _require_noun(agent, vocab, f"{where}/agent")
        if action[0] != "atom" or action[1] not in vocab or vocab[action[1]].type != "verb":
            raise SpineError(f"do/action must be a known verb atom at {where}, got {_brief(action)}")
        _require_noun(target, vocab, f"{where}/target")
    elif name == "have":
        ent, prop = args
        _require_noun(ent, vocab, f"{where}/entity")
        if prop[0] != "atom" or prop[1] not in vocab or vocab[prop[1]].type != "adj":
            raise SpineError(f"have/property must be a known adj atom at {where}, got {_brief(prop)}")
    elif name == "set":
        nm, val = args
        if nm[0] != "atom":
            raise SpineError(f"set/name must be an atom at {where}")
        ok = nm[1] in vocab and vocab[nm[1]].type == "noun"
        ident = (nm[1] != HOLE and bool(IDENT_RE.fullmatch(nm[1]))
                 and nm[1] not in vocab)
        if not (ok or ident):
            raise SpineError(f"set/name '{nm[1]}' must be a known noun or a lowercase identifier at {where}")
        _check_settable(val, vocab, where)
    elif name in COMPOUND_FRAMES:
        for idx, a in enumerate(args):
            if a[0] != "frame":
                raise SpineError(f"{name} member {idx} must be a frame at {where}, got {_brief(a)}")
            if a[1] in COMPOUND_FRAMES:
                raise SpineError(
                    f"{name} member {idx} must not nest {a[1]} -- same-kind "
                    f"nesting flattens automatically, but flat prose cannot "
                    f"disambiguate {a[1]} inside {name} at {where}")
            _validate(a, vocab, False, trail + (name, f"#{idx}"))
    elif name == "quant":
        cnt, kindv = args
        if cnt[0] != "int" or cnt[1] < 1:
            raise SpineError(f"quant/count must be a positive integer at {where}, got {_brief(cnt)}")
        if kindv[0] != "atom" or kindv[1] not in vocab:
            raise SpineError(f"quant/kind must be a known root atom at {where}, got {_brief(kindv)}")
        elif not vocab[kindv[1]].countable:
            raise SpineError(f"quant/kind '{kindv[1]}' is uncountable at {where}")
    elif name == "cause":
        src, res = args
        # and/or are legal sources too: both render as single sentences with a
        # comma-chain surface, so no seq(A,cause(B,R))-style ambiguity arises
        if src[0] != "frame" or src[1] not in ("do", "have", "set", "quant", "ban", "not", "and", "or") + RELATION_FRAMES:
            raise SpineError(
                f"cause/source must be a leaf frame (do/have/set/quant/ban/not/"
                f"and/or/{'/'.join(RELATION_FRAMES)}) at {where}, got {_brief(src)}")
        _validate(src, vocab, False, trail + (name, "source"))
        if res[0] != "atom" or res[1] not in vocab or vocab[res[1]].type != "noun":
            raise SpineError(f"cause/result must be a known noun atom at {where}, got {_brief(res)}")
    elif name == "ban":
        force, rule = args
        _require_noun(force, vocab, f"{where}/force")
        _require_noun(rule, vocab, f"{where}/rule")
    elif name == "not":
        inner = args[0]
        if inner[0] != "frame" or inner[1] not in NEGATABLE_FRAMES:
            raise SpineError(
                f"not/operand must be a {'/'.join(NEGATABLE_FRAMES)} frame at {where}, "
                f"got {_brief(inner)}")
        _validate(inner, vocab, False, trail + (name,))
    elif name == "ask":
        inner = args[0]
        if inner[0] != "frame" or inner[1] not in NEGATABLE_FRAMES:
            raise SpineError(
                f"ask/operand must be a {'/'.join(NEGATABLE_FRAMES)} frame at {where}, "
                f"got {_brief(inner)}")
        _validate(inner, vocab, False, trail + (name,))
    elif name in WH_FRAMES:
        inner = args[0]
        if inner[0] != "frame" or inner[1] != "do":
            raise SpineError(
                f"{name}/operand must be a do frame at {where}, got {_brief(inner)}")
        agent, action, target = inner[2]
        if action[0] != "atom" or action[1] not in vocab or vocab[action[1]].type != "verb":
            raise SpineError(
                f"{name}/operand action must be a known verb atom at {where}, "
                f"got {_brief(action)}")
        if name == "who":
            if agent != ("atom", HOLE):
                raise SpineError(
                    f"who blanks the agent slot of its do operand at {where}, "
                    f"got {_brief(agent)}")
            _require_noun(target, vocab, f"{where}/target")
        else:
            if target != ("atom", HOLE):
                raise SpineError(
                    f"what blanks the target slot of its do operand at {where}, "
                    f"got {_brief(target)}")
            _require_noun(agent, vocab, f"{where}/agent")
    elif name == "if":
        role = ("test", "then", "else")
        for idx, a in enumerate(args):
            if a[0] != "frame" or a[1] not in IF_OPERAND_FRAMES:
                raise SpineError(
                    f"if/{role[idx]} must be a single-sentence leaf frame "
                    f"(at {where}), got {_brief(a)}")
            _validate(a, vocab, False, trail + (name, f"#{idx}"))
    elif name in ("and", "or"):
        role = ("a", "b")
        for idx, a in enumerate(args):
            if a[0] != "frame" or a[1] not in IF_OPERAND_FRAMES:
                raise SpineError(
                    f"{name}/{role[idx]} must be a single-sentence leaf frame "
                    f"(at {where}), got {_brief(a)}")
            _validate(a, vocab, False, trail + (name, f"#{idx}"))
    elif name in ARITH_FRAMES:
        a, b = args
        for side, node in (("a", a), ("b", b)):
            if node[0] != "int":
                raise SpineError(f"{name}/{side} must be an integer atom at {where}, got {_brief(node)}")
        x, y = a[1], b[1]
        result = {"plus": x + y, "minus": x - y, "times": x * y}.get(name)
        if name == "divide":
            if y == 0:
                raise SpineError(f"divide/b is zero at {where}")
            if x % y != 0:
                raise SpineError(f"divide must be exact: {x} / {y} leaves a remainder at {where}")
            result = x // y
        if result < 0:
            raise SpineError(
                f"negative results are not renderable yet ({name}({x},{y}) = {result}) at {where}")
    elif name == "view":
        # perspective relation: from/a are noun standpoints; b may also be an
        # adjective ("From above, the river appears shallow.")
        _require_noun(args[0], vocab, f"{where}/from")
        _require_noun(args[1], vocab, f"{where}/a")
        b = args[2]
        if not (b[0] == "atom" and b[1] in vocab and vocab[b[1]].type in ("noun", "adj")):
            raise SpineError(f"{where}/b must be a noun or adj atom, got {_brief(b)}")
    elif name in RELATION_FRAMES:
        for idx, a in enumerate(args):
            _require_noun(a, vocab, f"{where}/arg{idx}")

    if name in WH_FRAMES:
        return  # operand fully checked above, hole slot included
    for idx, a in enumerate(args if name not in COMPOUND_FRAMES else args):
        if a[0] == "frame":
            _validate(a, vocab, False, trail + (name, f"#{idx}"))


def _require_noun(node, vocab, where):
    if node[0] != "atom" or node[1] not in vocab or vocab[node[1]].type != "noun":
        raise SpineError(f"{where} must be a known noun atom, got {_brief(node)}")


def _check_settable(val, vocab, where):
    k = val[0]
    if k == "int":
        return
    if k == "atom":
        if val[1] not in vocab:
            raise SpineError(f"set/value unknown root '{val[1]}' at {where}")
        if vocab[val[1]].type not in ("noun", "adj"):
            raise SpineError(f"set/value must be noun/adj/int/quant at {where}, got verb '{val[1]}'")
        return
    if k == "frame" and val[1] == "quant":
        _validate(val, vocab, False, ("set", "value"))
        return
    if k == "frame" and val[1] in ARITH_FRAMES:
        _validate(val, vocab, False, ("set", "value"))
        return
    raise SpineError(f"set/value must be noun/adj/int/quant/arith at {where}, got {_brief(val)}")


def _brief(node):
    if node[0] == "atom":
        return f"atom({node[1]})"
    if node[0] == "int":
        return f"int({node[1]})"
    return f"frame({node[1]},...)"


# --------------------------------------------------------------------------
# morphology + rendering
# --------------------------------------------------------------------------

def conjugate(verb):
    if verb in IRREGULAR_VERBS:
        return IRREGULAR_VERBS[verb]
    if verb.endswith(("s", "x", "z", "ss", "ch", "sh")):
        return verb + "es"
    if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
        return verb[:-1] + "ies"
    return verb + "s"


def numword(n):
    return NUMWORDS.get(n, str(n))


def cap(s):
    return s[:1].upper() + s[1:] if s else s


def lower1(s):
    return s[:1].lower() + s[1:] if s else s


class Renderer:
    def __init__(self, vocab):
        self.v = vocab
        self.proper = {r for r, e in vocab.items() if e.det == "proper"}

    def np(self, root):
        """Noun phrase without trailing period, mid-sentence casing."""
        e = self.v[root]
        if e.det == "proper":
            return cap(e.root)          # proper nouns stay capitalized
        return e.root if e.det == "none" else f"{e.det} {e.root}"

    def quant_phrase(self, n, kind):
        return f"{numword(n)} {self.v[kind].plural}"

    def sentence(self, ast):
        """Render any frame as one or more sentences (canonical)."""
        return self._render(ast)

    def _lower_first(self, s):
        """lower1() but never strips a leading proper-noun capital."""
        first = s.split(" ", 1)[0].rstrip(".,")
        if first in self.proper:
            return s
        return lower1(s)

    def _value_phrase(self, node):
        k = node[0]
        if k == "int":
            return numword(node[1])
        if k == "atom":
            e = self.v[node[1]]
            if e.type == "noun":
                return self.np(node[1])
            return node[1]  # adj bare
        if k == "frame" and node[1] == "quant":
            return self.quant_phrase(node[2][0][1], node[2][1][1])
        if k == "frame" and node[1] in ARITH_FRAMES:
            x, y = node[2][0][1], node[2][1][1]
            phrase = {"plus": "plus", "minus": "minus", "times": "times",
                      "divide": "divided by"}[node[1]]
            return f"{numword(x)} {phrase} {numword(y)}"
        raise SpineError(f"cannot render value {_brief(node)}")

    def _render(self, ast):
        name = ast[1]
        args = ast[2]
        if name == "do":
            agent, action, target = args
            return f"{cap(self.np(agent[1]))} {conjugate(action[1])} {self.np(target[1])}."
        if name == "have":
            ent, prop = args
            return f"{cap(self.np(ent[1]))} is {prop[1]}."
        if name == "set":
            nm, val = args
            return f"Set {nm[1]} to {self._value_phrase(val)}."
        if name == "quant":
            n, kind = args
            return f"{cap(self.quant_phrase(n[1], kind[1]))}."
        if name == "ban":
            force, rule = args
            return f"{cap(self.np(force[1]))} pushes, but {self.np(rule[1])} blocks it."
        if name == "need":
            return f"{cap(self.np(args[0][1]))} needs {self.np(args[1][1])}."
        if name == "later":
            return f"{cap(self.np(args[0][1]))} comes after {self.np(args[1][1])}."
        if name == "correlate":
            return f"{cap(self.np(args[0][1]))} correlates with {self.np(args[1][1])}."
        if name == "same":
            return f"{cap(self.np(args[0][1]))} is the same as {self.np(args[1][1])}."
        if name == "prefer":
            return (f"{cap(self.np(args[0][1]))} prefers {self.np(args[1][1])} "
                    f"over {self.np(args[2][1])}.")
        if name == "view":
            b = args[2]
            b_word = b[1] if self.v[b[1]].type == "adj" else self.np(b[1])
            return (f"From {self.np(args[0][1])}, {self.np(args[1][1])} "
                    f"appears as {b_word}.")
        if name == "not":
            inner = args[0]
            iname, iargs = inner[1], inner[2]
            if iname == "do":
                agent, action, target = iargs
                return f"{cap(self.np(agent[1]))} does not {action[1]} {self.np(target[1])}."
            if iname == "have":
                ent, prop = iargs
                return f"{cap(self.np(ent[1]))} is not {prop[1]}."
            a, b = iargs
            return f"{cap(self.np(a[1]))} is not the same as {self.np(b[1])}."
        if name == "ask":
            inner = args[0]
            iname, iargs = inner[1], inner[2]
            if iname == "do":
                agent, action, target = iargs
                return f"Does {self.np(agent[1])} {action[1]} {self.np(target[1])}?"
            if iname == "have":
                ent, prop = iargs
                return f"Is {self.np(ent[1])} {prop[1]}?"
            a, b = iargs
            return f"Is {self.np(a[1])} the same as {self.np(b[1])}?"
        if name == "who":
            _ag, action, target = args[0][2]
            return f"Who {conjugate(action[1])} {self.np(target[1])}?"
        if name == "what":
            agent, action, _tg = args[0][2]
            return f"What does {self.np(agent[1])} {action[1]}?"
        if name == "if":
            parts = [self._lower_first(self._render(a)[:-1]) for a in args]
            return f"If {parts[0]}, then {parts[1]}, otherwise {parts[2]}."
        if name in ("and", "or"):
            joiner = "and" if name == "and" else "or"
            parts = [self._lower_first(self._render(a)[:-1]) for a in args]
            out = cap(parts[0])
            for p in parts[1:]:
                out += f", {joiner} {p}"
            return out + "."
        if name in ARITH_FRAMES:
            x, y = args[0][1], args[1][1]
            if name == "plus":
                result = x + y
            elif name == "minus":
                result = x - y
            elif name == "times":
                result = x * y
            else:
                result = x // y   # exactness and nonzero divisor enforced by validator
            phrase = {"plus": "plus", "minus": "minus", "times": "times",
                      "divide": "divided by"}[name]
            return f"{cap(numword(x))} {phrase} {numword(y)} is {numword(result)}."
        if name == "cause":
            src, res = args
            return self._render(src) + f" This causes {self.np(res[1])}."
        if name == "seq":
            parts = [self._render(m) for m in args]
            n = len(parts)
            out = []
            for i, p in enumerate(parts):
                if i == 0:
                    out.append("First, " + self._lower_first(p))
                elif i == n - 1 and n >= 3:
                    out.append("Finally, " + self._lower_first(p))
                else:
                    out.append("Then, " + self._lower_first(p))
            return " ".join(out)
        if name == "par":
            parts = [self._render(m) for m in args]
            out = [parts[0]]
            for p in parts[1:]:
                out.append("At the same time, " + self._lower_first(p))
            return " ".join(out)
        raise SpineError(f"cannot render frame {name}")


def render(ast, vocab):
    """Validate + canonically render a parsed AST. Returns English text."""
    validate(ast, vocab)
    r = Renderer(vocab)
    text = r.sentence(ast)
    # collapse accidental double spaces, keep single spacing canonical
    return re.sub(r" {2,}", " ", text).strip()


def render_dense(dense, vocab):
    """ Convenience: dense string -> validated canonical dense + English. """
    ast = parse_dense(dense)
    can = canonical(ast)
    if can != dense.strip():
        raise SpineError(f"dense string is not canonical:\n  stored: {dense}\n  canon : {can}")
    return can, render(ast, vocab)


# --------------------------------------------------------------------------
# shared lookup tables for the English parser (used by roundtrip.py)
# --------------------------------------------------------------------------

def reverse_tables(vocab):
    conj_to_verb = {}
    for root, e in vocab.items():
        if e.type == "verb":
            conj_to_verb.setdefault(conjugate(root), []).append(root)
    plural_to_noun = {}
    for root, e in vocab.items():
        if e.type == "noun" and e.plural != "--":
            plural_to_noun.setdefault(e.plural, []).append(root)
    numword_to_int = {w: n for n, w in NUMWORDS.items()}
    nouns = {r for r, e in vocab.items() if e.type == "noun"}
    adjs = {r for r, e in vocab.items() if e.type == "adj"}
    return {
        "conj_to_verb": conj_to_verb,
        "plural_to_noun": plural_to_noun,
        "numword_to_int": numword_to_int,
        "nouns": nouns,
        "adjs": adjs,
    }


SLICES = ("math", "code", "music", "psych",
          "history", "cs", "sailing", "physics", "politics",
          "deps", "parallels", "times", "meta", "religion",
          "nature", "body", "law", "space", "world-hierarchy")


def slice_dir(name):
    return os.path.join(ROOT, "slices", name)


def load_items(slice_name):
    import json
    path = os.path.join(slice_dir(slice_name), "items.jsonl")
    items = []
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as ex:
                raise SpineError(f"{slice_name}/items.jsonl:{lineno}: bad JSON ({ex})")
    return items