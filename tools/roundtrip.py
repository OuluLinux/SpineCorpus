"""Round-trip validator: dense -> English (mechanical) -> dense (parsed back).

The English renderer is template-driven, so every canonical surface pattern is
recognizable. This module parses canonical English back into spine ASTs and
compares the canonical re-render against the source item. Any mismatch means
either the corpus drifted or the grammar grew an underspecified construct.

Usage:
    python3 tools/roundtrip.py            # all slices, summary
    python3 tools/roundtrip.py -v         # per-item detail
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine


class ParseFail(Exception):
    pass


SENT_SPLIT_RE = re.compile(r"(?<=[.?])\s+")
SEQ_MARKERS = ("First, ", "Then, ", "Finally, ")
PAR_MARKER = "At the same time, "
CAUSE_SEP = " This causes "
NUMWORD_ALT = "|".join(sorted(spine.NUMWORDS.values(), key=len, reverse=True))
NUMBER_RE = re.compile(rf"(?:{NUMWORD_ALT}|\d+)")


class RoundTripper:
    def __init__(self, vocab):
        self.v = vocab
        self.t = spine.reverse_tables(vocab)
        self.nouns = self.t["nouns"]
        self.adjs = self.t["adjs"]
        self.conj = self.t["conj_to_verb"]
        self.plural = self.t["plural_to_noun"]
        self.verbs = {r for r, e in vocab.items() if e.type == "verb"}

    # ------------------------------------------------------------------ NPs

    def parse_np(self, s):
        """Parse 'the note' / 'a wish' / 'three notes' / 'p' into a node."""
        s = s.strip().lower()
        if not s:
            raise ParseFail("empty noun phrase")
        m = re.fullmatch(r"(?:the|a)\s+([a-z][a-z0-9_-]*)", s)
        if m and m.group(1) in self.nouns:
            return ("atom", m.group(1))
        m = re.fullmatch(rf"({NUMWORD_ALT}|\d+)\s+([a-z][a-z0-9_-]*)", s)
        if m:
            n = int(m.group(1)) if m.group(1).isdigit() else self.t["numword_to_int"][m.group(1)]
            cands = self.plural.get(m.group(2), [])
            for root in cands:
                if self.v[root].countable:
                    return ("frame", "quant", [("int", n), ("atom", root)])
            raise ParseFail(f"uncountable or unknown kind '{m.group(2)}'")
        if s in self.nouns and self.v[s].det in ("none", "proper"):
            return ("atom", s)
        raise ParseFail(f"not a noun phrase: {s!r}")

    def parse_value(self, s):
        """Parse a set() value: int | adj | noun-with-det | bare-none-noun | quant phrase | arith expr."""
        s = s.strip().lower()
        if NUMBER_RE.fullmatch(s):
            n = int(s) if s.isdigit() else self.t["numword_to_int"][s]
            return ("int", n)
        if s in self.adjs:
            return ("atom", s)
        # arithmetic expression value: "three plus four" (flat, exactness checked)
        for phrase, fname in (("plus", "plus"), ("minus", "minus"),
                              ("times", "times"), ("divided by", "divide")):
            m = re.fullmatch(rf"({NUMBER_RE.pattern}) {phrase} ({NUMBER_RE.pattern})", s)
            if m:
                x_s, y_s = m.group(1), m.group(2)
                x = int(x_s) if x_s.isdigit() else self.t["numword_to_int"][x_s]
                y = int(y_s) if y_s.isdigit() else self.t["numword_to_int"][y_s]
                expect = {"plus": x + y, "minus": x - y, "times": x * y}.get(fname)
                if fname == "divide":
                    if y == 0 or x % y != 0:
                        raise ParseFail(f"inexact divide value: {s!r}")
                    expect = x // y
                if expect < 0:
                    raise ParseFail(f"negative arithmetic value: {s!r}")
                return ("frame", fname, [("int", x), ("int", y)])
        try:
            node = self.parse_np(s)
        except ParseFail:
            raise
        return node

    # ------------------------------------------------------------- sentences

    @staticmethod
    def split_sentences(text):
        return [s for s in SENT_SPLIT_RE.split(text.strip()) if s]

    def parse_block(self, text, top=True):
        text = text.strip()
        sents = self.split_sentences(text)
        if not sents:
            raise ParseFail("empty block")

        if sents[0].startswith(SEQ_MARKERS[0]):
            return self._parse_seq(sents)
        if any(s.startswith(PAR_MARKER) for s in sents):
            return self._parse_par(sents)
        return self._parse_frame_text(text, top)

    def _consume_marker(self, sent, marker):
        if not sent.startswith(marker):
            return None
        return sent[len(marker):]

    def _parse_seq(self, sents):
        chunks = []   # (marker, [sentences])
        for s in sents:
            hit = None
            for mk in SEQ_MARKERS:
                body = self._consume_marker(s, mk)
                if body is not None:
                    hit = (mk, body)
                    break
            if hit:
                chunks.append([hit])
            else:
                if not chunks:
                    raise ParseFail(f"seq chunk has no opening marker: {s!r}")
                chunks[-1].append(("cont", s))
        n = len(chunks)
        kinds = [c[0][0] for c in chunks]
        expected_first = SEQ_MARKERS[0]
        if kinds[0] != expected_first:
            raise ParseFail("seq does not open with 'First,'")
        if n >= 3:
            if kinds[-1] != SEQ_MARKERS[2] or any(k != SEQ_MARKERS[1] for k in kinds[1:-1]):
                raise ParseFail(f"bad seq marker sequence: {kinds}")
        elif n == 2:
            if kinds[1] != SEQ_MARKERS[1]:
                raise ParseFail("two-member seq must be First,/Then,")
        members = []
        for chunk in chunks:
            body = " ".join(b for _, b in chunk)
            members.append(self._parse_frame_text(body, top=False))
        return ("frame", "seq", members)

    def _parse_par(self, sents):
        chunks = []
        cur = []
        for s in sents:
            body = self._consume_marker(s, PAR_MARKER)
            if body is not None:
                chunks.append(cur)
                cur = [body]
            else:
                cur.append(s)
        chunks.append(cur)
        if len(chunks) < 2:
            raise ParseFail("par marker found but fewer than 2 chunks")
        members = [self._parse_frame_text(" ".join(c), top=False) for c in chunks if c]
        if len(members) < 2:
            raise ParseFail("par needs >= 2 members")
        return ("frame", "par", members)

    def _parse_frame_text(self, t, top=True):
        t = t.strip()

        # questions: a "?" closes the block; ask stands alone at top level
        if t.endswith("?"):
            return self._parse_question(t)

        # if: "If <test>, then <b1>, otherwise <b2>."  (conditional operator;
        # branches render as period-stripped single sentences, so re-append
        # the period before parsing each clause back)
        m = re.fullmatch(r"[Ii]f (.+), then (.+), otherwise (.+)\.", t)
        if m:
            parts = []
            for g in m.groups():
                clause = g.strip()
                node = self.parse_block(clause if clause.endswith(".") else clause + ".",
                                        top=False)
                if node[0] != "frame" or node[1] not in spine.IF_OPERAND_FRAMES:
                    raise ParseFail(
                        f"if operands must be single-sentence leaf frames: {t!r}")
                parts.append(node)
            return ("frame", "if", parts)

        # and / or chains: "<a>, <joiner> <b>[, <joiner> <c>...]."
        # (normalize() flattens same-kind nesting, so every ", <joiner> " in
        # a well-formed block is a true boundary -- whitelisted leaf operands
        # never emit that separator themselves. Cause strings are excluded
        # here because cause(and(...),R) is legal: the chain must only claim
        # texts with no " This causes " tail.)
        m = re.search(r", (and|or) ", t) if CAUSE_SEP not in t else None
        if m:
            joiner = m.group(1)
            parts = []
            for g in re.split(rf", {joiner} ", t):
                clause = g.strip()
                node = self.parse_block(clause if clause.endswith(".") else clause + ".",
                                        top=False)
                if node[0] != "frame" or node[1] not in spine.IF_OPERAND_FRAMES:
                    raise ParseFail(
                        f"{joiner} operands must be single-sentence leaf frames: {t!r}")
                parts.append(node)
            return ("frame", joiner, parts)

        # arithmetic: "<num> <op> <num> is <num>."  (renderer computes the
        # result; the parser re-checks exactness before emitting the frame)
        op_texts = (("plus", "plus"), ("minus", "minus"), ("times", "times"),
                    ("divided by", "divide"))
        for phrase, fname in op_texts:
            m = re.fullmatch(rf"({NUMBER_RE.pattern}) {phrase} ({NUMBER_RE.pattern}) is ({NUMBER_RE.pattern})\.",
                             t, re.IGNORECASE)
            if m:
                nums = []
                for g in m.groups()[:2]:
                    g = g.lower()
                    nums.append(int(g) if g.isdigit() else self.t["numword_to_int"][g])
                shown = m.group(3).lower()
                shown_n = int(shown) if shown.isdigit() else self.t["numword_to_int"][shown]
                x, y = nums
                expect = {"plus": x + y, "minus": x - y, "times": x * y}.get(fname)
                if fname == "divide":
                    if y == 0 or x % y != 0:
                        raise ParseFail(f"inexact divide: {t!r}")
                    expect = x // y
                if expect != shown_n:
                    raise ParseFail(f"arith mismatch: {t!r} (computed {expect})")
                return ("frame", fname, [("int", x), ("int", y)])

        # cause: "<source> This causes <result>."
        if CAUSE_SEP in t:
            left, _, right = t.rpartition(CAUSE_SEP)
            if not right.endswith("."):
                raise ParseFail("cause tail missing period")
            result = self.parse_np(right[:-1])
            if result[0] != "atom" or self.v[result[1]].type != "noun":
                raise ParseFail(f"cause result must be a noun: {right!r}")
            source = self.parse_block(left, top=top)
            return ("frame", "cause", [source, result])

        # ban: "<force> pushes, but <rule> blocks it."
        m = re.fullmatch(r"(.+) pushes, but (.+) blocks it\.", t)
        if m:
            force = self.parse_np(m.group(1))
            rule = self.parse_np(m.group(2))
            for node in (force, rule):
                if node[0] != "atom" or self.v[node[1]].type != "noun":
                    raise ParseFail(f"ban args must be noun atoms: {t!r}")
            return ("frame", "ban", [force, rule])

        # prefer: "<a> prefers <b> over <c>."  (ternary relation)
        m = re.fullmatch(r"(.+) prefers (.+) over (.+)\.", t)
        if m:
            lhs, mid, rhs = (self.parse_np(g) for g in m.groups())
            for node in (lhs, mid, rhs):
                if node[0] != "atom" or self.v[node[1]].type != "noun":
                    raise ParseFail(f"prefer args must be noun atoms: {t!r}")
            return ("frame", "prefer", [lhs, mid, rhs])

        # view: "From <x>, <a> appears as <b>."  (perspective relation;
        # b may be a bare adjective)
        m = re.fullmatch(r"[Ff]rom (.+?), (.+) appears as (.+)\.", t)
        if m:
            frm = self.parse_np(m.group(1))
            lhs = self.parse_np(m.group(2))
            rhs_s = m.group(3).strip().lower()
            if rhs_s in self.adjs:
                rhs = ("atom", rhs_s)
            else:
                rhs = self.parse_np(rhs_s)
            for node in (frm, lhs):
                if node[0] != "atom" or self.v[node[1]].type != "noun":
                    raise ParseFail(f"view from/a must be noun atoms: {t!r}")
            if rhs[0] != "atom" or self.v[rhs[1]].type not in ("noun", "adj"):
                raise ParseFail(f"view/b must be a noun or adj atom: {t!r}")
            return ("frame", "view", [frm, lhs, rhs])

        # not(same(...)): "<a> is not the same as <b>."
        m = re.fullmatch(r"(.+) is not the same as (.+)\.", t)
        if m:
            a, b = (self.parse_np(g) for g in m.groups())
            for node in (a, b):
                if node[0] != "atom" or self.v[node[1]].type != "noun":
                    raise ParseFail(f"not/same args must be noun atoms: {t!r}")
            return ("frame", "not", [("frame", "same", [a, b])])

        # relation frames: "<a> <phrase> <b>."
        for phrase, fname in (("needs", "need"), ("comes after", "later"),
                              ("correlates with", "correlate"),
                              ("is the same as", "same")):
            m = re.fullmatch(rf"(.+) {re.escape(phrase)} (.+)\.", t)
            if m:
                left = self.parse_np(m.group(1))
                right = self.parse_np(m.group(2))
                for node in (left, right):
                    if node[0] != "atom" or self.v[node[1]].type != "noun":
                        raise ParseFail(f"{fname} args must be noun atoms: {t!r}")
                return ("frame", fname, [left, right])

        # set: "Set <name> to <value>."  (connector-lowering may give "set ...")
        m = re.fullmatch(r"[Ss]et ([A-Za-z_][A-Za-z0-9_-]*) to (.+)\.", t)
        if m:
            name = m.group(1).lower()
            value = self.parse_value(m.group(2))
            return ("frame", "set", [("atom", name), value])

        sents = self.split_sentences(t)
        if len(sents) == 1:
            s = sents[0][:-1] if sents[0].endswith(".") else sents[0]
            toks = s.split(" ")

            # quant: "<number> <plural>."
            num_tok = toks[0].lower()
            if len(toks) == 2 and (num_tok.isdigit() or num_tok in self.t["numword_to_int"]):
                cands = self.plural.get(toks[1], [])
                for root in cands:
                    if self.v[root].countable:
                        n = int(num_tok) if num_tok.isdigit() else self.t["numword_to_int"][num_tok]
                        return ("frame", "quant", [("int", n), ("atom", root)])

            # not(have(...)): "<subj> is not <adj>."
            m = re.fullmatch(r"(.+) is not ([a-z][a-z0-9_-]*)", s)
            if m and m.group(2) in self.adjs:
                subj = self.parse_np(m.group(1))
                if subj[0] == "atom" and self.v[subj[1]].type == "noun":
                    return ("frame", "not", [("frame", "have", [subj, ("atom", m.group(2))])])

            # have: "<subj> is <adj>."
            m = re.fullmatch(r"(.+) is ([a-z][a-z0-9_-]*)", s)
            if m and m.group(2) in self.adjs:
                subj = self.parse_np(m.group(1))
                if subj[0] == "atom" and self.v[subj[1]].type == "noun":
                    return ("frame", "have", [subj, ("atom", m.group(2))])

            # not(do(...)): "<subj> does not <verb-base> <obj>."
            for i in range(2, len(toks) - 2):
                if toks[i].lower() == "not" and toks[i - 1].lower() == "does":
                    verb = toks[i + 1].lower()
                    if verb in self.verbs:
                        subj_s = " ".join(toks[:i - 1])
                        obj_s = " ".join(toks[i + 2:])
                        try:
                            subj = self.parse_np(subj_s)
                            obj = self.parse_np(obj_s)
                        except ParseFail:
                            continue
                        cand = ("frame", "not", [("frame", "do", [subj, ("atom", verb), obj])])
                        try:
                            spine.validate(cand, self.v)
                            return cand
                        except spine.SpineError:
                            continue

            # do: "<subj> <verb-conj> <obj>."
            for i in range(1, len(toks) - 1):
                for verb in sorted(self.conj.get(toks[i].lower(), [])):
                    subj_s = " ".join(toks[:i])
                    obj_s = " ".join(toks[i + 1:])
                    try:
                        subj = self.parse_np(subj_s)
                        obj = self.parse_np(obj_s)
                    except ParseFail:
                        continue
                    cand = ("frame", "do", [subj, ("atom", verb), obj])
                    try:
                        spine.validate(cand, self.v)
                        return cand
                    except spine.SpineError:
                        continue

        raise ParseFail(f"unrecognized pattern: {t!r}")

    def _parse_question(self, t):
        """Parse a canonical question ending in '?' into ask/who/what(...)."""
        # ask(same(...)): "Is <a> the same as <b>?"  (check first: its tail
        # would otherwise be mistaken for a bare have-question)
        m = re.fullmatch(r"[Ii]s (.+) the same as (.+)\?", t)
        if m:
            a, b = (self.parse_np(g) for g in m.groups())
            for node in (a, b):
                if node[0] != "atom" or self.v[node[1]].type != "noun":
                    raise ParseFail(f"ask/same args must be noun atoms: {t!r}")
            return ("frame", "ask", [("frame", "same", [a, b])])

        # ask(have(...)): "Is <x> <adj>?"
        m = re.fullmatch(r"[Ii]s (.+) ([a-z][a-z0-9_-]*)\?", t)
        if m and m.group(2) in self.adjs:
            subj = self.parse_np(m.group(1))
            if subj[0] == "atom" and self.v[subj[1]].type == "noun":
                return ("frame", "ask", [("frame", "have", [subj, ("atom", m.group(2))])])

        # ask(do(...)): "Does <subj> <verb-base> <obj>?"  (token scan so
        # multi-word NPs on either side resolve like the affirmative do path)
        toks = t[:-1].split(" ")
        if toks[0].lower() == "does" and len(toks) >= 4:
            for i in range(2, len(toks) - 1):
                verb = toks[i].lower()
                if verb not in self.verbs:
                    continue
                try:
                    subj = self.parse_np(" ".join(toks[1:i]))
                    obj = self.parse_np(" ".join(toks[i + 1:]))
                except ParseFail:
                    continue
                cand = ("frame", "ask", [("frame", "do", [subj, ("atom", verb), obj])])
                try:
                    spine.validate(cand, self.v)
                    return cand
                except spine.SpineError:
                    continue

        # who(do(_,V,Y)): "Who <conj-verb> <np>?"  (subject question; the
        # rendered verb carries default 3rd-singular agreement)
        toks = t[:-1].split(" ")
        if toks[0].lower() == "who" and len(toks) >= 4:
            for verb in sorted(self.conj.get(toks[1].lower(), [])):
                try:
                    obj = self.parse_np(" ".join(toks[2:]))
                except ParseFail:
                    continue
                cand = ("frame", "who",
                        [("frame", "do", [("atom", spine.HOLE), ("atom", verb), obj])])
                try:
                    spine.validate(cand, self.v)
                    return cand
                except spine.SpineError:
                    continue

        # what(do(X,V,_)): "What does <np> <verb-base>?"  (object question)
        m = re.fullmatch(r"[Ww]hat does (.+) ([a-z][a-z0-9_-]*)\?", t)
        if m and m.group(2) in self.verbs:
            try:
                subj = self.parse_np(m.group(1))
            except ParseFail:
                subj = None
            if (subj is not None and subj[0] == "atom"
                    and self.v[subj[1]].type == "noun"):
                return ("frame", "what",
                        [("frame", "do", [subj, ("atom", m.group(2)),
                                          ("atom", spine.HOLE)])])

        raise ParseFail(f"unrecognized question: {t!r}")

    # ---------------------------------------------------------------- driver

    def roundtrip(self, dense):
        """dense -> english -> ast; returns (canonical_dense, english)."""
        orig = spine.parse_dense(dense)
        english = spine.render(orig, self.v)
        parsed = self.parse_block(english, top=True)
        spine.validate(parsed, self.v)
        canon = spine.canonical(parsed)
        orig_canon = spine.canonical(orig)
        if canon != orig_canon:
            raise ParseFail(f"canonical mismatch:\n  source: {orig_canon}\n  reparse: {canon}")
        return canon, english


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    vocab = spine.load_vocab()
    rt = RoundTripper(vocab)
    total = passed = failed = 0

    for name in spine.SLICES:
        items = spine.load_items(name)
        sp = sf = 0
        for item in items:
            total += 1
            iid = item.get("id", "?")
            try:
                rt.roundtrip(item["dense"])
                sp += 1
                passed += 1
                if args.verbose:
                    print(f"[PASS] {name}/{iid}")
            except (spine.SpineError, ParseFail) as ex:
                sf += 1
                failed += 1
                print(f"[FAIL] {name}/{iid}: {ex}", file=sys.stderr)
        print(f"{name}: round-trip {sp}/{len(items)}")

    print(f"roundtrip TOTAL: {passed}/{total} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()