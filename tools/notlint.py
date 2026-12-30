"""not-lint: census of every negation in the corpus.

Seppo's rule (2026-12-30): an occurrence of "not" signals a lack of a proper
positive term. This tool makes that signal measurable. For every not(...) in
every slice it classifies the negation:

  FLIP    not(have(X, p)) where p has a BINARY antonym registered -- the
          negation could be restated positively ("is not guilty" -> "is
          innocent") without loss.
  SCALAR  not(have(X, p)) where p has only a SCALAR opposite -- a positive
          term exists but restating would be unsound (not-cold includes tepid,
          not just warm); keep the negation.
  GAP     not(have(X, p)) where p has NO registered opposite -- the flagged
          vocabulary gap: either register an antonym in spine/antonyms.tsv or
          accept that this claim needs the negative form forever.
  PROP    not(do(...)) -- propositional denial; no lexical flip exists by
          design (the engine restricts not-operands to do/have/same anyway).
  EQ      not(same(a, b)) -- equivalence denial; structural, stays negative.

Usage:
    python3 tools/notlint.py           # census + per-item detail
Exit status is always 0; this reports, it does not gate.
"""

import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine

ANTONYMS_PATH = os.path.join(spine.ROOT, "spine", "antonyms.tsv")


def load_antonyms(path=None):
    """root -> (other_root, class) both directions."""
    path = path or ANTONYMS_PATH
    table = {}
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise spine.SpineError(
                    f"antonyms.tsv:{lineno}: expected 3 columns, got {len(parts)}")
            a, b, cls = parts
            if cls not in ("binary", "scalar"):
                raise spine.SpineError(f"antonyms.tsv:{lineno}: bad class '{cls}'")
            table[a] = (b, cls)
            table[b] = (a, cls)
    return table


def collect_nots(node, found):
    if node[0] == "frame" and node[1] == "not":
        found.append(node[2][0])
    if node[0] == "frame":
        for a in node[2]:
            collect_nots(a, found)


def classify(inner, anti):
    kind = inner[0], inner[1]
    if inner[0] != "frame":
        return "PROP?", ""
    if inner[1] == "have":
        prop = inner[2][1][1]
        if prop in anti:
            other, cls = anti[prop]
            return ("FLIP" if cls == "binary" else "SCALAR"), other
        return "GAP", prop
    if inner[1] == "same":
        return "EQ", ""
    return "PROP", ""


def main():
    vocab = spine.load_vocab()
    anti = load_antonyms()
    counts = Counter()
    gaps = Counter()
    rows = []
    for name in spine.SLICES:
        for item in spine.load_items(name):
            ast = spine.parse_dense(item["dense"])
            found = []
            collect_nots(ast, found)
            for inner in found:
                verdict, detail = classify(inner, anti)
                counts[verdict] += 1
                if verdict == "GAP":
                    gaps[detail] += 1
                rows.append((name, item.get("id", "?"), verdict, detail,
                             spine.canonical(inner)))

    print("## not-lint census")
    total = sum(counts.values())
    print(f"- not-negations across corpus: {total}")
    for verdict in ("FLIP", "SCALAR", "GAP", "PROP", "EQ"):
        print(f"  {verdict}: {counts.get(verdict, 0)}")
    print()
    print("## per-item detail")
    for name, iid, verdict, detail, dense in rows:
        tail = f" ({detail})" if detail else ""
        print(f"[{verdict}]{tail} {name}/{iid}: {dense}")
    if gaps:
        print()
        print("## vocabulary gaps (properties negated without a registered opposite)")
        for prop, n in gaps.most_common():
            print(f"- {prop}: {n} occurrence(s) — register an antonym in "
                  f"spine/antonyms.tsv or keep the negative form")
    else:
        print()
        print("## vocabulary gaps: none — every negated property has a term")


if __name__ == "__main__":
    main()