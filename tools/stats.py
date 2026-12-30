"""Corpus measurements for SpineCorpus.

Reports per slice: item count, fusion tags, frame usage histogram, root
usage, cross-domain (glue) usage matrix, render health, round-trip pass
rate, and vocabulary coverage. Numbers here are the empirical basis for
every inclusion/exclusion decision about the corpus (measure, don't assume).

Usage:
    python3 tools/stats.py
"""

import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine
from roundtrip import RoundTripper, ParseFail


def walk_roots(node, out):
    if node[0] == "atom":
        out.append(node[1])
    elif node[0] == "frame":
        out.append(node[1])  # frame name goes to a separate histogram caller
    return out


def collect(node, frames, roots, vocab=None):
    if node[0] == "atom":
        # `_` is the wh-question hole marker, not a vocabulary root
        if node[1] != spine.HOLE:
            roots.append(node[1])
    elif node[0] == "frame":
        frames.append(node[1])
        for i, a in enumerate(node[2]):
            # set-names may be bare identifiers (grammar-sanctioned), not vocab
            # roots; skipping them keeps the OUT-OF-VOCAB report meaningful
            if (vocab is not None and node[1] == "set" and i == 0
                    and a[0] == "atom" and a[1] not in vocab):
                continue
            collect(a, frames, roots, vocab)


def main():
    vocab = spine.load_vocab()
    rt = RoundTripper(vocab)
    glue = collections.Counter()          # (slice -> root domain)
    all_used = set()
    grand = {"items": 0, "fusion": 0, "rt_pass": 0, "render_fail": 0}

    print("# SpineCorpus stats\n")
    for name in spine.SLICES:
        items = spine.load_items(name)
        frames = collections.Counter()
        roots = collections.Counter()
        fusion = 0
        rt_ok = rt_fail = render_fail = 0

        for item in items:
            try:
                ast = spine.parse_dense(item["dense"])
                spine.validate(ast, vocab)
            except spine.SpineError as ex:
                render_fail += 1
                print(f"  [INVALID] {item.get('id')}: {ex}")
                continue
            f2, r2 = [], []
            collect(ast, f2, r2, vocab)
            frames.update(f2)
            roots.update(r2)
            all_used.update(r2)
            if item.get("fusion"):
                fusion += 1
                for d in item["fusion"]:
                    if d != name:
                        glue[(name, d)] += 1
            try:
                rt.roundtrip(item["dense"])
                rt_ok += 1
            except (spine.SpineError, ParseFail):
                rt_fail += 1

        cross = sum(1 for root in roots
                    if root in vocab and vocab[root].domain not in (name, "spine"))
        print(f"## {name}")
        print(f"- items: {len(items)}  (invalid: {render_fail})")
        print(f"- fusion-tagged: {fusion}")
        print(f"- round-trip: {rt_ok}/{len(items) - render_fail} passed, {rt_fail} failed")
        print(f"- distinct frames used: {len(frames)} -> {dict(frames.most_common())}")
        print(f"- distinct roots used: {len(roots)}")
        print(f"- cross-domain root occurrences (glue): {cross}")
        dom_mix = collections.Counter()
        for root, cnt in roots.items():
            if root in vocab:
                dom_mix[vocab[root].domain] += cnt
        print(f"- root domain mix: {dict(dom_mix.most_common())}")
        print()

        grand["items"] += len(items)
        grand["fusion"] += fusion
        grand["rt_pass"] += rt_ok
        grand["render_fail"] += render_fail

    print("## overall")
    print(f"- items: {grand['items']}  fusion-tagged: {grand['fusion']}  "
          f"round-trip passed: {grand['rt_pass']}  invalid: {grand['render_fail']}")
    print(f"- vocab size: {len(vocab)} roots; used anywhere: {len(all_used & set(vocab))}; "
          f"coverage: {100.0 * len(all_used & set(vocab)) / max(1, len(vocab)):.1f}%")
    unused = sorted(set(vocab) - all_used)
    if unused:
        print(f"- unused roots ({len(unused)}): {', '.join(unused)}")
    oov = sorted(all_used - set(vocab))
    if oov:
        print(f"- OUT-OF-VOCAB roots: {oov}")
    if glue:
        print("- glue matrix (slice -> other domain, tagged fusion items):")
        for (src, dst), n in sorted(glue.items()):
            print(f"    {src} -> {dst}: {n}")


if __name__ == "__main__":
    main()