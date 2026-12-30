"""Mechanically expand dense corpus items into canonical English.

For every slice: reads slices/<name>/items.jsonl, validates + renders each
item, writes slices/<name>/english.txt as  id<TAB>english  lines aligned 1:1
with the input order.

Usage:
    python3 tools/render.py            # regenerate all english.txt files
    python3 tools/render.py --check    # verify committed english.txt files match
                                       # (exit 1 on drift or any failure)
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="compare against existing english.txt instead of writing")
    args = ap.parse_args()

    vocab = spine.load_vocab()
    failures = 0
    total = 0

    for name in spine.SLICES:
        sdir = spine.slice_dir(name)
        items = spine.load_items(name)
        out_path = os.path.join(sdir, "english.txt")
        existing = None
        if os.path.exists(out_path):
            with open(out_path, encoding="utf-8") as fh:
                existing = fh.read().splitlines()

        lines = []
        ok = 0
        for item in items:
            total += 1
            iid = item.get("id", "?")
            try:
                _, english = spine.render_dense(item["dense"], vocab)
                lines.append(f"{iid}\t{english}")
                ok += 1
            except spine.SpineError as ex:
                failures += 1
                print(f"[FAIL] {name}/{iid}: {ex}", file=sys.stderr)

        if args.check:
            if existing is None:
                failures += 1
                print(f"[FAIL] {name}/english.txt missing (run tools/render.py)", file=sys.stderr)
            elif existing != lines:
                failures += 1
                print(f"[DRIFT] {name}/english.txt differs from fresh render "
                      f"({len(existing)} vs {len(lines)} lines)", file=sys.stderr)
        else:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + ("\n" if lines else ""))
            print(f"{name}: rendered {ok}/{len(items)} items -> {os.path.relpath(out_path, spine.ROOT)}")

    status = "OK" if failures == 0 else f"{failures} FAILURE(S)"
    print(f"render: {total} items, {status}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()