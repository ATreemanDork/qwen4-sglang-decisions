#!/usr/bin/env python3
"""Fail if a relative link in a Markdown file points at a file that does not exist.

Used by CI; run it from anywhere:  python3 scripts/check-docs.py
"""
import pathlib, re, sys

root = pathlib.Path(__file__).resolve().parent.parent
bad = []
for md in sorted(root.rglob("*.md")):
    if ".git" in md.parts or "pristine-at-pin" in md.parts or "patched-files" in md.parts:
        continue
    text = md.read_text(errors="replace")
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    for m in re.finditer(r"\]\(([^)\s]+)\)", text):
        target = m.group(1).split("#")[0]
        if not target or re.match(r"[a-z]+:", target):
            continue
        if not (md.parent / target).exists():
            bad.append(f"{md.relative_to(root)}: {m.group(1)}")
print("\n".join(bad) if bad else "all relative links resolve")
sys.exit(1 if bad else 0)
