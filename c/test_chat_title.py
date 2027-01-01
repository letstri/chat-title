#!/usr/bin/env python3
"""Checks the C inference against what the int8 model in PyTorch gives (model/fixtures.json).

Fixtures only: every case's title, its per-word scores (within 0.002) and every settings entry.
Run `make test` in c/ (or `python3 c/test_chat_title.py` after building c/ctitle).

TODO: edge cases are deliberately not covered here yet - invalid lengths (NULL + errno=EINVAL),
TODO: invalid UTF-8 bytes -> U+FFFD, a lone image string vs a list, an unreachable min_length
TODO: giving the longest title, the files fallback, bare SQL naming, secret hiding, and the
TODO: words()/scores() shapes.
TODO: OCR is the host's job, so no OCR support is tested here (v2 is fine without it).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CLI = pathlib.Path(__file__).resolve().parent / "ctitle"


def call(req):
    p = subprocess.run([str(CLI)], input=json.dumps(req).encode("utf-8"), capture_output=True)
    if p.returncode != 0:
        raise RuntimeError("ctitle failed: %s" % p.stdout.decode("utf-8", "replace"))
    return json.loads(p.stdout.decode("utf-8"))


def main():
    cases = json.loads((ROOT / "model" / "fixtures.json").read_text(encoding="utf-8"))
    bad = 0
    for c in cases:
        text, images = c["text"], c["images"]
        got = call({"text": text, "images": images, "want": "title"})["title"]
        if got != c["title"]:
            bad += 1
            print("title: %r -> %r, want %r" % (text[:60], got, c["title"]))
        scores = call({"text": text, "images": images, "want": "scores"})["scores"]
        if len(scores) != len(c["scores"]):
            bad += 1
            print("scores length: %r -> %d, want %d" % (text[:60], len(scores), len(c["scores"])))
        for i, (a, b) in enumerate(zip(scores, c["scores"])):
            if abs(a - b) >= 2e-3:
                bad += 1
                print("score %d: %r -> %r vs %r" % (i, text[:60], a, b))
                break
        for s in c["settings"]:
            req = {"text": text, "images": images, "want": "title"}
            if "max_length" in s:
                req["max_length"] = s["max_length"]
            if "min_length" in s:
                req["min_length"] = s["min_length"]
            got = call(req)["title"]
            if got != s["title"]:
                bad += 1
                print("settings %r: %r -> %r, want %r" % (s, text[:60], got, s["title"]))
    if bad:
        print("%d failure(s)" % bad)
        return 1
    print("ok: %d cases, %d settings" % (len(cases), sum(len(c["settings"]) for c in cases)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
