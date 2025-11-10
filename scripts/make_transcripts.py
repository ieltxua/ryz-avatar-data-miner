#!/usr/bin/env python3

"""
Generate Montreal Forced Aligner transcript labels for GRID-style utterances.

Scans data/work/** for .wav files, decodes the GRID token embedded in the file
name, and writes a corresponding .lab transcript alongside each audio file.
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
WORK_DIR = BASE / "data" / "work"

CMD = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
CLR = {"b": "blue", "g": "green", "r": "red", "w": "white"}
PREP = {"a": "at", "b": "by", "i": "in", "w": "with"}
ADV = {"a": "again", "n": "now", "p": "please", "s": "soon"}


def decode_token(token: str) -> str:
    if len(token) != 6:
        raise ValueError(f"GRID token must be 6 characters, got {token!r}")

    t = token.lower()
    try:
        cmd = CMD[t[0]]
        colour = CLR[t[1]]
        prep = PREP[t[2]]
        letter = t[3].upper()
        digit = t[4]
        adv = ADV[t[5]]
    except KeyError as exc:
        raise ValueError(f"Unknown GRID code in token {token!r}: {exc}") from exc

    return f"{cmd} {colour} {prep} {letter} {digit} {adv}"


def main() -> None:
    if not WORK_DIR.exists():
        print(f"[WARN] Work directory missing: {WORK_DIR}", file=sys.stderr)
        return

    wavs = sorted(p for p in WORK_DIR.rglob("*.wav") if p.is_file())
    if not wavs:
        print(f"[INFO] No .wav files found under {WORK_DIR}")
        return

    written = 0
    for wav_path in wavs:
        stem_parts = wav_path.stem.split("_")
        token = stem_parts[-1]
        try:
            sentence = decode_token(token)
        except ValueError as exc:
            print(f"[WARN] Skipping {wav_path}: {exc}", file=sys.stderr)
            continue

        lab_path = wav_path.with_suffix(".lab")
        lab_path.write_text(sentence + "\n")
        written += 1

    print(f"Wrote {written} transcript(s).")


if __name__ == "__main__":
    main()
