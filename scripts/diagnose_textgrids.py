#!/usr/bin/env python3

"""
Quickly inspect TextGrid tier inventories across speakers.

Reads index manifests under data/index/, loads up to five TextGrid files per
talker (speaker), prints their tier names and entry counts, and emits a JSON
summary at data/report/tier_inventory.json. MFA outputs are preferred when
available.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from textgrids import TextGrid

BASE = Path(__file__).resolve().parents[1]
INDEX_DIR = BASE / "data" / "index"
REPORT_DIR = BASE / "data" / "report"
MFA_DIR = BASE / "data" / "mfa_out"


def iter_index_entries() -> Iterable[dict]:
    """Yield each index entry from the JSON manifests."""
    if not INDEX_DIR.exists():
        return
    for idx_path in sorted(INDEX_DIR.glob("*.json")):
        try:
            items = json.loads(idx_path.read_text())
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[WARN] Failed to parse {idx_path}: {exc}", file=sys.stderr)
            continue
        for it in items or []:
            it["_index_path"] = str(idx_path)
            yield it


def resolve_textgrid(entry: dict) -> Optional[Path]:
    """Return Path to the preferred TextGrid, favouring MFA output if present."""
    audio = entry.get("audio")
    video = entry.get("video")
    mfa_candidate: Optional[Path] = None

    stem = None
    for candidate in (audio, video):
        if candidate:
            stem = Path(candidate).stem
            break
    if stem:
        mfa_candidate = MFA_DIR / f"{stem}.TextGrid"
        if mfa_candidate.exists():
            return mfa_candidate

    raw_tg = entry.get("textgrid")
    if raw_tg:
        tg_path = (BASE / raw_tg).resolve()
        if tg_path.exists():
            return tg_path

    return None


def summarize_tiers(path: Path) -> Dict[str, int]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text())
        except Exception:
            return {}
        if isinstance(data, dict):
            _, value = next(iter(data.items()))
        else:
            value = data
        if isinstance(value, list):
            return {"phones_json": len(value)}
        return {}

    try:
        tg = TextGrid(path)
    except Exception:
        return {}
    return {name: len(tier.entries) for name, tier in tg.tiers.items()}


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    per_speaker: Dict[str, List[dict]] = defaultdict(list)

    for entry in iter_index_entries():
        speaker = entry.get("speaker", "UNKNOWN")
        if len(per_speaker[speaker]) >= 5:
            continue

        tg_path = resolve_textgrid(entry)
        if tg_path is None:
            print(
                f"[WARN] Missing TextGrid for {speaker} ({entry.get('audio') or entry.get('video')})",
                file=sys.stderr,
            )
            continue

        tier_counts = summarize_tiers(tg_path)
        per_speaker[speaker].append(
            {
                "textgrid": str(tg_path),
                "tiers": tier_counts,
            }
        )

        print(f"{speaker}: {tg_path.name}")
        if not tier_counts:
            print("  (no tiers found)")
        else:
            for name, count in tier_counts.items():
                print(f"  - {name}: {count}")

    report_path = REPORT_DIR / "tier_inventory.json"
    report_path.write_text(json.dumps(per_speaker, indent=2, sort_keys=True))
    print(f"\nWrote tier inventory to {report_path}")


if __name__ == "__main__":
    main()
