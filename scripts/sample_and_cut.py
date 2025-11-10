"""
Phase 0 sampler for Lombard GRID clips.

Recommended workflow:
  1) python scripts/make_transcripts.py
  2) bash scripts/run_mfa.sh
  3) python scripts/sample_and_cut.py --clips-per-class 10 --speech-sec 2.1 --hold-sec 1.5
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import click
import pandas as pd
from tqdm import tqdm
import yaml
from textgrids import TextGrid

BASE = Path(__file__).resolve().parents[1]
IDX = BASE / "data" / "index"
PROC = BASE / "data" / "processed"
WORK = BASE / "data" / "work"
MANIFEST = BASE / "data" / "manifest.csv"
REPORT_DIR = BASE / "data" / "report"
MFA_DIR = BASE / "data" / "mfa_out"

CANDIDATE_TIER_NAMES = [
    "phones",
    "phone",
    "phoneme",
    "Phones",
    "Phone",
    "PHONES",
    "PHONEMES",
    "PHN",
    "phone_tier",
    "Phones (1)",
]

MISSING_PHONE_TIER_PATH = REPORT_DIR / "missing_phone_tier.txt"
UNKNOWN_PHONES_PATH = REPORT_DIR / "unknown_phones.txt"
CANDIDATE_COUNTS_PATH = REPORT_DIR / "candidate_counts.csv"

CMD = {"b": "bin", "l": "lay", "p": "place", "s": "set"}
CLR = {"b": "blue", "g": "green", "r": "red", "w": "white"}
PREP = {"a": "at", "b": "by", "i": "in", "w": "with"}
ADV = {"a": "again", "n": "now", "p": "please", "s": "soon"}


def load_map(path: Path) -> Tuple[Dict[str, str], List[str]]:
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse viseme map {path}: {exc}") from exc

    if not isinstance(data, dict) or "classes" not in data:
        raise ValueError(f"Viseme map {path} must contain a top-level 'classes' mapping.")

    classes = data["classes"]
    if not isinstance(classes, dict):
        raise ValueError("'classes' must be a mapping of viseme -> list of phones.")

    phone_to_class: Dict[str, str] = {}
    for cls, phones in classes.items():
        if phones is None:
            continue
        if not isinstance(phones, (list, tuple)):
            raise ValueError(f"Viseme {cls} must map to a list of phones.")
        for ph in phones:
            phone_to_class[str(ph).upper()] = cls

    return phone_to_class, list(classes.keys())


def strip_phone(raw: str) -> str:
    core = raw.split("_")[0]
    return "".join(ch for ch in core if not ch.isdigit()).upper()


def get_phone_tier(tg: TextGrid):
    for name in CANDIDATE_TIER_NAMES:
        if name in tg.tiers:
            return tg.tiers[name]
    return None


def load_phone_annotations(path: Path):
    """Return (segments, duration, missing_tier_flag)."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text())
        except Exception as exc:
            print(f"[WARN] Failed to parse alignment JSON {path}: {exc}")
            return None, 0.0, False

        entries = []
        if isinstance(data, dict):
            _, value = next(iter(data.items()))
            if isinstance(value, list):
                entries = value
        elif isinstance(data, list):
            entries = data

        segments = []
        max_end = 0.0
        for entry in entries:
            try:
                start = float(entry.get("offset", 0.0))
                duration = float(entry.get("duration", 0.0))
                end = start + duration
                label = str(entry.get("phone", "")).strip()
            except Exception:
                continue
            segments.append((start, end, label))
            if end > max_end:
                max_end = end
        return segments, max_end, False

    try:
        tg = TextGrid(path)
    except Exception as exc:
        print(f"[WARN] Failed to read {path}: {exc}")
        return None, 0.0, False

    phone_tier = get_phone_tier(tg)
    if phone_tier is None:
        return None, float(getattr(tg, "maxTime", getattr(tg, "xmin", 0.0))), True

    segments = []
    for ann in getattr(phone_tier, "entries", []):
        start = float(getattr(ann, "start", getattr(ann, "xmin", 0.0)))
        end = float(getattr(ann, "end", getattr(ann, "xmax", 0.0)))
        label = str(getattr(ann, "label", getattr(ann, "text", "")) or "").strip()
        segments.append((start, end, label))

    utt_dur = float(getattr(phone_tier, "maxTime", getattr(tg, "maxTime", 0.0)))
    return segments, utt_dur, False


def decode_token(token: str) -> Optional[str]:
    if not token or len(token) != 6:
        return None
    t = token.lower()
    try:
        cmd = CMD[t[0]]
        colour = CLR[t[1]]
        prep = PREP[t[2]]
        letter = t[3].upper()
        digit = t[4]
        adv = ADV[t[5]]
    except KeyError:
        return None
    return f"{cmd} {colour} {prep} {letter} {digit} {adv}"


def resolve_textgrid(entry: dict) -> Optional[Path]:
    for media_key in ("audio", "video"):
        candidate = entry.get(media_key)
        if candidate:
            stem = Path(candidate).stem
            mfa_path = (MFA_DIR / f"{stem}.TextGrid").resolve()
            if mfa_path.exists():
                return mfa_path

    raw = entry.get("textgrid")
    if raw:
        tg_path = Path(raw)
        if not tg_path.is_absolute():
            tg_path = (BASE / raw).resolve()
        if tg_path.exists():
            return tg_path
    return None


def _entry_paths(entry: dict) -> Tuple[Optional[Path], Optional[Path]]:
    audio = entry.get("audio")
    video = entry.get("video")

    audio_path = Path(audio) if audio else None
    video_path = Path(video) if video else None

    if audio_path:
        if audio_path.is_absolute():
            audio_path = audio_path.resolve()
        else:
            audio_path = (BASE / audio_path).resolve()

    if video_path:
        if video_path.is_absolute():
            video_path = video_path.resolve()
        else:
            video_path = (BASE / video_path).resolve()

    return audio_path, video_path


def collect_candidates(
    index_files: Sequence[Path],
    phone_to_class: Dict[str, str],
    speech_sec: float,
    center_margin: float,
    allowed_conditions: Set[str],
) -> Tuple[Dict[str, List[dict]], Set[str], Set[str]]:
    buckets: Dict[str, List[dict]] = defaultdict(list)
    unknowns: Set[str] = set()
    missing_tiers: Set[str] = set()

    half_window = speech_sec / 2.0

    for inv in index_files:
        try:
            items = json.loads(inv.read_text())
        except Exception as exc:
            print(f"[WARN] Failed to load {inv}: {exc}")
            continue

        for it in items or []:
            cond = it.get("cond")
            if not cond or cond not in allowed_conditions:
                continue

            speaker = it.get("speaker", "UNKNOWN")
            utt = it.get("utt")
            audio_path, video_path = _entry_paths(it)
            media_path = video_path or audio_path
            if not media_path:
                continue
            if not utt:
                utt = media_path.stem

            clip_stem = f"{speaker}_{cond}_{utt}"

            tg_path = resolve_textgrid(it)
            if tg_path is None:
                continue

            segments, utt_dur, missing_tier = load_phone_annotations(tg_path)
            if missing_tier:
                missing_tiers.add(str(tg_path))
            if not segments:
                continue
            if utt_dur <= 0:
                continue

            for start, end, raw_label in segments:
                if not raw_label:
                    continue
                if not (end > start):
                    continue

                center = 0.5 * (start + end)
                window_start = center - half_window
                window_end = center + half_window

                if window_start < 0.0 or window_end > utt_dur:
                    continue

                frac = center / utt_dur if utt_dur else 0.0
                if not (center_margin <= frac <= 1.0 - center_margin):
                    continue

                phone = strip_phone(raw_label)
                viseme = phone_to_class.get(phone)
                if viseme is None:
                    unknowns.add(f"{speaker}, {clip_stem}, {raw_label}")
                    continue

                buckets[viseme].append(
                    {
                        "speaker": speaker,
                        "cond": cond,
                        "utt": utt,
                        "clip_stem": clip_stem,
                        "phone": phone,
                        "raw_phone": raw_label,
                        "viseme": viseme,
                        "center": center,
                        "window_start": window_start,
                        "window_end": window_end,
                        "utt_dur": utt_dur,
                        "video": str(media_path),
                        "audio": str(audio_path) if audio_path else None,
                        "textgrid": str(tg_path),
                    }
                )

    return buckets, unknowns, missing_tiers


def ensure_report_paths() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for target in (MISSING_PHONE_TIER_PATH, UNKNOWN_PHONES_PATH):
        if target.exists():
            target.write_text("")


def write_candidate_counts(rows: List[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with CANDIDATE_COUNTS_PATH.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["viseme", "count", "unique_phones", "speakers"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"Wrote candidate counts to {CANDIDATE_COUNTS_PATH}")


def write_missing_tiers(missing: Set[str]) -> None:
    if not missing:
        MISSING_PHONE_TIER_PATH.write_text("")
        return
    MISSING_PHONE_TIER_PATH.write_text("\n".join(sorted(missing)) + "\n")
    print(f"Wrote missing phone tier list to {MISSING_PHONE_TIER_PATH}")


def write_unknown_phones(unknowns: Set[str]) -> None:
    if not unknowns:
        UNKNOWN_PHONES_PATH.write_text("")
        return
    UNKNOWN_PHONES_PATH.write_text("\n".join(sorted(unknowns)) + "\n")
    print(f"Wrote unknown phones to {UNKNOWN_PHONES_PATH}")


def cut_with_hold(
    video_path: Path,
    audio_path: Optional[Path],
    out_path: Path,
    start: float,
    end: float,
    hold_sec: float,
) -> None:
    video = Path(video_path).resolve()
    audio = Path(audio_path).resolve() if audio_path else None
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    speech_sec = max(end - start, 0.0)
    if speech_sec <= 0:
        raise ValueError("Non-positive speech window.")

    cmd = ["ffmpeg", "-y", "-i", str(video)]
    audio_input_label: Optional[str] = None
    if audio and audio.exists() and audio != video:
        cmd.extend(["-i", str(audio)])
        audio_input_label = "1:a"
    else:
        audio_input_label = "0:a"

    if audio_input_label == "0:a":
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video),
            ],
            capture_output=True,
            text=True,
        )
        if not probe.stdout.strip():
            audio_input_label = None

    vf = (
        f"[0:v]trim={start:.6f}:{end:.6f},setpts=PTS-STARTPTS[v0];"
        f"[v0]tpad=stop_mode=clone:stop_duration={hold_sec:.6f}[v1]"
    )

    if audio_input_label == "1:a":
        af = (
            f"[1:a]atrim={start:.6f}:{end:.6f},asetpts=PTS-STARTPTS[a0];"
            f"aevalsrc=0:d={hold_sec:.6f}[sil];"
            f"[a0][sil]concat=n=2:v=0:a=1[a1]"
        )
    elif audio_input_label == "0:a":
        af = (
            f"[0:a]atrim={start:.6f}:{end:.6f},asetpts=PTS-STARTPTS[a0];"
            f"aevalsrc=0:d={hold_sec:.6f}[sil];"
            f"[a0][sil]concat=n=2:v=0:a=1[a1]"
        )
    else:
        af = (
            f"anullsrc=r=16000:cl=mono,atrim=0:{speech_sec:.6f},asetpts=PTS-STARTPTS[a0];"
            f"aevalsrc=0:d={hold_sec:.6f}[sil];"
            f"[a0][sil]concat=n=2:v=0:a=1[a1]"
        )

    cmd.extend(
        [
            "-filter_complex",
            vf + ";" + af,
            "-map",
            "[v1]",
            "-map",
            "[a1]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            str(out),
        ]
    )

    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except subprocess.CalledProcessError as exc:
        print(f"[ERROR] ffmpeg failed for {out}:\n{exc.stderr.decode('utf-8', 'ignore')}")
        raise

    probe_cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(out),
    ]
    result = subprocess.run(probe_cmd, check=True, capture_output=True, text=True)
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        print(f"[ERROR] Could not parse duration for {out}")
        return

    target = speech_sec + hold_sec
    tolerance = 1.0 / 30.0
    if abs(duration - target) > tolerance:
        print(
            f"[ERROR] Duration mismatch for {out.name}: expected {target:.3f}s, "
            f"got {duration:.3f}s"
        )
    else:
        print(f"[INFO] {out.name}: {duration:.3f}s")


def _cut_job(job: dict) -> str:
    video = Path(job["video"])
    audio = Path(job["audio"]).resolve() if job.get("audio") else None
    cut_with_hold(video, audio, Path(job["out"]), job["start"], job["end"], job["hold_sec"])
    return job["out"]


def execute_cuts(jobs: List[dict], workers: int) -> None:
    if not jobs:
        return

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_cut_job, job) for job in jobs]
            for _ in tqdm(as_completed(futures), total=len(jobs), desc="Cutting"):
                _.result()
    else:
        for job in tqdm(jobs, desc="Cutting"):
            _cut_job(job)


@click.command()
@click.option("--clips-per-class", default=10, show_default=True, type=int)
@click.option("--speech-sec", default=2.0, show_default=True, type=float)
@click.option("--hold-sec", default=1.5, show_default=True, type=float)
@click.option("--center-margin", default=0.2, show_default=True, type=float)
@click.option("--conditions", default="p", show_default=True, type=str)
@click.option("--dry-run", is_flag=True, help="Plan candidates without cutting or writing manifest.")
@click.option("--workers", default=1, show_default=True, type=int)
def main(clips_per_class, speech_sec, hold_sec, center_margin, conditions, dry_run, workers):
    try:
        phone_to_class, class_order = load_map(BASE / "config" / "viseme_map.yaml")
    except ValueError as exc:
        raise click.ClickException(str(exc))

    ensure_report_paths()

    inv_files = sorted(IDX.glob("s*.json"))
    condition_set = {c.strip() for c in conditions.split(",") if c.strip()}
    if not condition_set:
        raise click.ClickException("No valid conditions specified.")

    buckets, unknowns, missing_tiers = collect_candidates(
        inv_files,
        phone_to_class,
        speech_sec=speech_sec,
        center_margin=center_margin,
        allowed_conditions=condition_set,
    )

    write_missing_tiers(missing_tiers)
    write_unknown_phones(unknowns)

    candidate_rows: List[dict] = []
    summary: List[Tuple[str, int, int]] = []

    selections: Dict[str, List[dict]] = {}

    for viseme in class_order:
        cands = buckets.get(viseme, [])
        random.shuffle(cands)
        candidate_rows.append(
            {
                "viseme": viseme,
                "count": len(cands),
                "unique_phones": ";".join(sorted({c["phone"] for c in cands})),
                "speakers": ";".join(sorted({c["speaker"] for c in cands})),
            }
        )
        print(f"[INFO] {viseme}: {len(cands)} candidates")
        picks = cands[:clips_per_class]
        selections[viseme] = picks
        if len(picks) < clips_per_class:
            print(f"[WARN] {viseme}: only {len(picks)} candidates available (wanted {clips_per_class})")
        summary.append((viseme, len(picks), max(0, clips_per_class - len(picks))))

    write_candidate_counts(candidate_rows)

    jobs: List[dict] = []
    manifest_rows: List[dict] = []
    viseme_index = {name: idx + 1 for idx, name in enumerate(class_order)}

    for viseme, picks in selections.items():
        for idx, cand in enumerate(picks, 1):
            out_dir = PROC / viseme
            viseme_id = viseme_index.get(viseme, 0)
            token_sentence = decode_token(cand["utt"])
            if token_sentence:
                token_key = "".join(ch for ch in token_sentence.title() if ch.isalnum())
            else:
                token_key = cand["utt"]
            file_name = f"viseme_{viseme_id:02d}_{cand['phone']}_{token_key}_{idx:02d}.mp4"
            out_path = out_dir / file_name
            manifest_rows.append(
                {
                    "viseme": viseme,
                    "phone": cand["phone"],
                    "raw_phone": cand["raw_phone"],
                    "speaker": cand["speaker"],
                    "condition": cand["cond"],
                    "stem": cand["clip_stem"],
                    "center_s": round(cand["center"], 3),
                    "speech_sec": speech_sec,
                    "hold_sec": hold_sec,
                    "src_video": cand["video"],
                    "src_audio": cand.get("audio"),
                    "textgrid": cand["textgrid"],
                    "token_sentence": token_sentence,
                    "token_key": token_key,
                    "viseme_id": viseme_id,
                    "out": str(out_path),
                }
            )

            jobs.append(
                {
                    "video": cand["video"],
                    "audio": cand.get("audio"),
                    "out": str(out_path),
                    "start": cand["window_start"],
                    "end": cand["window_end"],
                    "hold_sec": hold_sec,
                }
            )

    if dry_run:
        print("[INFO] Dry run complete; skipping cuts and manifest generation.")
    else:
        execute_cuts(jobs, workers=max(1, workers))
        df = pd.DataFrame(manifest_rows)
        df.to_csv(MANIFEST, index=False)
        print(f"Wrote manifest with {len(df)} rows to {MANIFEST}")

    print("\nSummary (viseme: [wanted, have, shortfall]):")
    for viseme, have, shortfall in summary:
        print(f"  {viseme}: [{clips_per_class}, {have}, {shortfall}]")


if __name__ == "__main__":
    main()
