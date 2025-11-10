import zipfile, re, json, shutil
from pathlib import Path
import click
from tqdm import tqdm

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "data" / "raw"
WORK = BASE / "data" / "work"
IDX  = BASE / "data" / "index"
(WORK).mkdir(parents=True, exist_ok=True)
(IDX).mkdir(parents=True, exist_ok=True)

# We expect per-talker zips dropped into data/raw/s2 and data/raw/s6.
# Typical contents:
#  - audio: *.wav
#  - front video: *.mov (frontal)
#  - alignment: per-utterance TextGrid files (phones/words)
# Filenames follow SPKR_COND_UTTERANCE.ext (e.g., s8_p_sbbi9p.wav)

@click.command()
@click.option(
    "--talkers",
    default=None,
    help="Comma-separated list of talkers (e.g., 's2,s3'). Defaults to all subdirectories in data/raw/.",
)
def main(talkers):
    if talkers:
        talker_list = [t.strip() for t in talkers.split(",") if t.strip()]
    else:
        talker_list = sorted(p.name for p in RAW.iterdir() if p.is_dir())

    if not talker_list:
        raise SystemExit(f"No talker directories found under {RAW}.")

    for t in talker_list:
        folder = RAW / t
        if not folder.exists():
            print(f"[WARN] Missing folder {folder}; skipping.")
            continue
        zips = list(folder.glob("*.zip"))
        if not zips:
            print(f"[WARN] No zips found in {folder}; skipping.")
            continue

        out = WORK / t
        out.mkdir(parents=True, exist_ok=True)
        for z in zips:
            with zipfile.ZipFile(z, "r") as zf:
                zf.extractall(out)

        # Build a simple inventory of utterances with paths
        # We'll look for matching stems between front video and alignment
        vids = {p.stem: p for p in (out).rglob("*.mov")}
        # Some distributions might use .mp4; include them too
        vids.update({p.stem: p for p in (out).rglob("*.mp4")})
        tg   = {p.stem: p for p in (out).rglob("*.TextGrid")}
        tg.update({p.stem: p for p in (out).rglob("*.json")})
        wavs = {p.stem: p for p in (out).rglob("*.wav")}

        items = []
        for stem, vpath in vids.items():
            # Only take FRONT videos: the stem typically includes cond & utterance; side vs front may use different dirs.
            # If both side and front share stems, the directory name often indicates view; we assume only front zips were placed.
            apath = wavs.get(stem)
            tpath = tg.get(stem)
            if not apath:
                continue
            if tpath is None:
                # Default expected MFA output location relative to BASE.
                tpath = (BASE / "data" / "mfa_out" / f"{stem}.TextGrid")
            # parse bits
            # stem looks like 's6_p_pgag6a' (speaker s6, condition p/l, utterance code)
            m = re.match(r'^(s\d+)_(\w)_(\w+)$', stem)
            if not m:
                continue
            spkr, cond, utt = m.groups()
            items.append({
                "speaker": spkr, "cond": cond, "utt": utt,
                "video": str(vpath.relative_to(BASE)),
                "audio": str(apath.relative_to(BASE)),
                "textgrid": str(Path(tpath).resolve().relative_to(BASE))
            })

        inv_path = IDX / f"{t}.json"
        inv_path.write_text(json.dumps(items, indent=2))
        print(f"[{t}] indexed {len(items)} items -> {inv_path}")

if __name__ == "__main__":
    main()
