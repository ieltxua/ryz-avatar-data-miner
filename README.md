# Phase 0 — Lombard GRID → 10 clips per viseme (2.0s + 1.5s hold)

This pack helps you mine **two talkers** from the **Audio‑Visual Lombard GRID** corpus into a small, balanced viseme dataset.
- **Source:** University of Sheffield, CC‑BY 4.0 (commercial OK with attribution). Download page lists per‑talker zips and an **Alignment** bundle. See: https://spandh.dcs.shef.ac.uk/avlombard/  
- **Paper:** JASA 2018. The site states clearly it's under **Creative Commons Attribution 4.0**.

## What you’ll do (10–20 minutes total once files are downloaded)
1) **Download** for **talker s2 (M)** and **s6 (F)**:
   - `Audio` (s2, s6), `Front Video` (s2, s6), and **`Alignment`** (s2, s6).  
   On the Sheffield page, scroll to **“By talker”** and click **download** in the Alignment column for s2 and s6. *Do not* use talker s1 (discarded).

2) Put the zips here:
```
Phase0-LombardGRID/
  data/raw/s2/  <-- put s2_audio.zip, s2_front.zip, s2_alignment.zip
  data/raw/s6/  <-- put s6_audio.zip, s6_front.zip, s6_alignment.zip
```

3) Install deps and **extract + index**:
```bash
pip install -r requirements.txt
python scripts/extract_index.py
```

4) **Sample** exactly **10 clips per viseme** across both speakers (2.0s speech windows centered on phones, clipped to utterance duration, with a centrality check), then **cut MP4s** from **front** videos with a **1.5s freeze‑frame hold**:
```bash
python scripts/sample_and_cut.py --clips-per-class 10 --speech-sec 2.0 --hold-sec 1.5
```

5) Your dataset is in:
```
data/processed/{VISEME}/{speaker}_{utter}_{phone}_{idx}.mp4
data/manifest.csv
```

## Notes
- Uses **TextGrid** alignments per utterance from the Alignment zips. If an utterance lacks a phone tier, it is skipped.
- We **strip stress digits** (`AA1 -> AA`) and map ARPAbet phones to a **15-class viseme set** (see `config/viseme_map.yaml`).
- We prefer **plain (`_p_`)** condition for the first pass; you can enable Lombard tokens with `--include-lombard`.
- We ensure the **phone center** lies in the middle 60% of the sentence so we can place a full 2.0s window around it. Windows that would run off the edges are rejected.
- Cuts use **re-encode** + `tpad` to guarantee exact durations and a **1.5s** freeze tail with matching silence.

## Attribution
When you ship anything trained on this, include an acknowledgment like:
> “We used the Audio‑Visual Lombard GRID Speech corpus (Alghamdi et al., 2018), CC‑BY 4.0, University of Sheffield.”

