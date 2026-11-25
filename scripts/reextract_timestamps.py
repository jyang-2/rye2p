"""Re-extract legacy timestamps for the sweep worklist (2026-11).

For every ``status == ready`` row of
``audits/2026-11-24-timestamps-sweep/reextraction_worklist.csv``, runs the
unified step-2 extraction (strict counts + pairing fingerprints) on the raw
ThorSync h5 + Experiment.xml and writes

    <PROC>/<date>/<fly>/<movie>/timestamps_reextracted.npy

**`timestamps.npy` / `timestamps0.npy` are never touched** — the only file
this script writes (or, on re-runs, replaces) is its own
``timestamps_reextracted.npy``. Olf pulses outside scope pulses are dropped
(same as the final-file contract) and a ``provenance`` dict records where
each file came from. Raw-data roots stay read-only (pathguard).

Results (incl. per-movie failures — a strict-validation failure writes
nothing) land in ``reextraction_results.csv`` next to the worklist.

Run with the conda env that has the scientific stack:

    /home/remy/miniconda3/envs/twoppp311/bin/python scripts/reextract_timestamps.py [--limit N] [--only DATE/FLY/MOVIE]
"""
from __future__ import annotations

import argparse
import csv
import datetime
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rye2p.pathguard import guard_write_dir  # noqa: E402
from rye2p.thorsync.timestamps import (  # noqa: E402
    extract_timestamps_from_files, load_timestamps)
from rye2p import fix_frame_times  # noqa: E402

AUDIT_DIR = REPO / "audits" / "2026-11-24-timestamps-sweep"
PROC_DIR = Path("/local/matrix/Remy-Data/projects/odor_space_collab/processed_data")
RAW_DIR = Path("/local/tensor-archive/Remy/odor_space_collab/raw_data")
OUT_NAME = "timestamps_reextracted.npy"


def repo_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def old_file_deltas(movie_dir: Path, new: dict) -> dict:
    """First-stack delta vs the legacy file (expected ≈ +1 volume period for
    legacy-shifted files, ≈ +1 raw frame for hand-rescued ones)."""
    old_file = movie_dir / "timestamps.npy"
    if not old_file.is_file():
        return {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            old = load_timestamps(old_file)
        return {
            "n_stack_old": int(np.size(old.get("stack_times", []))),
            "first_stack_delta_old_minus_new_s": round(
                    float(np.asarray(old["stack_times"]).flat[0]
                          - new["stack_times"][0]), 6),
        }
    except Exception as e:
        return {"old_file_error": str(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None,
                    help="process only the first N ready rows (pilot)")
    ap.add_argument("--only", default=None,
                    help="process a single movie, as DATE/FLY/MOVIE")
    ap.add_argument("--microscope", default="upstairs-2p",
                    help="line-map rig name (fuzzy fallback covers drift)")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(AUDIT_DIR / "reextraction_worklist.csv"))
            if r["status"] == "ready"]
    if args.only:
        date, fly, movie = args.only.split("/")
        rows = [r for r in rows
                if (r["date"], r["fly"], r["movie"]) == (date, fly, movie)]
    if args.limit:
        rows = rows[:args.limit]

    commit = repo_commit()
    results = []
    n_ok = 0
    for i, r in enumerate(rows, 1):
        key = f"{r['date']}/{r['fly']}/{r['movie']}"
        movie_dir = PROC_DIR / r["date"] / r["fly"] / r["movie"]
        raw_dir = RAW_DIR / r["date"] / r["fly"]
        h5 = next(iter(sorted((raw_dir / r["thorsync"]).glob("Episode*.h5"))), None)
        xml = raw_dir / r["movie"] / "Experiment.xml"
        result = dict(date=r["date"], fly=r["fly"], movie=r["movie"],
                      thorsync=r["thorsync"], convention_was=r["convention"])
        print(f"[{i}/{len(rows)}] {key} <- {r['thorsync']}", flush=True)
        try:
            if h5 is None:
                raise FileNotFoundError(f"no Episode*.h5 in {raw_dir / r['thorsync']}")
            if not xml.is_file():
                raise FileNotFoundError(xml)
            guard_write_dir(movie_dir, what="re-extracted timestamps")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                ts = extract_timestamps_from_files(
                        h5, xml, microscope=args.microscope, strict=True)
                ts = fix_frame_times.fix_olf_times(ts)
            ts["provenance"] = dict(
                    source_h5=str(h5), experiment_xml=str(xml),
                    thorsync=r["thorsync"],
                    pairing_evidence="audits/2026-11-24-timestamps-sweep/pairing_audit.csv",
                    extracted=datetime.datetime.now().isoformat(timespec="seconds"),
                    rye2p_commit=commit,
                    tool="scripts/reextract_timestamps.py")
            out = movie_dir / OUT_NAME
            np.save(out, ts)
            n_ok += 1
            result.update(
                    status="ok", out=str(out),
                    n_stack_new=int(ts["stack_times"].size),
                    n_frame_new=int(ts["frame_times"].size),
                    first_stack_s=round(float(ts["stack_times"][0]), 6),
                    warnings="; ".join(sorted({str(w.message)[:80]
                                               for w in caught})) or None,
                    **old_file_deltas(movie_dir, ts))
            print(f"    ok: {result['n_stack_new']} stacks, "
                  f"old-new first-stack delta "
                  f"{result.get('first_stack_delta_old_minus_new_s')}s", flush=True)
        except Exception as e:
            result.update(status=f"FAILED: {type(e).__name__}", error=str(e)[:300])
            print(f"    FAILED: {e}", flush=True)
        results.append(result)

    keys = []
    for r in results:
        keys += [k for k in r if k not in keys]
    out_csv = AUDIT_DIR / "reextraction_results.csv"
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        if f.tell() == 0:
            w.writeheader()
        w.writerows(results)
    print(f"\n{n_ok}/{len(rows)} ok; results appended to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
