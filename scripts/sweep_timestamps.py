"""Read-only audit of legacy timestamps.npy files + ThorSync pairing (2026-11).

Phase A of the legacy-timestamps sweep (see WORKLOG 2026-11-24):

1. **Processed-data audit** — walk ``<PROC>/<date>/<fly>/<movie>/``, classify
   every ``timestamps.npy`` by its internal stack-time signature
   (first-plane / legacy-shifted / hand-rescued — see docs/known-issues.md
   #2, #22, #24) and its counts vs the acquisition settings.
2. **Pairing audit** — rebuild ThorImage <-> ThorSync pairing from acquisition
   times (Experiment.xml date + duration vs each episode's [mtime - duration,
   mtime] window) plus a cheap content fingerprint (the counter's final value,
   a partial h5 read), and diff the result against the manifest
   (``flat_linked_thor_acquisitions.json``). The manifest is a claim to
   verify, not ground truth.

Writes CSVs + a markdown report to ``audits/<stamp>-timestamps-sweep/`` in
the repo. **Reads only** — never writes under the data roots.

Run with the conda env that has the scientific stack:

    /home/remy/miniconda3/envs/twoppp311/bin/python scripts/sweep_timestamps.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from rye2p.thorimage.settings import FunctionalImagingSettings  # noqa: E402
from rye2p.thorsync.lines import sample_rate_from_xml  # noqa: E402

PRJ_DIR = Path("/local/matrix/Remy-Data/projects/odor_space_collab")
PROC_DIR = PRJ_DIR / "processed_data"
RAW_DIR = Path("/local/tensor-archive/Remy/odor_space_collab/raw_data")
MANIFEST = PRJ_DIR / "manifestos" / "flat_linked_thor_acquisitions.json"

ATOL = 1e-9  # timestamps are k/fs floats; signature matches are exact-ish


def _natural_key(name: str):
    import re
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


# --------------------------------------------------------------- settings

def load_settings(movie_dir: Path, raw_movie_dir: Path | None):
    """FunctionalImagingSettings from the processed copy, yaml, or raw xml."""
    xml = movie_dir / "Experiment.xml"
    if xml.is_file():
        return FunctionalImagingSettings.from_xml(xml), "proc_xml"
    yml = movie_dir / "thorimage_settings.yaml"
    if yml.is_file():
        return FunctionalImagingSettings.from_yaml(yml), "yaml"
    if raw_movie_dir is not None and (raw_movie_dir / "Experiment.xml").is_file():
        return (FunctionalImagingSettings.from_xml(raw_movie_dir / "Experiment.xml"),
                "raw_xml")
    return None, "missing"


# ------------------------------------------------- stack-time signatures

def classify_file(ts: dict, s: FunctionalImagingSettings) -> dict:
    """Classify one timestamps dict against its settings.

    Works by membership: every convention derives ``stack_times`` by striding
    the extraction's increment times, so each stack time should literally BE
    an entry of ``frame_times``. The index of the first match (phase: 0 =
    first-plane, spf-1 = legacy-shifted) and the stride between matches
    (spf, or the wrong decimation of known issue #1) identify the producer —
    robust to multi-pulse files with partial volumes, where naive global
    striding misaligns.
    """
    frame_times = np.asarray(ts.get("frame_times", []))
    stack_times = np.asarray(ts.get("stack_times", []))
    spf = s.steps_per_frame

    out = dict(
        n_frame_times=frame_times.size,
        n_stack_times=stack_times.size,
        stack_count_ok=stack_times.size == s.n_timepoints,
        frame_count_ok=(frame_times.size == s.n_timepoints * spf
                        if s.fast_z else None),
    )

    if frame_times.size == 0 or stack_times.size == 0:
        out["convention"] = "empty arrays"
        return out

    idx = np.searchsorted(frame_times, stack_times)
    idx_clipped = np.minimum(idx, frame_times.size - 1)
    member = np.abs(frame_times[idx_clipped] - stack_times) < ATOL
    member_frac = float(member.mean())
    out["member_frac"] = round(member_frac, 3)

    if member_frac < 0.9:
        out["convention"] = (f"unrecognized (only {member_frac:.0%} of "
                             f"stack_times appear in frame_times)")
        return out

    midx = idx_clipped[member]
    stride = int(np.median(np.diff(midx))) if midx.size > 1 else spf
    phase = int(midx[0]) if member[0] else -1
    all_but_last = bool(member[:-1].all() and not member[-1])
    out["phase"] = phase
    out["stride"] = stride

    if stride == spf and phase == 0 and member.all():
        out["convention"] = "first_plane (ok)"
    elif stride == spf and phase == spf - 1 and member.all():
        out["convention"] = "legacy_shifted (#22: one volume late)"
    elif stride == spf and phase == 0 and all_but_last:
        out["convention"] = ("hand_rescued (#24: synthetic final entry"
                             + ("" if not s.fast_z else ", unexpected for fast-z")
                             + ")")
    elif stride != spf and phase in (0, stride - 1) and (member.all() or all_but_last):
        out["convention"] = (f"wrong_decimation (stride {stride} vs "
                             f"steps_per_frame {spf} — #1/#24"
                             + (", +synthetic tail" if all_but_last else "") + ")")
    else:
        out["convention"] = (f"unrecognized (phase={phase}, stride={stride}, "
                             f"member={member_frac:.0%})")
    return out


# ------------------------------------------------------ processed walk

def audit_processed(manifest_keys: set) -> list[dict]:
    rows = []
    for date_dir in sorted(p for p in PROC_DIR.iterdir() if p.is_dir()):
        for fly_dir in sorted(p for p in date_dir.iterdir() if p.is_dir()):
            if not fly_dir.name.isdigit():
                continue
            for movie_dir in sorted(p for p in fly_dir.iterdir() if p.is_dir()):
                ts_file = movie_dir / "timestamps.npy"
                if not ts_file.is_file():
                    continue
                row = dict(date=date_dir.name, fly=fly_dir.name,
                           movie=movie_dir.name,
                           derived=("_tsub" in movie_dir.name
                                    or "dsub" in movie_dir.name),
                           in_manifest=(date_dir.name, fly_dir.name,
                                        movie_dir.name) in manifest_keys)
                raw_movie = RAW_DIR / date_dir.name / fly_dir.name / movie_dir.name
                settings, src = load_settings(
                        movie_dir, raw_movie if raw_movie.is_dir() else None)
                row["settings_source"] = src
                if settings is None:
                    row["convention"] = "no settings"
                    rows.append(row)
                    continue
                row.update(fast_z=settings.fast_z,
                           steps_per_frame=settings.steps_per_frame,
                           n_timepoints_xml=settings.n_timepoints)
                try:
                    ts = np.load(ts_file, allow_pickle=True).item()
                    row.update(classify_file(ts, settings))
                except Exception as e:  # unreadable file is a finding, not a crash
                    row["convention"] = f"load error: {e}"
                rows.append(row)
    return rows


# ------------------------------------------------------- pairing audit

def thorimage_info(movie_dir: Path) -> dict | None:
    xml = movie_dir / "Experiment.xml"
    if not xml.is_file():
        return None
    try:
        root = ET.parse(xml).getroot()
    except ET.ParseError:
        return None
    g = lambda tag: (root.find(tag).attrib if root.find(tag) is not None else {})
    date = g("Date")
    start = None
    if date.get("uTime"):  # unix time - most robust across software versions
        start = datetime.fromtimestamp(int(float(date["uTime"])))
    elif date.get("date"):  # e.g. '04/11/2023 15:04:21', sometimes date-only
        for fmt in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y"):
            try:
                start = datetime.strptime(date["date"], fmt)
                break
            except ValueError:
                pass
    cm = g("CaptureMode").get("mode")  # '1' = streaming; '0' = z-stack/anat
    try:
        s = FunctionalImagingSettings.from_xml(xml)
        duration = s.n_timepoints * s.steps_per_frame / s.raw_frame_rate
        expected_raw_frames = s.n_timepoints * s.steps_per_frame
    except Exception:
        duration, expected_raw_frames = None, None
    return dict(name=movie_dir.name, start=start, duration_s=duration,
                expected_raw_frames=expected_raw_frames,
                streaming=(cm == "1"))


def thorsync_info(sync_dir: Path) -> dict | None:
    import h5py

    h5 = next(iter(sorted(sync_dir.glob("Episode*.h5"))), None)
    if h5 is None:
        return None
    stat = h5.stat()
    sync_xml = sync_dir / "ThorRealTimeDataSettings.xml"
    fs = sample_rate_from_xml(sync_xml) if sync_xml.is_file() else 30000.0
    try:
        with h5py.File(h5, "r") as f:
            counter = f.get("CI/FrameCounter") or f.get("CI/Frame Counter")
            n_samples = counter.shape[0] if counter is not None else 0
            # the counter is nondecreasing: its last value is its max
            # (partial read - never load the full line here)
            counter_max = int(counter[-1].squeeze()) if n_samples else -1
    except Exception as e:
        warnings.warn(f"could not read {h5}: {e}")
        return None
    duration = n_samples / fs
    end = datetime.fromtimestamp(stat.st_mtime)
    return dict(name=sync_dir.name, start=end - timedelta(seconds=duration),
                end=end, duration_s=duration, counter_max=counter_max)


def audit_pairing(manifest_pairs: dict) -> list[dict]:
    rows = []
    for date_dir in sorted(p for p in RAW_DIR.iterdir() if p.is_dir()):
        for fly_dir in sorted(p for p in date_dir.iterdir() if p.is_dir()):
            if not fly_dir.name.isdigit():
                continue
            images, syncs = [], []
            for d in sorted(p for p in fly_dir.iterdir() if p.is_dir()):
                if (d / "Experiment.xml").is_file():
                    info = thorimage_info(d)
                    if info:
                        images.append(info)
                elif next(iter(d.glob("Episode*.h5")), None):
                    info = thorsync_info(d)
                    if info:
                        syncs.append(info)
            pad = timedelta(seconds=120)  # uTime is 1 s resolution; allow skew
            syncs.sort(key=lambda s: _natural_key(s["name"]))
            streaming = [img for img in images if img["streaming"]]

            # per-image candidate sets
            for img in streaming:
                exp = img["expected_raw_frames"]
                # content match: counter_max slightly overruns expected frames
                # (0 .. spf+slack, same rule as validate_pairing)
                img["fp"] = [s["name"] for s in syncs
                             if exp and 0 <= s["counter_max"] - exp <= 40]
                # time match: ThorImage start inside the padded episode window
                # (many episode mtimes were clobbered by a later re-write;
                # they only preserve ORDER - hence the order pass below)
                img["time"] = [s["name"] for s in syncs
                               if img["start"] and s["start"] is not None
                               and s["start"] - pad <= img["start"] <= s["end"] + pad]

            # order pass: episode numbering and ThorImage uTime are both
            # chronological, so assign fp-compatible pairs order-preservingly
            # (disambiguates repeated identical protocols). Only trusted when
            # every fp-bearing image has a start time and the counts balance.
            fp_imgs = sorted((i for i in streaming if i["fp"]),
                             key=lambda i: (i["start"] is None, i["start"]))
            fp_episodes = sorted({n for i in fp_imgs for n in i["fp"]},
                                 key=_natural_key)
            order = {}
            if fp_imgs and all(i["start"] for i in fp_imgs) \
                    and len(fp_imgs) == len(fp_episodes):
                j = 0
                for img in fp_imgs:
                    while j < len(fp_episodes) and fp_episodes[j] not in img["fp"]:
                        j += 1
                    if j >= len(fp_episodes):
                        order = {}
                        break
                    order[img["name"]] = fp_episodes[j]
                    j += 1

            for img in streaming:
                row = dict(date=date_dir.name, fly=fly_dir.name,
                           thorimage=img["name"],
                           manifest_thorsync=manifest_pairs.get(
                                   (date_dir.name, fly_dir.name, img["name"])))
                fp_hits, time_hits = img["fp"], img["time"]
                row["time_match"] = ",".join(time_hits) or None
                row["fingerprint_match"] = ",".join(fp_hits) or None
                # unique fingerprint > order assignment > time-narrowed fp
                if len(fp_hits) == 1:
                    best, source = fp_hits[0], "fp"
                elif img["name"] in order:
                    best, source = order[img["name"]], "order"
                else:
                    both = [n for n in fp_hits if n in time_hits]
                    best, source = (both[0], "time+fp") if len(both) == 1 else (None, None)
                if best and source == "fp" and img["name"] in order \
                        and order[img["name"]] != best:
                    best, source = None, None  # order pass contradicts fp: distrust
                row["best_pairing"] = best
                row["pairing_source"] = source
                m = row["manifest_thorsync"]
                row["verdict"] = (
                    "no_thorsync_in_folder" if not syncs else
                    f"agrees ({source})" if best and m == best else
                    f"manifest_missing ({source})" if best and m is None else
                    f"DISAGREES ({source})" if best and m and m != best else
                    "time_only (frame counts match no episode!)"
                    if not fp_hits and len(time_hits) == 1 else
                    "ambiguous" if (time_hits or fp_hits) else
                    "unmatched")
                rows.append(row)
            for img in images:
                if not img["streaming"]:
                    rows.append(dict(date=date_dir.name, fly=fly_dir.name,
                                     thorimage=img["name"],
                                     manifest_thorsync=manifest_pairs.get(
                                             (date_dir.name, fly_dir.name,
                                              img["name"])),
                                     verdict="anatomy/zstack (no pairing expected)"))
    return rows


# ------------------------------------------------ stimulus-log cross-check

def parse_stimulus_log(path: Path) -> list[dict]:
    """Parse one human-written ``stimulus_info_<date>.yaml`` acquisition log.

    Line-based and forgiving on purpose — these logs were never machine-read:
    fly boundaries exist only as ``# fly N`` comments, indentation varies,
    and some entries carry a shifted-fields typo
    (``- acquisition: <movie>`` / ``ThorImage: SyncData00N`` / empty
    ``ThorSync:``), which is repaired here.

    Returns one dict per acquisition entry: fly, thorimage, thorsync, line.
    """
    import re

    entries = []
    fly = None
    block = None

    def close(block):
        if block is None:
            return
        ti, ts, scalar = block["ti"], block["ts"], block["scalar"]
        if scalar and ti and re.match(r"SyncData", ti) and not ts:
            ti, ts = scalar, ti  # shifted-fields typo
        elif scalar and not ti:
            ti = scalar
        if ti:
            entries.append(dict(fly=block["fly"], thorimage=ti, thorsync=ts,
                                line=block["line"],
                                notes=" ".join(block["notes"]).strip()))

    notes_mode = False
    for i, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        m = re.match(r"\s*#\s*fly\s*0*(\d+)", raw, re.IGNORECASE)
        if m:
            fly = m.group(1)
            notes_mode = False
            continue
        m = re.match(r"\s*-\s*acquisition:\s*(\S.*)?$", raw)
        if m:
            close(block)
            scalar = (m.group(1) or "").split("#")[0].strip() or None
            block = dict(fly=fly, scalar=scalar, ti=None, ts=None, line=i,
                         notes=[])
            notes_mode = False
            continue
        if raw.startswith("---") or re.match(r"\s*#", raw):
            notes_mode = False
            continue
        if block is not None:
            m = re.match(r"\s*(ThorImage|ThorSync):\s*(.*)$", raw)
            if m:
                notes_mode = False
                val = m.group(2).split("#")[0].strip().rstrip(",")
                if m.group(1) == "ThorImage":
                    # honor recorded renames; drop other parentheticals
                    ren = re.search(r"\(renamed to (\w+)\)", val)
                    val = ren.group(1) if ren else re.sub(r"\s*\(.*\)\s*$", "", val)
                if val.lower() in ("", "null", "none", "~"):
                    val = None
                block["ti" if m.group(1) == "ThorImage" else "ts"] = val
                continue
            if re.match(r"\s*notes:\s*>?\s*(.*)$", raw):
                notes_mode = True
                first = re.match(r"\s*notes:\s*>?\s*(.*)$", raw).group(1).strip()
                if first:
                    block["notes"].append(first)
                continue
            if re.match(r"\s*\w[\w\s]*:", raw):  # another block key ends notes
                notes_mode = False
                continue
            if notes_mode and raw.strip():
                block["notes"].append(raw.strip())
    close(block)
    return entries


def _sync_key(name):
    """Digit groups of an episode name — 'SyncData001_0001' == 'SyncData001_001'."""
    import re
    return tuple(int(g) for g in re.findall(r"\d+", name or "")) or None


def audit_stimulus_logs(pair_rows: list[dict]) -> list[dict]:
    """Diff the human acquisition logs against the re-derived pairings.

    Episode names compare by digit groups (zero-padding and stray trailing
    characters in the hand-written log are cosmetic); a log entry listing
    several candidates ('SyncData001 (or SyncData002?)') agrees if the audit
    pairing is among them.
    """
    import re

    audit = {(r["date"], r["fly"], r["thorimage"]): r for r in pair_rows}
    rows = []
    for log in sorted(RAW_DIR.glob("*/stimulus_info_*.yaml")):
        date = log.parent.name
        for e in parse_stimulus_log(log):
            if e["thorsync"] is None:
                continue  # anatomy / no-sync entries aren't pairing claims
            key = (date, e["fly"] or "?", e["thorimage"])
            row = dict(date=date, fly=e["fly"], thorimage=e["thorimage"],
                       log_thorsync=e["thorsync"], log_line=e["line"])
            tokens = re.findall(r"SyncData\w*", e["thorsync"]) or [e["thorsync"]]
            hit = audit.get(key)
            if hit is None:
                # underscore-insensitive fallback for hand-written names
                squash = lambda s: s.replace("_", "").lower()
                matches = [v for (d, f, ti), v in audit.items()
                           if d == date and f == (e["fly"] or "?")
                           and squash(ti) == squash(e["thorimage"])]
                if len(matches) == 1:
                    hit = matches[0]
            if hit is None:
                row["audit_pairing"] = None
                row["pairing_source"] = None
                row["verdict"] = "log_names_unknown_movie (typo/rename?)"
            else:
                best = hit.get("best_pairing")
                row["audit_pairing"] = best
                row["pairing_source"] = hit.get("pairing_source")
                if not best:
                    row["verdict"] = "log_claim_unverified (audit has no pairing)"
                elif _sync_key(tokens[0]) == _sync_key(best):
                    row["verdict"] = ("agrees" if tokens[0] == best
                                      else "agrees (log name cosmetic)")
                elif any(_sync_key(t) == _sync_key(best) for t in tokens):
                    row["verdict"] = "agrees (log was unsure; audit resolves)"
                else:
                    row["verdict"] = f"LOG_DISAGREES (audit evidence: {row['pairing_source']})"
            rows.append(row)
    # duplicate claims for one movie (e.g. two runs logged under one name)
    seen = {}
    for r in rows:
        k = (r["date"], r["fly"], r["thorimage"])
        if k in seen:
            seen[k]["verdict"] += " +duplicate_log_entry"
            r["verdict"] += " +duplicate_log_entry"
        seen[k] = r
    return rows


# -------------------------------------------------------------- report

def write_csv(path: Path, rows: list[dict]):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="output dir (default: audits/<stamp>-timestamps-sweep)")
    ap.add_argument("--skip-pairing", action="store_true")
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%d")
    out = Path(args.out) if args.out else REPO / "audits" / f"{stamp}-timestamps-sweep"
    out.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text())
    manifest_keys = {(m["date_imaged"], str(m["fly_num"]), m["thorimage"])
                     for m in manifest}
    manifest_pairs = {(m["date_imaged"], str(m["fly_num"]), m["thorimage"]):
                      m["thorsync"] for m in manifest}

    print("auditing processed_data ...", flush=True)
    proc_rows = audit_processed(manifest_keys)
    write_csv(out / "processed_timestamps_audit.csv", proc_rows)
    print(f"  {len(proc_rows)} timestamps.npy files audited", flush=True)

    pair_rows = []
    log_rows = []
    if not args.skip_pairing:
        print("auditing raw_data pairing ...", flush=True)
        pair_rows = audit_pairing(manifest_pairs)
        write_csv(out / "pairing_audit.csv", pair_rows)
        print(f"  {len(pair_rows)} ThorImage acquisitions checked", flush=True)
        print("cross-checking stimulus_info logs ...", flush=True)
        log_rows = audit_stimulus_logs(pair_rows)
        write_csv(out / "stimulus_log_audit.csv", log_rows)
        print(f"  {len(log_rows)} logged pairing claims checked", flush=True)

    # ---- never-processed streaming acquisitions, annotated with log notes
    never_rows = []
    if pair_rows:
        squash = lambda s: (s or "").replace("_", "").lower()
        log_map = {}
        for log in sorted(RAW_DIR.glob("*/stimulus_info_*.yaml")):
            for e in parse_stimulus_log(log):
                log_map[(log.parent.name, e["fly"], squash(e["thorimage"]))] = e
        proc_all_keys = {(r["date"], r["fly"], r["movie"]) for r in proc_rows}
        for r in pair_rows:
            if r["verdict"].startswith(("anatomy", "no_thorsync")):
                continue
            if (r["date"], r["fly"], r["thorimage"]) in proc_all_keys:
                continue
            e = log_map.get((r["date"], r["fly"], squash(r["thorimage"])))
            never_rows.append(dict(
                    date=r["date"], fly=r["fly"], thorimage=r["thorimage"],
                    pairing=r.get("best_pairing"), verdict=r["verdict"],
                    log_thorsync=(e or {}).get("thorsync"),
                    log_notes=(e or {}).get("notes") or "(no log entry found)"))
        write_csv(out / "never_processed.csv", never_rows)

    # ---- re-extraction worklist: broken files x verified pairing
    pairing_best = {(r["date"], r["fly"], r["thorimage"]): r.get("best_pairing")
                    for r in pair_rows}
    needs_fix = ("legacy_shifted", "hand_rescued", "wrong_decimation",
                 "unrecognized", "empty")
    worklist = []
    for r in proc_rows:
        if r["derived"] or not str(r.get("convention", "")).startswith(needs_fix):
            continue
        key = (r["date"], r["fly"], r["movie"])
        thorsync = pairing_best.get(key)
        raw_candidate = None
        if not thorsync:
            # processed folders like megamat1_redo / megamat1_calyx_neu are
            # re-processings of a raw movie whose name is a prefix - suggest
            # it, but keep the row out of "ready" (human confirms the mapping)
            candidates = [(img, sync) for (d, f, img), sync in pairing_best.items()
                          if d == r["date"] and f == r["fly"] and sync
                          and r["movie"].startswith(img)]
            if candidates:
                img, sync = max(candidates, key=lambda c: len(c[0]))
                raw_candidate = f"{img} -> {sync}"
        worklist.append(dict(
                date=r["date"], fly=r["fly"], movie=r["movie"],
                convention=r["convention"], thorsync=thorsync,
                in_manifest=r["in_manifest"], raw_candidate=raw_candidate,
                status="ready" if thorsync else
                       f"needs-confirm (copy of {raw_candidate}?)"
                       if raw_candidate else "BLOCKED (no verified pairing)"))
    write_csv(out / "reextraction_worklist.csv", worklist)

    # ---- summary
    def count(rows, key):
        vals = {}
        for r in rows:
            vals[r.get(key)] = vals.get(r.get(key), 0) + 1
        return dict(sorted(vals.items(), key=lambda kv: -kv[1]))

    primary = [r for r in proc_rows if not r["derived"]]
    lines = [
        f"# Legacy timestamps sweep — {stamp}",
        "",
        "> **Start with [FINDINGS.md](FINDINGS.md)** — the hand-written",
        "> narrative. This file is regenerated tallies.",
        "",
        f"Read-only audit. processed_data: `{PROC_DIR}`; raw_data: `{RAW_DIR}`;",
        f"manifest: `{MANIFEST.name}` ({len(manifest)} entries).",
        "",
        f"## timestamps.npy classification ({len(primary)} primary movies, "
        f"{len(proc_rows) - len(primary)} _tsub derivatives)",
        "",
    ]
    for k, v in count(primary, "convention").items():
        lines.append(f"- **{v}** × {k}")
    lines += ["", "### Count checks (primary movies)", ""]
    lines.append(f"- stack_count_ok: {count(primary, 'stack_count_ok')}")
    lines.append(f"- in_manifest: {count(primary, 'in_manifest')}")
    if pair_rows:
        lines += ["", f"## Pairing audit ({len(pair_rows)} raw acquisitions)", ""]
        for k, v in count(pair_rows, "verdict").items():
            lines.append(f"- **{v}** × {k}")
        flagged = [r for r in pair_rows
                   if r["verdict"].startswith(("DISAGREES", "ambiguous",
                                               "time_only", "unmatched"))]
        if flagged:
            lines += ["", "### Flagged pairings (test/aborted acquisitions or "
                          "genuinely unresolved)", ""]
            for r in flagged:
                lines.append(f"- {r['date']}/{r['fly']}/{r['thorimage']}: "
                             f"manifest={r['manifest_thorsync']} "
                             f"time={r['time_match']} fp={r['fingerprint_match']} "
                             f"→ {r['verdict']}")

    if log_rows:
        lines += ["", f"## Stimulus-log cross-check ({len(log_rows)} logged "
                      f"pairing claims from stimulus_info_*.yaml)", ""]
        for k, v in count(log_rows, "verdict").items():
            lines.append(f"- **{v}** × {k}")
        log_flagged = [r for r in log_rows if not r["verdict"].startswith("agrees")]
        if log_flagged:
            lines += ["", "### Flagged log entries", ""]
            for r in log_flagged:
                lines.append(f"- {r['date']}/fly{r['fly']}/{r['thorimage']} "
                             f"(log line {r['log_line']}): log says "
                             f"{r['log_thorsync']}, audit says "
                             f"{r['audit_pairing']} → {r['verdict']}")

    if never_rows:
        lines += ["", f"## Never-processed streaming acquisitions "
                      f"({len(never_rows)}) — see `never_processed.csv` "
                      f"(log notes included)", ""]

    if worklist:
        ready = [w for w in worklist if w["status"] == "ready"]
        blocked = [w for w in worklist if w["status"] != "ready"]
        lines += ["", f"## Re-extraction worklist "
                      f"({len(ready)} ready, {len(blocked)} blocked)", "",
                  "Broken primary movies with a verified ThorSync pairing — "
                  "see `reextraction_worklist.csv`. Re-extraction writes "
                  "`timestamps_reextracted.npy` next to the old file "
                  "(never overwrites `timestamps.npy`).", ""]
        for w in blocked:
            lines.append(f"- {w['status']}: {w['date']}/{w['fly']}/{w['movie']} "
                         f"({w['convention']})")
        odd = [r for r in primary
               if str(r.get("convention", "")).startswith(("unrecognized", "empty"))]
        if odd:
            lines += ["", "### Odd files worth eyeballing", ""]
            for r in odd:
                lines.append(f"- {r['date']}/{r['fly']}/{r['movie']}: "
                             f"{r['convention']}")
    lines += ["", "Note: `rye2p/datadirs.py` still points RAW at `/local/tensor/...`;",
              "the data now lives under `/local/tensor-archive/...` (fix in step 3).", ""]
    (out / "report.md").write_text("\n".join(lines))
    print(f"\nreport: {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
