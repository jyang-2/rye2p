"""Process one day of ThorImage/ThorSync recordings into a processed-data root.

Thin driver around the library (no timing logic lives here):

- :func:`rye2p.pipeline.preprocess.preprocess_thorimage` — ``Experiment.xml``
  copy, ``thorimage_settings.yaml``, ``Image_001_001.tif``, ``stk/`` chunks.
- :func:`rye2p.thorsync.timestamps.extract_timestamps_from_files` —
  ``timestamps.npy`` (strict count validation + pairing fingerprints).
- ``sync_lines.npz`` (1 kHz QC copy), ``screenshots/processed_sync_lines.png``.
- ``df_pins2odors.csv`` / ``df_stim.csv`` / ``stim_list.json`` from the
  olfactometer config (refused if its trial count != detected olf pulses).

The raw day folder is only ever read. Every destination goes through
``guard_write_dir`` and is additionally required to lie outside the raw day.

Pairings are given explicitly (they are recorded in neither Thorlabs file)
and verified by fingerprint before anything is saved::

    python scripts/for_ruoyi/process_day.py \\
        --raw-day  /local/tensor/Ruoyi/<prj>/raw_data/2026-12-07 \\
        --proc-root /local/tensor/Ruoyi/<prj>/processed_data \\
        --olf-config-dir /local/tensor/Ruoyi/<prj>/olfactometer_configs \\
        --microscope upstairs-2p \\
        --acq 1/stack \\
        --acq 2/saline:SyncData001:20261206_114834_stimuli_.yaml

``THORSYNC`` may be ``SyncDataNNN/<episode file>`` to pick a specific episode.

Run with the env that has utils2p/h5py (conda ``twoppp311``).
"""

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

#: ThorSync episode filenames, in lookup order (ThorSync 4.4 writes the second).
EPISODE_NAMES = ("Episode001.h5", "Episode_0000.h5")

QC_PLOT_LINES = ("scope_pin", "olf_disp_pin", "frame_counter", "piezo_monitor")


def repo_commit():
    try:
        return subprocess.check_output(
                ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse",
                 "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def find_episode(thorsync_folder):
    """Episode file in a ThorSync folder. ``thorsync_folder`` may also name
    the file itself (``SyncData002/Episode_0000.h5_001``) — ThorSync writes
    such suffixed files when a run is restarted inside one folder."""
    if thorsync_folder.is_file():
        return thorsync_folder
    for name in EPISODE_NAMES:
        if thorsync_folder.joinpath(name).is_file():
            return thorsync_folder.joinpath(name)
    raise FileNotFoundError(f"no {EPISODE_NAMES} in {thorsync_folder}")


def parse_acq(spec):
    """``FLY/THORIMAGE[:THORSYNC[:OLF_CONFIG]]`` -> dict."""
    parts = spec.split(":")
    if len(parts) > 3 or "/" not in parts[0]:
        raise argparse.ArgumentTypeError(
                f"bad --acq {spec!r}; want FLY/THORIMAGE[:THORSYNC[:OLF_CONFIG]]")
    fly, thorimage = parts[0].split("/", 1)
    return dict(fly=fly, thorimage=thorimage,
                thorsync=parts[1] if len(parts) > 1 and parts[1] else None,
                olf_config=parts[2] if len(parts) > 2 and parts[2] else None)


def save_sync_lines_qc(h5_file, fs, microscope, proc_mov_dir, timestamps):
    """Write ``sync_lines.npz`` (1 kHz) and the 4-panel QC figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import signal

    from rye2p.thorsync.lines import load_sync_lines, normalize_line

    lines = load_sync_lines(h5_file, microscope=microscope)
    q = int(round(fs / 1000))
    ds = {k: (v[::q] if k == "frame_counter" else signal.decimate(v, q=q))
          for k, v in lines.items()}
    ds["time"] = (np.arange(lines["frame_counter"].size) / fs)[::q]
    np.savez_compressed(proc_mov_dir / "sync_lines.npz", **ds)

    fig, axarr = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    for ax, name in zip(axarr, QC_PLOT_LINES):
        y = ds[name]
        if name in ("scope_pin", "olf_disp_pin"):
            y = normalize_line(y)
        ax.plot(ds["time"], y, lw=0.5, color="k")
        ax.set_title(name)
        for ict, fct in zip(timestamps["scope_ict"], timestamps["scope_fct"]):
            ax.axvspan(ict, fct, alpha=0.2, lw=0, zorder=0)
    for ict, fct in zip(timestamps["olf_ict"], timestamps["olf_fct"]):
        axarr[1].axvspan(ict, fct, alpha=0.5, color="r", lw=0, zorder=0.5)
    axarr[-1].set_xlabel("time since ThorSync start (s)")
    fig.tight_layout()
    shots = proc_mov_dir / "screenshots"
    shots.mkdir(exist_ok=True)
    fig.savefig(shots / "processed_sync_lines.png", dpi=300)
    plt.close(fig)


def save_stim_tables(olf_config_file, proc_mov_dir, n_olf_pulses):
    """Write the stimulus tables; refuse a config whose trial count is wrong."""
    # NB: importing rye2p.olf_configs imports rye2p.datadirs, which only sets
    # default path *variables* (prints a line); no project folder is touched.
    from rye2p.olf_configs import parse_olf_config_file

    df_pins2odors, df_stim = parse_olf_config_file(olf_config_file)
    # odors without an ``abbrev`` (e.g. CO2) would get stim "nan": use the name
    for df in (df_pins2odors, df_stim):
        if "abbrev" in df and df["abbrev"].isna().any():
            df["abbrev"] = df["abbrev"].fillna(df["name"])
            df["stim"] = df["abbrev"] + " @ " + df["log10_conc"].astype(str)
    if len(df_stim) != n_olf_pulses:
        raise ValueError(
                f"{olf_config_file.name} has {len(df_stim)} trials but "
                f"{n_olf_pulses} olf pulses were detected — wrong config?")
    df_pins2odors.to_csv(proc_mov_dir / "df_pins2odors.csv", sep="\t")
    df_stim.to_csv(proc_mov_dir / "df_stim.csv", sep="\t")
    with open(proc_mov_dir / "stim_list.json", "w") as f:
        json.dump(dict(stim_list_flatstr=df_stim["stim"].to_list()), f)
    return df_stim


def process_acq(acq, raw_day, proc_root, olf_config_dir, microscope, overwrite,
                lenient_counts=False):
    from rye2p.pathguard import guard_write_dir
    from rye2p.pipeline.preprocess import preprocess_thorimage, validate_thorimage_folder
    from rye2p.thorsync.lines import sample_rate_from_xml
    from rye2p.thorsync.timestamps import extract_timestamps_from_files

    raw_mov_dir = raw_day / acq["fly"] / acq["thorimage"]
    proc_mov_dir = proc_root / raw_day.name / acq["fly"] / acq["thorimage"]
    print(f"\n=== {acq['fly']}/{acq['thorimage']} -> {proc_mov_dir}")

    guard_write_dir(proc_mov_dir, what="processed day outputs")
    if raw_day.resolve() in [proc_mov_dir.resolve(), *proc_mov_dir.resolve().parents]:
        raise RuntimeError(f"{proc_mov_dir} is inside the raw day folder")

    # resolve + check every input before the (slow) movie conversion
    raw_file = validate_thorimage_folder(raw_mov_dir)
    h5_file = olf_config_file = None
    if acq["thorsync"]:
        h5_file = find_episode(raw_day / acq["fly"] / acq["thorsync"])
    if acq["olf_config"]:
        olf_config_file = olf_config_dir / acq["olf_config"]
        if not olf_config_file.is_file():
            raise FileNotFoundError(olf_config_file)

    timestamps = None
    if h5_file is not None:
        # strict: raises on pairing-fingerprint or frame-count mismatch.
        # lenient_counts is for movies ThorImage cut off at stimulusMaxFrames
        # (xml ``frames`` is then not a whole number of volumes): the pairing
        # fingerprint is still enforced, and the times must still match the
        # saved movie exactly (checked against the .raw size below).
        from rye2p.thorimage.settings import FunctionalImagingSettings
        from rye2p.thorsync.timestamps import validate_pairing
        from rye2p.thorsync.lines import load_sync_lines

        settings = FunctionalImagingSettings.from_xml(raw_mov_dir / "Experiment.xml")
        if lenient_counts:
            fs_ = sample_rate_from_xml(h5_file.with_name("ThorRealTimeDataSettings.xml"))
            validate_pairing(
                    load_sync_lines(h5_file, ["frame_counter"],
                                    microscope=microscope)["frame_counter"],
                    fs_, settings, strict=True)
        timestamps = extract_timestamps_from_files(
                h5_file, raw_mov_dir / "Experiment.xml", microscope=microscope,
                strict=not lenient_counts, check_pairing=not lenient_counts)
        import xml.etree.ElementTree as ET
        lsm = ET.parse(raw_mov_dir / "Experiment.xml").getroot().find("LSM").attrib
        raw_frames = raw_file.stat().st_size / (int(lsm["pixelX"]) * int(lsm["pixelY"]) * 2)
        if (timestamps["frame_times"].size != raw_frames
                or timestamps["stack_times"].size != settings.n_timepoints):
            raise ValueError(
                    f"timestamps don't match the saved movie: "
                    f"{timestamps['frame_times'].size} frame times vs {raw_frames} "
                    f"raw frames; {timestamps['stack_times'].size} stack times vs "
                    f"{settings.n_timepoints} timepoints")
        print("timestamps ok:",
              {k: int(np.size(v)) for k, v in timestamps.items()
               if not isinstance(v, list)})

    tiff_file = proc_mov_dir / raw_file.with_suffix(".tif").name
    have_movie = tiff_file.is_file() and proc_mov_dir.joinpath("stk").is_dir()
    preprocess_thorimage(
            raw_mov_dir, proc_mov_dir,
            thorsync_name=acq["thorsync"].split("/")[0] if acq["thorsync"] else None,
            save_single_tiff=overwrite or not have_movie,
            save_tiff_sequence=overwrite or not have_movie)

    if timestamps is not None:
        fs = sample_rate_from_xml(h5_file.with_name("ThorRealTimeDataSettings.xml"))
        timestamps["provenance"] = dict(
                extractor="rye2p.thorsync.timestamps.extract_timestamps_from_files",
                driver="scripts/for_ruoyi/process_day.py",
                commit=repo_commit(),
                extracted_at=datetime.now().isoformat(timespec="seconds"),
                h5_file=str(h5_file),
                experiment_xml=str(raw_mov_dir / "Experiment.xml"),
                microscope=microscope,
                sample_rate_hz=fs,
                olf_config=acq["olf_config"],
                lenient_counts=lenient_counts,
        )
        np.save(proc_mov_dir / "timestamps.npy", timestamps)
        save_sync_lines_qc(h5_file, fs, microscope, proc_mov_dir, timestamps)

        if olf_config_file is not None:
            save_stim_tables(olf_config_file, proc_mov_dir,
                             n_olf_pulses=timestamps["olf_ict"].size)

    return proc_mov_dir


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw-day", type=Path, required=True)
    p.add_argument("--proc-root", type=Path, required=True)
    p.add_argument("--olf-config-dir", type=Path)
    p.add_argument("--microscope", required=True)
    p.add_argument("--acq", type=parse_acq, action="append", required=True,
                   help="FLY/THORIMAGE[:THORSYNC[:OLF_CONFIG]] (repeatable)")
    p.add_argument("--overwrite", action="store_true",
                   help="re-convert movies that already have a tiff + stk/")
    p.add_argument("--lenient-counts", action="store_true",
                   help="tolerate an Experiment.xml frame count that is not a "
                        "whole number of volumes (movie cut at stimulusMaxFrames)")
    args = p.parse_args()

    for acq in args.acq:
        process_acq(acq, args.raw_day, args.proc_root, args.olf_config_dir,
                    args.microscope, args.overwrite, args.lenient_counts)
    print("\ndone.")


if __name__ == "__main__":
    main()
