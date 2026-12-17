# Worklog

One entry per work session, **newest first**. The NOW block is the single
source of truth for what's in flight — update it before stopping work.
(Claude sessions: maintenance rules are in CLAUDE.md.)

## Session ritual (context-window management)

**Starting:** open a session *in this folder* → say what you want to work on
(e.g. "pick up roadmap step 1") — Claude reads CLAUDE.md + this file and
orients itself. One session = one task.

**Ending (or stepping away):** say **"update the worklog and stop."**
That's the whole ritual.

**Start a FRESH session when:** switching to a different task; the current
session gets slow, repeats itself, or forgets earlier decisions; or a long
debugging dig ended in a small finding (have it write the finding down first).
Fresh sessions are cheap — this file is the handoff.

**Working in parallel:** second session goes in its own worktree
(`git worktree add ../rye2p-<topic> -b <branch>`) and claims a line in NOW.

## NOW

- **No session is actively claiming work right now.**
- **Legacy-timestamps sweep + re-extraction (done 2026-11-25):**
  (`cleanup` branch). **Sweep done** (read-only; results in
  `audits/2026-11-24-timestamps-sweep/`): of 150 primary movies, 86
  legacy-shifted (#22), 17 hand-rescued (#24), 38 already correct; pairing
  rebuilt from counter fingerprints + uTime order — manifest has **0 wrong
  pairs, 65 missing ones** (now recovered). Re-extraction worklist: **98
  ready, 8 needs-confirm (`_redo`/`_neu` copies with suggested mappings),
  2 blocked** (`2023-04-15/2/megamat_001_redo` name typo;
  `2023-09-21/1/validation2f` counts match no episode — suspect recording).
- **Stimulus-log cross-check (2026-11-24, same audit dir):** parsed all
  `stimulus_info_<date>.yaml` human logs (never machine-read before) →
  184 pairing claims: **168 agree** with the re-derived pairings, **7 log
  errors** (all fingerprint-backed: false-start episodes the logger didn't
  count on 2022-11-10 / 2023-08-21, swapped neighbours on
  2023-11-29/12-06/12-19, ThorImage auto-rename on 2023-04-11 fly 1),
  6 unverifiable claims (aborted/suspect recordings — incl. `validation2f`,
  where log says SyncData001 but manifest+time say SyncData002 and counts
  match neither), 3 log typos naming nonexistent movies.
- **Re-extraction DONE (2026-11-25): 98/98 ok** —
  `timestamps_reextracted.npy` written per movie (strict validation +
  pairing fingerprints passed on every one; `timestamps.npy` untouched;
  provenance embedded). Deltas vs old files match the bug signatures
  (one volume period for #22, one raw frame for #24); details in
  FINDINGS.md "Re-extraction results" + `reextraction_results.csv`.
  `load_timestamps` warns when loading a stale file with a re-extracted
  sibling.
- **Next decisions (user):** the 8 needs-confirm `_redo`/`_neu` mappings;
  optional extraction of the never-processed shortlist (FINDINGS.md);
  downstream migration to the re-extracted files + `plane_times`
  (roadmap step 5).
- **Previous milestone:** **roadmap step 2 complete** (timing correctness:
  unified extraction in the library, verified against all three
  ground-truthed 2023-04-11/2 recordings; 3 commits, 73 tests green).
- **Next action:** roadmap step 3 — deduplicate and guard: delete the
  verbatim duplicates (#21), strip import-time execution (`master.py`,
  `datadirs` → `config.py`, `pid.py`, `scrape_chem.py`), retire the
  `fix_frame_times.__main__` scratchpad into `thorsync/repair.py`, fix the
  small catalogued bugs (`read_gctr`, `tsub,` tuples, broken script imports).
  **Also queue:** decide mass re-extraction of legacy `timestamps.npy` files
  (every pre-step-2 file still carries #22's one-volume-late stack times;
  the extraction + pairing check now make a sweep cheap), and run a real
  downstairs (digital scopePin) recording through
  `extract_timestamps_from_files` — #3 is fixed by construction + synthetic
  test but not yet verified on downstairs data.
- **Heads-up for downstream work:** legacy `timestamps.npy` files (e.g. all
  odor_space_collab-era) have `stack_times[i]` = first plane of volume i+1
  (~337 ms late) and `frame_times` one frame late — see known issues #22 and
  docs/timestamps.md. Single-plane files: hand-rescued stack_times are one
  raw frame (~16.6 ms) late with a synthetic final entry, frame_times
  unrepaired (issue #24). Authoritative pairing record =
  `stimulus_info_<date>.yaml` in the date folder (human log, never
  machine-read; 2023-04-11/2: megamat1↔SyncData001 confirmed by log AND
  data fingerprints).
- **Side project:** ThorSync Timestamp GUI lives in `../rye2p-gui` (own git
  repo, private: github.com/jyang-2/rye2p-gui, has its own CLAUDE.md +
  launcher `thorsync-gui`). Verified on all three 2023-04-11/2 recording
  types (fast-z, 4x averaged, single-plane raw) against ground truth.
  **Work on the GUI in sessions rooted in `../rye2p-gui`, not here.**
- **Ruoyi day processing (side task, done through 2026-12-17 — doesn't
  change the roadmap next action):** all three `ruoyi_kc_xmbc1/raw_data`
  days (12-07, 12-11, 12-15) → her `processed_data/` via
  `scripts/for_ruoyi/process_day.py`. Open for Ruoyi/Remy: 12-07 log is
  blank (pairing/olf config inferred); `2026-12-11/1/saline_left` is a
  truncated movie (7 of 51 trials); anatomy tif-sequence z-stacks are not
  processed (pipeline needs a `.raw`).
- **Ruoyi runs it herself on HAL (lab workstation, Linux + conda):** install
  path prepared + tested here 2026-12-17 (`environment.yml`, README
  "Install", `numpy<2` pin — known issue #26). `cleanup` pushed 2026-12-17
  (through `299219c`), so she can clone it. **Next action for this
  thread:** on HAL: `git clone -b cleanup` → the 4 README install commands → known-answer check
  (reprocess `2026-12-07` `1/stack` to a scratch `--proc-root`, compare with
  the copy in her `processed_data`). Nothing was tested on HAL itself.
- **Order agreed 2026-12-17 (user felt overloaded):** 1) close out Ruoyi,
  2) move xRSA onto `timestamps_reextracted.npy` (xRSA has no `rye2p`
  import — the two only meet through files on disk), 3) rye2p roadmap
  step 3 items as gap-filler, one per session. Audits of other projects are
  parked until xRSA needs that project's data.
- **Parallel sessions:** before starting a second simultaneous session, claim a
  line here (branch + worktree path), e.g.
  `- session B: branch fix-timing, worktree ../rye2p-timing`.

## 2026-12-17 (later) — Install path for Ruoyi on HAL; fresh-env test

**Done**
- Tested a clean install (throwaway envs in the session scratchpad, from an
  export of the tree): plain `pip install` **fails** on `utils2p` (sdist-only,
  `setup.py` imports numpy; `tifffile.c` won't compile against numpy 2) →
  known issue #26.
- `pyproject.toml`: `numpy<2`. New `environment.yml` (conda-forge only:
  python 3.11, numpy<2, `c-compiler`, pip/setuptools/wheel). README: "Install"
  section with the 4 commands; the old Setup block (pointed at a
  `~/git/utils2p` checkout) became "Developer setup (tests + docs only)".
- Known-answer check from the conda env: `2026-12-07/1/stack` and
  `2026-12-11/1/saline_left` reproduce the delivered outputs exactly
  (pixels, settings, timestamps, stimulus tables). Resolved versions: utils2p
  1.0.1 (this machine: 0.1.0), pandas 3.0, scipy 1.17, numpy 1.26.

**Why**
- Ruoyi will process her own data on HAL, so `twoppp311` here is no help.

**Decisions**
- Mitigate, don't fix: the real fix is the `utils2p` strategy (roadmap
  step 4). The pin just records what already had to be true.
- `nodefaults` in `environment.yml`: without it conda also searches the
  default channels and the solve ran >10 min here.

**Open questions**
- HAL: gcc not needed (conda supplies it), but RAM (~2× the largest movie,
  not measured), PyPI/GitHub access and her data mount path are unverified.
- Python 3.12, Windows, macOS untested.

## 2026-12-17 — Record-keeping session: pushed `cleanup` through 1617522

**Done**
- Pushed the 9 step-2/sweep/re-extraction commits (`bed8cbb..1617522`) to
  GitHub; all of that work is now backed up. (The Ruoyi `process_day.py`
  commits below landed afterwards in the parallel session — push them too.)
- Cleaned the stale "(this session)" claim out of the NOW block; no session
  is claiming active work.

## 2026-12-17 — Processed Ruoyi's 2026-12-11 and 2026-12-15 (ruoyi_kc_xmbc1)

**Done**
- 8 functional movies → `/local/tensor/Ruoyi/ruoyi_kc_xmbc1/processed_data/`
  (full contract each): `2026-12-11/1/{test,saline_right,saline_left}`,
  `2026-12-11/2/saline_right`, `2026-12-15/1/{saline,histamine}_right`,
  `2026-12-15/2/{saline,histamine}_left`. Same method as 12-07 (sandboxed run
  into scratch staging → one `cp` → `diff -r` identical; raw listing unchanged).
- Logged pairings + olf configs (logs filled in this time) all confirmed by
  fingerprint and by olf-pulse count (17 / 51 / 54 trials, 3 s, 30.02 s apart).
- `process_day.py` gained: `THORSYNC` may name the episode file
  (`SyncData002/Episode_0000.h5_001`); `--lenient-counts` (still enforces the
  pairing fingerprint + frame times == `.raw` frame count); `abbrev` falls
  back to `name` (CO2 has none → stim would be "nan").

**Findings**
- `2026-12-11/1/SyncData002`: `Episode_0000.h5` is a 12 s false start
  (counter max 373); the real episode is `Episode_0000.h5_001`. ThorSync 4.4
  appends `_001` on a restart inside one folder — a new pairing landmine.
- `2026-12-11/1/saline_left`: ThorImage stopped at `stimulusMaxFrames=12000`
  → 666 volumes (2.97–205 s) while ThorSync/olfactometer ran all 51 trials;
  only the first 7 odor pulses are inside the movie. xml `frames=12000` is
  not a whole number of volumes (raw has 11988), so strict count validation
  fails by construction → processed with `--lenient-counts`. `df_stim.csv`
  lists all 51 trials; filter by `olf_ict < stack_times[-1]`.
- 12-15 "test" config `20261214_172533` has `[odor, 2]` pin groups (balance
  pin in the groups) — not used by any recording; the presentation config is
  single-pin and parses with `parse_olf_config_file`.

**Not done**
- Anatomy z-stacks (`zstack_lowres`, `anat_*`, `left_hires_preview`): ThorImage
  tif sequences, no `Image_001_001.raw` → `preprocess_thorimage` can't take
  them. Ruoyi already saved combined tifs for two of them in raw.

## 2026-12-11 — Processed Ruoyi's 2026-12-07 (upstairs-2p, ruoyi_kc_xmbc1)

**Done**
- New CLI driver `scripts/for_ruoyi/process_day.py` (library calls only:
  `preprocess_thorimage` + `extract_timestamps_from_files` + sync_lines.npz /
  QC png / stimulus tables; explicit `--acq FLY/THORIMAGE[:THORSYNC[:OLF]]`).
  Run with `PYTHONPATH=. <twoppp311 python>` (rye2p isn't installed there).
- Outputs in `/local/tensor/Ruoyi/ruoyi_kc_xmbc1/processed_data/2026-12-07/`:
  `1/stack` (106 vol × 16 z, no ThorSync → movie + settings only) and
  `2/saline` (3560 vol × 16 z; full contract incl. `timestamps.npy`).
- `pathguard`: `Episode_0000.h5` (ThorSync 4.4 name) added to the raw
  fingerprints.

**Why / how**
- Sandbox mounts `/local/tensor` read-only → pipeline ran sandboxed into the
  session scratchpad (raw physically unwritable), then one `cp` into
  `processed_data`; `diff -r` identical; raw listing/size/mtime unchanged.

**Decisions (inferred — the human log is blank)**
- `saline`↔`SyncData001`: only episode; fingerprints pass (counter 64083 vs
  64080, 59.289 vs 59.273 Hz); both started 17:57:14.
- Olf config `20261206_114834_stimuli_.yaml`: 36 pulses × 5.003 s, 30.018 s
  apart = its 36 trials / 5 s pulse / 30 s trial; file mtime 17:56 that day.
  (The log's "reference yaml" `…114629…` is 12 trials × 2 s — doesn't match.)

**Open questions**
- scopePin was already high at ThorSync start, dipped, then rose at 5.814 s
  ("dropped 1 unpaired edge" warning); extraction is consistent (first frame
  5.815 s) but worth a glance at the QC png.
- `utils2p.save_img` warns "truncating ImageJ file" on the 7.5 GB tiff; it
  reads back (3560,16,256,256) and stk/ sums to 3560.
- Fly 1 has only the z-stack; fly 2 has no fly metadata in the log.

## 2026-11-19 (evening) — Roadmap step 2 done: timing correctness

**Done** (3 commits on `cleanup`: `3c49c92`, `4586a14`, `cf9c233`)
- **`rye2p/thorsync/lines.py`** (new): max-normalize → threshold-0.5 edge
  detection at the full sample rate (#3: digital 0/1 pins work; #23: no 1 kHz
  quantization), pulse matching + brief-gap merging (ported from the verified
  GUI), `sample_rate_from_xml` (active-board enabled rate),
  `load_sync_lines` via the per-rig YAML maps (#5 on the extraction path;
  `linenames.match_lines` gained a `line_names` subset param).
- **Unified extraction** `thorsync/timestamps.py::extract_timestamps` /
  `extract_timestamps_from_files`: raw-counter increment times keep frame 0 /
  volume 0 (#22); `steps_per_frame` from `FunctionalImagingSettings` (#1 incl.
  averageMode facet); first-plane `stack_times` per scope pulse (#2); fast-z
  floors partial volumes, single-plane keeps all in-window frames (started
  averaging block is saved — ceil). `validate_frame_counts` **raises by
  default** (#4) and knows the per-mode save rules;
  `expected_frame_counts` learned `fast_z` (xml `Streaming/frames` counts
  .raw-file frames: raw planes for fast-z, *averaged* frames for
  single-plane — so = timepoints there). New `validate_pairing`
  (counter max + realized frame rate vs xml; run automatically by
  `extract_timestamps_from_files`).
- **Legacy path + notebook moved onto it**: `process_thorsync.
  extract_timestamp_data`/`convert_thorsync_to_timestamps_npy` delegate
  (no more single-plane re-decimation; `fix_olf_times` applied uniformly;
  nothing saved when validation fails; new `microscope=`/`strict=` params).
  `fix_timestamps0` fixed (first-plane, settings-derived steps, warns) but
  demoted to pre-step-2-file repair. `thorsync_lines_demo.ipynb` computes
  frame/edge times at full rate via the library (`sync_lines_1khz` is
  plotting-only; `scope_fct[1:]` hack gone).
- **Verified read-only against all three ground-truthed recordings**
  (upstairs 2023-04-11/2): megamat1 4,537/4,537 stacks, 90,740/90,740 frames,
  `frame_times[::20] == stack_times`; calyx 4x-avg 23,032/23,032; calyx_001
  92,125/92,125; 51 olf pulses each; wrong pairing (megamat1 xml ×
  SyncData003) refused by the fingerprint check. Note: megamat1 stack 0 =
  2.5301 s (sample 75903/30 kHz); the GUI README's "2.5304 s" is the same
  physical sample under a different clock readout/rounding, not a shift.
- Tests 39 → 73 (lines, extraction regressions pinning each issue, pairing,
  save-rule validator cases); mkdocs clean; known-issues #1–#5, #22, #23
  struck through; roadmap + timestamps.md rewritten around the unified path.

**Why**
- Step 2 is the science-critical step; the GUI session (2026-11-19) had
  already ground-truthed the exact extraction semantics (frame-0 kept,
  first-plane, averaging save rule), so this was a port + regression-pin,
  not a redesign.

**Decisions**
- `Streaming/frames` semantics pinned by reading all three real XMLs:
  for single-plane it equals *timepoints* (averaged frames), so the
  validator compares in .raw-file frame units per mode.
- Pairing tolerances calibrated on the three recordings: rate rtol 0.5 %
  (correct ≤0.1 % off, wrong ~1.5 %), counter overrun allowed up to
  `steps_per_frame + 8` (observed +12/+2/+2).
- Old `timestamps.npy` files are NOT silently reinterpreted — re-extraction
  (or an explicit shim) is a queued decision, see NOW.
- GUI endgame unchanged: once rye2p is installable in its env, rye2p-gui
  deletes its duplicated `core.py` extraction and imports the library.

**Open questions**
- Mass re-extraction sweep of processed_data vs load-time shim (#22 files).
- Downstairs digital-scopePin recording still unverified end-to-end.

## 2026-11-19 (later) — Roadmap step 1 done: notebook pipeline → library

**Done** (4 commits on `cleanup`)
- `rye2p/thorimage/io.py` is now the single home of raw→tiff
  (`load_raw` str-arg bug fixed, `split_tiff_files` gains `overwrite=`);
  `pipeline/raw.py` + `convert_raw_fn_thorimage.py` are re-export shims
  (first part of known issue #21 closed; existing importers unaffected).
- `rye2p/pipeline/preprocess.py`: `preprocess_thorimage` +
  `validate_thorimage_folder` promoted from `pipeline_demo.ipynb` (now a thin
  driver). Fixed en route: Image_0001_0001.raw crash, `copy_xml=False` crash
  (new known issue #25 catalogues the notebook traps).
- Per-rig line maps → `rye2p/data/microscopes/` (package data + pyproject
  rule); `linenames.load_line_map` / `match_lines` — YAML primary, Hungarian
  fuzzy fallback-only (warns), heavy imports lazy.
- Frame-count validator → `thorsync/timestamps.py`
  (`frames_by_scope_pulse`, `expected_frame_counts`,
  `validate_frame_counts(strict=False)`; covers single-plane/averaging, not
  just fast-z); both notebook validator cells now call the library.
- Tests 7 → 29 (preprocess, linenames, frame counts; CI gains pyyaml only);
  mkdocs clean; smoke test in `twoppp311` confirms shim identity + package
  data + fuzzy fallback.
- **Raw-data write guard** (follow-up audit, same session): checked every
  filesystem write in the package — none targets tensor-archive when used as
  documented, but tensor-archive is mounted **rw, 777** (verified), so added
  `rye2p/pathguard.py`: all output-root writers (`preprocess_thorimage`,
  `thorimage.io.*`, legacy `process_thorsync`) raise `RawDataWriteError` on
  destinations under `tensor-archive`/`raw_data` or inside a folder holding a
  raw acquisition file (catches swapped raw/proc args).
  `RYE2P_ALLOW_RAW_WRITES=1` downgrades to a warning. Tests 29 → 39; guard
  verified in `twoppp311` against a fake tensor-archive path (refused, nothing
  created).

**Why**
- Roadmap order: step 1 unblocks step 2 (the timing fixes land in library
  code instead of notebooks).

**Decisions**
- Legacy `convert_raw_fn_thorimage` shimmed now (byte-identical bodies, zero
  risk) rather than waiting for step 5; formal `DeprecationWarning`s still
  step 5.
- `validate_frame_counts` warns by default for now — flipping to
  `strict=True` is step 2, alongside making extraction call it.

**Open questions**
- None new; step-2 scope as listed in NOW.

## 2026-11-19 — Single-plane re-derivation; ThorSync GUI built + verified

**Done**
- Re-derived single-plane timestamps from SyncData002/003 with current code:
  saved timestamps0.npy reproduced bit-exactly; end-to-end the legacy path
  would save stack_times = 1,152 for BOTH calyx recordings (issue #1 gains a
  facet: `get_n_averaging()` ignores averageMode). Save-rule resolved for
  averaging blocks: a block starting in-window that completes after the
  trigger fall IS kept (calyx: 92,128 raw frames saved, 92,125 in-window).
- Piezo phase pinned with counter-aligned volume index: planes 0–15 ascend
  ~34 mV/step; flyback = one step up to the max then a 3-frame descent;
  monitor settles ~5–8 ms per step; FrameOut is identical for every frame
  (cannot mark flyback). Docs corrected (earlier "4-frame descent" wording).
- **ThorSync Timestamp GUI** (`../rye2p-gui`, own git repo + README): ported
  the design-canvas mockup to a standalone Preact page served by its FastAPI
  backend; verified end-to-end on megamat1/SyncData001 (4,537/4,537 stacks,
  90,740/90,740 frames, stack 0 @ 2.5304 s = true first plane, piezo-vs-
  position z clean). Verification caught and fixed: wrong SampleRate node
  (1 MHz vs 30 kHz), last-step stack stamps, piezo sampled mid-slew, export
  dir defaulting onto tensor-archive (now refused server-side). Exports:
  npy / parquet / JSON / new ~1 MB `timestamps.h5` sidecar (arrays +
  provenance attrs incl. z_plane_um from Experiment.xml), user-selectable
  export folder.
- Later same day: launcher (`thorsync-gui` command, pyproject, desktop entry,
  `?folder=` prefill); user-selectable export folder + refusal of any export
  under tensor-archive; **single-plane verified in the GUI** (calyx 4x avg:
  23,032/23,032 first-of-block, calyx_001: 92,125/92,125; three more bugs
  found+fixed: averageMode ignored in xml parse, missing averaging decimation
  in the page, a stacks-aliasing regression). ThorImage trigger-tail rule now
  surfaced as an explained warning. Both repos pushed to GitHub (rye2p-gui
  created private).

**Why**
- The GUI gives a correct, inspectable extraction path (first-plane,
  frame-0-kept) ahead of roadmap step 2, plus hand-repair for broken
  recordings — and its verification doubled as more ground-truthing.

**Decisions**
- GUI stays a sibling repo (not in rye2p) until the step-1/2 library exists;
  its `timestamps.h5` sidecar is the candidate long-term timestamps format.

**Open questions**
- Downstairs (digital scopePin) recording not yet run through the GUI.
- When step 2 lands: adopt sidecar h5 in rye2p's loader?

## 2026-11-12 — ThorSync ground-truth check (upstairs rig)

**Done**
- Enumerated every dataset in a real upstairs `Episode001.h5`
  (odor_space_collab 2023-04-11 fly 2, read-only): 9 canonical lines + `Freq/`
  (zeros, unused) + `Global/GCtr` (20 MHz board timebase, not a frame
  counter). Inventory tables added to `docs/timestamps.md` ("Line inventory")
  and as comments in `data/microscopes/upstairs-2p/thorsync_lines.yaml`.
- Verified: upstairs `scopePin` is analog AI 0–4.9 V (2.5 V thresholds valid);
  `FrameIn` constant 0; `FrameOut` toggles 0↔2; `PiezoMonitor` near-constant
  (useless for z-QC); `edges(size=...)` is jump-magnitude, not level-threshold
  (docs wording fixed); sample rate exactly 30000 from XML; GCtr vs sample
  clock disagree ~1e-4 (noted, ignored).
- **Reproduced the saved `timestamps.npy`/`timestamps0.npy` bit-exactly**
  (max diff 0 on all 6 keys) from SyncData001 + current legacy code — after
  discovering the real pairing is megamat1↔SyncData001 (fingerprints:
  counter max 90,752 vs 90,740 movie frames; realized 59.29 Hz vs xml 59.273;
  SyncData003 belongs to megamat1_calyx_001 at 60.17 Hz).
- **New known issue #22 (the big one):** legacy `extract_timestamp_data` drops
  the first frame and first volume (`get_start_times` default
  `zero_based_counter=False` on a cropped counter): `frame_times[j]` =
  physical frame j+1, `stack_times[i]` = first plane of volume i+1 (~337 ms
  late). Known issue #2 re-attributed (notebooks = true first-plane; legacy =
  next-volume first plane; fix_timestamps0 = last step). Issue #23: notebook
  edge times are 1 kHz-quantized + undocumented `scope_fct[1:]` hack.
- Saved megamat1 file demonstrates issue #4 live: 90,749 frame times saved
  (expected 90,740, not divisible by 20; `plane_times` refuses it).
- Docs patched: timestamps.md (inventory, legacy-drop danger box, convention
  box rewrite, edges semantics, notebook 1 kHz, validation + pairing
  fingerprints), known-issues (#2/#4/#20 updated, #22/#23 added), roadmap
  (step 2 scope + done-list), per-plane tutorial warning box.
- Env recorded in CLAUDE.md: data inspection runs in conda `twoppp311`;
  `~/git/utils2p` checkout is NOT the installed copy.

**Why**
- NOW action queued this before any code changes; the user supplied the
  acquisition. The per-plane downstream goal is directly affected: legacy
  stack_times error (one volume) is ~20× the per-plane error plane_times
  corrects.

**Decisions**
- No code changes yet (roadmap order holds); fixes for #22/#23 added to
  roadmap step 2 scope.
- Inventory lives in timestamps.md + yaml comments (prose-with-evidence, not
  generated — revisit when extraction code is unified in step 2).

**Open questions**
- Were other flies' timestamps extracted from mispaired SyncData episodes?
  Worth a fingerprint sweep over processed_data when pipeline code is unified
  (cheap: counter max + frame-rate check per movie).
- Should legacy-produced timestamps.npy files be mass re-extracted after the
  step-2 fix, or shimmed on load (one-volume shift)?

## 2026-11-11/12 — Cleanup kickoff: audit, docs site, per-plane timestamps

**Done**
- Full codebase audit (module map + line-by-line timestamp/output trace).
- Checkpoint commit `67ee170` of all pre-existing WIP; all work since is on the
  `cleanup` branch (`master` = checkpoint).
- `pyproject.toml` replaces `setup.py` (which was silently omitting the
  `thorsync/`, `thorimage/`, `pipeline/`, `olfactometer/` subpackages).
- **`rye2p/thorsync/timestamps.py`** — `plane_times()`: per-plane timestamps
  for volumetric stacks, `(n_timepoints, n_z)`, aligned with the saved tiff.
  7 passing tests (`tests/test_plane_times.py`), verified against
  `data/haoru/timestamps.npy`.
- Documentation site (MkDocs Material): timestamps deep-dive, output-file
  reference, pipeline overview, 3 tutorials, API pages, 21-item known-issues
  catalog, refactor roadmap. `mkdocs serve` → localhost:8000.
- README landing page; local-only `CLAUDE.md` (gitignored, never in git history).
- Junk removed: stray `None` PDF, `.run/`, empty Sphinx skeleton.
- Docs-drift enforcement: CI workflow (pytest + mkdocs build, fails on broken
  links) and warn-only pre-commit hook (`.githooks/`, enabled via
  `git config core.hooksPath .githooks`). Principle adopted: prefer generated
  docs (docstrings, tests pinning invariants) over prose.
- Session workflow: ritual at top of this file; stop phrase = "update the
  worklog and stop" (then Claude offers to push); tripwire rule — sessions
  name conflicts and require fresh confirmation before risky git/workflow
  actions.
- `CLAUDE.md` + `.claude/` version-controlled in a local-only side repo
  (`.claude-local.git`, `git local` alias), auto-snapshotted by the pre-commit
  hook; never pushed.
- Pushed `master` + `cleanup` to GitHub (first backup of all cleanup work);
  roadmap gained step 7 (PyPI release / outsider quickstart).
- Found a stash from Oct 2022 (master.py / fix_frame_times.py / pid.py);
  left untouched — likely superseded, diff before ever dropping.

**Why**
- Repo had three coexisting pipeline generations (flat legacy modules, half-built
  subpackages, newest orchestration living only in notebooks) and untracked
  timing bugs. Goal: intuitive modules, real docs, handoff-ready for other
  Claude Code projects.
- Driving need: downstream volumetric analyses must use **per-plane** timestamps
  instead of one time per volume (planes are ~181 ms apart in the example data —
  up to ~543 ms systematic error on the deepest plane).

**Key decisions**
- `stack_times` = **first-plane** convention (matches notebooks + committed
  example; `fix_timestamps0`'s last-step indexing is a bug to fix — known issue #2).
- attrs/cattrs for serialization; pydantic is legacy, being removed.
- MkDocs Material + mkdocstrings (not Sphinx); `pymdown-extensions<12`.
- Code behavior unchanged so far — bugs documented first, fixes staged in the
  roadmap (steps 1–3 next).

**Open questions**
- `utils2p` strategy (pinned editable checkout at `~/git/utils2p`): keep /
  vendor / wrap narrowly — decide in roadmap step 4.
- Which downstream repo(s) consume `rye2p` imports and need deprecation shims
  (roadmap step 5) — list them before moving modules.
