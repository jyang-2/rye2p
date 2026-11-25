# Legacy timestamps sweep — findings (2026-11-24)

Plain-language summary of the audit. The numbers come from the CSVs in this
folder (regenerate them with `scripts/sweep_timestamps.py`; `report.md` is
the machine-generated tally). Everything here was **read-only** — nothing
under the data roots was touched.

## Why this audit exists

Roadmap step 2 fixed the timing bugs in the extraction code, but every
`timestamps.npy` written **before** the fix still carries the old errors.
This audit answers three questions for `odor_space_collab`:

1. Which timestamps files on disk are wrong, and how?
2. Which ThorSync episode truly belongs to which ThorImage movie?
3. Which recordings were never processed at all — and did any good ones
   slip through?

---

## 1. Which timestamps files are wrong?

Of **150 real movies** in processed_data (derivatives like `_tsub`/`_dsub`
excluded):

| count | state | meaning for analyses |
|---|---|---|
| **86** | legacy-shifted (#22) | every `stack_times[i]` is **one volume (~337 ms) late** |
| **17** | hand-rescued (#24) | every timestamp one raw frame (~17 ms) late + a fake final entry |
| **38** | correct | first-plane convention, nothing to do |
| 9 | odd / unreadable | listed in `report.md` "Odd files worth eyeballing" |

How files were classified: every honest `stack_times` entry is literally a
member of `frame_times`; the *index* of the first match tells you which code
produced the file (index 0 = correct first-plane; index 19 of 20 = the
legacy one-volume shift).

**The fix** (parked, awaiting go): re-extract from the raw h5 and write
**`timestamps_reextracted.npy`** next to the old file. `timestamps.npy` is
never overwritten; switching analyses over happens deliberately, later.
Worklist in `reextraction_worklist.csv`: **98 ready**, 8 needs-confirm
(`_redo`/`_neu` copies — each row suggests its raw movie), 2 blocked
(`2023-04-15/2/megamat_001_redo`: folder-name typo;
`2023-09-21/1/validation2f`: see below).

## 2. Which ThorSync belongs to which ThorImage?

Neither file names the other, and ThorSync records **no wall-clock time
anywhere** (h5 has zero attributes, object-header times zeroed, GCtr resets
per episode — see docs/timestamps.md "Validation"). The pairing was
re-derived from evidence:

- **Counter fingerprint** (strongest): `Experiment.xml` predicts the raw
  frame count; the episode's `FrameCounter` final value must slightly
  overrun it. Read cheaply (last value only). Unique hit ⇒ pairing proven.
- **Acquisition order**: when one protocol was run repeatedly (identical
  frame counts), ThorImage `uTime` order vs episode numbering disambiguates.
- **Time windows** (weak): many episode h5 mtimes were destroyed during the
  2022-era offload from the rig (uniform ~5-min spacings = transfer
  durations, not recording times), so this only corroborates.

Results (`pairing_audit.csv`), 327 raw acquisitions:

- **191 verified pairings** (130 by unique fingerprint, 61 by order).
- **Manifest** (`flat_linked_thor_acquisitions.json`): **0 wrong entries,
  65 missing ones** — all 65 recovered here.
- **Human logs** (`stimulus_info_*.yaml`, cross-checked in
  `stimulus_log_audit.csv`): 184 claims, **168 agree, 7 log errors** — each
  fingerprint-backed and explained: false-start episodes the log didn't
  count (2022-11-10, 2023-08-21), swapped neighbouring entries (2023-11-29,
  2023-12-06, 2023-12-19), and a ThorImage auto-rename (2023-04-11 fly 1
  logged `megamat1` twice; the second is folder `megamat1_001`).
- **`2023-09-21/1/validation2f`** is the one genuine mess: log says
  SyncData001, manifest+time say SyncData002, frame counts match neither.
  Probably an irregular/aborted recording — don't trust any pairing for it.

Trust ordering from now on: **file content > human log > manifest**.

## 3. Never processed — anything forgotten?

**77 streaming acquisitions have no processed folder**
(`never_processed.csv`, each with its log note attached). Most have a
recorded reason: brain died / drift / stopped early / explicit "don't
bother to analyze", or they're tests (`test_flyback*`, `pmt_test*`,
the 2023-09-08 "test" day) and paraffin controls.

**Possibly-good, never processed — with odor repeats** (the interesting ones):

| recording | protocol | notes |
|---|---|---|
| **2023-04-15/1 `megamat1`** | 17 odors × 3, volumetric | "nice strong responses, return to baseline; MB looks a little funny though" |
| **2023-10-17/2 `validation2j`** | 17 × 3 (config `20231017_234628`), volumetric, 181,476 frames | clean notes, complete |
| **2022-11-13/1 `megamat1_001`** | 17 × 3 (config `20221114_055808`), single-plane 4×-avg @ ~15 fps raw | full 25.6 min. ⚠️ repeats are **consecutive blocks** (AAA BBB…), not shuffled; effective rate ~3.75 fps |
| 2022-10-11/1 `megamat0_` | 3 shuffled blocks, 181,520 frames | ⚠️ "pin 44 might not be working!!!" |
| 2023-11-10/1 `validation2_weak0_001`/`_002` | repeats, quick ITI | weak-odor series, complete |

**Possibly-good but single presentations only:** both
`megamat0_single_repeats` flies (2022-10-10; "strong responses!"), both
2022-08-29 `validation1` flies, `validation2g_single_plane` (2023-10-03/3,
"signal looks great", 11 × 1), all three 2023-12-06 `validation2jwmh`
flies (17 × 1), 2023-09-14/1 `validation2d` (17 × 1, stopped early as a
precaution, "very strong responses").

Caveat: "never processed" = no same-named `timestamps.npy` in this
project's processed_data; something processed under a different name or in
`processed_data_tom` would show up here anyway.

---

## Decisions already made

- Re-extraction writes **`timestamps_reextracted.npy`**, never overwrites.
- `load_timestamps` will warn when loading a stale `timestamps.npy` that
  has a re-extracted sibling (to be implemented with the batch).
- Manifest is treated as a claim to verify, never as truth.

## Re-extraction results (2026-11-25)

**98/98 movies re-extracted successfully** (`reextraction_results.csv`;
`scripts/reextract_timestamps.py`). Every file passed strict count
validation + pairing fingerprints before being written; each contains a
`provenance` dict. The measured old−new first-stack deltas match the
predicted bug signatures: ~one volume period for the #22-shifted files
(0.34 s for 16+4-plane movies, 0.30 s for 18-plane, 0.17 s for 10-plane,
…), ~one raw frame (0.017 s) for the hand-rescued single-plane files. Two
outliers (0.59 s, 3.07 s) are movies whose *old* files were classified
"unrecognized"/garbage — the delta characterizes the old file's error, not
the new one. 8 movies logged benign warnings (fuzzy line-name fallback on
2023-09-12/13; one unpaired pulse edge dropped on three movies) — all
still validated.

## Parked next actions

1. ~~Re-extract the 98 ready movies~~ **done 2026-11-25** (see above).
2. Confirm the 8 `_redo`/`_neu` mappings (suggestions are in the worklist).
3. Optionally extract the never-processed shortlist above (creates new
   processed folders containing only timestamps).
4. Fix `datadirs.py` raw root (`/local/tensor` → `/local/tensor-archive`,
   roadmap step 3).
5. Migrate downstream analyses to `timestamps_reextracted.npy` +
   `plane_times` (roadmap step 5); `load_timestamps` already warns when a
   stale file is loaded.

## File guide

| file | contents |
|---|---|
| `FINDINGS.md` | this narrative (hand-written — not regenerated) |
| `report.md` | machine-generated tallies + flagged-item lists |
| `processed_timestamps_audit.csv` | every timestamps.npy, classified |
| `pairing_audit.csv` | every raw acquisition: evidence + verdict |
| `stimulus_log_audit.csv` | every logged pairing claim vs the evidence |
| `reextraction_worklist.csv` | the 98/8/2 re-extraction queue |
| `never_processed.csv` | the 77 unprocessed acquisitions + log notes |
