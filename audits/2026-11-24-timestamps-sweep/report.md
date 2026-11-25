# Legacy timestamps sweep — 2026-11-24

> **Start with [FINDINGS.md](FINDINGS.md)** — the hand-written
> narrative. This file is regenerated tallies.

Read-only audit. processed_data: `/local/matrix/Remy-Data/projects/odor_space_collab/processed_data`; raw_data: `/local/tensor-archive/Remy/odor_space_collab/raw_data`;
manifest: `flat_linked_thor_acquisitions.json` (141 entries).

## timestamps.npy classification (146 primary movies, 48 _tsub derivatives)

- **86** × legacy_shifted (#22: one volume late)
- **38** × first_plane (ok)
- **17** × hand_rescued (#24: synthetic final entry)
- **1** × unrecognized (phase=9, stride=40, member=100%)
- **1** × unrecognized (phase=184, stride=370, member=100%)
- **1** × unrecognized (phase=19, stride=200, member=100%)
- **1** × unrecognized (only 90% of stack_times appear in frame_times)
- **1** × unrecognized (phase=17, stride=90, member=100%)

### Count checks (primary movies)

- stack_count_ok: {True: 142, False: 4}
- in_manifest: {True: 130, False: 16}

## Pairing audit (327 raw acquisitions)

- **117** × anatomy/zstack (no pairing expected)
- **85** × agrees (fp)
- **45** × manifest_missing (fp)
- **41** × agrees (order)
- **20** × manifest_missing (order)
- **13** × unmatched
- **6** × time_only (frame counts match no episode!)

### Flagged pairings (test/aborted acquisitions or genuinely unresolved)

- 2022-10-26/1/spontaneous: manifest=None time=None fp=None → unmatched
- 2022-10-26/1/test_flyback: manifest=None time=None fp=None → unmatched
- 2022-10-26/1/test_flyback_step3um: manifest=None time=None fp=None → unmatched
- 2022-10-26/2/test_flyback: manifest=None time=None fp=None → unmatched
- 2022-11-10/1/megamat0_001: manifest=None time=None fp=None → unmatched
- 2022-11-10/1/test_flyback_frames: manifest=None time=None fp=None → unmatched
- 2022-11-10/1/testing_flyback_frames: manifest=None time=None fp=None → unmatched
- 2022-11-10/1/testing_flyback_frames_001: manifest=None time=None fp=None → unmatched
- 2022-11-10/1/testing_flyback_frames_002: manifest=None time=None fp=None → unmatched
- 2023-09-08/2/test: manifest=None time=SyncData001 fp=None → time_only (frame counts match no episode!)
- 2023-09-08/2/test_001: manifest=None time=SyncData002 fp=None → time_only (frame counts match no episode!)
- 2023-09-14/2/validation2d: manifest=None time=None fp=None → unmatched
- 2023-09-18/1/test_fastz: manifest=None time=None fp=None → unmatched
- 2023-09-18/1/test_fastz_001: manifest=None time=SyncData001 fp=None → time_only (frame counts match no episode!)
- 2023-09-18/1/validation2e: manifest=None time=SyncData001 fp=None → time_only (frame counts match no episode!)
- 2023-09-18/2/validation2e: manifest=None time=SyncData001 fp=None → time_only (frame counts match no episode!)
- 2023-09-21/1/test_fastz: manifest=None time=None fp=None → unmatched
- 2023-09-21/1/validation2f: manifest=SyncData002 time=SyncData002 fp=None → time_only (frame counts match no episode!)
- 2023-10-17/1/fastz_test: manifest=None time=None fp=None → unmatched

## Stimulus-log cross-check (184 logged pairing claims from stimulus_info_*.yaml)

- **159** × agrees
- **6** × log_claim_unverified (audit has no pairing)
- **6** × agrees +duplicate_log_entry
- **4** × LOG_DISAGREES (audit evidence: fp)
- **3** × log_names_unknown_movie (typo/rename?)
- **2** × LOG_DISAGREES (audit evidence: fp) +duplicate_log_entry
- **2** × agrees (log name cosmetic)
- **1** × LOG_DISAGREES (audit evidence: order)
- **1** × agrees +duplicate_log_entry +duplicate_log_entry

### Flagged log entries

- 2022-11-10/fly1/megamat0_001 (log line 92): log says SyncData002, audit says None → log_claim_unverified (audit has no pairing)
- 2022-11-10/fly1/megamat0_002 (log line 102): log says SyncData002, audit says SyncData003 → LOG_DISAGREES (audit evidence: order)
- 2022-11-13/fly1/megamat_001 (log line 89): log says SyncData002, audit says None → log_names_unknown_movie (typo/rename?)
- 2023-04-11/fly1/megamat1 (log line 88): log says SyncData002, audit says SyncData001 → LOG_DISAGREES (audit evidence: fp) +duplicate_log_entry
- 2023-04-13/fly1/megamat_singleplane_001 (log line 119): log says SyncData004, audit says None → log_names_unknown_movie (typo/rename?)
- 2023-08-21/fly1/three_odor_test (log line 85): log says SyncData001, audit says SyncData002 → LOG_DISAGREES (audit evidence: fp)
- 2023-08-21/fly1/three_odor_test_001 (log line 103): log says SyncData002, audit says SyncData003 → LOG_DISAGREES (audit evidence: fp)
- 2023-09-11/fly1/pmt_test (log line 68): log says SyncData002, audit says None → log_names_unknown_movie (typo/rename?)
- 2023-09-14/fly2/validation2d (log line 75): log says SyncData001, audit says None → log_claim_unverified (audit has no pairing)
- 2023-09-18/fly1/validation2e (log line 85): log says SyncData001, audit says None → log_claim_unverified (audit has no pairing)
- 2023-09-18/fly2/validation2e (log line 105): log says SyncData001, audit says None → log_claim_unverified (audit has no pairing)
- 2023-09-21/fly1/validation2f (log line 84): log says SyncData001, audit says None → log_claim_unverified (audit has no pairing)
- 2023-11-03/fly3/anat_RHS (log line 171): log says SyncData_0002, audit says None → log_claim_unverified (audit has no pairing)
- 2023-11-29/fly2/validation2iwmh1 (log line 85): log says SyncData_0001, audit says SyncData_0002 → LOG_DISAGREES (audit evidence: fp) +duplicate_log_entry
- 2023-12-06/fly2/validation2jwmh (log line 110): log says SyncData_0002, audit says SyncData_0001 → LOG_DISAGREES (audit evidence: fp)
- 2023-12-19/fly2/validation2kwmh_single_repeat (log line 127): log says SyncData_0002, audit says SyncData_0001 → LOG_DISAGREES (audit evidence: fp)

## Never-processed streaming acquisitions (77) — see `never_processed.csv` (log notes included)


## Re-extraction worklist (98 ready, 10 blocked)

Broken primary movies with a verified ThorSync pairing — see `reextraction_worklist.csv`. Re-extraction writes `timestamps_reextracted.npy` next to the old file (never overwrites `timestamps.npy`).

- needs-confirm (copy of megamat1_001 -> SyncData002?): 2022-10-26/1/megamat1_001_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1 -> SyncData001?): 2022-10-26/2/megamat1_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1_calyx -> SyncData002?): 2023-04-11/2/megamat1_calyx_neu (hand_rescued (#24: synthetic final entry))
- needs-confirm (copy of megamat1 -> SyncData001?): 2023-04-11/2/megamat1_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1 -> SyncData001?): 2023-04-11/3/megamat1_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1_001 -> SyncData002?): 2023-04-13/1/megamat1_001_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1 -> SyncData001?): 2023-04-15/2/megamat1_redo (legacy_shifted (#22: one volume late))
- BLOCKED (no verified pairing): 2023-04-15/2/megamat_001_redo (legacy_shifted (#22: one volume late))
- needs-confirm (copy of megamat1_calyx_001 -> SyncData002?): 2023-05-10/2/megamat1_calyx_001_neu (hand_rescued (#24: synthetic final entry))
- BLOCKED (no verified pairing): 2023-09-21/1/validation2f (unrecognized (only 90% of stack_times appear in frame_times))

### Odd files worth eyeballing

- 2022-11-13/2/megamat1_001: unrecognized (phase=9, stride=40, member=100%)
- 2023-04-13/1/megamat1_lobes_002: unrecognized (phase=184, stride=370, member=100%)
- 2023-09-11/1/validation2c: unrecognized (phase=19, stride=200, member=100%)
- 2023-09-21/1/validation2f: unrecognized (only 90% of stack_times appear in frame_times)
- 2023-11-21/2/validation2iwmh1_single_plane: unrecognized (phase=17, stride=90, member=100%)

Note: `rye2p/datadirs.py` still points RAW at `/local/tensor/...`;
the data now lives under `/local/tensor-archive/...` (fix in step 3).
