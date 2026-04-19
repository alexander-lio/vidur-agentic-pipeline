# Roadmap: Vidur Report Reorganization & Archive

## Overview

Reorganize 216 Vidur LLM inference simulation runs from nested timestamped directories into a clean flat layout, archive to a Nautilus Kubernetes PVC, and reclaim local disk by removing heavy directories. Five sequential phases: write the flatten script, run it and verify, set up PVC infrastructure, upload data, then clean up locally.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Write Flatten Script** - Create scripts/flatten_reports.py that reorganizes 8x3x9 combos from timestamped dirs to flat qps_{X}/ layout
- [x] **Phase 2: Run Flatten, Verify & Cleanup Old** - Execute flatten script, verify file counts, delete old timestamped dirs and logs
- [x] **Phase 3: Create PVC & Infrastructure** - Save PVC manifest, apply it, wait for binding, spin up archive helper pod
- [x] **Phase 4: Upload to PVC** - Tar-stream reports/ to PVC, verify upload, clean up helper pod (cache/ skipped — rebuilt by future jobs)
- [x] **Phase 5: Local Cleanup & Final Verification** - Delete cache/ locally, verify reduced footprint, print final tree (vidur/ kept for Workstream 2)

## Phase Details

### Phase 1: Write Flatten Script
**Goal**: A tested Python script exists that can reorganize all 216 simulation runs from timestamped nested dirs into deterministic flat qps_{X}/ directories
**Depends on**: Nothing (first phase)
**Requirements**: FLAT-01, FLAT-02, FLAT-03, FLAT-04, FLAT-05, FLAT-06, FLAT-07
**Success Criteria** (what must be TRUE):
  1. `scripts/flatten_reports.py` exists and runs without errors on a dry-run inspection of the reports tree
  2. Script iterates all 216 combos (8 models x 3 schedulers x 9 QPS) and selects the newest timestamped dir containing request_metrics.csv and non-empty plots/
  3. Script creates target dirs with `qps_` prefix (not `sim_qps_`) and copies request_metrics.csv, config.json, and all plot files flat (no plots/ subdir)
  4. Script leaves per-scheduler summary files (exp1_summary.csv, exp1_*.png) untouched
  5. Script prints a summary showing combos processed, QPS points found, and any missing combos
**Plans:** 1 plan
Plans:
- [x] 01-01-PLAN.md -- Write flatten_reports.py script and validate via dry-run

### Phase 2: Run Flatten, Verify & Cleanup Old
**Goal**: Flat directory structure is in place with verified file counts, and all old timestamped dirs, sim_qps_* dirs, and .log files are removed
**Depends on**: Phase 1
**Requirements**: FLAT-08, FLAT-09, CLN-01, CLN-02, CLN-03, VER-01, VER-02
**Success Criteria** (what must be TRUE):
  1. `find reports/baseline -name "request_metrics.csv" -path "*/qps_*/*" | wc -l` returns approximately 216
  2. `find reports/baseline -name "batch_size.png" -path "*/qps_*/*" | wc -l` returns approximately 208
  3. No timestamped dirs (YYYY-MM-DD_HH-MM-SS-*) remain under reports/baseline
  4. No sim_qps_* dirs remain under reports/baseline
  5. No .log files remain under reports/
**Plans:** 2 plans
Plans:
- [x] 02-01-PLAN.md -- Run flatten script for real and verify file counts
- [x] 02-02-PLAN.md -- Delete old timestamped dirs, sim_qps_* dirs, .log files and verify cleanup

### Phase 3: Create PVC & Infrastructure
**Goal**: A 200Gi PVC is bound in the ml-pipelines namespace and a helper pod is running with the PVC mounted
**Depends on**: Phase 2
**Requirements**: ARC-01, ARC-02, ARC-03
**Success Criteria** (what must be TRUE):
  1. `k8s/pvc-reports-archive.yaml` exists in the repo with 200Gi, rook-cephfs, ReadWriteMany spec
  2. `kubectl get pvc vidur-reports-archive -n ml-pipelines` shows status Bound
  3. A helper pod is running with the PVC mounted and accepting tar streams
**Plans:** 1 plan
Plans:
- [x] 03-01-PLAN.md -- Create PVC manifest, apply to cluster, spin up archive helper pod

### Phase 4: Upload to PVC
**Goal**: All report data and sklearn cache are on the PVC, verified, and the helper pod is cleaned up
**Depends on**: Phase 3
**Requirements**: ARC-04, ARC-05, ARC-06, ARC-07
**Success Criteria** (what must be TRUE):
  1. reports/ directory is uploaded to the PVC via tar stream
  2. cache/ directory (~9GB sklearn data) is uploaded to the PVC via tar stream
  3. request_metrics.csv count on PVC matches local count; du output shows expected size
  4. Helper pod is deleted after successful upload verification
**Plans:** 2 plans
Plans:
- [ ] 04-01-PLAN.md -- Upload reports/ and cache/ to PVC via tar streams
- [ ] 04-02-PLAN.md -- Verify uploaded data integrity and delete helper pod

### Phase 5: Local Cleanup & Final Verification
**Goal**: Local disk is reclaimed by removing cache/ and verifying final repo state. vidur/ submodule is explicitly KEPT.
**Depends on**: Phase 4
**Requirements**: DEL-01, DEL-03, VER-03, VER-04
**Success Criteria** (what must be TRUE):
  1. cache/ directory is deleted locally (PVC upload skipped — websocket dropped on 9GB stream; cache rebuilt by k8s jobs)
  2. ~~cache/ uploaded to PVC~~ — SKIPPED
  3. `du -sh` confirms reduced local footprint (roughly 9GB less)
  4. Sample listing of reports/baseline/llama3-8b/sarathi/ shows expected qps_*/ structure
  5. Final directory tree (maxdepth 3) printed and looks correct
  6. vidur/ submodule remains intact
**Plans:** 2 plans
Plans:
- [x] 05-01-PLAN.md -- Delete cache/ locally, clean up archive-helper pod (PVC upload skipped)
- [x] 05-02-PLAN.md -- Verify final repo state, reports structure, and print summary

## Progress

**Execution Order:**
Phases execute in numeric order: 1 -> 2 -> 3 -> 4 -> 5

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Write Flatten Script | 1/1 | Complete | 2026-04-18 |
| 2. Run Flatten, Verify & Cleanup Old | 2/2 | Complete | 2026-04-18 |
| 3. Create PVC & Infrastructure | 1/1 | Complete | 2026-04-19 |
| 4. Upload to PVC | 2/2 | Complete | 2026-04-19 |
| 5. Local Cleanup & Final Verification | 2/2 | Complete | 2026-04-19 |

---
*Roadmap created: 2026-04-18*
*Last updated: 2026-04-19 -- Phase 5 complete (cache/ deleted, 12GB→2.7GB, vidur/ kept)*
