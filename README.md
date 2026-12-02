# Exact Policy-Aware Regression Diagnosis for Precision-Constrained Threshold Selectors

This repository contains the revision-level reference implementation, certificate
checker, benchmark drivers, and pinned SciPy and ONNX replay scripts. The project-owned code is MIT-licensed. See
artifact/LICENSE and artifact/THIRD_PARTY_NOTICES.md for source terms.

## Run the checks

Use Python 3.11 with assertions enabled. Obtain IST_Zenodo_Dataset.zip from the
companion data release and extract it into this repository root. Both archives
use artifact/ paths so the data overlay needs no file renaming. The dataset DOI
can be added to the repository description after the record is published.

    python -m pip install -r requirements.txt
    python artifact/matched_output.py --quick

The quick check uses the WDBC fixture, independently verifies the certificates,
and reports six isolated mismatches. The checked-in Windows timing record is in
the data bundle. To rerun the eight-configuration benchmark with 25 repetitions,
work on a copy because the command updates artifact/results/matched_output.json.

    python artifact/matched_output.py --repetitions 25

Other revision-level checks:

    python artifact/program_evaluation.py
    python artifact/grid_budget.py
    python artifact/scipy_documented_defect.py
    python artifact/dependency_replay.py

The latter replays bundled SciPy score archives. For new score archives use
artifact/version_worker.py in each separately pinned environment: SciPy 1.15.3,
NumPy 1.26.4 and Python 3.11; or SciPy 1.18.1, NumPy 2.3.5 and Python 3.13.
Run the worker with --expected VERSION --out artifact/results/dependency/VERSION.

To replay ONNX #1226, use a dedicated Python 3.11 environment with NumPy 1.26.4,
scikit-learn 1.9.1, ONNX 1.23.2 and ONNX Runtime 1.32.0. Use two checkouts of
https://github.com/onnx/sklearn-onnx at the commits in artifact/onnx_1226_manifest.json.
Pass their paths as BEFORE and AFTER:

    python artifact/replay_onnx_1226.py BEFORE AFTER
    python artifact/measure_onnx_1226_precision.py BEFORE AFTER --output replay_results.json --diagnostics boundary_diagnostics.jsonl

The original 33-stage historical pipeline has its own archives and evidence in
the manuscript submission bundle.

## Provenance

Source submission bundle SHA-256: 65096484395820778992495dbed0bd7bd817170b9507a6fcd53f5f27a29feb28

SHA256SUMS_CODE lists the files distributed in this code archive.
