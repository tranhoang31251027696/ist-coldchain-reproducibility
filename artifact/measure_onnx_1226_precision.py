"""Evaluate #1226 across exact minimum-precision cells on a frozen fixture."""
import argparse
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

import numpy as np

BEFORE = "e49fa02ed8afa460869ef9be9d03e27214d50278"
AFTER = "7caeebaedb4ff3ffc3407c8d6ddfd84f98660fff"
LOW, HIGH = F(3, 10), F(9, 10)


def commit(repo):
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        gitdir = repo / ".git"
        if gitdir.is_file():
            gitdir = repo / gitdir.read_text().strip().removeprefix("gitdir: ")
        head = (gitdir / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            raise ValueError("Use a detached checkout for the replay")
        return head


def worker(repo, fixture):
    sys.path.insert(0, str(repo))
    import onnx
    import onnxruntime as ort
    import skl2onnx
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    if not Path(skl2onnx.__file__).resolve().is_relative_to(repo):
        raise ValueError("Converter must be imported from the input checkout")
    # The parent process generated this temporary pickle during this run.
    with fixture.open("rb") as f:
        model, rows, thresholds = pickle.load(f)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    outputs = {}
    probabilities = {}
    for threshold in thresholds:
        model.best_threshold_ = threshold
        graph = to_onnx(
            model, initial_types=[("X", FloatTensorType([None, rows.shape[1]]))],
            options={"zipmap": False}, target_opset=18,
        )
        session = ort.InferenceSession(
            graph.SerializeToString(), sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        labels, proba = session.run(None, {"X": rows})
        labels = np.asarray(labels).ravel()
        probabilities[threshold.hex()] = np.asarray(proba)[:, 1].tolist()
        if labels.shape != (len(rows),) or not np.isin(labels, [0, 1]).all():
            raise ValueError("Expected one binary label per test row")
        outputs[threshold.hex()] = np.flatnonzero(labels == 1).tolist()
    return {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "ids": outputs, "probabilities": probabilities}


def measure(before, after, diagnostic_path=None):
    import sklearn
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split

    if (commit(before), commit(after)) != (BEFORE, AFTER):
        raise ValueError("Expected the #1226 parent and fix checkouts")
    X, y = make_classification(
        n_samples=1000, weights=[0.9, 0.1], class_sep=0.8, random_state=42,
    )
    X_train, X_test, y_train, _ = train_test_split(X, y, stratify=y, random_state=42)
    fit, cal, y_fit, y_cal = train_test_split(
        X_train, y_train, test_size=1 / 3, stratify=y_train, random_state=42,
    )
    model = TunedThresholdClassifierCV(
        RandomForestClassifier(random_state=0), scoring="balanced_accuracy",
    ).fit(fit, y_fit)
    X_test = X_test.astype(np.float32)
    scores = model.estimator_.predict_proba(cal.astype(np.float32))[:, 1]
    candidates = []
    for score in np.unique(scores):
        labels = y_cal[scores >= score]
        tp = int(labels.sum())
        candidates.append((tp, len(labels), float(score), F(tp, len(labels))))

    # Recall has a constant denominator over calibration candidates.
    def choose(alpha):
        return max((entry for entry in candidates if entry[3] >= alpha), default=None)

    cuts = sorted({LOW, HIGH} | {p for _, _, _, p in candidates if LOW < p < HIGH})
    points = [(a, a, a) for a in cuts]
    intervals = [(a, b, (a + b) / 2) for a, b in zip(cuts, cuts[1:])]
    grid = [LOW + (HIGH - LOW) * i / 12 for i in range(13)]
    all_probes = {alpha: choose(alpha) for _, _, alpha in points + intervals}
    all_probes.update({alpha: choose(alpha) for alpha in grid})
    thresholds = sorted({c[2] for c in all_probes.values() if c is not None})
    reference = {}
    for threshold in thresholds:
        model.best_threshold_ = threshold
        reference[threshold.hex()] = np.flatnonzero(model.predict(X_test) == 1).tolist()
    with tempfile.TemporaryDirectory(prefix="onnx1226-") as temp:
        fixture = Path(temp) / "fixture.pkl"
        with fixture.open("wb") as f:
            pickle.dump((model, X_test, thresholds), f)
        old, new = [
            json.loads(subprocess.check_output(
                [sys.executable, str(Path(__file__).resolve()), str(repo), "--fixture", str(fixture)],
                text=True,
            ))
            for repo in (before, after)
        ]
    if (old["onnx"], old["onnxruntime"]) != (new["onnx"], new["onnxruntime"]):
        raise ValueError("ONNX environments differ")

    if diagnostic_path is not None:
        native_scores = model.estimator_.predict_proba(X_test)[:, 1]
        with diagnostic_path.open("w", encoding="utf-8") as stream:
            for threshold in thresholds:
                key = threshold.hex()
                runtime_scores = np.asarray(new["probabilities"][key], dtype=np.float32)
                exported_threshold = np.float32(threshold)
                old_ids, fixed_ids, native_ids = map(
                    set, (old["ids"][key], new["ids"][key], reference[key]),
                )
                if fixed_ids != set(np.flatnonzero(runtime_scores >= exported_threshold)):
                    raise ValueError("Fixed ONNX labels depart from the exported comparison")
                if native_ids != set(np.flatnonzero(native_scores >= threshold)):
                    raise ValueError("Native labels depart from the reference comparison")
                for row in sorted(fixed_ids ^ native_ids):
                    record = {
                        "threshold": threshold,
                        "row_id": row,
                        "native_score": float(native_scores[row]),
                        "onnx_score": float(runtime_scores[row]),
                        "exported_threshold": float(exported_threshold),
                        "native_positive": row in native_ids,
                        "native_float32_positive": bool(np.float32(native_scores[row]) >= exported_threshold),
                        "fixed_positive": row in fixed_ids,
                        "parent_positive": row in old_ids,
                    }
                    stream.write(json.dumps(record) + "\n")

    def describe(alpha):
        choice = all_probes[alpha]
        if choice is None:
            return dict(alpha=str(alpha), threshold=None, changed_ids=[], before_mismatch_ids=[],
                        after_mismatch_ids=[], symmetric_difference=0)
        tp, count, threshold, precision = choice
        key = threshold.hex()
        a, b, ref = map(set, (old["ids"][key], new["ids"][key], reference[key]))
        return dict(alpha=str(alpha), threshold=threshold, calibration_tp=tp, calibration_selected=count,
                    calibration_precision=str(precision), before_count=len(a), after_count=len(b),
                    reference_count=len(ref), changed_ids=sorted(a ^ b),
                    before_mismatch_ids=sorted(a ^ ref), after_mismatch_ids=sorted(b ^ ref),
                    symmetric_difference=len(a ^ b))

    cells = [dict(lower=str(a), upper=str(b), **describe(alpha))
             for a, b, alpha in sorted(points + intervals)]
    divergent = [cell for cell in cells if cell["changed_ids"]]
    affected_grid = [describe(alpha) for alpha in grid]
    length = sum((F(cell["upper"]) - F(cell["lower"]) for cell in divergent), F(0))
    singleton_only = [cell["alpha"] for cell in divergent if cell["lower"] == cell["upper"]
                      and not any(other["lower"] != other["upper"]
                                  and cell["alpha"] in (other["lower"], other["upper"])
                                  for other in divergent)]
    return dict(
        before=BEFORE, after=AFTER, python=platform.python_version(), platform=platform.platform(),
        numpy=np.__version__, sklearn=sklearn.__version__, onnx=new["onnx"],
        onnxruntime=new["onnxruntime"], fit_rows=len(fit), calibration_rows=len(cal),
        held_out_rows=len(X_test), selection="max calibration true positives, then selected count, then threshold",
        domain=[str(LOW), str(HIGH)], cut_count=len(cuts), distinct_export_thresholds=len(thresholds),
        feasibility="exact rational precision >= alpha, abstain in wrapper if no candidate",
        psc=str(length / (HIGH - LOW)), any_divergence=bool(divergent),
        isolated_divergent_points=singleton_only,
        grid13_detected=any(row["changed_ids"] for row in affected_grid),
        post_fix_matches_reference=not any(cell["after_mismatch_ids"] for cell in cells),
        cells=cells, grid13=affected_grid, old_onnx_ids=old["ids"],
        new_onnx_ids=new["ids"], sklearn_ids=reference,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--diagnostics", type=Path)
    args = parser.parse_args()
    if args.fixture:
        print(json.dumps(worker(args.before.resolve(), args.fixture)))
    else:
        report = json.dumps(measure(args.before.resolve(), args.after.resolve(), args.diagnostics), indent=2)
        if args.output:
            args.output.write_text(report + "\n", encoding="utf-8")
        else:
            print(report)
