"""Run PR #1226 and its parent against the same fitted estimator."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TunedThresholdClassifierCV, train_test_split

PARENT = "e49fa02ed8afa460869ef9be9d03e27214d50278"
FIX = "7caeebaedb4ff3ffc3407c8d6ddfd84f98660fff"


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

def worker(repo):
    sys.path.insert(0, str(repo))
    import onnxruntime as ort
    import skl2onnx
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import FloatTensorType

    assert Path(skl2onnx.__file__).resolve().is_relative_to(repo)
    X, y = make_classification(
        n_samples=1000, weights=[0.9, 0.1], class_sep=0.8, random_state=42
    )
    X_train, X_test, y_train, _ = train_test_split(
        X, y, stratify=y, random_state=42
    )
    model = TunedThresholdClassifierCV(
        RandomForestClassifier(random_state=0), scoring="balanced_accuracy"
    ).fit(X_train, y_train)
    X_test = X_test.astype(np.float32)
    exported = to_onnx(
        model, initial_types=[("X", FloatTensorType([None, X_test.shape[1]]))],
        options={"zipmap": False}, target_opset=18,
    )
    session = ort.InferenceSession(
        exported.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return {
        "commit": commit(repo),
        "sklearn": sklearn_version,
        "runtime": ort.__version__,
        "threshold": float(model.best_threshold_),
        "reference": model.predict(X_test).tolist(),
        "onnx": session.run(None, {"X": X_test})[0].ravel().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    args = parser.parse_args()
    if args.after is None:
        print(json.dumps(worker(args.before.resolve())))
        return
    before, after = args.before.resolve(), args.after.resolve()
    if (commit(before), commit(after)) != (PARENT, FIX):
        parser.error("Expected exact #1226 fix checkout and its first parent")
    old, new = [
        json.loads(subprocess.check_output([sys.executable, __file__, str(repo)], text=True))
        for repo in (before, after)
    ]
    for key in ("sklearn", "runtime", "threshold", "reference"):
        if old[key] != new[key]:
            raise ValueError(f"Unmatched experiment attribute: {key}")
    ref = np.asarray(old["reference"])
    a, b = np.asarray(old["onnx"]), np.asarray(new["onnx"])
    if not (ref.shape == a.shape == b.shape == (250,)):
        raise ValueError("Expected one label per row for all 250 test samples")
    result = {
        "before": old["commit"], "after": new["commit"],
        "sklearn": new["sklearn"], "onnxruntime": new["runtime"],
        "threshold": new["threshold"], "n": len(ref),
        "before_positive_ids": np.flatnonzero(a == 1).tolist(),
        "after_positive_ids": np.flatnonzero(b == 1).tolist(),
        "reference_positive_ids": np.flatnonzero(ref == 1).tolist(),
        "changed_ids": np.flatnonzero(a != b).tolist(),
        "before_mismatch_ids": np.flatnonzero(a != ref).tolist(),
        "after_mismatch_ids": np.flatnonzero(b != ref).tolist(),
    }
    print(json.dumps(result, indent=2))
    if not result["before_mismatch_ids"] or result["after_mismatch_ids"]:
        raise SystemExit("Expected pre-fix disagreement and post-fix parity were not both observed")


if __name__ == "__main__":
    main()
