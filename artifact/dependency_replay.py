"""Diagnose real SciPy version changes from hash-checked worker outputs."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from matched_output import ROOT, load_input
from policy_exact import at, compare_policies
from streaming_checker import verify

VERSIONS = ('1.15.3', '1.18.1')
INPUTS = ROOT / 'inputs' / 'version_inputs'
OUTPUTS = ROOT / 'results' / 'dependency'


def load_scores(version):
    directory = OUTPUTS / version
    meta = json.loads((directory / 'runtime.json').read_text())
    path = directory / 'scores.npz'
    assert meta['scipy'] == version
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['scores_sha256']
    with np.load(path, allow_pickle=False) as scores:
        return dict(scores)


def main():
    manifest = json.loads((INPUTS / 'manifest.json').read_text())
    old_scores, new_scores = map(load_scores, VERSIONS)
    grid = [Fraction(point, 100) for point in range(30, 91, 5)]
    rows = []
    for case in manifest['cases']:
        name = case['case_id']
        path = INPUTS / case['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == case['sha256']
        with np.load(path, allow_pickle=False) as data:
            y = data['y']
        ids = list(range(len(y)))
        old, new = old_scores[name], new_scores[name]
        cert = compare_policies(y, old, new, ids=ids)
        assert verify(y, old, new, ids, cert)['verified']
        (OUTPUTS / f'{name}.json').write_text(json.dumps(cert, indent=2))
        rows.append(dict(case=name, n=len(y), score_changes=int(np.count_nonzero(old != new)),
                         divergent=not cert['equivalent'], psc=cert['psc_exact'],
                         grid13_intersects=any(not at(cert, p)['equal'] for p in grid),
                         first_divergent_cell=next((c for c in cert['cells'] if not c['equal']), None)))
    (OUTPUTS / 'summary.json').write_text(json.dumps(rows, indent=2))
    print('version pairs:', len(rows), 'divergent:', sum(r['divergent'] for r in rows),
          'grid intersections:', sum(r['grid13_intersects'] for r in rows))


if __name__ == '__main__':
    main()
