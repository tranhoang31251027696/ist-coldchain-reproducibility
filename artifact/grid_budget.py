"""Re-execute uniform grids against the unchanged executable-study oracle."""
import csv
import json
from fractions import Fraction
from pathlib import Path
from statistics import median
from collections import Counter
from time import perf_counter_ns

from matched_output import load_input
from program_evaluation import execute_program, modules
from independent_oracle import candidates, select
from policy_exact import DEFAULT

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results' / 'v2'
BUDGETS = (13, 25, 61)
LO = Fraction(3, 10)
HI = Fraction(9, 10)


def main():
    manifest = json.loads((ROOT / 'inputs/manifest.json').read_text(encoding='utf-8'))
    by_id = {record['case_id']: record for record in manifest['cases']}
    corpus = list(csv.DictReader((RESULTS / 'program_results.csv').open(newline='', encoding='utf-8')))
    variants = modules()
    detected = Counter()
    missed_shape = Counter()
    timings = {budget: [] for budget in BUDGETS}
    rows = []
    for record in corpus:
        name = record['program']
        module, source_sha = variants[name]
        assert source_sha == record['source_sha256']
        y, scores, _ = load_input(by_id[record['case_id']])
        expected = candidates(y, scores, DEFAULT)
        table = module.build(y, scores)
        positive = bool(y.sum())
        cert = json.loads((ROOT / record['certificate_file']).read_text(encoding='utf-8'))
        cuts = set(cert['critical_values'])
        bad = [probe['alpha'] for probe in cert['probes'] if not probe['conforms']]
        divergence = record['conformance_failure'] == 'True'
        assert divergence == bool(bad)
        found = {}
        for budget in BUDGETS:
            probes = [LO + (HI - LO) * i / (budget - 1) for i in range(budget)]
            start = perf_counter_ns()
            outcomes = []
            for alpha in probes:
                actual, _ = execute_program(module, table, alpha, positive, len(y))
                outcomes.append(actual != select(expected, alpha, positive, DEFAULT)[2])
            elapsed = (perf_counter_ns() - start) / 1e6
            found[budget] = any(outcomes)
            assert divergence or not found[budget]
            detected[budget] += found[budget]
            timings[budget].append(elapsed)
            rows.append(dict(case=record['case_id'], program=name, probes=budget,
                             divergent=divergence, detected=found[budget], probe_loop_ms=elapsed))
        assert found[13] == (record['grid_detected'] == 'True')
        if divergence and not found[13]:
            label = 'singleton_only' if set(bad) <= cuts else 'includes_open_interval'
            missed_shape[label] += 1
    result = dict(runs=len(corpus), nonconforming=sum(r['conformance_failure'] == 'True' for r in corpus),
                  detected=detected, grid13_miss_shapes=missed_shape,
                  median_probe_loop_ms={b: median(times) for b, times in timings.items()},
                  records=rows)
    (ROOT / 'results' / 'grid_budget.json').write_text(json.dumps(result, indent=2))
    print({key: value for key, value in result.items() if key != 'records'})


if __name__ == '__main__':
    main()
