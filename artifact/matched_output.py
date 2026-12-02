"""Matched-output benchmark and reviewer's smoke test."""
import argparse
from bisect import bisect_left, bisect_right
import hashlib
import json
import platform
import random
import sys
import tracemalloc
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from policy_exact import compare_policies
from policy_domain_query import answer
from streaming_checker import verify

COHORTS = (
    'wdbc_logistic_isotonic_seed0',
    'digits_svc_sigmoid_seed0',
    'generated_rf_quantized_seed0',
    'plain_6h__manual_float64_endpoint',
)
STRICT = {'precision': 'strict'}
QUERY = dict(semantics='rational', kind='interval', lo='0.50', hi='0.70',
             left_closed=True, right_closed=True)


def direct_winner(profile, alpha):
    if not profile['has_positive']:
        return 0
    inclusive = profile['spec']['precision'] == 'inclusive'
    maximize_size = profile['spec']['objective'] == 'max_tp_max_n'
    best_key = (-1, 0)
    best_size = 0
    for candidate in profile['candidates']:
        precision = candidate['p']
        if precision > alpha or (inclusive and precision == alpha):
            size = candidate['n']
            key = (candidate['tp'], size if maximize_size else -size)
            if key > best_key:
                best_key, best_size = key, size
    return best_size


def suffix_winner(profile, alpha):
    if not profile['has_positive']:
        return 0
    if 'suffix_index' not in profile:
        maximize_size = profile['spec']['objective'] == 'max_tp_max_n'
        ordered = sorted(profile['candidates'], key=lambda candidate: candidate['p'])
        ratios = [candidate['p'] for candidate in ordered]
        winners = [0] * (len(ordered) + 1)
        best = (-1, 0)
        for index in range(len(ordered) - 1, -1, -1):
            candidate = ordered[index]
            size = candidate['n']
            priority = (candidate['tp'], size if maximize_size else -size)
            winners[index] = winners[index + 1]
            if priority > best:
                best = priority
                winners[index] = size
        profile['suffix_index'] = (ratios, winners)
    ratios, winners = profile['suffix_index']
    search = bisect_left if profile['spec']['precision'] == 'inclusive' else bisect_right
    return winners[search(ratios, alpha)]


def load_input(case):
    path = ROOT / 'inputs' / case['file']
    if hashlib.sha256(path.read_bytes()).hexdigest() != case['sha256']:
        raise ValueError(f'Input digest mismatch for {path.name}')
    with np.load(path, allow_pickle=False) as data:
        return data['y'], data['old'], data['ids'].tolist()


def measure(data, strict, method):
    y, scores, ids = data
    selectors = {'direct': direct_winner, 'suffix': suffix_winner}
    options = {'select_winner': selectors[method]} if method in selectors else {}
    start = perf_counter_ns()
    cert = compare_policies(y, scores, scores, ids=ids,
                            new_spec=STRICT if strict else None, **options)
    payload = json.dumps(cert, ensure_ascii=False, separators=(',', ':')).encode()
    decoded = json.loads(payload)
    verification = verify(y, scores, scores, ids, decoded)
    end = perf_counter_ns()
    assert verification['verified']
    query = answer(decoded, QUERY)
    query_time = (perf_counter_ns() - end) / 1e3
    return payload, query, (end - start) / 1e6, query_time


def describe(values):
    lower, upper = np.percentile(values, (25, 75))
    return {'median': float(np.median(values)), 'iqr': float(upper - lower)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--repetitions', type=int, default=15)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    records = json.loads((ROOT / 'inputs/manifest.json').read_text(encoding='utf-8'))['cases']
    by_id = {record['case_id']: record for record in records}
    first = load_input(by_id[COHORTS[0]])
    sweep = measure(first, True, 'sweep')
    direct = measure(first, True, 'direct')
    assert sweep[:2] == direct[:2] == measure(first, True, 'suffix')[:2]
    cert = json.loads(sweep[0])
    divergent = [cell for cell in cert['cells'] if not cell['equal']]
    assert len(divergent) == 6 and all(cell['lo'] == cell['hi'] for cell in divergent)
    assert cert['psc_exact'] == '0' and not cert['equivalent']
    if args.quick:
        print('PASS: six isolated mismatches, byte-identical certificates, independent verification')
        return
    randomizer = random.Random(20261129)
    rows, raw = [], []
    for name in COHORTS:
        data = load_input(by_id[name])
        for strict in (False, True):
            mode = 'strict' if strict else 'invariant'
            methods = ('direct', 'suffix', 'sweep')
            expected = {method: measure(data, strict, method) for method in methods}
            assert all(result[:2] == expected['sweep'][:2] for result in expected.values())
            cert = json.loads(expected['sweep'][0])
            pair = {method: [] for method in methods}
            for repetition in range(args.repetitions):
                for method in randomizer.sample(methods, len(methods)):
                    payload, query, elapsed, query_us = measure(data, strict, method)
                    assert (payload, query) == expected[method][:2]
                    record = dict(case=name, mode=mode, repetition=repetition,
                                  method=method, verified_ms=elapsed, query_us=query_us)
                    pair[method].append(record)
                    raw.append(record)
            row = dict(case=name, mode=mode, n=len(data[0]),
                       cuts=len(cert['critical_values']), equivalent=cert['equivalent'],
                       certificate_bytes=len(expected['sweep'][0]))
            for method in methods:
                tracemalloc.start()
                try:
                    result = measure(data, strict, method)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                assert result[:2] == expected[method][:2]
                row[method] = dict(
                    verified_ms=describe([item['verified_ms'] for item in pair[method]]),
                    query_us=describe([item['query_us'] for item in pair[method]]),
                    traced_peak_bytes=peak,
                )
            sweep_times = np.array([item['verified_ms'] for item in pair['sweep']])
            paired_ms = np.array([item['verified_ms'] for item in pair['suffix']]) - sweep_times
            bootstrap = np.random.default_rng(20261129).choice(
                paired_ms, size=(10000, len(paired_ms)), replace=True)
            row['suffix_minus_sweep_ms'] = {
                'median': float(np.median(paired_ms)),
                'ci95': np.percentile(np.median(bootstrap, axis=1), [2.5, 97.5]).tolist(),
            }
            rows.append(row)
            print(name, mode, 'PASS', flush=True)
    result = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                  repetitions=args.repetitions, summary=rows, timing_records=raw)
    (ROOT / 'results' / 'matched_output.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
