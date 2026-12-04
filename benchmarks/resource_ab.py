"""Linux A/B benchmark against an explicit baseline checkout, no external model.
Run in one dependency environment with separate subprocesses for each case.
Times are descriptive; exact outputs and coarse resource regressions are gates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def digest(value):
    return hashlib.sha256(repr(value).encode('utf-8')).hexdigest()


def timed(fn):
    wall, cpu = time.perf_counter(), time.process_time()
    result = fn()
    return result, (time.perf_counter() - wall) * 1000, (time.process_time() - cpu) * 1000


def worker(root, case, n, seed):
    sys.path.insert(0, str(root))
    import numpy as np
    from nexus_simple import EvidenceIndex, EmbedderConfig, NexusMemory, VectorDBConfig, VectorMemoryIndex
    rng = random.Random(seed)
    if case in ('memory', 'sqlite'):
        def embed(texts):
            v = np.random.default_rng(int(texts[0].split()[-1]) + seed).standard_normal((len(texts), 384))
            v[:, 0] = 0  # avoids ambiguity in the original legacy BLOB format
            return v.tolist()
        with tempfile.TemporaryDirectory() as folder:
            index = VectorMemoryIndex(VectorDBConfig(backend=case, db_path=str(Path(folder) / 'v.db')),
                                      EmbedderConfig(provider='callable', custom_fn=embed))
            items = [(i, f'turn_{i}', f'key {i}') for i in range(n)]
            _, ingest_ms, ingest_cpu = timed(lambda: index.add_many(items, 128))
            _, cold_ms, _ = timed(lambda: index.search('query 0', 5))
            for i in range(10):
                index.search(f'query {i+1}', 5)
            outputs, times, cpu = [], [], []
            for i in range(100):
                hits, w, c = timed(lambda: index.search(f'query {i%10+1}', 5))
                outputs.append([(h.turn_id, h.source, h.text, h.score) for h in hits]); times.append(w); cpu.append(c)
            index.close()
            disk = sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file())
            result = dict(digest=digest(outputs), ingest_ms=ingest_ms, ingest_cpu_ms=ingest_cpu,
                          cold_ms=cold_ms, median_ms=statistics.median(times), p95_ms=float(np.percentile(times, 95)),
                          cpu_ms=sum(cpu), disk_bytes=disk)
    elif case == 'bm25':
        idx = EvidenceIndex()
        idx.add('test', '\n'.join(f'Reactor {i} status {rng.choice(("green", "red", "blue"))} sensor {i%101}.' for i in range(n)))
        questions = [f'reactor status green sensor {i}' for i in range(25)] + ['missing', '', 'reactor status']
        idx.search(questions[0], 5)
        output, wall, cpu = timed(lambda: [idx.search(q, 5) for q in questions])
        result = dict(digest=digest(output), wall_ms=wall, cpu_ms=cpu)
    elif case == 'prefilter':
        text = ' '.join(f'Record {i}. reactor {rng.choice(("alpha", "beta", "gamma"))} code {rng.choice(("red", "green", "blue"))} term{rng.randrange(200000)}.' for i in range(n))
        text += '\nFinal question: reactor alpha code green.'
        with NexusMemory(embed_provider='hash_offline', use_bpcn=False) as mem:
            callback = lambda s, p: digest((s, p))
            mem.process_giant_query('reactor test. ' * 1500, callback, mode='prefilter')
            out, wall, cpu = timed(lambda: mem.process_giant_query(text, callback, mode='prefilter'))
        result = dict(digest=digest(out), wall_ms=wall, cpu_ms=cpu, chars=len(text))
    else:
        raise ValueError(case)
    result.update(case=case, n=n, seed=seed, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  python=platform.python_version(), numpy=np.__version__)
    print(json.dumps(result))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--candidate', type=Path, default=Path.cwd())
    p.add_argument('--out', type=Path, default=Path('artifacts/resource_ab.json'))
    p.add_argument('--n', type=int, default=12000)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--worker', nargs=4, metavar=('ROOT', 'CASE', 'N', 'SEED'))
    args = p.parse_args()
    if not sys.platform.startswith('linux'):
        p.error('RSS units and benchmark gates are defined for Linux only')
    if args.worker:
        root, case, n, seed = args.worker
        worker(Path(root), case, int(n), int(seed)); return
    if args.baseline is None or args.n < 1024 or args.repeats < 1:
        p.error('provide --baseline, n >= 1024 and repeats >= 1')
    roots = {'baseline': args.baseline.resolve(), 'candidate': args.candidate.resolve()}
    env = dict(os.environ, PYTHONHASHSEED='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    rows, failures, summary = [], [], []
    for case in ('memory', 'sqlite', 'bm25', 'prefilter'):
        for rep in range(args.repeats):
            names = list(roots); random.Random(rep + 42).shuffle(names); pair = {}
            for name in names:
                cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', str(roots[name]), case, str(args.n), str(42+rep)]
                row = json.loads(subprocess.check_output(cmd, env=env, text=True, timeout=180))
                row['profile'] = name; rows.append(row); pair[name] = row
                print(json.dumps(row), flush=True)
            if pair['baseline']['digest'] != pair['candidate']['digest']:
                failures.append(f'{case} repeat {rep}: output mismatch')
            if case == 'sqlite' and pair['candidate']['disk_bytes'] > pair['baseline']['disk_bytes'] * 1.05:
                failures.append(f'{case} repeat {rep}: DB grew by more than 5%')
        values = {name: statistics.median(r['peak_rss_mib'] for r in rows if r['case']==case and r['profile']==name) for name in roots}
        summary.append({'case':case,'peak_rss_mib':values})
        # Avoid noisy wall-clock thresholds. RSS is still a coarse process-level gate.
        if values['candidate'] > values['baseline'] * 1.15:
            failures.append(f'{case}: median peak RSS regression >15%')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'system':platform.platform(),'rows':rows,'summary':summary,'failures':failures}, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit('\n'.join(failures))


if __name__ == '__main__':
    main()
