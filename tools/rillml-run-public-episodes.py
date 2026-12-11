#!/usr/bin/env python3
"""Run packaged public development episodes against the real Rust adapter.
This is NOT the fresh independent holdout evaluator.
"""
import argparse, importlib.util, json, pathlib, sys

PACK = pathlib.Path('/tmp/rillml-dev-pack-v7/RillML_1.6-1.9_Development_Pack_v7')
sys.path.insert(0, str(PACK / 'tools'))
import corpus_v4 as c
import episodes_v5 as ep
import online_v6 as online


def load_adapter(path):
    spec = importlib.util.spec_from_file_location('rillml_real_adapter', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AdaptiveAdapter


def evidence(x):
    return ep.evidence_state(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', default=str(PACK / 'corpus/episodes.jsonl'))
    p.add_argument('--initial-state', required=True)
    p.add_argument('--runtime', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--model-trust-key', required=True)
    p.add_argument('--configuration', required=True)
    p.add_argument('--workdir', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--only-kind')
    p.add_argument('--kinds', help='comma-separated kind allowlist')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--no-probes', action='store_true')
    a = p.parse_args()
    rows, _ = c.load(a.episodes)
    initial = evidence(c.read_json(a.initial_state))
    adapter_cls = load_adapter(str(pathlib.Path(__file__).with_name('rillml-eval-adapter.py')))
    groups = {}
    for row in rows:
        groups.setdefault(row['episode_id'], []).append(row)
    work = pathlib.Path(a.workdir); work.mkdir(parents=True, exist_ok=True)
    output = pathlib.Path(a.output)
    if output.exists():
        raise ValueError('output exists')
    reports = {}
    for index, (eid, group) in enumerate(groups.items()):
        if a.only_kind and group[0]['kind'] != a.only_kind:
            continue
        if a.kinds and group[0]['kind'] not in a.kinds.split(','):
            continue
        if a.limit and index >= a.limit:
            break
        session = work / eid
        session.mkdir(parents=True, exist_ok=True)
        argv = [
            sys.executable, str(pathlib.Path(__file__).with_name('rillml-eval-adapter.py')),
            '--runtime', str(pathlib.Path(a.runtime).resolve()),
            '--model', a.model, '--model-trust-key', a.model_trust_key,
            '--configuration', a.configuration, '--logical-clock',
        ]
        adapter = adapter_cls(argv, session)
        try:
            report = online.run(group, adapter, 'candidate', initial, not a.no_probes)
            reports[eid] = report
            print(eid, 'regret', round(report['mean_regret'], 5), 'coverage', round(report['coverage'], 3),
                  'learned', report['learning_updates_verified_by_receipt'], 'restarts', report['restarts'],
                  'recovery', report['recovery_steps'], flush=True)
        finally:
            adapter.close()
    output.write_text(json.dumps({'qualification': 'public development only; not fresh holdout', 'reports': reports}, allow_nan=False, indent=2) + '\n')


if __name__ == '__main__':
    main()
