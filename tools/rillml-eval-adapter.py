#!/usr/bin/env python3
"""Evaluator JSONL transport for the real rill-adaptive Rust process.

No model, policy, reward or metric computation lives here. A single reader
thread owns stdout; calls are serialized by the evaluator and matched by id.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


class AdaptiveAdapter:
    def __init__(self, argv, workdir, timeout=30):
        if len(argv) > 1 and argv[1].endswith('rillml-eval-adapter.py'):
            argv = argv[1:]
        if argv and argv[0].endswith('rillml-eval-adapter.py'):
            argv = argv[1:]
        runtime = None
        rest = []
        evidence_root = None
        i = 0
        while i < len(argv):
            if argv[i] == '--runtime':
                runtime = argv[i + 1]
                i += 2
            elif argv[i] == '--evidence-root':
                evidence_root = argv[i + 1]
                i += 2
            elif argv[i] == '--timeout':
                # Consumed by the Python transport, not by rill-adaptive.
                i += 2
            else:
                rest.append(argv[i])
                i += 1
        if not runtime or not Path(runtime).is_absolute():
            raise ValueError(f'absolute --runtime required: {runtime!r}')
        self.argv = [runtime, *rest]
        self.client_name = 'evaluator'
        self.partition = 'default'
        for index, arg in enumerate(rest):
            if arg == '--client-name' and index + 1 < len(rest):
                self.client_name = rest[index + 1]
            elif arg == '--partition' and index + 1 < len(rest):
                self.partition = rest[index + 1]
        self._decision_epoch = None
        self._next_decide_sequence = None
        self._durable_next_decide_sequence = None
        if evidence_root:
            self.workdir = Path(evidence_root) / f'session-{os.getpid()}-{uuid.uuid4().hex[:12]}'
            self.workdir.mkdir(parents=True, mode=0o700)
        else:
            self.workdir = Path(workdir)
        self.timeout = timeout
        self.state = self.workdir / 'runtime-state.json'
        self.trace_path = self.workdir / 'adapter-trace.jsonl'
        self.process = None
        self.start_count = 0
        self.stop_count = 0
        self._response = None
        self._error = None
        self._wake = threading.Event()
        self._closed = False
        self._reader = None
        self._start()

    def _start(self):
        previous = getattr(self, 'process', None)
        if previous is not None:
            raise RuntimeError(
                f'previous runtime PID {previous.pid} was not reaped before _start; '
                'refusing to race the state lock'
            )
        self.start_count += 1
        self._closed = False
        env = {k: os.environ[k] for k in ('PATH', 'SystemRoot', 'WINDIR', 'TMP', 'TEMP', 'LANG', 'LC_ALL') if k in os.environ}
        self.stderr = open(self.workdir / f'runtime-stderr-{self.start_count}.log', 'ab')
        self.process = subprocess.Popen(
            self.argv[:1] + ['serve', '--state', str(self.state), *self.argv[1:]],
            cwd=self.workdir, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr, bufsize=0,
        )
        with self.trace_path.open('ab') as trace:
            trace.write(json.dumps({
                'event': 'process_started', 'pid': self.process.pid,
                'startCount': self.start_count,
                'stateSha256': sha256(self.state) if self.state.exists() else None,
            }).encode() + b'\n')
        self._response = None
        self._error = None
        self._wake = threading.Event()
        self._reader = threading.Thread(target=self._read_stdout, args=(self.process,), daemon=True)
        self._reader.start()

    def _read_stdout(self, process):
        stdout = process.stdout
        try:
            while True:
                line = stdout.readline(1024 * 1024 + 1)
                if not line:
                    detail = ''
                    if process.poll() == 1 and self.state.exists():
                        try:
                            listings = subprocess.run(
                                ['lsof', str(self.state.with_name(self.state.name + '.rill-adaptive.lock'))],
                                capture_output=True, text=True, timeout=2, check=False,
                            )
                            detail = ' lsof=' + (listings.stdout or listings.stderr).strip()
                        except (OSError, subprocess.SubprocessError):
                            pass
                    self._error = ValueError(
                        f'runtime stdout EOF pid={process.pid} rc={process.poll()}{detail}'
                    )
                    self._wake.set()
                    return
                if len(line) > 1024 * 1024 or not line.endswith(b'\n'):
                    self._error = ValueError('invalid oversized runtime response')
                    self._wake.set()
                    return
                message = json.loads(line)
                self._response = message
                self._wake.set()
        except Exception as exc:
            self._error = exc
            self._wake.set()

    def call(self, method, **fields):
        request = {'request_id': uuid.uuid4().hex, 'method': method, **fields}
        raw = (json.dumps(request, separators=(',', ':'), allow_nan=False) + '\n').encode()
        with self.trace_path.open('ab') as trace:
            trace.write(json.dumps({'direction': 'request', 'pid': self.process.pid, 'request': request}).encode() + b'\n')
        self._response = None
        self._error = None
        self._wake.clear()
        self.process.stdin.write(raw)
        self.process.stdin.flush()
        if not self._wake.wait(self.timeout):
            # A late response must never be consumed by the next request.
            self.stop(graceful=False)
            raise TimeoutError(f'runtime {method} deadline; transport discarded')
        if self._error:
            error = self._error
            self.stop(graceful=False)
            raise error
        message = self._response
        if message.get('request_id') != request['request_id'] or set(message) not in ({'request_id', 'result'}, {'request_id', 'error'}):
            raise ValueError(f'response envelope/request id mismatch: {message}')
        with self.trace_path.open('ab') as trace:
            state_hash = sha256(self.state) if self.state.exists() else None
            trace.write(json.dumps({'direction': 'response', 'pid': self.process.pid, 'response': message, 'stateSha256': state_hash}).encode() + b'\n')
        if 'error' in message:
            raise RuntimeError(f"{method}: {message['error']}")
        return message['result']

    @staticmethod
    def _decision_scope_namespace(client_name, partition):
        encoded = json.dumps(
            [len(client_name.encode('utf-8')), client_name,
             len(partition.encode('utf-8')), partition],
            sort_keys=True, separators=(',', ':'), ensure_ascii=False,
        ).encode('utf-8')
        return hashlib.sha256(encoded).hexdigest()[:32]

    def _observe_evidence(self, evidence):
        epoch = evidence['decision_epoch']
        next_sequence = evidence['next_decide_request_sequence']
        if self._decision_epoch != epoch:
            self._next_decide_sequence = None
            self._durable_next_decide_sequence = None
        if (self._decision_epoch == epoch
                and self._durable_next_decide_sequence is not None
                and next_sequence < self._durable_next_decide_sequence):
            raise ValueError('durable Decide request sequence high-water mark moved backwards')
        self._decision_epoch = epoch
        self._next_decide_sequence = max(next_sequence, self._next_decide_sequence or 1)
        self._durable_next_decide_sequence = next_sequence
        # The frozen episode evaluator authenticates the original five-field
        # evidence object. Keep its report contract stable while retaining the
        # sequence/asset diagnostics internally and in the raw protocol trace.
        core = {
            'model_identity', 'decision_epoch', 'state_revision',
            'learning_updates', 'durable_sha256',
        }
        return {k: v for k, v in evidence.items() if k in core}

    @staticmethod
    def _evidence(value):
        fields = {
            'modelIdentity', 'decisionEpoch', 'stateRevision', 'learningUpdates',
            'durableSha256', 'nextDecideRequestSequence',
        }
        optional = {
            'activeAssetIdentity', 'activeExecutionMode',
            'activeProvenanceStatus', 'lastRollbackPolicyRestored',
        }
        if not fields.issubset(value) or not set(value).issubset(fields | optional):
            raise ValueError(f'invalid evidence fields: {value}')
        if type(value['nextDecideRequestSequence']) is not int or value['nextDecideRequestSequence'] < 1:
            raise ValueError('invalid nextDecideRequestSequence')
        return {
            'model_identity': value['modelIdentity'],
            'decision_epoch': value['decisionEpoch'],
            'state_revision': value['stateRevision'],
            'learning_updates': value['learningUpdates'],
            'durable_sha256': value['durableSha256'],
            'next_decide_request_sequence': value['nextDecideRequestSequence'],
        }

    def inspect(self):
        return self._observe_evidence(self._evidence(self.call('inspect')))

    def inspect_neural(self):
        """Read independent v8.3 counters; never alter legacy receipt fields."""
        result = self.call('inspect_neural')
        fields = {
            'mlpUpdates', 'encoderUpdates', 'headUpdates', 'historyRevision',
            'mlpSha256', 'encoderSha256', 'headSha256', 'optimizerSha256',
            'historySha256', 'durableSha256',
        }
        if not isinstance(result, dict) or set(result) != fields:
            raise ValueError(f'invalid inspect_neural fields: {result}')
        return result

    @staticmethod
    def _wire_view(view):
        return {
            'scenarioId': view['scenario_id'],
            'candidates': [
                {'id': c['id'], 'allowed': c['allowed'], 'features': c['features']}
                for c in view['candidates']
            ],
        }

    @staticmethod
    def _wire_outcome(outcome):
        return {
            'quality': outcome['quality'], 'actualCost': outcome['actual_cost'],
            'actualLatency': outcome['actual_latency'], 'slaTimeout': outcome['sla_timeout'],
        }

    def predict(self, view):
        return self.call('predict', view=self._wire_view(view))

    def decide(self, view, now_ms, probe_allowed):
        if self._decision_epoch is None:
            self.inspect()
        sequence = self._next_decide_sequence
        if sequence >= 2**64 - 1:
            raise ValueError('Decide request sequence exhausted')
        namespace = self._decision_scope_namespace(self.client_name, self.partition)
        request_id = f'r-{self._decision_epoch}-{sequence}-{namespace}'
        # Reserve before sending so an Unknown/transport failure cannot reuse
        # the same authorization sequence for a different logical view.
        self._next_decide_sequence = sequence + 1
        result = self.call(
            'decide', request_id=request_id, view=self._wire_view(view),
            now_ms=now_ms, probe_allowed=probe_allowed,
        )
        if set(result) != {'action_id', 'decision_id', 'state', 'decision_mode'}:
            raise ValueError('decision receipt shape')
        result['state'] = self._observe_evidence(self._evidence(result['state']))
        return result

    def feedback(self, decision_id, action_id, reward, now_ms, outcome, outcome_time_ms=None):
        request_id = uuid.uuid4().hex
        fields = {
            'request_id': request_id,
            'decision_id': decision_id, 'action_id': action_id, 'reward': reward,
            'now_ms': now_ms, 'outcome': self._wire_outcome(outcome),
        }
        if outcome_time_ms is not None:
            fields['outcome_time_ms'] = outcome_time_ms
        result = self.call('feedback', **fields)
        if set(result) != {'status', 'decision_id', 'action_id', 'state', 'observation_status'}:
            raise ValueError('feedback receipt shape')
        result['state'] = self._observe_evidence(self._evidence(result['state']))
        return result

    def restart(self):
        before = self.inspect()
        self.stop(graceful=True)
        self._start()
        self._closed = False
        after = self.inspect()
        if before != after:
            raise ValueError(f'restart evidence mismatch: {before} != {after}')
        self.stop_count += 1
        with self.trace_path.open('ab') as trace:
            trace.write(json.dumps({'event': 'restart', 'before': before, 'after': after, 'startCount': self.start_count}).encode() + b'\n')
        return {'status': 'restored', 'before': before, 'after': after}

    def stop(self, graceful=True):
        process = self.process
        if process is None:
            return
        if graceful and process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        if process.poll() is None:
            if graceful:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            else:
                process.kill()
        try:
            returncode = process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            returncode = process.wait()
        with self.trace_path.open('ab') as trace:
            trace.write(json.dumps({
                'event': 'process_reaped', 'pid': process.pid,
                'returncode': returncode,
                'stateSha256': sha256(self.state) if self.state.exists() else None,
            }).encode() + b'\n')
        for pipe in (process.stdin, process.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        reader = self._reader
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=1)
        if self.stderr is not None and not self.stderr.closed:
            self.stderr.close()
        self.process = None
        self._closed = True

    def close(self):
        if not self._closed:
            self.stop(graceful=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--state-dir', required=False, default=None)
    parser.add_argument('--timeout', type=float, default=30)
    args, unknown = parser.parse_known_args()
    adapter = AdaptiveAdapter(
        [sys.argv[0], '--runtime', args.runtime, *unknown],
        args.state_dir or os.getcwd(), timeout=args.timeout,
    )
    for line in sys.stdin.buffer:
        request = json.loads(line)
        rid = request['request_id']
        try:
            method = request['method']
            fields = {k: v for k, v in request.items() if k not in ('request_id', 'method')}
            if method == 'restart':
                result = adapter.restart()
            elif method == 'inspect':
                result = adapter.inspect()
            elif method == 'inspect_neural':
                result = adapter.inspect_neural()
            elif method == 'decide':
                result = adapter.decide(**fields)
            elif method == 'feedback':
                result = adapter.feedback(**fields)
            elif method == 'predict':
                result = adapter.predict(**fields)
            else:
                result = adapter.call(method, **fields)
            response = {'request_id': rid, 'result': result}
        except Exception as exc:
            print(json.dumps({'request_id': rid, 'error': str(exc)}, ensure_ascii=False), file=sys.stderr, flush=True)
            return 1
        sys.stdout.write(json.dumps(response, separators=(',', ':')) + '\n')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
