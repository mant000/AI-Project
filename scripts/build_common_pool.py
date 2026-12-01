"""Freeze a common rule pool using discovery-only route equivalence, never quality.

Run on the Linux GPU host. Imports used by the selection/recovery tests need no
Torch, CUDA, or Linux resource module. Only probe_instances.json is read from
--prepare; screening, development, and final instances are never loaded here.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from tsp.programs import canonical_program

SYSTEM = ('Design a pure numeric edge-priority rule for Euclidean TSP guided '
          'local search. Return only the requested arithmetic expression. '
          'No prose, imports, comments, assignments, or additional functions.')
TASK = '''The solver penalizes a maximum-priority edge of its CURRENT tour and then
performs best-improvement 2-opt. Propose one concise, numerically safe rule.
d is the array of current edge lengths; p is their nonnegative penalty counts.
mean_d/max_d are the current-tour mean/maximum lengths, lam is the GLS penalty
weight, progress=log1p(penalty events), stagnation=log1p(stagnation sweeps), and
best_ratio=best/current original tour length. Standard GLS is d/(1+p).
Use only + - * / ** and bare sqrt, log1p, exp, minimum, maximum, abs, clip.
No np prefix, attributes, indexing, conditionals, loops, or assignments.
At most 96 AST nodes; finite constants of magnitude <=100; literal powers of
magnitude <=4. Scalar expressions broadcast. Return ONE expression on ONE line.
This is a predeclared proposal schedule: no measured quality, previous output,
or selected rule is available. Invalid and duplicate outputs consume slots.
'''
STRATEGIES = (
    'Vary the strength and curvature of the nonnegative penalty denominator.',
    'Use centered edge lengths while retaining a safe penalty denominator.',
    'Combine two simple distance/penalty terms with fixed positive weights.',
    'Use bounded progress to vary penalty sensitivity smoothly.',
    'Use bounded stagnation to vary the balance of long edges and penalties.',
    'Normalize distances by current mean or maximum using safe denominators.',
    'Use sqrt or log1p of nonnegative penalty counts in a simple rule.',
    'Use bounded best_ratio to blend two concise distance/penalty expressions.',
)
PREFILL = 'def priority(d, p, mean_d, max_d, lam, progress, stagnation, best_ratio):\n    return '


def stamp():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 ** 2), b''):
            h.update(chunk)
    return h.hexdigest()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    try:
        with temporary.open('wb') as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, allow_nan=False) + '\n').encode())


def immutable(path, value):
    """A completed record must never silently change on recovery."""
    if Path(path).exists():
        if read(path) != value:
            raise ValueError(f'Immutable record mismatch: {path}')
    else:
        atomic(path, value)


def append(path, value):
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(value, allow_nan=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def messages_for(seed_position, index):
    strategy = (index + seed_position) % len(STRATEGIES)
    return [dict(role='system', content=SYSTEM),
            dict(role='user', content=TASK + '\nFixed strategy: ' + STRATEGIES[strategy])]


def validate_config(cfg):
    for field in ('proposals_per_seed', 'max_pool', 'workers'):
        if type(cfg[field]) is not int or cfg[field] < 1:
            raise ValueError(f'{field} must be a positive integer')
    seeds = cfg['generation_seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError('generation_seeds must be distinct nonnegative integers')
    # The sampling map seed*1000+index must be one-to-one.
    if cfg['proposals_per_seed'] > 1000:
        raise ValueError('At most 1000 proposals per seed are supported')
    probe_seeds = cfg.get('probe_solver_seeds', [0])
    if not probe_seeds or len(set(probe_seeds)) != len(probe_seeds):
        raise ValueError('probe_solver_seeds must be nonempty and distinct')
    if not cfg['manual_rules']:
        raise ValueError('manual_rules must be a nonempty ordered list')
    for expression in cfg['manual_rules']:
        canonical_program(expression)
    if cfg.get('inference_compute_dtype', 'bfloat16') not in ('bfloat16', 'float16'):
        raise ValueError('Unsupported inference_compute_dtype')


def validate_probes(items, cfg):
    if not isinstance(items, list) or not items:
        raise ValueError('probe_instances.json must be a nonempty instance array')
    ids = [row['instance_id'] for row in items]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate probe instance IDs')
    for row in items:
        n = row['nodes']
        if type(n) is not int or str(n) not in cfg['delta_budget_by_nodes']:
            raise ValueError('Missing work cap for a probe size')
        if len(row['coords']) != n or any(len(xy) != 2 or not all(math.isfinite(x) for x in xy) for xy in row['coords']):
            raise ValueError('Invalid probe coordinates')
        if not math.isfinite(row['reference_length']) or row['reference_length'] <= 0:
            raise ValueError('Invalid probe reference length')
        if not isinstance(row['project_use'], str):
            raise ValueError('Probe project_use is required')


def freeze_protocol(out, cfg_path, manifest_path, probe_path, sources):
    """Freeze input bytes and execution sources before the first probe/generation."""
    record = dict(protocol=read(cfg_path), config_sha256=digest(cfg_path),
                  model_manifest_sha256=digest(manifest_path), probe_instances_sha256=digest(probe_path),
                  source_sha256={p.relative_to(CODE).as_posix(): digest(p) for p in sources},
                  prompt_schedule=dict(system=SYSTEM, task=TASK, strategies=list(STRATEGIES),
                                       assignment='(candidate_index + seed_list_position) modulo 8', prefill=PREFILL),
                  selection='manual list order, then generation seed list order and candidate index; first source and route-vector occurrence; no quality ranking',
                  recovery='completed records immutable; interrupted started slots consume budget without retry',
                  parameter_training=False, screening_read=False, development_read=False, final_opened=False)
    path = out / 'protocol_frozen.json'
    if path.exists():
        prior = read(path)
        for key, value in record.items():
            if prior.get(key) != value:
                raise ValueError(f'Frozen protocol changed: {key}')
        for relative, expected in record['source_sha256'].items():
            if digest(out / 'executed_source' / relative) != expected:
                raise ValueError(f'Executed source changed: {relative}')
        for name, expected in (('config.json', record['config_sha256']), ('model_manifest.json', record['model_manifest_sha256'])):
            if digest(out / 'inputs' / name) != expected:
                raise ValueError(f'Frozen input copy changed: {name}')
    else:
        if any((out / name).exists() for name in ('candidates', 'generations', 'probes', 'completed.json', 'pool_frozen.json')):
            raise ValueError('Existing experiment records have no frozen protocol')
        for source in sources:
            atomic_bytes(out / 'executed_source' / source.relative_to(CODE), source.read_bytes())
            if digest(out / 'executed_source' / source.relative_to(CODE)) != record['source_sha256'][source.relative_to(CODE).as_posix()]:
                raise ValueError('Execution source changed during protocol freeze')
        atomic_bytes(out / 'inputs/config.json', cfg_path.read_bytes())
        atomic_bytes(out / 'inputs/model_manifest.json', manifest_path.read_bytes())
        atomic(path, dict(at_utc=stamp(), **record))
    return digest(path)


def behavior_fingerprint(results, items, seeds):
    """Hash the entire ordered route vector; lengths/gaps never affect selection."""
    indexed = {}
    for row in results:
        key = (row['instance_id'], row['seed'])
        if key in indexed:
            raise ValueError('Duplicate probe route identity')
        indexed[key] = row
    expected = {(row['instance_id'], seed) for row in items for seed in seeds}
    if set(indexed) != expected:
        raise ValueError('Incomplete or extra probe route identities')
    vector = []
    for item in items:
        for seed in seeds:
            row = indexed[item['instance_id'], seed]
            tour = row['best_tour']
            if row['nodes'] != item['nodes'] or sorted(tour) != list(range(item['nodes'])):
                raise ValueError('Invalid probe tour')
            vector.append(dict(instance_id=item['instance_id'], seed=seed, best_tour=tour))
    return object_digest(vector)


class PoolReducer:
    """Replay the deterministic first-occurrence selection on every restart."""
    def __init__(self, maximum):
        self.maximum = maximum
        self.sources = {}
        self.behaviors = {}
        self.programs = []
        self.origins = []

    def consider(self, candidate_id, program, probe=None):
        sha = program['program_sha256']
        if sha in self.sources:
            return dict(decision='duplicate_source', duplicate_of=self.sources[sha], retained=False)
        self.sources[sha] = candidate_id
        if probe is None or not probe['ok']:
            return dict(decision='probe_failed', retained=False)
        behavior = probe['behavior_sha256']
        if behavior in self.behaviors:
            return dict(decision='duplicate_behavior', duplicate_of=self.behaviors[behavior], retained=False,
                        behavior_sha256=behavior)
        self.behaviors[behavior] = candidate_id
        retained = len(self.programs) < self.maximum
        if retained:
            self.programs.append(program)
            self.origins.append(dict(candidate_id=candidate_id, program_sha256=sha, behavior_sha256=behavior))
        return dict(decision='retained' if retained else 'pool_capacity', retained=retained, behavior_sha256=behavior)


def interrupted_result(started, kind):
    return dict(**started, ok=False, interrupted=True,
                error=f'Interrupted {kind} consumed its original slot; no retry or replacement')


class ProbeRunner:
    def __init__(self, out, items, cfg, protocol_sha256):
        from experiment_io import worker
        self.worker = worker
        self.out, self.items, self.cfg = out, items, cfg
        self.protocol_sha256 = protocol_sha256
        self.seeds = cfg.get('probe_solver_seeds', [0])

    def evaluate(self, program):
        sha = program['program_sha256']
        path, started_path = self.out / 'probes' / f'{sha}.json', self.out / 'probe_started' / f'{sha}.json'
        identity = dict(program_sha256=sha, protocol_sha256=self.protocol_sha256)
        if path.exists():
            result = read(path)
            if any(result.get(k) != v for k, v in identity.items()):
                raise ValueError('Probe identity changed on recovery')
            if result['ok'] and behavior_fingerprint(result['results'], self.items, self.seeds) != result['behavior_sha256']:
                raise ValueError('Probe routes changed on recovery')
            return result
        if started_path.exists():
            result = interrupted_result(read(started_path), 'probe')
            immutable(path, result)
            return result
        started = dict(at_utc=stamp(), **identity)
        immutable(started_path, started)
        begin = time.perf_counter()
        try:
            chunks = [self.items[i:i + 4] for i in range(0, len(self.items), 4)]
            requests = [dict(mode='endpoint', method='gls', expression=program['expression'], items=chunk,
                             seeds=self.seeds, budget_by_nodes=self.cfg['delta_budget_by_nodes']) for chunk in chunks]
            with ThreadPoolExecutor(max_workers=self.cfg['workers']) as executor:
                parts = list(executor.map(lambda request: self.worker(request, self.cfg), requests))
            result = dict(**started, ok=all(part['ok'] for part in parts),
                          results=[row for part in parts for row in part.get('results', [])], subprocess_records=parts,
                          worker_internal_cpu_seconds=sum(part.get('cpu_seconds', 0.) for part in parts),
                          cpu_scope='Worker-internal CPU sum excludes subprocess startup; overlapping child deltas must not be summed')
            if result['ok']:
                result['behavior_sha256'] = behavior_fingerprint(result['results'], self.items, self.seeds)
            else:
                result['error'] = 'At least one isolated probe partition failed; no retry'
        except Exception:
            result = dict(**started, ok=False, error=traceback.format_exc())
        result['wall_seconds'] = time.perf_counter() - begin
        immutable(path, result)
        return result


class Generator:
    def __init__(self, out, manifest, cfg, attempt):
        import torch
        from transformers import AutoTokenizer
        from qwen_model import load_base
        from gpu_monitor import monitor_gpu
        self.torch, self.out, self.cfg = torch, out, cfg
        torch.set_num_threads(cfg.get('threads', 1))
        begin = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(manifest['snapshot_path'], local_files_only=True)
        self.model = load_base(manifest['snapshot_path'], False, cfg.get('inference_compute_dtype', 'bfloat16'))
        self.model.eval().requires_grad_(False)
        self.model.config.use_cache = True
        if any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError('Generator parameters must be frozen')
        torch.cuda.synchronize()
        append(out / 'model_load_costs.jsonl', dict(attempt=attempt, wall_seconds=time.perf_counter() - begin))
        torch.cuda.reset_peak_memory_stats()
        self.stop, self.monitor = monitor_gpu(out, attempt, time.perf_counter())

    def generate(self, candidate_id, messages, sampling_seed, protocol_sha256):
        from transformers import StoppingCriteria, StoppingCriteriaList
        torch = self.torch
        record = dict(candidate_id=candidate_id, sampling_seed=sampling_seed, messages=messages,
                      protocol_sha256=protocol_sha256, at_utc=stamp(), input_token_ids=[], output_token_ids=[],
                      input_tokens=0, output_tokens=0, assistant_prefill=PREFILL)
        begin, cpu = time.perf_counter(), time.process_time()
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + PREFILL
            batch = self.tokenizer(prompt, return_tensors='pt')
            tokens = int(batch['input_ids'].shape[1])
            record.update(rendered_prompt=prompt, input_token_ids=batch['input_ids'][0].tolist(), input_tokens=tokens)
            immutable(self.out / 'generation_started' / f'{candidate_id}.json', record)
            if tokens + self.cfg['generation']['max_new_tokens'] > self.cfg.get('max_context_tokens', 4096):
                raise ValueError('Predeclared context cap exceeded')
            batch = batch.to('cuda')
            torch.manual_seed(sampling_seed)
            torch.cuda.manual_seed_all(sampling_seed)
            tokenizer = self.tokenizer

            class StopAtLine(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    return '\n' in tokenizer.decode(input_ids[0, tokens:], skip_special_tokens=True)

            torch.cuda.synchronize()
            generation_begin = time.perf_counter()
            with torch.inference_mode():
                output = self.model.generate(**batch, **self.cfg['generation'],
                                             stopping_criteria=StoppingCriteriaList([StopAtLine()]),
                                             pad_token_id=self.tokenizer.eos_token_id)
            torch.cuda.synchronize()
            ids = output[0, tokens:].cpu().tolist()
            suffix = self.tokenizer.decode(ids, skip_special_tokens=True)
            record.update(ok=True, output_token_ids=ids, output_tokens=len(ids), model_response=suffix,
                          response=PREFILL + suffix.split('\n', 1)[0].strip() + '\n',
                          generation_wall_seconds=time.perf_counter() - generation_begin,
                          hit_output_cap=len(ids) == self.cfg['generation']['max_new_tokens'])
        except Exception:
            record.update(ok=False, error=traceback.format_exc())
        record.update(wall_seconds=time.perf_counter() - begin, parent_cpu_seconds=time.process_time() - cpu)
        return record

    def close(self):
        self.stop.set()
        self.monitor.join(timeout=4)
        return dict(cuda_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(),
                    cuda_peak_reserved_bytes=self.torch.cuda.max_memory_reserved())


def run(args):
    import fcntl
    import resource
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / 'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        cfg, manifest = read(args.config), read(args.model_manifest)
        validate_config(cfg)
        expected_revision = cfg.get('qwen_revision', cfg.get('model_revision'))
        if expected_revision is not None and manifest['config']['revision'] != expected_revision:
            raise ValueError('Model revision differs from the protocol')
        # Deliberately do not enumerate or read any other file in --prepare.
        probe_path = args.prepare / 'probe_instances.json'
        items = read(probe_path)
        validate_probes(items, cfg)
        sources = [Path(__file__).resolve(), *[CODE / 'scripts' / (name + '.py') for name in
                   ('experiment_io', 'solver_worker', 'qwen_model', 'gpu_monitor')],
                   *sorted((CODE / 'src/tsp').glob('*.py'))]
        protocol_sha = freeze_protocol(out, args.config, args.model_manifest, probe_path, sources)
        def verify_inputs():
            if freeze_protocol(out, args.config, args.model_manifest, probe_path, sources) != protocol_sha:
                raise ValueError('Protocol changed during this attempt')
        return build(out, cfg, manifest, items, protocol_sha, resource, verify_inputs)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def build(out, cfg, manifest, items, protocol_sha, resource, verify_inputs):
    for name in ('programs', 'candidates', 'generations', 'probes', 'generation_started', 'probe_started'):
        (out / name).mkdir(exist_ok=True)
    reducer = PoolReducer(cfg['max_pool'])
    probes = ProbeRunner(out, items, cfg, protocol_sha)
    candidates, generations = [], []
    generator = None
    attempt = uuid.uuid4().hex
    begin, cpu = time.perf_counter(), time.process_time()
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    completed_before = (out / 'completed.json').exists()
    status = 'interrupted'

    def process(candidate_id, kind, response, raw=None):
        path = out / 'candidates' / f'{candidate_id}.json'
        result = dict(candidate_id=candidate_id, kind=kind, protocol_sha256=protocol_sha,
                      valid=False, retained=False)
        if raw is not None:
            result['generation_sha256'] = digest(out / 'generations' / f'{candidate_id}.json')
        if raw is not None and not raw['ok']:
            result.update(decision='generation_failed', error=raw['error'])
        else:
            try:
                program = canonical_program(response)
            except Exception as exc:
                result.update(decision='invalid_expression', error=f'{type(exc).__name__}: {exc}')
            else:
                result.update(program)
                source_path = out / 'programs' / (program['program_sha256'] + '.py')
                if source_path.exists():
                    if source_path.read_bytes() != program['source'].encode():
                        raise ValueError('Saved program source changed')
                else:
                    atomic_bytes(source_path, program['source'].encode())
                duplicate = program['program_sha256'] in reducer.sources
                probe = None if duplicate else probes.evaluate(program)
                result.update(valid=True, **reducer.consider(candidate_id, program, probe))
                if probe is not None:
                    result['probe_record_sha256'] = digest(out / 'probes' / (program['program_sha256'] + '.json'))
        immutable(path, result)
        candidates.append(result)

    try:
        for index, expression in enumerate(cfg['manual_rules']):
            process(f'manual-{index:03d}', 'manual', expression)
        for seed_position, seed in enumerate(cfg['generation_seeds']):
            for index in range(cfg['proposals_per_seed']):
                candidate_id = f'seed{seed}-candidate{index:03d}'
                path = out / 'generations' / f'{candidate_id}.json'
                started_path = out / 'generation_started' / f'{candidate_id}.json'
                messages = messages_for(seed_position, index)
                sampling_seed = seed * 1000 + index
                if path.exists():
                    raw = read(path)
                elif started_path.exists():
                    raw = interrupted_result(read(started_path), 'generation')
                    immutable(path, raw)
                else:
                    if completed_before or (out / 'pool_frozen.json').exists():
                        raise ValueError('A frozen pool is missing a generation record')
                    if generator is None:
                        generator = Generator(out, manifest, cfg, attempt)
                    raw = generator.generate(candidate_id, messages, sampling_seed, protocol_sha)
                    immutable(path, raw)
                if (raw['candidate_id'], raw['messages'], raw['sampling_seed'], raw['protocol_sha256']) != (candidate_id, messages, sampling_seed, protocol_sha):
                    raise ValueError('Generation identity or fixed prompt changed')
                generations.append(raw)
                process(candidate_id, 'generated', raw.get('response'), raw)
                if not completed_before:
                    atomic(out / 'progress.json', dict(at_utc=stamp(), outputs=len(generations),
                           total=len(cfg['generation_seeds']) * cfg['proposals_per_seed'],
                           retained_programs=len(reducer.programs), candidate_id=candidate_id,
                           attempt=attempt, attempt_wall_seconds=time.perf_counter() - begin))
                print(candidate_id, candidates[-1]['decision'], len(reducer.programs), flush=True)
        if not reducer.programs:
            raise ValueError('No valid behaviorally distinct rule survived the probe')
        candidate_files = sorted((out / 'candidates').glob('*.json'))
        expected_ids = {row['candidate_id'] for row in candidates}
        if {p.stem for p in candidate_files} != expected_ids:
            raise ValueError('Unexpected candidate files in the frozen pool directory')
        if {p.stem for p in (out / 'generations').glob('*.json')} != {r['candidate_id'] for r in generations}:
            raise ValueError('Unexpected generation files in the frozen pool directory')
        # A source/input edit while the process was running must not produce a
        # completed pool under the original provenance.
        verify_inputs()
        frozen = dict(status='frozen', programs=reducer.programs, origins=reducer.origins,
                      protocol_sha256=protocol_sha, candidate_records_sha256={p.name: digest(p) for p in candidate_files},
                      proposals=len(generations), manual_proposals=len(cfg['manual_rules']), max_pool=cfg['max_pool'],
                      unique_sources=len(reducer.sources), unique_behaviors=len(reducer.behaviors),
                      behavior_probe_instance_ids=[row['instance_id'] for row in items],
                      behavior_probe_solver_seeds=cfg.get('probe_solver_seeds', [0]),
                      quality_ranking_used=False, screening_read=False, development_read=False, final_opened=False)
        pool_path = out / 'pool_frozen.json'
        if pool_path.exists():
            prior = read(pool_path)
            frozen['at_utc'] = prior['at_utc']
        else:
            frozen['at_utc'] = stamp()
        immutable(pool_path, frozen)
        completed = dict(status='completed', protocol_sha256=protocol_sha, pool_frozen_sha256=digest(pool_path),
                         outputs=len(generations), successful_generations=sum(r['ok'] for r in generations),
                         valid=sum(r['valid'] for r in candidates), pool_size=len(reducer.programs),
                         input_tokens=sum(r.get('input_tokens', 0) for r in generations),
                         output_tokens=sum(r.get('output_tokens', 0) for r in generations),
                         parameter_training=False, screening_read=False, development_read=False, final_opened=False)
        completed['at_utc'] = read(out / 'completed.json')['at_utc'] if completed_before else stamp()
        immutable(out / 'completed.json', completed)
        status = 'verified_completed' if completed_before else 'completed'
    finally:
        peaks = generator.close() if generator is not None else {}
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        append(out / 'attempt_costs.jsonl', dict(attempt=attempt, at_utc=stamp(), status=status,
               wall_seconds=time.perf_counter() - begin, parent_cpu_seconds=time.process_time() - cpu,
               waited_child_cpu_seconds=(after.ru_utime + after.ru_stime) - (child_before.ru_utime + child_before.ru_stime),
               gpu_seconds_scope='Per-call synchronized generation wall time; model loads and utilization recorded separately', **peaks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CODE / 'configs/final_screening_v1.json')
    parser.add_argument('--model-manifest', type=Path, required=True)
    parser.add_argument('--prepare', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.name != 'posix':
        parser.error('Pool execution requires the Linux solver/GPU host; CPU-only helper tests are portable')
    run(args)


if __name__ == '__main__':
    main()
