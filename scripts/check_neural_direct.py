"""Check historical NeuralDirect portability on synthetic and pinned dev inputs.

Never trains a model or accepts arbitrary/final input data. Development inputs
must match the already published milestone file hash before JSON parsing.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / 'src'))
from tsp.data import distances, length, validate_tour
from tsp.solver import clone, create_state, nearest_neighbor, run, select_edge
from tsp_legacy_value.neural_direct import NeuralDirect, digest, require, SEEDS

DEV_SHA256 = 'bf02900b92809adf8bc17cac2208c1fec87cd63146f5e4717c04cf51594387bd'
ENCODER_SHA256 = 'aaa09d8799d26908212dd8cacdb5d7f7af97fa45a2d8721172211198eef56f16'


def state_signature(state):
    def convert(value):
        return value.tolist() if isinstance(value, np.ndarray) else value
    return hashlib.sha256(json.dumps(state, default=convert, sort_keys=True).encode()).hexdigest()


def state_for(item):
    s = create_state(item['coords'], seed=71)
    if item['convention'] == 'tsplib_euc_2d':
        matrix = distances(item['coords'], 'tsplib_euc_2d')
        tour = nearest_neighbor(matrix, int(np.random.default_rng(71).integers(len(matrix))))
        s.update(distance=matrix, tour=tour, best_tour=tour.copy(),
                 current_length=length(tour, matrix), best_length=length(tour, matrix))
    run(s, 200 * len(s['pair_i']), stop_at_decision=True)
    require(s['needs_penalty'], 'Fixture did not reach a decision state')
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--archive', type=Path)
    source.add_argument('--weights-root', type=Path)
    source.add_argument('--legacy-root', type=Path)
    parser.add_argument('--compare-legacy-root', type=Path)
    parser.add_argument('--development-inputs', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(digest(CODE / 'src/tsp_legacy_value/value_model.py') == ENCODER_SHA256, 'Historical feature/model code changed')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    items = [dict(instance_id='synthetic-continuous-8', convention='continuous_euclidean',
                  coords=np.random.default_rng(234).uniform(0, 1, (8, 2)).tolist()),
             dict(instance_id='synthetic-integer-12', convention='tsplib_euc_2d',
                  coords=np.random.default_rng(235).uniform(0, 100, (12, 2)).tolist())]
    if args.development_inputs is not None:
        require(digest(args.development_inputs) == DEV_SHA256, 'Only the published development fixture is allowed')
        development = json.loads(args.development_inputs.read_text())
        require(all(not row['project_use'].startswith('final') for row in development), 'Final inputs are prohibited')
        for n in (50, 100):
            row = next(row for row in development if row['nodes'] == n)
            items.append(dict(instance_id=row['instance_id'], convention='continuous_euclidean', coords=row['coords']))
    teacher = NeuralDirect(archive=args.archive, weights_root=args.weights_root,
                           legacy_root=args.legacy_root, device=args.device)
    original = (NeuralDirect(legacy_root=args.compare_legacy_root, device=args.device)
                if args.compare_legacy_root is not None else None)
    exact_tensors = 0
    if original is not None:
        for left, right in zip(teacher.models, original.models):
            lstate, rstate = left.state_dict(), right.state_dict()
            require(lstate.keys() == rstate.keys(), 'Model state keys differ')
            for key in lstate:
                require(torch.equal(lstate[key], rstate[key]), 'Raw/exported tensor differs: ' + key)
                exact_tensors += 1
    results = []
    for item in items:
        state = state_for(item)
        before = state_signature(state)
        reference = select_edge(clone(state))
        edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in
                        zip(state['tour'], np.roll(state['tour'], -1))} - {reference}) + [reference]
        predictions, _ = teacher.predictions(state, edges)
        require(np.array_equal(predictions[:, -1], np.zeros(3)), 'Reference predictions are not zero-centered')
        prediction_error = None
        if original is not None:
            other, _ = original.predictions(state, edges)
            prediction_error = float(np.max(np.abs(predictions - other)))
            require(prediction_error == 0, 'Raw/exported predictions differ')
        d = state['distance'][state['tour'], np.roll(state['tour'], -1)]
        p = state['penalties'][state['tour'], np.roll(state['tour'], -1)]
        teacher.reset_profile()
        priorities = teacher(d.copy(), p.copy(), state)
        require(state_signature(state) == before, 'Callback mutated solver state or RNG')
        require(priorities.shape == d.shape and np.isfinite(priorities).all(), 'Bad returned priorities')
        # Simulate an all-zero model signal to exercise the actual fallback
        # callback without changing any weights or persistent model setting.
        predict = teacher.predictions
        teacher.predictions = lambda s, e: (np.zeros((3, len(e)), dtype=np.float32),
            dict(feature_wall_seconds=0., inference_wall_seconds=0., cuda_event_milliseconds=0.))
        fallback = teacher(d.copy(), p.copy(), state)
        teacher.predictions = predict
        require(np.array_equal(fallback, d / (1 + p)), 'Fallback differs from conventional GLS priorities')
        require(select_edge(clone(state), lambda dd, pp, ss: fallback) == select_edge(clone(state)),
                'Fallback changed the conventional tie/RNG action')
        teacher.reset_profile()
        branch = clone(state)
        budget = 3 * len(branch['pair_i'])
        start = time.perf_counter()
        run(branch, budget, rule=teacher)
        wall = time.perf_counter() - start
        validate_tour(branch['best_tour'], len(item['coords']))
        actual = length(branch['best_tour'], distances(item['coords'], item['convention']))
        require(abs(actual - branch['best_length']) < 1e-9, 'Continuation objective changed')
        if original is not None:
            compare = clone(state)
            run(compare, budget, rule=original)
            require(np.array_equal(compare['best_tour'], branch['best_tour']) and
                    compare['best_length'] == branch['best_length'] and state_signature(compare) == state_signature(branch),
                    'Raw/exported continuation differs')
        results.append(dict(instance_id=item['instance_id'], nodes=len(item['coords']), distance_convention=item['convention'],
            raw_export_prediction_max_abs_error=prediction_error, continuation_deltas=budget,
            continuation_wall_seconds=wall, profile=dict(teacher.profile),
            callback_state_and_rng_unchanged=True, standard_fallback_exact=True,
            actual_objective_repriced=True, reference_costs_used=False))
    output = dict(status='passed', device=args.device, torch_version=torch.__version__,
        fixed_seeds=list(SEEDS), dtype='float32', ensemble='equal mean and population std', threshold_pp=.001,
        checkpoint_identity=teacher.checkpoints, load_profile=teacher.load_profile,
        comparison_load_profile=original.load_profile if original is not None else None,
        raw_export_exact_tensors=exact_tensors, fixtures=results,
        source_sha256={p: digest(CODE / p) for p in ['scripts/check_neural_direct.py',
            'src/tsp_legacy_value/__init__.py', 'src/tsp_legacy_value/value_model.py',
            'src/tsp_legacy_value/neural_direct.py', 'src/tsp/solver.py', 'src/tsp/data.py']},
        development_inputs_sha256=DEV_SHA256 if args.development_inputs else None,
        final_inputs_read=False, parameter_training=False,
        feature_convention='Historical continuous float32 geometry; solver objective remains declared continuous/EUC_2D',
        scope='Portability and behavior fixture only, not a final or full development benchmark')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status='passed', fixtures=len(results), raw_export_exact_tensors=exact_tensors)))


if __name__ == '__main__':
    main()
