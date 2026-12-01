"""Portable stage-2 Transformer ensemble for the historical NeuralDirect baseline.

Always uses seeds 101/202/303, equal FP32 predictions and population standard
deviation. Model loading is outside per-instance timing; every online feature,
transfer, inference and action-selection cost is inside the callback profile.
"""
import hashlib
import json
from pathlib import Path
import tarfile
import time

import numpy as np

from tsp.solver import clone, select_edge

SEEDS = (101, 202, 303)
ARCHITECTURE = dict(hidden=128, layers=4, heads=8, dropout=.1)
ARCHIVE_SHA256 = 'fbcc250e4b6840616b446545a26bcbb48c1b0f5ead8c74d2952d0a05d3b31118'
RAW_SHA256 = {
    101: '03510fdb53e66f740d58e6545397ef9bf6830920461f6e7b1f4a6d10cf99b988',
    202: '2282d0776dd8901875986094c391a7df58ac788bf728c71f4c6ecc54ec220631',
    303: 'a3b9d0774c432233e1b000098f201fa0f171fdeacc64fc01ba857bdc1a29f053'}
WEIGHT_SHA256 = {
    101: 'c416aba3f9032f22efc82165f049df8792a602b06b607d491493dbe8cd92f3d8',
    202: '467969ae9ba227df8b39c1bfe6cc20fb56fed2c5c3c619e685c709ea97e2eda4',
    303: 'f4b7a8877b595125b850bdbdd4423434bfa332f6543379773a798e6c9a282c00'}
CONFIG_SHA256 = {
    101: '60a69d91880ff45c0205a5915f0be997856e4ff918c93c5419c07fada9624ec2',
    202: '0e4b85e0e279289281ffabf85bc2e753366948a92aec9cab0650d18706a473fb',
    303: '8188a2552cc210fd5a2041e5b4660d762f949ff140c719eb9945b2c80b26a65a'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def choose_edge(edges, reference, mean, std, threshold=.001):
    """Strict uncertainty gate, with stable edge ordering and standard fallback."""
    require(threshold == .001, 'The historical baseline fixes the threshold at 0.001 pp')
    mean, std = np.asarray(mean), np.asarray(std)
    require(mean.shape == std.shape == (len(edges),) and np.isfinite(mean).all() and
            np.isfinite(std).all() and (std >= 0).all(), 'Invalid teacher predictions')
    eligible = np.flatnonzero(mean > np.maximum(threshold, std))
    if not len(eligible):
        return reference
    maximum = mean[eligible].max()
    return tuple(edges[int(eligible[np.flatnonzero(mean[eligible] == maximum)[0]])])


def compact_state(weight_bytes, config_bytes, seed):
    """Validate pinned safe exports before deserializing the state dictionary."""
    from safetensors.torch import load
    require(hashlib.sha256(weight_bytes).hexdigest() == WEIGHT_SHA256[seed], 'Exported weight hash mismatch')
    require(hashlib.sha256(config_bytes).hexdigest() == CONFIG_SHA256[seed], 'Exported config hash mismatch')
    config = json.loads(config_bytes)
    require(config['model_kind'] == 'transformer' and config['architecture'] == ARCHITECTURE and
            config['original_checkpoint_sha256'] == RAW_SHA256[seed] and
            config['state_dict_sha256'] == WEIGHT_SHA256[seed], 'Exported model identity mismatch')
    return load(weight_bytes)


class NeuralDirect:
    """Read one explicit model location; never infer paths from training summaries.

    Exactly one of archive, weights_root or legacy_root is required. weights_root
    is the directory containing value/stage2/training-v1. A parent directory
    containing trained_models is also accepted. Archive members are read in
    memory, never extracted. Legacy pickle checkpoints are accepted only after
    checking the exact historical checkpoint hashes.
    """
    def __init__(self, *, archive=None, weights_root=None, legacy_root=None, device='cuda', threshold=.001):
        import torch
        from .value_model import EdgeValue
        require(sum(x is not None for x in (archive, weights_root, legacy_root)) == 1,
                'Select exactly one archive, weights_root or legacy_root')
        require(threshold == .001, 'This frozen baseline cannot tune its threshold')
        self.torch = torch
        self.device = torch.device(device)
        require(self.device.type in ('cpu', 'cuda'), 'Only CPU/CUDA inference is supported')
        if self.device.type == 'cuda':
            require(torch.cuda.is_available(), 'CUDA is unavailable')
        self.threshold = threshold
        self.models, self.checkpoints = [], []
        begin, cpu = time.perf_counter(), time.process_time()
        states = []
        if archive is not None:
            require(digest(archive) == ARCHIVE_SHA256, 'Model archive hash mismatch')
            with tarfile.open(archive, 'r:gz') as bundle:
                for seed in SEEDS:
                    base = f'trained_models/value/stage2/training-v1/transformer-seed{seed}'
                    members = [bundle.getmember(base + '/' + name) for name in ('model.safetensors', 'config.json')]
                    require(all(member.isfile() for member in members), 'Model member is not a regular file')
                    states.append(compact_state(*[bundle.extractfile(member).read() for member in members], seed))
            representation = 'verified_archive_safetensors'
        elif weights_root is not None:
            root = Path(weights_root)
            if (root / 'trained_models').is_dir():
                root = root / 'trained_models'
            for seed in SEEDS:
                base = root / f'value/stage2/training-v1/transformer-seed{seed}'
                states.append(compact_state((base / 'model.safetensors').read_bytes(),
                                             (base / 'config.json').read_bytes(), seed))
            representation = 'verified_directory_safetensors'
        else:
            for seed in SEEDS:
                path = Path(legacy_root) / f'checkpoints/stage2/training-v1/transformer-seed{seed}/best.pt'
                require(digest(path) == RAW_SHA256[seed], 'Original checkpoint hash mismatch')
                # Full original checkpoints include optimizer/RNG objects; only
                # these exact known hashes may use the legacy pickle loader.
                checkpoint = torch.load(path, map_location='cpu', weights_only=False)
                require(checkpoint['config']['architecture'] == ARCHITECTURE, 'Original model architecture changed')
                states.append(checkpoint['model'])
            representation = 'verified_original_checkpoint'
        for seed, state in zip(SEEDS, states):
            model = EdgeValue('transformer', **ARCHITECTURE).float()
            model.load_state_dict(state, strict=True)
            model = model.to(self.device).eval().requires_grad_(False)
            self.models.append(model)
            self.checkpoints.append(dict(seed=seed, raw_checkpoint_sha256=RAW_SHA256[seed],
                exported_weights_sha256=WEIGHT_SHA256[seed], exported_config_sha256=CONFIG_SHA256[seed]))
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        self.load_profile = dict(wall_seconds=time.perf_counter() - begin, host_cpu_seconds=time.process_time() - cpu,
            representation=representation, device=str(self.device), dtype='float32',
            parameter_count_per_model=[sum(p.numel() for p in model.parameters()) for model in self.models],
            model_loading_amortized_outside_per_instance_clock=True)
        self.reset_profile()

    def reset_profile(self):
        self.profile = dict(calls=0, changed_actions=0, fallback_actions=0, candidate_edges=0,
            feature_wall_seconds=0., inference_wall_seconds=0., selection_wall_seconds=0.,
            total_wall_seconds=0., host_cpu_seconds=0., cuda_event_milliseconds=0.)

    def predictions(self, state, edges):
        """Return all three fixed model outputs, plus feature/inference timings."""
        from .value_model import state_features, collate
        torch = self.torch
        begin = time.perf_counter()
        features = state_features(state, edges)
        batch = collate([features], self.device)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        feature_seconds = time.perf_counter() - begin
        infer = time.perf_counter()
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                first.record()
        with torch.inference_mode():
            values = torch.stack([model(batch)[0] for model in self.models])
        if self.device.type == 'cuda':
            with torch.cuda.device(self.device):
                last.record()
        values = values.cpu().numpy()
        cuda_ms = 0.
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            cuda_ms = float(first.elapsed_time(last))
        require(values.shape == (3, len(edges)) and np.isfinite(values).all(), 'Invalid ensemble prediction')
        return values, dict(feature_wall_seconds=feature_seconds,
            inference_wall_seconds=time.perf_counter() - infer, cuda_event_milliseconds=cuda_ms)

    def __call__(self, d, p, state):
        begin, cpu = time.perf_counter(), time.process_time()
        reference = select_edge(clone(state))
        edges = sorted({tuple(sorted((int(a), int(b))))
            for a, b in zip(state['tour'], np.roll(state['tour'], -1))} - {reference}) + [reference]
        setup = time.perf_counter() - begin
        values, timings = self.predictions(state, edges)
        selection_started = time.perf_counter()
        chosen = choose_edge(edges, reference, values.mean(0), values.std(0, ddof=0), self.threshold)
        if chosen == reference:
            scores = d / (1 + p)  # Actual solver retains conventional RNG/ties.
        else:
            scores = np.asarray([float(tuple(sorted((int(a), int(b)))) == chosen)
                for a, b in zip(state['tour'], np.roll(state['tour'], -1))])
            require(scores.sum() == 1, 'Teacher chose a non-tour edge')
        self.profile['calls'] += 1
        self.profile['changed_actions'] += int(chosen != reference)
        self.profile['fallback_actions'] += int(chosen == reference)
        self.profile['candidate_edges'] += len(edges)
        self.profile['feature_wall_seconds'] += setup + timings['feature_wall_seconds']
        self.profile['inference_wall_seconds'] += timings['inference_wall_seconds']
        self.profile['selection_wall_seconds'] += time.perf_counter() - selection_started
        self.profile['cuda_event_milliseconds'] += timings['cuda_event_milliseconds']
        self.profile['total_wall_seconds'] += time.perf_counter() - begin
        self.profile['host_cpu_seconds'] += time.process_time() - cpu
        return scores
