"""Selection and recovery contracts, using invented records and no GPU/data."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_common_pool import (CODE, PoolReducer, atomic, behavior_fingerprint,
                               canonical_program, freeze_protocol, immutable,
                               interrupted_result, messages_for, read)


class CommonPoolContracts(unittest.TestCase):
    def test_behavior_ignores_quality_and_worker_completion_order(self):
        items = [dict(instance_id='invented-b', nodes=3), dict(instance_id='invented-a', nodes=3)]
        rows = [dict(instance_id=item['instance_id'], nodes=3, seed=seed,
                     best_tour=[0, 1, 2], gap_percent=seed + 100)
                for item in items for seed in (0, 1)]
        fingerprint = behavior_fingerprint(rows, items, [0, 1])
        changed = [dict(row, gap_percent=-999) for row in reversed(rows)]
        self.assertEqual(fingerprint, behavior_fingerprint(changed, items, [0, 1]))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            behavior_fingerprint(rows[:-1], items, [0, 1])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            behavior_fingerprint(rows + rows[:1], items, [0, 1])

    def test_first_occurrence_capacity_and_replayed_recovery(self):
        programs = [canonical_program(text) for text in ('d/(1+p)', '2*d/(1+p)', 'd/(1+0.5*p)', 'd')]
        events = [('manual', programs[0], dict(ok=True, behavior_sha256='same')),
                  ('duplicate-source', programs[0], None),
                  ('equivalent', programs[1], dict(ok=True, behavior_sha256='same')),
                  ('new', programs[2], dict(ok=True, behavior_sha256='new')),
                  ('after-cap', programs[3], dict(ok=True, behavior_sha256='third'))]

        def replay():
            reducer = PoolReducer(2)
            decisions = [reducer.consider(*event) for event in events]
            return reducer, decisions

        first, decisions = replay()
        resumed, repeated = replay()
        self.assertEqual([r['decision'] for r in decisions],
                         ['retained', 'duplicate_source', 'duplicate_behavior', 'retained', 'pool_capacity'])
        self.assertEqual(first.programs, [programs[0], programs[2]])
        self.assertEqual(first.programs, resumed.programs)
        self.assertEqual(decisions, repeated)
        self.assertEqual(len(first.behaviors), 3)

    def test_interruption_consumes_slot_and_completed_records_are_immutable(self):
        started = dict(candidate_id='seed2101-candidate003', messages=messages_for(0, 3),
                       sampling_seed=2101003, protocol_sha256='invented', input_token_ids=[1, 2])
        failed = interrupted_result(started, 'generation')
        self.assertFalse(failed['ok'])
        self.assertEqual(failed['input_token_ids'], [1, 2])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'candidate.json'
            immutable(path, failed)
            immutable(path, failed)
            self.assertEqual(read(path), failed)
            with self.assertRaisesRegex(ValueError, 'Immutable'):
                immutable(path, dict(failed, ok=True))

    def test_freeze_rejects_changed_inputs_and_executed_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            cfg, manifest, probes = [folder / name for name in ('config.json', 'model.json', 'probe.json')]
            atomic(cfg, dict(generation_seeds=[2101]))
            atomic(manifest, dict(snapshot_path='invented-snapshot'))
            atomic(probes, [])
            source = CODE / 'scripts/build_common_pool.py'
            out = folder / 'run'
            out.mkdir()
            frozen = freeze_protocol(out, cfg, manifest, probes, [source])
            self.assertEqual(frozen, freeze_protocol(out, cfg, manifest, probes, [source]))
            atomic(cfg, dict(generation_seeds=[9999]))
            with self.assertRaisesRegex(ValueError, 'Frozen protocol changed'):
                freeze_protocol(out, cfg, manifest, probes, [source])
            atomic(cfg, dict(generation_seeds=[2101]))
            (out / 'executed_source/scripts/build_common_pool.py').write_text('changed', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Executed source changed'):
                freeze_protocol(out, cfg, manifest, probes, [source])


if __name__ == '__main__':
    unittest.main()
