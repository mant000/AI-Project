import json
from pathlib import Path
import tempfile
import unittest
from build_final_cost_closeout import coordinator_history,observed


class Accounting(unittest.TestCase):
    def test_unobserved_zero_is_null_and_measured_zero_is_zero(self):
        self.assertEqual(observed(dict(known_sum=0.,observed_count=0,missing_count=138))['known_sum'],None)
        self.assertEqual(observed(dict(known_sum=0.,observed_count=138,missing_count=0))['known_sum'],0.)

    def test_raw_and_classified_same_invocation_are_not_added_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);work=root/'pipeline-resume-v2';work.mkdir()
            row=dict(stage='cpu-timing',attempt_index=1,wall_seconds=10.,exit_code=1,
                     idle_only_resume_permitted=True,at_utc='2026-12-03T10:00:10+00:00')
            for name in ('cpu-timing-001.json','cpu-timing-001-raw.json'):
                (work/name).write_text(json.dumps(row),encoding='utf-8')
            result=coordinator_history(root)['stage_summaries']['cpu-timing']
            self.assertEqual(result['measured_invocation_wall_seconds'],10.)
            self.assertEqual(result['invocations'],1)
            self.assertEqual(result['elapsed_span_including_gaps_seconds'],10.)
            self.assertEqual(result['pre_task_idle_invocations'],1)


if __name__=='__main__':unittest.main()
