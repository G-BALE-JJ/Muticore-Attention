import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prefill_experiment
import prefill_optimized


RETIRED_OPTIONS = ('--pool-dma-landings', '--group-resident-tiles', '--down-prefetch',
                   '--down-release', '--down-b-read-order', '--down-private-c', '--current-build')
RETIRED_KEYS = ('ltcm_dma_landing_pool', 'ltcm_down_prefetch', 'ltcm_down_release',
                'ltcm_group_resident_tiles', 'ltcm_peer_down_segment_release',
                'ltcm_prefill_direct_gemv_weight')


class PrefillBaselineTests(unittest.TestCase):
    def test_standard_entry_applies_selected_policy_and_resets_old_overrides(self):
        for decode in (0, 1):
            with self.subTest(decode=decode), tempfile.TemporaryDirectory() as temp:
                source, output = Path(temp), Path(temp) / 'run'
                (source / 'manifest.json').write_text(json.dumps(
                    {'config': {'prompt': 1024, 'decode': decode}}))
                program = SimpleNamespace(config=dict.fromkeys(RETIRED_KEYS, True))

                def finish(_program, path, **_kwargs):
                    path.mkdir()
                    return dict(passed=True, bitwise_tensors=1, cache_exact=True,
                                total_cycles=1, architecture_audit='PASS')

                with patch.dict(os.environ), patch.object(prefill_optimized, 'Replay', return_value=program), \
                     patch.object(prefill_optimized, 'spread_vectors'), \
                     patch.object(prefill_optimized, 'tile_ffn_producers'), \
                     patch.object(prefill_optimized, 'run_prepared', side_effect=finish), \
                     contextlib.redirect_stdout(io.StringIO()):
                    prefill_optimized.main(['--prompt', '1024', '--decode', str(decode),
                                            '--source', str(source), '--out', str(output)])
                if decode:
                    self.assertEqual(program.config['ltcm_policy'], 'fixed')
                    self.assertFalse(program.config.get('ltcm_down_b_read_order', False))
                else:
                    self.assertEqual(program.config['ltcm_policy'], 'segmented')
                    for name in ('ltcm_down_b_read_order', 'ltcm_down_private_c',
                                 'ltcm_prefill_graph_a_reuse', 'ltcm_prefill_timed_kv',
                                 'ltcm_prefill_coalesce_resident_io'):
                        self.assertTrue(program.config[name])
                self.assertFalse(program.config.keys() & set(RETIRED_KEYS))

    def test_public_entry_excludes_policy_switches(self):
        with contextlib.redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit):
            prefill_optimized.main(['--help'])
        for option in (*RETIRED_OPTIONS, '--prefill-memory-policy', '--coalesce-resident-io'):
            self.assertNotIn(option, output.getvalue())

        parser = argparse.ArgumentParser()
        prefill_experiment.add_arguments(parser)
        for option in (*RETIRED_OPTIONS, 'direct', 'coordinated'):
            self.assertNotIn(option, parser.format_help())
        args = parser.parse_args(['--prefill-memory-policy', 'reuse-reclaim-kv'])
        policy = prefill_experiment.select_policy(parser, args, True)
        self.assertTrue(policy['ltcm_prefill_retry_down_window'])
        self.assertTrue(policy['ltcm_prefill_timed_kv'])
        self.assertFalse(policy['ltcm_down_b_read_order'])
        self.assertFalse(policy['ltcm_down_private_c'])
