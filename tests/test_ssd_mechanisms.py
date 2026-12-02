"""Physical replay and recovery checks for the three evaluated SSD mechanisms."""
from dataclasses import replace
from pathlib import Path
import random
import tempfile
import unittest

from weave.simulator.config import DEFAULT_SIMULATOR_BINARY, SimulatorConfig
from weave.simulator.minos_config import MinosPolicyConfig, write_minos_policy_config
from weave.simulator.stateful import (
    SSDEvent, run_event_files, write_event_file, write_live_segment_selection,
    extract_checkpoint_live_segments, iter_selected_live_page_extents,
)


@unittest.skipUnless(DEFAULT_SIMULATOR_BINARY.exists(), 'build native tools first')
class SSDMechanismTests(unittest.TestCase):
    def test_gc_migration_recovery_and_selected_live_pages(self):
        for mechanism in ('sepbit', 'sepgc', 'minos'):
            with self.subTest(mechanism=mechanism), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                config = SimulatorConfig(
                    internal_placement=mechanism, segment_size_blocks=4,
                    open_segments=2 if mechanism == 'sepgc' else 6,
                    physical_capacity_blocks=160, vba_estimate=96, debug=True)
                if mechanism == 'minos':
                    policy = write_minos_policy_config(root / 'minos.policy', MinosPolicyConfig())
                    config = replace(config, gc_policy='native', max_open_segments=6,
                                     policy_config=policy)
                prefill, first, second = [root / name for name in ('prefill', 'first', 'second')]
                write_event_file(prefill, [SSDEvent('W', 0, 0, 96)])
                rng = random.Random(1729)
                write_event_file(first, [SSDEvent('W', 0, rng.randrange(96), 1) for _ in range(300)])
                write_event_file(second, [SSDEvent('M', 0, 96, 4), SSDEvent('D', 0, 0, 4)] +
                                 [SSDEvent('W', 0, rng.randrange(4, 96), 1) for _ in range(300)])
                checkpoint = root / 'first.checkpoint'
                run_event_files([first], config=config, checkpoint_out=checkpoint,
                                prefill_event_paths=[prefill], prefill_online_events=True,
                                measurement_start_host_pages=0).require_success()
                resumed_checkpoint = root / 'resumed.checkpoint'
                resumed = run_event_files([second], config=config, checkpoint_in=checkpoint,
                                          checkpoint_out=resumed_checkpoint).require_success()
                continuous = run_event_files(
                    [first, second], config=config, checkpoint_out=None, discard_final_state=True,
                    prefill_event_paths=[prefill], prefill_online_events=True,
                    adaptive_mechanism_out=root / 'mechanism.json' if mechanism == 'minos' else None,
                    measurement_start_host_pages=0).require_success()
                a, b = resumed.simulation, continuous.simulation
                self.assertEqual(600, a.host_write_blocks)
                self.assertEqual(4, a.migration_write_blocks)
                self.assertGreater(a.gc_write_blocks, 0)
                self.assertEqual(a.host_write_blocks, b.host_write_blocks)
                self.assertEqual(a.gc_write_blocks, b.gc_write_blocks)
                self.assertEqual(a.migration_write_blocks, b.migration_write_blocks)
                self.assertEqual(a.policy_diagnostics, b.policy_diagnostics)
                self.assertEqual(a.physical_write_blocks, 604 + a.gc_write_blocks)
                self.assertAlmostEqual(a.waf, a.physical_write_blocks / 600, places=6)
                selection, extents = root / 'selection', root / 'selected'
                write_live_segment_selection(selection, [(0, 0, 0, 1)])
                report = extract_checkpoint_live_segments(
                    resumed_checkpoint, config=config, selection_path=selection, output_path=extents)
                rows = list(iter_selected_live_page_extents(extents))
                self.assertEqual(96, report['selected_live_pages'])
                self.assertEqual(96, sum(row.length_4k for row in rows))
                self.assertEqual(4, min(row.lba_4k for row in rows))


if __name__ == '__main__':
    unittest.main()
