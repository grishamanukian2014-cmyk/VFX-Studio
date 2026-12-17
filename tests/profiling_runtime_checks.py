"""Real CUDA instrumentation smoke, not a VACE model/quality benchmark."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import torch
from models.vace_skyreels.profiling import NativeProfiler


@unittest.skipUnless(torch.cuda.is_available(), 'Actual CUDA runtime required')
class ProfilingRuntimeChecks(unittest.TestCase):
    def test_real_cuda_events_peaks_and_optional_trace_leave_result_exact(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / 'native-trace.json'
            with NativeProfiler({'test': 'instrumentation'}, event=events.append,
                                cuda_events=True, trace_path=trace) as profiler:
                with profiler.span('cuda_test', cuda=True):
                    value = torch.arange(32, dtype=torch.float32, device='cuda')
                    output = value.square()
                self.assertTrue(torch.equal(output.cpu(), torch.arange(32, dtype=torch.float32).square()))
            report = profiler.report()
            self.assertGreater(report['cuda_stage_intervals']['cuda_test']['stream_elapsed_ms'], 0)
            self.assertGreater(report['cuda_memory']['peak_allocated_bytes'], 0)
            self.assertTrue(trace.is_file())
            self.assertGreater(trace.stat().st_size, 100)
            self.assertEqual(events[0]['report']['status'], 'completed')


if __name__ == '__main__': unittest.main()
