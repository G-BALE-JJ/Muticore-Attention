import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from metrics import summarize


class MetricTests(unittest.TestCase):
    def sample(self):
        events=[dict(event=event,step=str(step),cycle=str(c)) for event,step,c in [
            ('request_begin',0,100),('token_ready',0,500),
            ('mode_transition_begin',1,500),('mode_transition_end',1,520),
            ('token_ready',1,700),('token_ready',2,1000),('request_end',0,1010)]]
        def row(worker,step,start,finish):
            return dict(worker=str(worker),mode=str(int(step>0)),kind='1',step=str(step),
                        start_cycle=str(start),worker_start_cycle=str(start+3),
                        worker_end_cycle=str(finish-2),end_cycle=str(finish),
                        hbm_read_bytes='128',hbm_write_bytes='64',reuse_windows='1',array_launches='2')
        trace=[row(0,0,100,500),row(1,0,110,490),row(0,1,520,700),row(0,2,700,1000)]
        return trace,events

    def test_parallel_wall_cycles_and_token_denominator(self):
        trace,events=self.sample();m=summarize(trace,events,2,True)
        self.assertEqual(m['ttft_cycles'],400)
        self.assertEqual(m['tpot_cycles'],250) # two intervals, three tokens
        self.assertEqual(m['decode']['latency_cycles'],500)
        self.assertEqual(m['decode']['mode_transition_cycles'],20)
        self.assertEqual(m['total_latency_cycles'],910)
        self.assertEqual(m['final_drain_cycles'],10)
        self.assertEqual(m['prefill']['hbm_read_bytes'],256)
        self.assertEqual([s['latency_cycles'] for s in m['decode']['steps']],[200,300])

    def test_missing_duplicate_and_cross_phase_events_fail(self):
        trace,events=self.sample()
        with self.assertRaises(AssertionError):summarize(trace,events[:-1],2)
        with self.assertRaises(AssertionError):summarize(trace,events+[events[1]],2)
        trace[2]['start_cycle']='499'
        with self.assertRaises(AssertionError):summarize(trace,events,2)

    def test_prefill_only_accounts_for_token_and_drain(self):
        trace,events=self.sample()
        prefill_events=events[:2]+[dict(event='request_end',step='0',cycle='510')]
        metrics=summarize(trace[:2],prefill_events,0,True)
        self.assertEqual(metrics['generated_tokens'],1)
        self.assertEqual(metrics['ttft_cycles'],400)
        self.assertEqual(metrics['final_drain_cycles'],10)
        self.assertEqual(metrics['total_latency_cycles'],410)
        self.assertEqual(metrics['decode']['tasks'],0)
        self.assertIsNone(metrics['tpot_cycles'])
        with self.assertRaises(AssertionError):
            summarize(trace[:2],prefill_events+[events[2]],0,True)

if __name__=='__main__':unittest.main()
