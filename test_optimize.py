import json
import subprocess
import unittest
from unittest.mock import patch
from search_space import parse_devices, candidates
from bench_driver import measure, flags
from optimize import tune

LISTING = """Available devices:
  CUDA0: NVIDIA RTX A4000 (14958 MiB, 14789 MiB free)
  CUDA1: NVIDIA RTX A4000 (14958 MiB, 14600 MiB free)
  Vulkan0: Intel(R) Arc(TM) 130V GPU (8GB) (9138 MiB, 8425 MiB free)
  CPU: Host (2000 MiB, 1111 MiB free)
"""
DEV = parse_devices(LISTING)
TENSOR = dict(devices=['CUDA0','CUDA1'], layers=99, mode='tensor', split=[2,1], flash=1, threads=4)


class TestOptimizer(unittest.TestCase):
    def test_device_listing(self):
        self.assertEqual([d['id'] for d in parse_devices(LISTING*2)], ['CUDA0','CUDA1','Vulkan0'])
        self.assertEqual(DEV[-1]['free_mib'],8425)
        self.assertEqual(DEV[-1]['total_mib'],9138)
        self.assertEqual(parse_devices('Available devices:\n'),[])

    def test_candidate_search(self):
        pool=candidates(DEV[:2],19000,4,{'CUDA0':30,'CUDA1':15})
        self.assertEqual(pool[0]['devices'],[])
        self.assertTrue(any(c['mode']=='tensor' and c['split'][0]==2*c['split'][1] for c in pool))
        self.assertTrue(any(c['mode']=='layer' for c in pool))
        self.assertTrue(any(0<c['layers']<99 for c in pool))
        self.assertLessEqual(len(pool),32)
        self.assertEqual(len(pool),len(set(json.dumps(c,sort_keys=True) for c in pool)))

    def test_argv(self):
        for server,div in ((True,','),(False,'/')):
            args=flags(TENSOR,server=server)
            self.assertIn('CUDA0'+div+'CUDA1',args)
            self.assertIn('2'+div+'1',args)
            self.assertIn('tensor',args)

    def test_bad_results(self):
        c=TENSOR
        data=dict(build_number=13523,n_prompt=0,n_gen=32,n_depth=0,n_gpu_layers=99,flash_attn=1,
                  n_threads=4,split_mode='tensor',devices='CUDA0/CUDA1',tensor_split='2.00/1.00',samples_ts=[15,16])
        with patch('subprocess.run') as run:
            def execute(**changes):
                run.return_value=subprocess.CompletedProcess([],0,json.dumps([dict(data,**changes)]),'')
                return measure('bench','model',c,32,2,0,15)
            self.assertEqual(execute()['median'],15.5)
            for bad in [dict(samples_ts=[0,5]),dict(samples_ts=[3]),dict(n_depth=1),dict(n_gen=2),
                        dict(samples_ts=[float('nan'),1]),dict(n_gpu_layers=0),dict(devices='none'),
                        dict(split_mode='layer'),dict(tensor_split='1.00/1.00')]:
                with self.subTest(bad=bad),self.assertRaises(ValueError):
                    execute(**bad)

    def test_fastest_must_reproduce(self):
        def trial(c,stage):
            if c['mode']=='tensor':
                raise subprocess.TimeoutExpired('bench',1)
            if c['devices'] and stage=='recheck':
                raise RuntimeError('out of memory')
            return dict(median=10 if c['devices'] else 1)
        history,winner=tune(DEV[:2],18000,4,trial,8)
        self.assertEqual(winner['config']['devices'],[])
        self.assertEqual(winner['stage'],'recheck')
        self.assertTrue(any(row.get('error')=='timeout' for row in history))

    def test_no_fabricated_winner(self):
        def fail(c,stage):
            raise RuntimeError('failed')
        self.assertIsNone(tune([],1,4,fail,2)[1])
    def test_realistic_budget_and_weighting(self):
        def time_trial(c,stage):
            score=12 if c['devices']==['CUDA0'] else 6
            if c['mode']=='tensor' and c['split']==[2,1]:
                score=25
            return dict(median=score)
        history,best=tune(DEV[:2],1000,4,time_trial,12)
        self.assertEqual(best['median'],25)
        self.assertEqual(best['config']['split'],[2,1])
        self.assertLessEqual(sum(r['stage']=='search' for r in history),12)
        self.assertEqual(sum(r['stage']=='recheck' for r in history),2)

    def test_partial_when_context_exhausts_memory(self):
        pool=candidates(DEV[:1],120,4)
        self.assertTrue(any(c['layers']==8 for c in pool))
        self.assertTrue(any(c['layers']==16 for c in pool))

    def test_bad_split(self):
        for shares in ([0,10],[10],[-1,3]):
            with self.assertRaises(ValueError):
                flags(dict(TENSOR,split=shares))
