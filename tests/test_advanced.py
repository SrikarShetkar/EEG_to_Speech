import tempfile,unittest
from dataclasses import replace
import numpy as np
from experiment import seed_fixture,load,evaluate,score
from advanced import chapter_folds,partition,temporal_fit,dynamic_metrics,run_fold
from paired_statistics import holm,signflip,compare
from asr_metrics import edit_distance,evaluate as asr
from audit_cache import audit
class TestAdvanced(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();seed_fixture(cls.temp.name);cls.runs=load(cls.temp.name)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()
    def test_chapter_disjoint(self):
        plans=chapter_folds(self.runs);self.assertEqual(len(plans),3)
        self.assertEqual(len(set(sum([x['test'] for x in plans],[]))),6)
        for p in plans:
            tr,va,te=partition(self.runs,'sub-001','loso',p)
            self.assertFalse({r.subject for r in tr+va}&{r.subject for r in te})
            self.assertFalse({r.stimulus for r in tr}&{r.stimulus for r in te+va})
            self.assertFalse({r.stimulus for r in va}&{r.stimulus for r in te})
    def test_dynamic_fit(self):
        tr,_,te=partition(self.runs,'sub-001','loso',chapter_folds(self.runs)[0])
        m=temporal_fit(tr,[8],.01,1,1,300)
        self.assertGreater(score(evaluate(te,[8],m,'mel')),.6)
    def test_no_dynamics(self):
        y=np.arange(100)[:,None];r=dynamic_metrics(np.zeros_like(y),y)
        self.assertEqual(r['variance_ratio'],0)
        self.assertEqual(r['derivative_pcc'],0)
    def test_holm(self):self.assertTrue(np.allclose(holm([.01,.04,.03]),[.03,.06,.06]))
    def test_exact_sign_flip(self):self.assertAlmostEqual(signflip([1,1,1]),.25)
    def test_matched_coverage(self):
        rr=[dict(subject='s',stimulus='r',model='x',temporal_pcc=1)]
        with self.assertRaises(ValueError):compare(rr,'x','y','temporal_pcc')
    def test_wer(self):
        self.assertEqual(edit_distance(list('abc'),list('abd')),1)
        r=dict(subject='s',stimulus='1',segment='1',model='m',reference='Good morning!',hypothesis='Good evening',status='completed')
        self.assertEqual(asr([r])['corpus']['m']['wer'],.5)
        with self.assertRaises(ValueError):asr([dict(r,status='failed')])
    def test_audit(self):
        self.assertTrue(audit(self.runs,3,6)['passes_configured_coverage'])
        dup=replace(self.runs[0],subject='unknown')
        self.assertFalse(audit(self.runs+[dup],3,6)['passes_configured_coverage'])
    def test_complete_advanced_fold(self):
        tr,va,te=partition(self.runs,'sub-001','loso',chapter_folds(self.runs)[0])
        r,rows=run_fold(tr,va,te,200,19)
        self.assertEqual(len(rows),12)
        self.assertGreater(r['envelope_null']['observed'],.8)
if __name__=='__main__':unittest.main()
