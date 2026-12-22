import tempfile, unittest
import numpy as np
from experiment import seed_fixture,load,split,design,corr,fit_fold,null_test,retrieval
class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();seed_fixture(cls.tmp.name);cls.runs=load(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_lag_direction(self):
        r=self.runs[0];x,idx=design(r,[8]);self.assertGreater(corr(x[:,0],r.envelope[idx]),.8)
    def test_no_stimulus_or_subject_overlap(self):
        tr,va,te=split(self.runs,'loso','sub-001')
        self.assertFalse({r.subject for r in tr+va}&{r.subject for r in te})
        self.assertFalse({r.stimulus for r in tr}&{r.stimulus for r in va+te})
        self.assertFalse({r.stimulus for r in va}&{r.stimulus for r in te})
    def test_known_signal(self):
        train,val,test=split(self.runs,'loso','sub-001')
        report,res=fit_fold(train,val,test,400,99,True)
        self.assertEqual(report['selected_direction'],'post_stimulus')
        self.assertGreater(report['envelope_null']['observed'],.8)
        self.assertLessEqual(report['envelope_null']['p_upper'],.05)
        self.assertGreater(len(report['scaling']),1)
    def test_constant_correlation(self): self.assertEqual(corr(np.ones(50),np.arange(50)),0)
    def test_retrieval_ties(self):
        r=self.runs[0];y=np.zeros((688,8));res=retrieval([(r,y,y)],344);self.assertEqual(res["top_k"]["1"],.5)
    def test_input_controls(self):
        train,val,test=split(self.runs,"loso","sub-001");report,_=fit_fold(train,val,test,300,19,False,5);self.assertEqual(set(report["mel_input_nulls"]),{"channel_permutation","phase_randomization","mismatched_run"})
    def test_null_cannot_zero(self):
        r=self.runs[0];a=r.envelope[50:-50,None];res=null_test([(r,a,a)],19);self.assertGreaterEqual(res['p_upper'],1/20)
if __name__=='__main__':unittest.main()
