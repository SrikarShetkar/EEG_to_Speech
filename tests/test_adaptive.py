import tempfile,unittest
import numpy as np
from experiment import seed_fixture,load,score
from advanced import chapter_folds,partition
from adaptive import mixing_weights,select_calibration,run_fold,band_remove
class TestAdaptive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=tempfile.TemporaryDirectory();seed_fixture(cls.t.name);cls.runs=load(cls.t.name)
    @classmethod
    def tearDownClass(cls):cls.t.cleanup()
    def test_simplex_recovery(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(1000,2,3));y=x[:,:,1]
        w=mixing_weights(x,y)
        self.assertTrue(np.allclose(w.sum(1),1));self.assertTrue((w>=0).all());self.assertTrue((w[:,1]>.9).all())
    def test_calibration_isolation(self):
        plan=chapter_folds(self.runs)[0];tr,va,te=partition(self.runs,'sub-001','loso',plan)
        cal=select_calibration(self.runs,'sub-001',plan,1)
        self.assertEqual({x.subject for x in cal},{'sub-001'})
        self.assertFalse({x.stimulus for x in cal}&{x.stimulus for x in te+va})
        self.assertFalse({x.subject for x in cal}&{x.subject for x in tr})
    def test_band_remove(self):
        r=self.runs[0];z=band_remove(r,4,8)
        self.assertEqual(z.eeg.shape,r.eeg.shape);self.assertTrue(np.isfinite(z.eeg).all())
        self.assertFalse(np.array_equal(z.eeg,r.eeg))
    def test_full_adaptive(self):
        report,rows,res=run_fold(self.runs,'sub-001',chapter_folds(self.runs)[0],200,19,1,True,2)
        self.assertEqual(len(rows),8);self.assertEqual(len(report['occlusion']),7)
        self.assertGreater(score(res['adaptive_zero_shot']),.6)
        self.assertEqual(report['fixed_lag'],8)
        self.assertTrue(np.allclose(np.array(report['weights_by_mel_band']).sum(1),1))
if __name__=='__main__':unittest.main()

class TestWhisperManifest(unittest.TestCase):
    def test_join_reference(self):
        from whisper_transcribe import join_references
        r=dict(subject='s',stimulus='a',segment='1',model='m',audio='a.wav')
        ref=dict(subject='s',stimulus='a',segment='1',reference='hello world')
        self.assertEqual(join_references([r],[ref])[0]['reference'],'hello world')
        with self.assertRaises(ValueError):join_references([r],[])
        with self.assertRaises(ValueError):join_references([r,dict(r,model='n',segment='2')],[ref])
