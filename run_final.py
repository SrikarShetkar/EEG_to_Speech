"""One-command offline final benchmark runner; fails closed on missing coverage."""
import argparse,subprocess,sys
from pathlib import Path

def command(*parts):
    cmd=[sys.executable,*map(str,parts)]
    print('Running:', ' '.join(cmd),flush=True);subprocess.run(cmd,check=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('--out',required=True);p.add_argument('--synthetic',action='store_true');p.add_argument('--subject');p.add_argument('--chapter-folds',type=int,default=0);p.add_argument('--cap',type=int,default=1200);p.add_argument('--permutations',type=int,default=999);p.add_argument('--calibration-runs',type=int,default=1);p.add_argument('--save-predictions',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parent;out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    cache=Path(a.cache).resolve()
    if a.synthetic:
        if list(cache.glob('*.npz')):raise ValueError('Use fresh synthetic cache')
        command(root/'fixture.py',cache)
    command(root/'audit_cache.py',cache,'--expected-subjects',3 if a.synthetic else 19,'--expected-stimuli',6 if a.synthetic else 20,'--out',out/'cache_audit.json')
    shared=[cache,'--cap',a.cap,'--permutations',a.permutations,'--chapter-folds',a.chapter_folds]
    if a.synthetic:shared+=['--allow-synthetic']
    if a.subject:shared+=['--subject',a.subject]
    command(root/'advanced.py',*shared,'--out',out/'advanced')
    command(root/'paired_statistics.py',out/'advanced/run_metrics.csv','--out',out/'advanced/paired.json')
    extra=['--save-predictions'] if a.save_predictions else []
    command(root/'adaptive.py',*shared,'--calibration-runs',a.calibration_runs,'--occlusion',*extra,'--out',out/'adaptive')
    command(root/'paired_statistics.py',out/'adaptive/run_metrics.csv','--model','adaptive_zero_shot','--baselines','fixed_lag','multilag_ridge','--out',out/'adaptive/zero_shot_paired.json')
    command(root/'paired_statistics.py',out/'adaptive/run_metrics.csv','--model','adaptive_calibrated','--baselines','adaptive_zero_shot','--out',out/'adaptive/calibration_paired.json')
if __name__=='__main__':main()
