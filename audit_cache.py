"""Coverage, exact duplicate EEG, and provenance checks before running experiments."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from experiment import load,RATE
def audit(runs,expected_subjects=19,expected_stimuli=20):
    subjects=sorted({r.subject for r in runs});stims=sorted({r.stimulus for r in runs})
    coverage={s:sorted({r.stimulus for r in runs if r.subject==s}) for s in subjects}
    hashes={};duplicates=[]
    for r in runs:
        digest=hashlib.sha256(np.ascontiguousarray(r.eeg).tobytes()).hexdigest();k=f'{r.subject}/{r.stimulus}'
        if digest in hashes:duplicates.append([hashes[digest],k])
        hashes[digest]=k
    missing={s:sorted(set(stims)-set(v)) for s,v in coverage.items() if set(v)!=set(stims)}
    real=runs[0].origin=='REAL_MANIFEST'
    problems=[]
    if len(subjects)!=expected_subjects:problems.append('subject count differs from expected')
    if len(stims)!=expected_stimuli:problems.append('stimulus count differs from expected')
    if missing:problems.append('incomplete observed subject/stimulus grid')
    if duplicates:problems.append('duplicate EEG arrays')
    if real and any(r.eeg.shape[1]!=128 or r.mel.shape[1]!=80 for r in runs):problems.append('unexpected real-data channel or mel count')
    return {'provenance':runs[0].origin,'subjects':subjects,'stimuli':stims,'runs':len(runs),'duration_minutes':sum(len(r.eeg) for r in runs)/RATE/60,'coverage':coverage,'missing_observed_chapters':missing,'duplicate_eeg':duplicates,'issues':problems,'passes_configured_coverage':not problems,'note':'Structural checks only. Confirm stimulus identities, offsets, artifact handling and dataset provenance independently.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('--out',required=True);p.add_argument('--expected-subjects',type=int,default=19);p.add_argument('--expected-stimuli',type=int,default=20);a=p.parse_args()
    result=audit(load(a.cache),a.expected_subjects,a.expected_stimuli)
    Path(a.out).write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ['provenance','runs','issues','passes_configured_coverage']}))
    if result['issues']:raise SystemExit(2)
