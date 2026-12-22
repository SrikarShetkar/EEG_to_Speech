"""Paired participant-level sensitivity analysis, not independent-window inference."""
import argparse,csv,itertools,json
from pathlib import Path
import numpy as np

def holm(ps):
    order=np.argsort(ps);out=np.zeros(len(ps));running=0.
    for rank,i in enumerate(order):
        running=max(running,(len(ps)-rank)*ps[i]);out[i]=min(1.,running)
    return out.tolist()
def signflip(d,seed=42,draws=19999):
    d=np.asarray(d,float);n=len(d);obs=abs(d.mean())
    if n<=16:
        samples=np.array(list(itertools.product((-1,1),repeat=n)))
        return float(np.mean(np.abs(samples@d/n)>=obs-1e-12))
    rng=np.random.default_rng(seed);total=0
    for start in range(0,draws,1000):
        b=min(1000,draws-start);s=rng.choice([-1,1],(b,n))
        total+=int(np.sum(np.abs(s@d/n)>=obs-1e-12))
    return (1+total)/(draws+1)
def compare(data,model,baseline,metric,seed=42):
    def keyed(name):
        result={}
        for row in data:
            if row['model']!=name:continue
            key=(row['subject'],row['stimulus'],row.get('chapter_fold','0'))
            if key in result:raise ValueError(f'Duplicate run metric {name}: {key}')
            result[key]=float(row[metric])
        return result
    a,b=keyed(model),keyed(baseline)
    if not a or a.keys()!=b.keys():raise ValueError(f'Unmatched test coverage: {model} vs {baseline}')
    by={}
    direction=-1 if metric in ('mae','rmse','dynamic_mae') else 1
    for k,x in a.items():by.setdefault(k[0],[]).append(direction*(x-b[k]))
    sub={k:float(np.mean(v)) for k,v in by.items()};d=np.array(list(sub.values()))
    if not np.isfinite(d).all():raise ValueError('Nonfinite contrasts')
    n=len(d);rng=np.random.default_rng(seed)
    ci=np.quantile(rng.choice(d,(5000,n),replace=True).mean(1),[.025,.975]).tolist() if n>=2 else None
    sd=d.std(ddof=1) if n>=2 else 0
    return {'model':model,'baseline':baseline,'metric':metric,'n_subjects':n,'n_matched_runs':len(a),'mean_advantage':float(d.mean()),'subject_bootstrap_95ci':ci,'paired_dz':float(d.mean()/sd) if sd>0 else None,'p_signflip':signflip(d,seed) if n>=2 else None,'subject_advantages':sub}
def main():
    p=argparse.ArgumentParser();p.add_argument('metrics');p.add_argument('--out',required=True);p.add_argument('--model',default='dynamic_ridge');p.add_argument('--baselines',nargs='+',default=['ridge','median','mean','shuffled_mel','zero_eeg']);p.add_argument('--metric',choices=['temporal_pcc','derivative_pcc','mae','rmse','dynamic_mae'],default='temporal_pcc');a=p.parse_args()
    with open(a.metrics) as f:data=list(csv.DictReader(f))
    if len({(r.get('provenance'),r.get('mode')) for r in data})!=1:raise ValueError('Do not mix protocols/provenance')
    rs=[compare(data,a.model,x,a.metric) for x in a.baselines]
    valid=[r for r in rs if r['p_signflip'] is not None]
    for r,pval in zip(valid,holm([r['p_signflip'] for r in valid])):r['p_holm']=pval
    Path(a.out).write_text(json.dumps({'provenance':data[0].get('provenance','UNKNOWN'),'metric':a.metric,'inference':'Participant-aggregated exploratory sign-flip sensitivity; shared training folds/stimuli can induce dependence. Not confirmatory inference.','comparisons':rs},indent=2))
if __name__=='__main__':main()
