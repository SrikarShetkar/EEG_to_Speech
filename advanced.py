"""Crossed subject/chapter benchmark and dynamic-regularized linear hypothesis.

This is a new candidate objective, not established novelty. No real-data claims.
All candidate selection is on validation chapters, never on outer test data.
"""
import argparse,csv,json,platform,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy import linalg
from experiment import load,design,corr,score,mae,evaluate,select,rows,baselines,null_test,retrieval,RATE

def chapter_folds(runs,size=2):
    ids=sorted({r.stimulus for r in runs})
    if size<2 or len(ids)<3*size:
        raise ValueError('Require at least 3 blocks of >=2 chapters')
    blocks=[ids[i:i+size] for i in range(0,len(ids),size)]
    # Final incomplete block is training-only in all plans; report explicitly.
    blocks=[b for b in blocks if len(b)==size]
    return [{'fold':i,'test':b,'validation':blocks[(i-1)%len(blocks)]} for i,b in enumerate(blocks)]

def partition(runs,subject,mode,plan):
    tests=set(plan['test']); vals=set(plan['validation'])
    if tests&vals:raise ValueError('Overlapping stimuli')
    if mode not in ('within','loso'):raise ValueError('Unknown mode')
    if subject not in {r.subject for r in runs}:raise ValueError('Unknown subject')
    pool=[r for r in runs if (r.subject==subject if mode=='within' else r.subject!=subject)]
    train=[r for r in pool if r.stimulus not in tests|vals]
    val=[r for r in pool if r.stimulus in vals]
    test=[r for r in runs if r.subject==subject and r.stimulus in tests]
    if len({r.stimulus for r in train})<2 or not val or {r.stimulus for r in test}!=tests:
        raise ValueError('Incomplete subject/chapter split')
    return train,val,test

def temporal_statistics(train,lags,cap):
    """Ridge + derivative MSE + within-run demeaned MSE.
    Objective on standardized design Z:
      ||Y-ZW-b||² + beta||ΔY-ΔZW||² + gamma||Yc-ZcW||² + alpha*n||W||².
    Differencing is within a recording ONLY (never across recording boundaries).
    """
    G=B=sx=sy=DG=DB=CG=CB=None;n=0
    for r in train:
        x,ix=design(r,lags,cap);y=r.mel[ix].astype('f8')
        # Derivatives use the actual immediately preceding native frame, not the previous subsampled frame.
        prev=np.concatenate([r.eeg[ix-1+lag] for lag in lags],axis=1).astype('f8')
        dx=x-prev;dy=y-r.mel[ix-1]
        xc=x-x.mean(0);yc=y-y.mean(0)
        stats=(x.T@x,x.T@y,x.sum(0),y.sum(0),dx.T@dx,dx.T@dy,xc.T@xc,xc.T@yc)
        if G is None:G,B,sx,sy,DG,DB,CG,CB=stats
        else:
            G+=stats[0];B+=stats[1];sx+=stats[2];sy+=stats[3];DG+=stats[4];DB+=stats[5];CG+=stats[6];CB+=stats[7]
        n+=len(x)
    mx=sx/n;my=sy/n;G-=n*np.outer(mx,mx);B-=n*np.outer(mx,my)
    sd=np.sqrt(np.maximum(np.diag(G)/n,1e-12))
    return G,B,DG,DB,CG,CB,mx,my,sd,n
def temporal_solve(stats,alpha,beta,gamma):
    G,B,DG,DB,CG,CB,mx,my,sd,n=stats
    reg=(G+beta*DG+gamma*CG)/sd[:,None]/sd[None,:]
    rhs=(B+beta*DB+gamma*CB)/sd[:,None]
    weights=linalg.solve(reg+alpha*n*np.eye(len(sd)),rhs,assume_a='pos')
    return alpha,mx,sd,my,weights

def temporal_fit(train,lags,alpha,beta,gamma,cap):
    return temporal_solve(temporal_statistics(train,lags,cap),alpha,beta,gamma)

def choose_dynamic(train,val,lags,cap):
    # Small predeclared grid; optional leave-out ablations evaluated on same outer test.
    candidates=[]
    stats=temporal_statistics(train,lags,cap)
    for beta,gamma in [(0,0),(1,0),(0,1),(1,1),(4,1)]:
        for alpha in [.01,.1,1]:
            m=temporal_solve(stats,alpha,beta,gamma)
            candidates.append((score(evaluate(val,lags,m,'mel')),alpha,beta,gamma,m))
    best=max(candidates,key=lambda x:x[0])
    return best, [{'val_pcc':s,'alpha':a,'beta':b,'gamma':g} for s,a,b,g,_ in candidates]

def dynamic_metrics(p,y):
    p=np.asarray(p);y=np.asarray(y)
    pc=p-p.mean(0);yc=y-y.mean(0)
    pv=np.std(p,axis=0);yv=np.std(y,axis=0)
    good=yv>1e-10
    return {'dynamic_mae':float(np.mean(np.abs(pc-yc))),
            'derivative_pcc':corr(np.diff(p,axis=0),np.diff(y,axis=0)),
            'variance_ratio':float(np.mean(pv[good]/yv[good])) if good.any() else None}

def run_fold(train,val,test,cap,permutations):
    grids={'post':list(range(0,33,4)),'pre':list(range(0,-33,-4)),'zero':[0]}
    cand=[]
    for name,lags in grids.items():
        m=select(train,val,lags,'envelope',cap,[.01,.1,1])
        cand.append((score(evaluate(val,lags,m,'envelope')),name,lags,m))
    v,direction,lags,env= max(cand,key=lambda x:x[0])
    plain=select(train,val,lags,'mel',cap,[.01,.1,1])
    shuffled=select(train,val,lags,'mel',cap,[.01,.1,1],True)
    best,grid=choose_dynamic(train,val,lags,cap);_,alpha,beta,gamma,model=best
    predictions={'ridge':evaluate(test,lags,plain,'mel'),'dynamic_ridge':evaluate(test,lags,model,'mel'),
                 'shuffled_mel':evaluate(test,lags,shuffled,'mel')}
    predictions.update(baselines(train,test,lags,'mel',cap))
    predictions['zero_eeg']=evaluate([replace(r,eeg=np.zeros_like(r.eeg)) for r in test],lags,model,'mel')
    out=[]
    for name,pairs in predictions.items():
        for r,p,y in pairs:
            out.append(dict(rows([(r,p,y)],name)[0],**dynamic_metrics(p,y)))
    report={'lag_direction':direction,'lags':lags,'validation_envelope_pcc':v,
            'envelope_null':null_test(evaluate(test,lags,env,'envelope'),permutations),
            'selected':{'alpha':alpha,'beta':beta,'gamma':gamma,'validation_pcc':best[0]},
            'grid':grid,'dynamic_null':null_test(predictions['dynamic_ridge'],permutations),
            'retrieval':{k:retrieval(v) for k,v in predictions.items()},
            'splits':{k:[f'{r.subject}/{r.stimulus}' for r in v] for k,v in [('train',train),('validation',val),('test',test)]}}
    return report,out

def main():
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('--out',required=True);p.add_argument('--mode',choices=['within','loso'],default='loso');p.add_argument('--subject');p.add_argument('--chapter-folds',type=int,default=0,help='0=all disjoint chapter folds');p.add_argument('--cap',type=int,default=1200);p.add_argument('--permutations',type=int,default=999);p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args()
    if a.cap<0 or a.permutations<1 or a.chapter_folds<0:raise ValueError('Invalid experiment configuration')
    runs=load(a.cache);origin=runs[0].origin
    if origin=='SYNTHETIC' and not a.allow_synthetic:raise ValueError('Synthetic fixture refused')
    plans=chapter_folds(runs);plans=plans[:a.chapter_folds] if a.chapter_folds else plans
    subjects=[a.subject] if a.subject else sorted({r.subject for r in runs})
    if a.mode=='loso' and len({r.subject for r in runs})<3:raise ValueError('Need at least three subjects')
    all_rows=[];reports=[];t0=time.monotonic()
    for subject in subjects:
        for plan in plans:
            tr,va,te=partition(runs,subject,a.mode,plan)
            report,rr=run_fold(tr,va,te,a.cap,a.permutations)
            report.update(subject=subject,chapter_fold=plan['fold'])
            for row in rr:row.update(chapter_fold=plan['fold'],provenance=origin,mode=a.mode)
            all_rows.extend(rr);reports.append(report)
            print(subject,plan['fold'],report['selected'],flush=True)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with (out/'run_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
    (out/'report.json').write_text(json.dumps({'provenance':origin,'mode':a.mode,'chapter_plans':plans,'subjects':subjects,'config':vars(a),'python':platform.python_version(),'numpy':np.__version__,'seconds':time.monotonic()-t0,'reports':reports},indent=2))
if __name__=='__main__':main()
