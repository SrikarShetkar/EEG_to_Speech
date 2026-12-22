"""Final candidate: validation-learned per-band lag mixture + labeled subject calibration.
Offline research implementation. Not a claim of novelty or improved human-EEG results.
"""
import argparse,csv,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy import optimize,signal,linalg
from experiment import load,design,select,predict,score,rows,null_test,retrieval,save,RATE
from advanced import chapter_folds,partition,dynamic_metrics

LAGS=(-16,-8,0,8,16,24,32)
ALPHAS=(.01,.1,1.)

def mixing_weights(predictions,truth,reg=.01):
    """Fit nonnegative per-band simplex weights on centered validation predictions."""
    X=np.asarray(predictions,dtype='f8'); Y=np.asarray(truth,dtype='f8')
    if X.ndim!=3 or Y.shape!=X.shape[:2]:raise ValueError('Expected (frames,bands,lag) and (frames,bands)')
    X=X-X.mean(0);Y=Y-Y.mean(0)
    K=X.shape[-1];W=np.empty((X.shape[1],K));u=np.ones(K)/K
    for b in range(X.shape[1]):
        x=X[:,b,:];y=Y[:,b];scale=max(np.mean(y*y),1e-9)
        G=x.T@x/len(y)/scale+reg*np.eye(K); c=x.T@y/len(y)/scale+reg*u
        fun=lambda w:float(w@G@w-2*c@w)
        jac=lambda w:2*(G@w-c)
        fit=optimize.minimize(fun,u,jac=jac,method='SLSQP',bounds=[(0,1)]*K,
            constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(K)}],options={'maxiter':100,'ftol':1e-9})
        if not fit.success:raise RuntimeError(f'Lag mixture optimization failed: {fit.message}')
        W[b]=np.clip(fit.x,0,1);W[b]/=W[b].sum()
    return W

def bank_predict(r,bank):
    ps=[];indices=None
    for lag,model in bank:
        p,ix=predict(r,[lag],model)
        if indices is not None and not np.array_equal(indices,ix):raise ValueError('Unaligned lag bank')
        indices=ix;ps.append(p)
    return np.stack(ps,axis=-1),indices

def fit_bank(train,val,cap):
    bank=[(l,select(train,val,[l],'mel',cap,ALPHAS)) for l in LAGS]
    xs=[];ys=[]
    for r in val:
        p,ix=bank_predict(r,bank);y=r.mel[ix]
        # Center per recording before pooling; remove run-specific stationary offsets.
        xs.append(p-p.mean(0));ys.append(y-y.mean(0))
    weights=mixing_weights(np.concatenate(xs),np.concatenate(ys))
    lag_scores=[score([(r,bank_predict(r,[(l,m)])[0][:,:,0],r.mel[design(r,[l])[1]]) for r in val]) for l,m in bank]
    return bank,weights,int(np.argmax(lag_scores)),lag_scores

def mixed(r,bank,w):
    p,ix=bank_predict(r,bank)
    return np.einsum('tbk,bk->tb',p,w),ix

def calibration_fit(runs,bank,w,cap,alpha=.5):
    """Fit a residual affine ridge using labeled calibration chapters only.
    Predictor features are lag-bank output plus current EEG; no held-out test EEG is used.
    """
    xs=[];ys=[]
    for r in runs:
        p,ix=mixed(r,bank,w)
        if cap and len(ix)>cap:
            sel=np.linspace(0,len(ix)-1,cap,dtype=int);p=p[sel];ix=ix[sel]
        xs.append(np.concatenate([p,r.eeg[ix]],axis=1));ys.append(r.mel[ix]-p)
    x=np.concatenate(xs);y=np.concatenate(ys);mx=x.mean(0);my=y.mean(0)
    sd=np.maximum(x.std(0),1e-6);z=(x-mx)/sd
    wfit=linalg.solve(z.T@z+alpha*len(x)*np.eye(x.shape[1]),z.T@(y-my),assume_a='pos')
    return mx,sd,my,wfit

def calibrated(r,bank,w,cal):
    p,ix=mixed(r,bank,w);mx,sd,my,coef=cal
    return p+(np.concatenate([p,r.eeg[ix]],axis=1)-mx)/sd@coef+my,ix

def select_calibration(runs,subject,plan,n):
    # Fixed, lexicographic calibration IDs drawn from source-training chapter set;
    # never touch shared validation or test chapter IDs.
    barred=set(plan['test'])|set(plan['validation'])
    eligible=sorted((r for r in runs if r.subject==subject and r.stimulus not in barred),key=lambda r:r.stimulus)
    if n<1 or len(eligible)<n:raise ValueError('Insufficient disjoint calibration runs')
    return eligible[:n]

def band_remove(r,low,high):
    """Offline test-time spectral intervention on already prepared EEG."""
    sos=signal.butter(3,[low,high],btype='bandstop',fs=r.rate,output='sos')
    return replace(r,eeg=signal.sosfiltfilt(sos,r.eeg,axis=0).astype('f4'))

def channel_remove(r,start,stop,mean):
    x=r.eeg.copy();x[:,start:stop]=mean[start:stop]
    return replace(r,eeg=x)

def pairs_for(test,fn):
    out=[]
    for r in test:
        p,ix=fn(r);out.append((r,p,r.mel[ix]))
    return out

def run_fold(runs,subject,plan,cap,perms,cal_runs,occlusion, group):
    train,val,test=partition(runs,subject,'loso',plan)
    bank,w,best,scores=fit_bank(train,val,cap)
    fixed_lag, fixed_model=bank[best]
    mult=select(train,val,list(LAGS),'mel',cap,ALPHAS)
    caldata=select_calibration(runs,subject,plan,cal_runs)
    cal=calibration_fit(caldata,bank,w,cap)
    results={'fixed_lag':pairs_for(test,lambda r:predict(r,[fixed_lag],fixed_model)),
             'multilag_ridge':pairs_for(test,lambda r:predict(r,list(LAGS),mult)),
             'adaptive_zero_shot':pairs_for(test,lambda r:mixed(r,bank,w)),
             'adaptive_calibrated':pairs_for(test,lambda r:calibrated(r,bank,w,cal))}
    ablations=[]
    if occlusion:
        # Train-based reference for zero/mean occlusion, not test-set statistics.
        ref=np.mean([r.eeg.mean(0) for r in train],axis=0);base=score(results['adaptive_zero_shot'])
        for lo,hi in [(1,4),(4,8),(8,13),(13,30),(30,39)]:
            pp=pairs_for([band_remove(r,lo,hi) for r in test],lambda r:mixed(r,bank,w))
            ablations.append({'kind':'frequency_band_stop','range':[lo,hi],'pcc':score(pp),'drop':base-score(pp)})
        for start in range(0,len(ref),group):
            end=min(start+group,len(ref))
            pp=pairs_for([channel_remove(r,start,end,ref) for r in test],lambda r:mixed(r,bank,w))
            ablations.append({'kind':'channel_index_group','range':[start,end],'pcc':score(pp),'drop':base-score(pp)})
    report={'subject':subject,'chapter_fold':plan['fold'],'lags_samples':list(LAGS),'lags_ms':[1000*l/RATE for l in LAGS],
            'weights_by_mel_band':w.tolist(),'fixed_lag':fixed_lag,'validation_lag_pcc':scores,
            'splits':{k:[f'{r.subject}/{r.stimulus}' for r in v] for k,v in [('source_train',train),('source_validation',val),('target_calibration',caldata),('target_test',test)]},
            'nulls':{k:null_test(v,perms) for k,v in results.items()},
            'retrieval':{k:retrieval(v) for k,v in results.items()},'occlusion':ablations}
    rr=[]
    for name,pairs in results.items():
        for r,p,y in pairs:rr.append(dict(rows([(r,p,y)],name)[0],**dynamic_metrics(p,y)))
    return report,rr,results

def main():
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('--out',required=True);p.add_argument('--subject');p.add_argument('--chapter-folds',type=int,default=0);p.add_argument('--cap',type=int,default=1200);p.add_argument('--permutations',type=int,default=999);p.add_argument('--calibration-runs',type=int,default=1);p.add_argument('--occlusion',action='store_true');p.add_argument('--channel-group',type=int,default=16);p.add_argument('--save-predictions',action='store_true');p.add_argument('--allow-synthetic',action='store_true');a=p.parse_args()
    if min(a.permutations,a.calibration_runs,a.channel_group)<1 or min(a.cap,a.chapter_folds)<0:raise ValueError('Invalid config')
    runs=load(a.cache);origin=runs[0].origin
    if origin=='SYNTHETIC' and not a.allow_synthetic:raise ValueError('Synthetic fixture refused')
    subjects=[a.subject] if a.subject else sorted({r.subject for r in runs})
    if len({r.subject for r in runs})<3:raise ValueError('Require >2 participants')
    plans=chapter_folds(runs);plans=plans[:a.chapter_folds] if a.chapter_folds else plans
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);reports=[];allrows=[];t=time.monotonic()
    for sub in subjects:
        for plan in plans:
            r,rr,preds=run_fold(runs,sub,plan,a.cap,a.permutations,a.calibration_runs,a.occlusion,a.channel_group)
            reports.append(r)
            for x in rr:x.update(chapter_fold=plan['fold'],provenance=origin,mode='loso_with_separate_calibration')
            allrows.extend(rr)
            if a.save_predictions:
                for name,pairs in preds.items():
                    dest=out/'predictions'/sub/f'fold-{plan["fold"]}'/name;dest.mkdir(parents=True,exist_ok=True)
                    for run,p,y in pairs:np.savez_compressed(dest/f'{run.subject}_stim-{run.stimulus}.npz',pred=p,truth=y,subject=run.subject,stimulus=run.stimulus,start_frame=int(np.ceil(.45*run.rate)),provenance=origin)
            print(sub,plan['fold'],'fixed lag',r['fixed_lag'],flush=True)
    with (out/'run_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(allrows[0]));writer.writeheader();writer.writerows(allrows)
    (out/'report.json').write_text(json.dumps({'provenance':origin,'config':vars(a),'elapsed_seconds':time.monotonic()-t,'reports':reports},indent=2))
if __name__=='__main__':main()
