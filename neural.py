"""Optional PyTorch dual-resolution offline model and controlled ablations.
No claim of proven novelty or performance. Use only after envelope sanity gate.
"""
import argparse,json,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from experiment import load,split,design,corr,score,mae,null_test,rows,retrieval,RATE

class Model(nn.Module):
    def __init__(self,inputs,bands,width=64,fusion=True):
        super().__init__()
        self.fusion=fusion
        self.stem=nn.Conv1d(inputs,width,1)
        self.blocks=nn.ModuleList([nn.Conv1d(width,width,5,padding=2*d,dilation=d) for d in (1,2,4)])
        self.norms=nn.ModuleList([nn.LayerNorm(width) for _ in self.blocks])
        self.coarse=nn.Conv1d(width,bands,1)
        self.gate=nn.Conv1d(width*2,width,1)
        self.fine=nn.Conv1d(width,bands,1)
        self.eeg_embed=nn.Linear(width,32)
        self.audio_embed=nn.Linear(bands,32)
    def forward(self,x):
        h=self.stem(x.transpose(1,2))
        for conv,norm in zip(self.blocks,self.norms):
            h=h+F.gelu(norm(conv(h).transpose(1,2)).transpose(1,2))
        c=F.avg_pool1d(h,4,4,ceil_mode=True)
        up=F.interpolate(c,size=h.shape[-1],mode='linear',align_corners=False)
        g=torch.sigmoid(self.gate(torch.cat([h,up],1)))
        f=g*h+(1-g)*up if self.fusion else h
        return self.fine(f).transpose(1,2),self.coarse(c).transpose(1,2),self.eeg_embed(h.transpose(1,2))
def coarse_target(y):
    return F.avg_pool1d(y.transpose(1,2),4,4,ceil_mode=True).transpose(1,2)
def loss_fn(model,p,c,z,y,ids,variant):
    base=F.l1_loss(p,y)+.5*F.l1_loss(c,coarse_target(y))
    if variant=='reconstruction_only': return base
    # Reward temporal dynamics, not just long-term spectral mean.
    dy=y[:,1:]-y[:,:-1];dp=p[:,1:]-p[:,:-1]
    yp=y-y.mean(1,keepdim=True);pp=p-p.mean(1,keepdim=True)
    temporal=1-F.cosine_similarity(yp,pp,dim=1,eps=1e-6).mean()
    # Within each window: discriminate time-local acoustic representations.
    # Use temporally separated 16-frame blocks, exclude ambiguous immediate neighbours.
    e=F.avg_pool1d(z.transpose(1,2),16,16).transpose(1,2)
    a=F.avg_pool1d(y.transpose(1,2),16,16).transpose(1,2)
    a=a-a.mean(1,keepdim=True)
    e=e-e.mean(1,keepdim=True)
    e=F.normalize(e,dim=-1);a=F.normalize(model.audio_embed(a),dim=-1)
    logits=e@a.transpose(1,2)/.12
    n=logits.shape[-1];i=torch.arange(n,device=y.device)
    mask=(i[:,None]-i[None,:]).abs()==1
    logits=logits.masked_fill(mask[None],-1e4)
    labels=i[None].expand(len(y),-1).reshape(-1)
    contrast=F.cross_entropy(logits.reshape(-1,n),labels)
    return base+.2*F.l1_loss(dp,dy)+.2*temporal+.1*contrast
class Windows(Dataset):
    def __init__(self,runs,lags,mu,sd,length=344,stride=172):
        self.runs=runs;self.lags=lags;self.mu=mu;self.sd=sd;self.length=length;self.items=[]
        # No windows span runs; validation/test use nonoverlapping windows.
        margin=int(np.ceil(.45*RATE))
        for i,r in enumerate(runs):
            for start in range(margin,len(r.eeg)-margin-length+1,stride):
                self.items.append((i,start))
        if not self.items:raise ValueError('No complete windows')
    def __len__(self):return len(self.items)
    def __getitem__(self,i):
        ri,t=self.items[i];r=self.runs[ri];idx=np.arange(t,t+self.length)
        x=np.concatenate([r.eeg[idx+l] for l in self.lags],1)
        return torch.from_numpy(((x-self.mu)/self.sd).astype('f4')),torch.from_numpy(r.mel[idx].astype('f4')),ri
def stats(train,lags):
    count=0;s=q=None
    for r in train:
        x,_=design(r,lags)
        s=x.sum(0) if s is None else s+x.sum(0);q=(x*x).sum(0) if q is None else q+(x*x).sum(0);count+=len(x)
    mu=s/count;return mu,np.sqrt(np.maximum(q/count-mu*mu,1e-8))
@torch.no_grad()
def predict_runs(model,runs,ds,device,batch):
    model.eval();pred={};truth={}
    for x,y,idx in DataLoader(ds,batch_size=batch,shuffle=False):
        p=model(x.to(device))[0].cpu().numpy()
        for i,k in enumerate(idx.tolist()):
            pred.setdefault(k,[]).append(p[i]);truth.setdefault(k,[]).append(y[i].numpy())
    if len(pred)!=len(runs):raise ValueError('At least one run has no complete windows')
    return [(runs[k],np.concatenate(pred[k]),np.concatenate(truth[k])) for k in sorted(pred)]
def run(a):
    runs=load(a.cache)
    if runs[0].origin=='SYNTHETIC' and not a.allow_synthetic:raise ValueError('Synthetic not allowed')
    audit=json.loads(Path(a.audit).read_text())
    if audit['mode']!=a.mode or audit['provenance']!=runs[0].origin:raise ValueError('Audit must match protocol and provenance')
    fold=next(r for r in audit['reports'] if r['fold']==a.subject)
    # Do not use test significance as a selection criterion. Investigate a failed sanity check before publication.
    lags=fold['lags_samples']
    train,val,test=split([r for r in runs if r.subject==a.subject] if a.mode=='within' else runs,a.mode,a.subject)
    expected={k:[f'{r.subject}/{r.stimulus}' for r in v] for k,v in [('train',train),('val',val),('test',test)]}
    if expected!=fold['splits']:raise ValueError('Audit partitions differ')
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(a.seed)
    device=torch.device(a.device);mu,sd=stats(train,lags)
    tr=Windows(train,lags,mu,sd);va=Windows(val,lags,mu,sd,stride=344);te=Windows(test,lags,mu,sd,stride=344)
    model=Model(len(mu),runs[0].mel.shape[1],fusion=a.variant!='no_fusion').to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=.01)
    best=-float('inf');state=None;history=[];wait=0
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for ep in range(a.epochs):
        model.train();losses=[]
        for x,y,i in DataLoader(tr,batch_size=a.batch,shuffle=True):
            opt.zero_grad();x=x.to(device);y=y.to(device)
            p,c,z=model(x);loss=loss_fn(model,p,c,z,y,i,a.variant);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step();losses.append(loss.item())
        val_pcc=score(predict_runs(model,val,va,device,a.batch));history.append({'epoch':ep+1,'loss':float(np.mean(losses)),'validation_pcc':val_pcc})
        print(history[-1],flush=True)
        if val_pcc>best+1e-6:
            best=val_pcc;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};wait=0
        else:wait+=1
        if wait>=a.patience:break
    model.load_state_dict(state)
    testpairs=predict_runs(model,test,te,device,a.batch)
    torch.save({'state_dict':state,'mean':mu,'sd':sd,'lags':lags,'variant':a.variant,'bands':runs[0].mel.shape[1]},out/'model.pt')
    dest=out/'predictions'/a.subject/a.variant;dest.mkdir(parents=True,exist_ok=True)
    for r,p,y in testpairs:
        np.savez_compressed(dest/f'{r.subject}_stim-{r.stimulus}.npz',pred=p,truth=y,subject=r.subject,stimulus=r.stimulus,start_frame=int(np.ceil(.45*r.rate)),provenance=r.origin)
    report={'provenance':runs[0].origin,'subject':a.subject,'mode':a.mode,'variant':a.variant,'seed':a.seed,'lag_samples':lags,'history':history,'test_pcc':score(testpairs),'test_mae':mae(testpairs),'null':null_test(testpairs,a.permutations),'run_metrics':rows(testpairs,a.variant),'retrieval':retrieval(testpairs),'splits':expected}
    (out/'neural_report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache');p.add_argument('audit');p.add_argument('--subject',required=True);p.add_argument('--mode',choices=['within','loso'],default='within');p.add_argument('--variant',choices=['full','no_fusion','reconstruction_only'],default='full');p.add_argument('--out',required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--patience',type=int,default=5);p.add_argument('--seed',type=int,default=42);p.add_argument('--batch',type=int,default=16);p.add_argument('--permutations',type=int,default=999);p.add_argument('--device',default='cpu');p.add_argument('--allow-synthetic',action='store_true');run(p.parse_args())
