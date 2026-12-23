import sys,json,torch,numpy as np
sys.path.insert(0,'.'); torch.set_num_threads(4)
from coves.data.datapipes.ais_cache import load_ais_caches
from coves.eval.consistent_spoofs import *
pool=load_ais_caches([f'data/cache/ais_{d}_T64.pt' for d in ('2023_01_01','2023_01_02','2023_04_01','2023_07_15')],max_per_cache=40000,seed=0).float()
kept=pool[moving_windows(pool)]
r=json.load(open('runs/mac/2026-12-21_consistent_pilot/metrics.json'))['result']['auc_per_seed']
A={f:[] for f in UNSEEN}
for s in range(5):
    _,val=study_split(kept,8000,2048,s)
    for f in UNSEEN:
        x,y=make_pairs(val,seed=s+777,spoof_fn=with_curation_renorm(with_consistent_motion(test_families()[f])))
        v=x[...,3]; A[f].append(tie_aware_auc((v.amax(1)-v.amin(1)).numpy(),y.numpy()))
m=np.mean([A[f] for f in UNSEEN],0); print('speed range',{f:round(np.mean(A[f]),3) for f in UNSEEN},'mean %.3f'%m.mean(),m.round(3))
for a in ('B','C','D','C_drift'):
    for f in (*UNSEEN,'mean'):
        p=np.mean([r[g][f'consistent:{a}'] for g in UNSEEN],0) if f=='mean' else np.array(r[f][f'consistent:{a}'])
        d=p-(m if f=='mean' else np.array(A[f])); se=d.std(ddof=1)/5**.5
        print(a,f,'%+.3f [%+.3f,%+.3f] %d/5'%(d.mean(),d.mean()-2.776*se,d.mean()+2.776*se,(d>0).sum()))
json.dump({'rule':'max minus min reported speed','auc_per_seed':A},open('speed_range.json','w'),indent=1)
