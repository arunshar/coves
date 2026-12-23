import sys,os,time,numpy as np
sys.path.insert(0,'.')
from coves.physbench import matched as M
from coves.physbench.study import load_pool,draw_split,TRAIN_SPLIT
from coves.physbench.spoofs import TRAIN_SMOOTH,make_spoofs
D=os.environ['TMPDIR']+'/matched_check/'
C=['data/physbench/ais_2023_01_01_T64.npz','data/physbench/ais_2023_01_02_T64.npz','data/physbench/ais_2023_04_01_T64.npz','data/physbench/ais_2023_07_15_T64.npz']
w,ids=load_pool(C); t,tid=load_pool(['data/physbench/ais_2023_10_01_strict_T64.npz']); new=t[~np.isin(tid,ids)]
for seed in map(int,sys.argv[1:]):
    t0=time.time(); tr,rows=draw_split(w,ids,8000,2048,seed,np.arange(len(new))); x=w[tr]
    out={'train':x,'test':new[rows]}
    for side,(n,fam) in enumerate((('smooth',TRAIN_SMOOTH),('steps',M.STEPS))):
        S=[];O=[];N=[]
        for k in range(24):
            s,ok,f=make_spoofs(x,fam,(seed,TRAIN_SPLIT,M.MATCH_KEY,side,k)); S.append(s);O.append(ok);N.append(f)
        out[n]=np.array(S);out[n+'_ok']=np.array(O);out[n+'_fam']=np.array(N)
        z=[M.sizes(s,x) for s in S]
        for q in z[0]: out[f'{n}_{q}']=np.array([a[q] for a in z])
    np.savez(D+f'pool{seed}.npz',**out); print(seed,time.time()-t0,flush=True)
