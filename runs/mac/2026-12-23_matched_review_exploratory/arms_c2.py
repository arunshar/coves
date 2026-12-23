import sys,os,time,json,numpy as np,torch
sys.path.insert(0,'.'); torch.set_num_threads(2)
from coves.physbench import matched as M
from coves.physbench.spoofs import *
from coves.physbench.spoofs import _direction
from coves.physbench.study import *
from coves.physbench.study import rule_matrix
D=os.environ['TMPDIR']+'/matched_check/'
archs=[a for a in sys.argv[1].split(',') if a!='none']; seeds=list(map(int,sys.argv[2].split(','))); outf=sys.argv[3]; want=sys.argv[4].split(',')
def edge(x,seed):
    st=x.copy();ra=x.copy();ok=np.zeros(len(x),bool)
    for i,w in enumerate(x):
        rng=np.random.default_rng([seed,991,i]); tau=(w[:,SEC]-w[0,SEC])/(w[-1,SEC]-w[0,SEC])
        on=rng.uniform(.25,.75); L=.4; b=min(rng.uniform(.5,4.),.5*float(np.median(w[:,SOG]))); sg=rng.choice([-1.,1.])
        d=_direction(w)[0]; d=d if rng.random()<.5 else d@np.array([[0.,1.],[-1.,0.]])
        z=np.clip((tau-on)/L+.5,0,1); prof={'s':(tau>=on).astype(float),'r':.5*(1-np.cos(np.pi*z))}
        if b<=0: continue
        o={k:add_velocity(w,p[:,None]*d*sg*b) for k,p in prof.items()}
        if all(passes_filter(v[None])[0] and not np.array_equal(v,w) for v in o.values()): st[i],ra[i],ok[i]=o['s'],o['r'],True
    return st,ra,ok
def four(P,cal):
    x=P['train'];Q=('peak_knots','largest_shift_km','mean_knots','last_shift_km');A=[]
    for n in('smooth','steps'):
        g=P[n+'_ok']&(P[n+'_peak_knots']>0)&(P[n+'_last_shift_km']>0)
        A.append([np.log(np.where(g,np.maximum(P[f'{n}_{q}'],1e-9),np.nan)) for q in Q])
    gap=np.max([np.abs(a[:,None]-b[None]) for a,b in zip(*A)],0); gap=np.where(np.isfinite(gap),gap,np.inf).reshape(-1,len(x))
    b=gap.argmin(0); i,j=np.unravel_index(b,(24,24)); k=np.exp(gap.min(0))<=cal; r=np.arange(len(x))
    return P['smooth'][i,r][k],P['steps'][j,r][k],k
res={}
for s in seeds:
    t0=time.time(); P=dict(np.load(D+f'pool{s}.npz')); x=P['train'];test=P['test']; sets={}
    if 'edge' in want:
        st,ra,ok=edge(x,s); sets['ST']=(x[ok],st[ok]);sets['RA']=(x[ok],ra[ok])
    if 'four' in want:
        a,b,k=four(P,1.25); pass
        # same windows, two-quantity matching
        def ar(n):
            g=P[n+'_ok']&(P[n+'_peak_knots']>0)&(P[n+'_largest_shift_km']>0)
            return tuple(np.where(g,P[f'{n}_{q}'],np.nan) for q in('peak_knots','largest_shift_km'))
        i,j,gap=M.closest_pairs(ar('smooth'),ar('steps')); r=np.arange(len(x)); k2=k&(gap<=1.1)
        sets['CM2']=(x[k2],P['smooth'][i,r][k2]);sets['BM2']=(x[k2],P['steps'][j,r][k2])
    del P; F={}
    for a,(g,v) in sets.items():
        z=M.sizes(v,g); print(s,a,len(g),{q:np.median(u).round(3) for q,u in z.items()},'range/unique rule AUC',flush=True)
        X=np.concatenate([g,v]);y=np.repeat([0,1],len(g))
        F['TREE_'+a]=train_trees(rule_matrix(X).numpy(),y,seed=s);F['LR_'+a]=train_logistic(X,y)
        for ar_ in archs: F[ar_+'_'+a],_=train_network(X,y,s,ar_,60)
        print('  ',a,round(time.time()-t0),'s',flush=True)
    for gname,fams in M.GROUPS.items():
        for f in fams:
            for b in (BUDGETS if not archs else (1.,2.,4.)):
                v,ok,_=make_spoofs(test,(f,),(s,TEST_SPLIT,FAMILY_ID[f],int(10*b)),b); X=np.concatenate([test[ok],v[ok]]);y=np.repeat([0,1],int(ok.sum())); R=rule_matrix(X).numpy()
                for n,h in F.items(): res.setdefault(f'{gname}|{f}|{b:g}|{n}',[]).append(float(tie_aware_auc(h(R) if n.startswith('TREE') else h(X),y)))
json.dump(res,open(D+'rev/'+outf,'w'))
prs=[p for p in(('RA','ST'),('CM4','BM4'),('CM2','BM2')) if p[0] in sets]
def ci(d):
    d=np.array(d);h={2:12.706,3:4.303}.get(len(d),float('nan'))*d.std(ddof=1)/len(d)**.5 if len(d)>1 else float('nan'); return f'{d.mean():+.3f}[{d.mean()-h:+.3f},{d.mean()+h:+.3f}]'
for det in['TREE','LR',*archs]:
  for a,b in prs:
    for B in('0.5','1','2','4'):
      for g,fs in M.GROUPS.items():
        if f'{g}|{fs[0]}|{B}|{det}_{a}' not in res: continue
        A=np.mean([res[f'{g}|{f}|{B}|{det}_{a}'] for f in fs],0);C=np.mean([res[f'{g}|{f}|{B}|{det}_{b}'] for f in fs],0)
        print(det,B,g,a,A.mean().round(3),b,C.mean().round(3),ci(A-C), {f:round(np.mean(np.subtract(res[f'{g}|{f}|{B}|{det}_{a}'],res[f'{g}|{f}|{B}|{det}_{b}'])),3) for f in fs} if B=='2' else '')
