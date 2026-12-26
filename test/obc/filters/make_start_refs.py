"""References for test_obc_pf.jl: the start of pydyn's particle filter (pydyn main 53557ef), given its normal draws.

    python make_start_refs.py PYDYN_FOLDER      (DYNARE_PREPROCESSOR and PYDYN_KORDER_LIB set)
"""
import sys, warnings; sys.path.insert(0,sys.argv[1]); warnings.filterwarnings('ignore')
import numpy as np, tempfile, shutil
from pathlib import Path
from scipy.io import loadmat, savemat
import pydyn
from pydyn import enkf as en, obc_pf
from pydyn.enkf_estimation import occbin_problem
from pydyn.occbin_estimation import OccbinEstimation
REF=Path(sys.argv[1])/'reference'; d=Path(tempfile.mkdtemp()); shutil.copy(REF/'occest_nkm.mod',d)
m=pydyn.Model(pydyn.run_preprocessor(d/'occest_nkm.mod')); r=loadmat(REF/'occest_nkm_lik.mat',squeeze_me=True)
data=np.atleast_2d(r['data'].T).T; X=np.atleast_2d(r['X'])
class D:
    def __init__(s,N,ns,nx,nb,seed):
        g=np.random.default_rng(seed); s.N=N; s.i=g.standard_normal((ns,N)); s.b=g.standard_normal((nx,N,nb))
    def initial(s,dim): return s.i
    def burnin(s,t,nx): return s.b[:,:,t]
out={}
def case(tag,order,form,t0,gap,scale=1.0,N=24,nb=12):
    dat=data[t0:t0+8].copy(); dat[:gap]=np.nan
    e=OccbinEstimation(m,data={v:dat[:,j] for j,v in enumerate(m.varobs)},nobs=8,first_obs=1,obc_filter='particle',obc_method='news',obc_order=order,obc_formulation=form,obc_pf_initial_scale=scale)
    e._H0=np.diag(0.05*np.nanvar(data,axis=0)); th=X[:,0] if X.shape[0]==e.n else X[0]
    tr,Y,H,Q,ob=occbin_problem(e,th); tr.nburn=nb if order==2 else tr.nburn; rows=tr.obs_rows_of(e._obs_decl)
    q=D(N,tr.start_model().ist.size,Q.shape[0],max(tr.nburn,1) if order==2 else 1,len(out)+5)
    x,lw,tot=obc_pf._guided_start(tr,q,Y,H,rows,0.05)
    out[tag]=dict(order=order,form=form,t0=t0,gap=gap,scale=scale,nburn=nb,initial=q.i,burnin=q.b,X=x,lw=lw,total=tot,plain=tr.initial(q))
    print(tag,x.shape,float(tot),float(1/np.exp(2*lw).sum()),tr.first_periods())
zl=int(np.argmin(data[:,1])); print('lowest rate at',zl,data[max(zl-3,0):zl+4,1])
case('o1_lcp',1,'lcp',0,0); case('o1_bound',1,'regime',zl,0); case('o1_gap',1,'lcp',zl-3,2); case('o2_lcp',2,'lcp',0,0); case('o2_bound',2,'regime',zl,0); case('o2_bound_lcp',2,'lcp',zl,0); case('o2_gap',2,'regime',zl-3,2); case('o1_scale',1,'lcp',0,0,0.3); case('o2_scale',2,'lcp',zl,0,0.3)
savemat(str(Path(__file__).with_name('pf_start_nkm.mat')),out,do_compression=True)
