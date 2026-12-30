import numpy as np, os, sys
os.chdir(sys.argv[1])      # an empty folder; then: octave-cli --no-gui go.m < /dev/null, which writes ref.mat (Dynare 7.2 under Octave 8.4)
T=14
rng=np.random.default_rng(3)
y=np.round(np.cumsum(rng.normal(size=(T,2))*np.array([1.2,0.8]),0)*0.7+np.array([4.0,-2.5]),2)
def wr(f,a):
    open(f,'w').write('\n'.join('%s=[%s];'%(n,';'.join('NaN' if np.isnan(v) else repr(float(v)) for v in a[:,i])) for i,n in enumerate(('y1','y2')))+'\n')
wr('dfull.m',y)
g=y.copy(); g[0,1]=np.nan; g[4,:]=np.nan; g[8,0]=np.nan; wr('dmiss.m',g)
g=y.copy(); g[0,:]=np.nan; g[5,1]=np.nan; wr('dnone.m',g)
HET="heteroskedastic_shocks; var e; periods 1, 6:7; scales 6, 0.3; var u; periods 1, 9; values 2.5, 0.1; end;\n"
FIS="filter_initial_state; q(0)=3; x(0)=-1; end;\n"
def mod(name, rho=0.9, data='dfull', corr=False, het=True, fis=False, redux=False, opt=''):
    s=f'''var x q z y1 s y2; varexo e u; varobs y1 y2; parameters a; a=0.5;
model(linear); q=e; x={rho}*x(-1)+u+a*q(-1); z=q(-1)+0.2*x(-1); y1=x+q; s=x-q+0.3*u; y2=x-0.4*q; end;
shocks; var e; stderr 0.8; var u; stderr 1; var y1; stderr 0.5; var y2; stderr 0.4; {"corr y1, y2 = 0.4;" if corr else ""} end;
estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
'''
    if het: s+=HET
    if fis: s+=FIS
    s+=("" if corr else "options_.smoothed_state_uncertainty=true;\n")+f"estimation(datafile={data},mode_compute=0,mh_replic=0,{'heteroskedastic_filter,' if het else ''}{'smoother_redux,' if redux else ''}{opt}smoother,filter_covariance,filter_step_ahead=[1:2],nograph,nodisplay,order=1,prefilter=0,cova_compute=0) x q z y1 s y2;\n"
    open(name+'.mod','w').write(s)
C=dict(
 h1=dict(), h2=dict(opt='kalman_algo=2,'), h1m=dict(data='dmiss'), h2m=dict(data='dmiss',opt='kalman_algo=2,'), h1n=dict(data='dnone'),
 hc1=dict(corr=True), hc2=dict(corr=True,opt='kalman_algo=2,'),
 hl2=dict(opt='lik_init=2,'), hl4=dict(opt='lik_init=4,'), hd3=dict(rho=1,opt='diffuse_filter,kalman_algo=3,'), hd4=dict(rho=1,opt='diffuse_filter,kalman_algo=4,'),
 hd4c=dict(rho=1,corr=True,opt='diffuse_filter,kalman_algo=4,'), hd3m=dict(rho=1,data='dmiss',opt='diffuse_filter,kalman_algo=3,'),
 hr=dict(redux=True), hp=dict(opt='presample=3,'), hf=dict(opt='first_obs=3,nobs=12,'),
 r1=dict(het=False,fis=True,redux=True), r2=dict(het=False,fis=True,redux=True,opt='kalman_algo=2,'), f1=dict(het=False,fis=True), f2=dict(het=False,fis=True,opt='kalman_algo=2,'),
 r1n=dict(het=False,fis=True,redux=True,data='dnone'), r1m=dict(het=False,fis=True,redux=True,data='dmiss'), f1m=dict(het=False,fis=True,data='dmiss'), r1h=dict(fis=True,redux=True),
)
for k,v in C.items(): mod(k,**v)
# known start: Harvey_scale_factor by a line
for k,v in dict(r0=dict(het=False,fis=True,redux=True,opt='lik_init=2,'),f0=dict(het=False,fis=True,opt='lik_init=2,'),r00=dict(het=False,redux=True,opt='lik_init=2,'),f00=dict(het=False,opt='lik_init=2,'),h0=dict(opt='lik_init=2,')).items():
    mod(k,**v); s=open(k+'.mod').read(); open(k+'.mod','w').write(s.replace('estimation(','options_.Harvey_scale_factor=0;\nestimation('))
    C[k]=v
for k,v in dict(d3r=dict(rho=1,het=False,fis=True,redux=True,opt='diffuse_filter,kalman_algo=3,'),d4r=dict(rho=1,het=False,fis=True,redux=True,opt='diffuse_filter,kalman_algo=4,'),d4f=dict(rho=1,het=False,fis=True,opt='diffuse_filter,kalman_algo=4,')).items():
    mod(k,**v); C[k]=v
open('cases.m','w').write('cases__={'+','.join("'%s'"%k for k in C)+'};\n')
open('runcase.m','w').write('''function s=runcase(f__)
clear -global
clear evaluate_likelihood
evalin('base','global oo_ M_ options_ estim_params_ bayestopt_ dataset_ dataset_info');
evalin('base',['dynare ' f__ '.mod console noclearall']);
global oo_ M_ options_ estim_params_ bayestopt_
s=struct(); s.sm=oo_.SmoothedVariables; s.up=oo_.UpdatedVariables; s.sh=oo_.SmoothedShocks; s.fl=oo_.FilteredVariables;
try, s.V=oo_.Smoother.State_uncertainty; s.P=oo_.Smoother.Variance; end
[ll,priorv]=evaluate_likelihood('prior mean',M_,estim_params_,oo_,options_,bayestopt_); s.ll=ll;
end
''')
open('go.m','w').write('''warning('off','all'); addpath('/root/ref/dynare-7.2/matlab');
for p__ = {'control','datatypes','io','optim','statistics'}, try, pkg('load', p__{1}); catch, end, end
global oo_ M_ options_ estim_params_ bayestopt_
cases; R__=struct();
for c__=1:numel(cases__)
 f__=cases__{c__};
 try, evalc('s=runcase(f__);');
  R__.(f__)=s; printf('RES %s ll %.10g e1 %.6g z1 %.6g uz1 %.6g\\n',f__,s.ll,s.sh.e(1),s.sm.z(1),s.up.z(1));
 catch e, printf('FAIL %s %s\\n',f__,e.message), end
end
save('-v7','ref.mat','R__');
''')
