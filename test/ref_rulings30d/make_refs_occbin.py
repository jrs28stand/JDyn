"""The models of occbin.mat (filter_initial_state with OccBin), and how Dynare 7.2 was run on them under Octave 8.4:
   python3 make_refs_occbin.py FOLDER (which holds dfull.m and dmiss.m), then there, for every name in cases.txt, in an Octave process of its own (occbin's solvers
   keep the rules of the model before in persistent variables):   CASE=name octave-cli --no-gui one.m < /dev/null"""
import os, sys
os.chdir(sys.argv[1])
HET="heteroskedastic_shocks; var e; periods 1, 6:7; scales 6, 0.3; var u; periods 1, 9; values 2.5, 0.1; end;\n"
# rmin: the bound of r (-1000: never reached)
def mod(name, data='dfull', het=False, fis='q(0)=3; x(0)=-1;', redux=False, opt='', lines='', cap=None, ivf=False, occ=True, rho='0.9'):
    me = '' if ivf else 'var y1; stderr 0.5; var y2; stderr 0.4;'
    s=f'''var x q z y1 s y2{' r' if occ else ''}; varexo e u; varobs y1 y2; parameters a; a=0.5;
model; q=e; x={rho}*x(-1)+u+a*q(-1){'-0.2*(1.5*x-r)' if cap else ''}; z=q(-1)+0.2*x(-1); y1=x+q; s=x-q+0.3*u; y2=x-0.4*q;
'''+(f"[name='r',relax='LB'] r=1.5*x;\n[name='r',bind='LB'] r={cap or -1000};\n" if occ else '')+'end;\n'+(f"occbin_constraints; name 'LB'; {f'bind 1.5*x<{cap}; relax 1.5*x>{cap}' if cap else 'bind r<-1000; relax 1.5*x>-1000'}; end;\n" if occ else '')+f'''steady_state_model; x=0; q=0; z=0; y1=0; s=0; y2=0; {'r=0;' if occ else ''} end;
shocks; var e; stderr 0.8; var u; stderr 1; {me} end;
estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
'''
    if het: s+=HET
    if fis: s+=f"filter_initial_state; {fis} end;\n"
    if occ: s+=f"occbin_setup(likelihood_periodic_solution,smoother_periodic_solution{',likelihood_inversion_filter,smoother_inversion_filter' if ivf else ''});\noptions_.occbin.smoother.plot=false;\n"
    s+=lines+f"\nestimation(datafile={data},mode_compute=0,mh_replic=0,{'heteroskedastic_filter,' if het else ''}{'smoother_redux,' if redux else ''}{opt}smoother,nograph,nodisplay,order=1,prefilter=0,cova_compute=0) x q z y1 s y2;\n"
    open(name+'.mod','w').write(s)
L="options_.occbin.likelihood.first_period_occbin_update=%s; options_.occbin.smoother.first_period_occbin_update=%s;"
OFF="options_.occbin.likelihood.use_updated_regime=0;"; H0="options_.Harvey_scale_factor=0;"; K="lik_init=2,"
C=dict(o1=dict(), o1m=dict(data='dmiss'), o4=dict(lines=L%(4,4)), oi=dict(lines=L%('inf',1)), ois=dict(lines=L%(1,'inf')), oo=dict(lines=OFF), oh=dict(het=True), oh4=dict(het=True,lines=L%(4,4)), oho=dict(het=True,lines=OFF),
 ok=dict(opt=K,lines=H0), ok4=dict(opt=K,lines=H0+L%(4,4)), oko=dict(opt=K,lines=H0+OFF), ok0=dict(opt=K,lines=H0+OFF,fis=''), oH=dict(opt=K), oHo=dict(opt=K,lines=OFF),
 ob=dict(cap=-1.2), ob0=dict(cap=-1.2,fis=''), ob4=dict(cap=-1.2,lines=L%(4,4)), obo=dict(cap=-1.2,lines=OFF), obm=dict(cap=-1.2,data='dmiss'), obk=dict(cap=-1.2,opt=K,lines=H0),
 obs=dict(cap=-1.2,fis='x(0)=-2/0.9;'), obsm=dict(cap=-1.2,fis='x(0)=-2/0.9;',data='dmiss'), obsh=dict(cap=-1.2,fis='x(0)=-2/0.9;',het=True), obh=dict(cap=-1.2,het=True),
 or0=dict(redux=True,fis=''), or1=dict(redux=True), orb=dict(redux=True,cap=-1.2), oiv=dict(ivf=True), oiv0=dict(ivf=True,fis=''), oivb=dict(ivf=True,cap=-1.2), oivb0=dict(ivf=True,cap=-1.2,fis=''), od=dict(opt='diffuse_filter,',lines='options_.occbin.likelihood.status=false;'),
 k0=dict(opt=K,lines=H0,fis=''), k04=dict(opt=K,lines=H0+L%(4,4),fis=''), k0i=dict(opt=K,lines=H0+L%('inf',1),fis=''), k0h=dict(opt=K,lines=H0+OFF,fis='',het=True),
 k0m=dict(opt=K,lines=H0+OFF,fis='',data='dmiss'), k0b=dict(opt=K,lines=H0+OFF,fis='',cap=-1.2), k4b=dict(opt=K,lines=H0+L%(4,4),fis='',cap=-1.2), k4o=dict(opt=K,lines=H0+OFF+L%(4,4),fis=''),
 lin=dict(occ=False), l4=dict(occ=False,opt='lik_init=4,'), o5=dict(opt='lik_init=4,'))
C.update(p4=dict(opt='lik_init=4,',fis=''), p4u=dict(opt='lik_init=4,',fis='',lines=L%(4,4)), p4i=dict(opt='lik_init=4,',fis='',lines=L%('inf',1)), p4o=dict(opt='lik_init=4,',fis='',lines=OFF), p4b=dict(opt='lik_init=4,',fis='',cap=-1.2),
 p4s=dict(opt='lik_init=4,'), p4m=dict(opt='lik_init=4,',fis='',data='dmiss',cap=-1.2), p5=dict(opt='lik_init=5,',fis=''), p5b=dict(opt='lik_init=5,',fis='',cap=-1.2), p5s=dict(opt='lik_init=5,'),
 p5r=dict(opt='lik_init=5,',fis='',rho='1'), p5rb=dict(opt='lik_init=5,',fis='',rho='1',cap=-1.2), l5r=dict(occ=False,opt='lik_init=5,',fis='',rho='1'),
 rd=dict(opt='diffuse_filter,',lines="options_.occbin.likelihood.status=false;",redux=True,rho='1',fis=''), rdn=dict(opt='diffuse_filter,',lines="options_.occbin.likelihood.status=false;",rho='1',fis=''))
for k,v in C.items(): mod(k,**v)
open('cases.txt','w').write('\n'.join(C)+'\n')
open('runcase.m','w').write("function s=runcase(f__)\nclear -global\nclear evaluate_likelihood\nevalin('base','global oo_ M_ options_ estim_params_ bayestopt_ dataset_ dataset_info');\nevalin('base',['dynare ' f__ '.mod console noclearall']);\nglobal oo_ M_ options_ estim_params_ bayestopt_\ns=struct(); s.sm=oo_.SmoothedVariables; s.up=oo_.UpdatedVariables; s.sh=oo_.SmoothedShocks;\ntry, s.V=oo_.Smoother.State_uncertainty; s.P=oo_.Smoother.Variance; end\n[ll,priorv]=evaluate_likelihood('prior mean',M_,estim_params_,oo_,options_,bayestopt_); s.ll=ll; try, s.init=oo_.Smoother.loglinear; end; try, s.lsh=oo_.occbin.linear_smoother.etahat(:,1); s.la0=oo_.occbin.linear_smoother.alphahat0; s.a0=oo_.occbin.smoother.alphahat0; end\nend\n")
open('one.m','w').write("warning('off','all'); addpath('/root/ref/dynare-7.2/matlab');\nfor p__ = {'control','datatypes','io','optim','statistics'}, try, pkg('load', p__{1}); catch, end, end\nf__=getenv('CASE');\ntry, evalc('s=runcase(f__);');\n  printf('RES %s ll %.10g e1 %.6g z1 %.6g uz1 %.6g x %s\\n',f__,s.ll,s.sh.e(1),s.sm.z(1),s.up.z(1),mat2str(s.sm.x(1:7)',4));\n  save('-v7',['r_' f__ '.mat'],'s');\ncatch e, printf('FAIL %s %s\\n',f__,e.message), end\n")
