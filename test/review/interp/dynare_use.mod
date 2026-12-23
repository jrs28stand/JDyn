var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
names=M_.endo_names; oo_.a=numel(names); oo_.b=double(names{1}); i=strmatch('yy_',M_.endo_names,'exact'); oo_.c=i; j=find(strcmp(M_.param_names,'rho_')); oo_.d=M_.params(j);
[tf,k]=ismember({'yy_'},M_.endo_names); oo_.e=k; oo_.f=oo_.steady_state(k);
for i=1:M_.exo_nbr, fprintf('%s %g\n', M_.exo_names{i}, M_.Sigma_e(i,i)); oo_.g(i)=sqrt(M_.Sigma_e(i,i)); end
oo_.h=isfield(oo_,'dr'); f=fieldnames(oo_); oo_.i=any(strcmp(f,'var')); m=struct(); for i=1:M_.endo_nbr, m.(M_.endo_names{i})=oo_.var(i,i); end; oo_.j=m.yy_;
o=options_.order; oo_.k=o; options_.irf=5; oo_.l=options_.irf; 
p=M_.params; p(j)=0.25; M_.params=p; [info,oo_,options_]=stoch_simul(M_,options_,oo_,[]); oo_.m=oo_.var; oo_.n=size(oo_.irfs.yy__ee_);
irf=oo_.irfs.([M_.endo_names{1} '_' M_.exo_names{1}]); oo_.o=irf(1:3); oo_.q=cumsum(irf);
oo_.r=double(sprintf('%s,',M_.endo_names{:})); c=[M_.endo_names; M_.exo_names]; oo_.s=size(c);
