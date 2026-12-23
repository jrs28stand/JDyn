var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
rhos=[0.1 0.3 0.9]; res=zeros(numel(rhos),3); names={};
for i=1:numel(rhos)
  set_param_value('rho_',rhos(i));
  [info, oo_, options_] = stoch_simul(M_, options_, oo_, []);
  res(i,:)=[rhos(i) oo_.var(1,1) oo_.dr.ghx(1)];
  names{end+1}=sprintf('rho=%.1f',rhos(i));
  r(i).rho=rhos(i); r(i).sd=sqrt(oo_.var(1,1)); r(i).name=names{i}; r(i).dr=oo_.dr;
end
oo_.a=res; oo_.b=double([names{:}]); oo_.c=[r.sd]; [~,imax]=max([r.sd]); oo_.d=imax; oo_.e=double(r(imax).name); oo_.f=r(2).dr.ghx;
T=sortrows(res,-2); oo_.g=T; mask=res(:,2)>1.05; oo_.h=res(mask,:); oo_.i=find(mask); oo_.j=cumsum(res(:,2));
for i=1:size(res,1), fprintf('%6.2f %10.4f %10.4f\n',res(i,:)); end
oo_.k=double(num2str(res)); oo_.l=double(mat2str(res,4)); oo_.m=double(sprintf('%.4g;',res'));
