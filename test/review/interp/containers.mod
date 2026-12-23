var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
m=containers.Map(); m('a')=1; m('b')=[2 3]; oo_.a=[length(m) m('a') m('b')]; k=keys(m); oo_.b=double([k{:}]); v=values(m); oo_.c=[v{:}]; oo_.d=[isKey(m,'a') isKey(m,'z')]; oo_.e=isKey(m,{'a','q'});
m2=containers.Map({'x','y','z'},{10,20,30}); oo_.f=cell2mat(values(m2,{'z','x'})); remove(m2,'x'); oo_.g=length(m2); ks=keys(m2); oo_.h=double([ks{:}]);
m3=containers.Map('KeyType','double','ValueType','any'); m3(5)='five'; m3(2)='two'; k=keys(m3); oo_.i=cell2mat(k); oo_.j=double(m3(2)); oo_.k=length(m3);
m4=containers.Map(); m4('s')=struct('q',1); t=m4('s'); oo_.l=t.q; try, m4('nokey'), catch, oo_.m=1; end
n=containers.Map(); for i=1:3, n(sprintf('k%d',i))=i^2; end; kk=n.keys; s=0; for i=1:numel(kk), s=s+n(kk{i}); end; oo_.n=s;
