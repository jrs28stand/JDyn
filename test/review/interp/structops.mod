var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
s.a=1; s.b='two'; s.c=[1 2 3]; f=fieldnames(s); oo_.a=numel(f); for i=1:numel(f), v=s.(f{i}); oo_.b(i)=numel(v); end
t=rmfield(s,{'a','b'}); oo_.c=numel(fieldnames(t)); oo_.d=[isfield(s,'a') isfield(s,'z')]; s=setfield(s,'d',4); oo_.e=getfield(s,'d');
c=struct2cell(s); oo_.f=size(c); u=cell2struct({1;2},{'p';'q'},1); oo_.g=[u.p u.q]; 
q=struct('n',{{'a','b'}},'v',3); oo_.h=[size(q) numel(q.n) q.v];
w.x.y.z=1; w.x.y.w=2; oo_.i=w.x.y.z+w.x.y.w; names=fieldnames(w.x.y); oo_.j=numel(names);
nm='dyn'; w.([nm '_1'])=5; oo_.k=w.dyn_1; oo_.l=isstruct(w); oo_.m=isempty(struct()); oo_.n=isempty(struct([]));
r=struct(); for k={'gdp','inf'}, r.(k{1})=numel(k{1}); end; oo_.o=[r.gdp r.inf];
a.v(3).w=4; oo_.p=size(a.v); a.v(2).w=2; oo_.q=[a.v.w]; a.v(1)=[]; oo_.r=numel(a.v); oo_.s=a.v(end).w;
p=struct('n',{'x','y'},'val',{1,2}); idx=find(strcmp({p.n},'y')); oo_.t=p(idx).val; p(idx)=[]; oo_.u=numel(p);
h=struct('n',{'b','a','c'}); [~,o]=sort({h.n}); h=h(o); oo_.v=double([h.n]);
g=arrayfun(@(k) struct('id',k,'sq',k^2), 1:4); oo_.w=[g([g.sq]>3).id];
oo_.x=numel(struct2cell(struct('a',1,'b',2))); 
