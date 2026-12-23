var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
k=0; s=0; while k<10, k=k+1; if k==3, continue; elseif k==8, break; end; s=s+k; end; oo_.a=[k s];
for v={'a','bb','zz',3}
  x=v{1};
  switch x
    case 'a'
      r=1;
    case {'bb','c'}
      r=2;
    case 3
      r=3;
    otherwise
      r=-1;
  end
  if ~exist('acc','var'), acc=[]; end
  acc(end+1)=r;
end
oo_.b=acc;
try, error('my:id','value %d too large',5); catch err, oo_.c=double([err.identifier '|' err.message]); end
try, error('plain message'); catch err, oo_.d=double([err.identifier '|' err.message]); end
try, a=[1 2]; a(3), catch err, oo_.e=1; end
try, ones(2,3)*ones(2,3), catch err, oo_.g=1; end
try; try; error('A:b','in'); catch e1; rethrow(e1); end; catch e2; oo_.h=double(e2.identifier); end
try, assert(1==2,'assert:me','bad %s','thing'), catch q, oo_.k=double([q.identifier q.message]); end
try, c={1}; c{2}, catch q, oo_.l=1; end
try, s=struct(); s.zz, catch q, oo_.m=1; end
n=0; for i=1:3, for j=1:3, if j==2, break; end; n=n+10*i+j; end; end; oo_.n=n;
for col=[1 2;3 4], oo_.o=col; end
k=0; for i=[], k=k+1; end; for i=zeros(0,3), k=k+1; end; oo_.p=k;
if [1 1 0], oo_.q=1; else oo_.q=2; end; if [], oo_.r=1; else oo_.r=2; end
x=3; y=x>2 && x<5; oo_.s=[y xor(true,false) ~y !y];
