var yy_; varexo ee_; parameters rho_; rho_=0.5;
model(linear); yy_=rho_*yy_(-1)+ee_; end;
shocks; var ee_; stderr 1; end;
stoch_simul(order=1, irf=0, noprint, nograph);
for k=1:3, fprintf('k=%d v=%.4f\n',k,k/7); end
fprintf('%s %d\n','a',1); fprintf(1,'x=%g\n',pi); disp(pi); disp([1 2;3 4]); disp('abc'); disp({1,2});
x1=5
y1=[1 2 3]
z1='str'
display(x1);
s.a=1; s
warning('my warning %d', 3); warning('a:b','id warning'); warning('off','all'); warning('gone');
oo_.a=1;
m=sprintf('%8.4f',[pi;exp(1)]); oo_.b=double(m);
fid=fopen('out_tmp.txt','w'); fprintf(fid,'%d,%.3f\n',[1 2 3;0.5 0.25 0.125]); fclose(fid); 
oo_.h=exist('s','var'); delete('out_tmp.txt');
