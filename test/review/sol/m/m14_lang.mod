@#include "hdrl.inc"
oo_.a1=double(int2str([1.4 2.6;-3.5 10])); oo_.a2=double([isvector(zeros(1,0)) isvector(zeros(0,1)) isvector([]) isvector(5) isvector([1 2]) isvector(ones(2))]);
x=[]; x([1 2],:)=[7;8]; oo_.a3=x; x=[]; x(:,[1 2])=[7 8;9 1]; oo_.a4=x; x=[]; x(2,:)=[1 2 3]; oo_.a5=x; x=[]; x(:,3)=[1;2]; oo_.a6=x;
oo_.b1=accumarray([1;2;1;4],[10;20;30;40]); oo_.b2=accumarray([1 1;2 2;1 1],[1;2;3]); oo_.b3=accumarray([1;2;1],[5;6;7],[3 1],@max); oo_.b4=accumarray([1;2;2],1);
oo_.c1=circshift([1 2 3 4],1); oo_.c2=circshift([1 2;3 4;5 6],-1); oo_.c3=circshift([1 2;3 4;5 6],1,2);
oo_.d1=interp1([1 2 4],[10 20 15],[0 1 1.5 3 4 5]); oo_.d2=interp1([1 2 4]',[10 20 15]',[0;3],'linear','extrap'); oo_.d3=interp1([1 2 4],[10 20 15],[0 3],'linear',0);
oo_.e1=quantile([3 1 2 5 4.5],[0.1 0.5 0.9]); oo_.e2=quantile([3 1;2 5;4 7;1 1],0.3); oo_.e3=quantile([3;1;2;9],[0.25;0.75]); oo_.e4=quantile([3 1 2 5],0.5,2);
oo_.f1=roots([1 -6 11 -6]); oo_.f2=roots([2 -4 0]); oo_.f3=polyval([1 2 3],[1 2;3 4]); oo_.f4=trapz([1 2 4]); oo_.f5=trapz([0 1 3],[1 2 4]);
oo_.g1=double(xor([1 0 1],[1 1 0])); oo_.g2=rot90([1 2;3 4]); oo_.g3=cross([1 2 3],[4 5 6]); [a,b]=meshgrid(1:3,1:2); oo_.g4=a; oo_.g5=b;
oo_.h1=double(ischar(info_try(0)));
oo_.k1=double(num2str([1.5 2;-3.25 100])); oo_.k2=double(num2str([1 2 3])); oo_.k3=double(num2str([1 -2;300 NaN])); oo_.k4=double(num2str([pi;exp(1)],8)); oo_.k5=double(int2str([1 2;3 4]));
