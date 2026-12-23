function [g1, T_order, T] = dynamic_g1(y, x, params, steady_state, sparse_rowval, sparse_colval, sparse_colptr, T_order, T)
if nargin < 9
    T_order = -1;
    T = NaN(0, 1);
end
[T_order, T] = l01_corr_me_diffuse0.dynamic_g1_tt(y, x, params, steady_state, T_order, T);
g1_v = NaN(22, 1);
g1_v(1)=(-params(4));
g1_v(2)=(-params(7));
g1_v(3)=(-params(8));
g1_v(4)=1;
g1_v(5)=(-params(2));
g1_v(6)=(-((1-params(4))*params(6)));
g1_v(7)=(-1);
g1_v(8)=1;
g1_v(9)=(-((1-params(4))*params(5)));
g1_v(10)=params(3);
g1_v(11)=1;
g1_v(12)=(-1);
g1_v(13)=1;
g1_v(14)=(-1);
g1_v(15)=1;
g1_v(16)=1;
g1_v(17)=(-1);
g1_v(18)=(-params(3));
g1_v(19)=(-params(1));
g1_v(20)=(-1);
g1_v(21)=(-1);
g1_v(22)=(-1);
g1 = sparse(sparse_rowval, sparse_colval, g1_v, 6, 21);
end
