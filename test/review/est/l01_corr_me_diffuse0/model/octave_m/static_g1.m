function [g1, T_order, T] = static_g1(y, x, params, sparse_rowval, sparse_colval, sparse_colptr, T_order, T)
if nargin < 8
    T_order = -1;
    T = NaN(0, 1);
end
[T_order, T] = l01_corr_me_diffuse0.static_g1_tt(y, x, params, T_order, T);
g1_v = NaN(13, 1);
g1_v(1)=(-params(2));
g1_v(2)=(-((1-params(4))*params(6)));
g1_v(3)=(-1);
g1_v(4)=(-params(3));
g1_v(5)=1-params(1);
g1_v(6)=(-((1-params(4))*params(5)));
g1_v(7)=params(3);
g1_v(8)=1-params(4);
g1_v(9)=(-1);
g1_v(10)=1-params(7);
g1_v(11)=(-1);
g1_v(12)=1-params(8);
g1_v(13)=1;
g1 = sparse(sparse_rowval, sparse_colval, g1_v, 6, 6);
end
