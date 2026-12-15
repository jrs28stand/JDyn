function [g1, T_order, T] = dynamic_g1(y, x, params, steady_state, sparse_rowval, sparse_colval, sparse_colptr, T_order, T)
if nargin < 9
    T_order = -1;
    T = NaN(5, 1);
end
[T_order, T] = ramst_block_mfs1.dynamic_g1_tt(y, x, params, steady_state, T_order, T);
g1_v = NaN(17, 1);
g1_v(1)=(-(params(5)*x(1)*getPowerDeriv(y(2),params(1),1)))-(1-params(3));
g1_v(2)=(-params(6));
g1_v(3)=1;
g1_v(4)=getPowerDeriv(y(6),(-params(2)),1);
g1_v(5)=1;
g1_v(6)=(-(T(4)*T(2)*params(5)*params(1)*y(15)*getPowerDeriv(y(7),params(1)-1,1)));
g1_v(7)=1;
g1_v(8)=(-params(7));
g1_v(9)=(-params(7));
g1_v(10)=1;
g1_v(11)=1;
g1_v(12)=(-(T(5)*getPowerDeriv(y(11),(-params(2)),1)));
g1_v(13)=(-(T(4)*T(2)*params(5)*params(1)*T(3)));
g1_v(14)=(-(params(5)*T(1)));
g1_v(15)=(-1);
g1_v(16)=(-1);
g1_v(17)=(-1);
g1 = sparse(sparse_rowval, sparse_colval, g1_v, 5, 18);
end
