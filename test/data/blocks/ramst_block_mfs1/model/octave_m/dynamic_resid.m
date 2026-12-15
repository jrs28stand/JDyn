function [residual, T_order, T] = dynamic_resid(y, x, params, steady_state, T_order, T)
if nargin < 6
    T_order = -1;
    T = NaN(5, 1);
end
[T_order, T] = ramst_block_mfs1.dynamic_resid_tt(y, x, params, steady_state, T_order, T);
residual = NaN(5, 1);
residual(1) = y(6)+y(7)-params(5)*x(1)*T(1)-y(2)*(1-params(3));
residual(2) = y(6)^(-params(2))-T(4)*T(5);
    residual(3) = (y(8)) - (params(7)*y(9)+x(2));
    residual(4) = (y(9)) - (y(8)*params(7)+params(6)*y(4)+x(3));
    residual(5) = (y(10)) - (x(1));
end
