function [fval, info, exit_flag, arg1, arg2] = tobj2(x)
  info = zeros(4,1); exit_flag = 1; arg2 = [];
  x = x(:);
  ff = [ (x(1)-0.3)*(x(1)-0.3); 2*(x(2)+0.1*x(1))*(x(2)+0.1*x(1)); (x(3)-x(1)*x(2))*(x(3)-x(1)*x(2)); 0.5*(x(4)-1)*(x(4)-1)*(1+0.1*x(3)*x(3)); (x(1)+x(2)+x(3)+x(4)-1.5)*(x(1)+x(2)+x(3)+x(4)-1.5)*0.2; 1e-3*(x(1)*x(4))*(x(1)*x(4)) ];
  arg1 = ff; fval = ((((ff(1)+ff(2))+ff(3))+ff(4))+ff(5))+ff(6);
end
