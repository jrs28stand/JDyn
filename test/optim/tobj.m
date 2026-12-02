function [fval, info, exit_flag, arg1, arg2] = tobj(x)
  global CALLS NOBJ
  CALLS(end+1,:) = x(:)';
  arg1 = []; arg2 = []; exit_flag = 1; info = zeros(4,1);
  % Rosenbrock-like valley with a forbidden half-space beyond a wall (info = 1 there)
  if x(1) > 0.6 || x(2) < -0.5
    info = [1; 0; 0; 5]; fval = NaN; exit_flag = 0; return
  end
  fval = 100*(x(2)-x(1)^2)^2 + (1-x(1))^2 + 3*(x(3)-0.5*x(2))^2 + (x(4)-1)^2;
end
