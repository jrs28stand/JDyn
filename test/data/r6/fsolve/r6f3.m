function [r, J] = r6f3(p)
% fsolve.m's 4-equation test problem with its analytic Jacobian, and a call counter
global NFEV; NFEV = NFEV + 1;
x = p(1); y = p(2); z = p(3); w = p(4);
r = zeros (4, 1);
r(1) = 3*x + 4*y + exp (z + w) - 1.007;
r(2) = 6*x - 4*y + exp (3*z + w) - 11;
r(3) = x^4 - 4*y^2 + 6*z - 8*w - 20;
r(4) = x^2 + 2*y^3 + z - w - 4;
if nargout > 1
  J = [3, 4, exp(z+w), exp(z+w); 6, -4, 3*exp(3*z+w), exp(3*z+w); 4*x^3, -8*y, 6, -8; 2*x, 6*y^2, 1, -1];
end
