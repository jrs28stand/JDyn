function r = r6f2(p)
% fsolve.m's own test problem (3 equations), with a call counter
global NFEV; NFEV = NFEV + 1;
x = p(1); y = p(2); z = p(3);
r = zeros (3, 1);
r(1) = sin (x) + y^2 + log (z) - 7;
r(2) = 3*x + 2^y -z^3 + 1;
r(3) = x + y + z - 5;
