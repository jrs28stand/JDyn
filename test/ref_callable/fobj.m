function [r,J] = fobj(x)
r = [x(1)^2-4; x(2)-x(1)];
J = [2*x(1) 0; -1 1];
