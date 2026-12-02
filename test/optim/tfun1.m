function f = tfun1(x)
  global CALLS
  x = x(:);
  CALLS(end+1,:) = x';
  a = x(2)-x(1)*x(1); b = 1-x(1); c = x(3)-0.5*x(2); d = x(4)-1;
  f = 100*(a*a) + b*b + 3*(c*c) + d*d + 0.1*(((x(1)*x(1)+x(2)*x(2))+x(3)*x(3))+x(4)*x(4));
end
