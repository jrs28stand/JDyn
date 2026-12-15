function y = r6f1(h)
% collard_2001_analytical_steady_state_helper's equation (alpha=.33, beta=.99, delta=.023, psi=1.7, theta=2.95) with a call counter
global NFEV; NFEV = NFEV + 1;
alpha = .33; beta = .99; delta = .023; psi = 1.7; theta = 2.95;
y = 1- ((((((1/beta-(1-delta))/alpha)^(1/(alpha-1))*h)^(alpha-1))*(h^(1-alpha))-(((1-alpha)*((((1/beta-(1-delta))/alpha)^(1/(alpha-1)))^alpha))/(theta*h^psi))/(((1/beta-(1-delta))/alpha)^(1/(alpha-1))*h))+(1-delta));
