function h=collard_2001_analytical_steady_state_helper(alpha,beta,delta,psi,theta)
global R6N R6LOG; if isempty(R6LOG), R6LOG = ''; end
n0 = R6N; if isempty(n0), n0 = 0; end
options=optimset('Display','Final','TolX',1e-10,'TolFun',1e-10);
h=fsolve(@(h)r6cnt()+1- ((((((1/beta-(1-delta))/alpha)^(1/(alpha-1))*h)^(alpha-1))*(h^(1-alpha))-(((1-alpha)*((((1/beta-(1-delta))/alpha)^(1/(alpha-1)))^alpha))/(theta*h^psi))/(((1/beta-(1-delta))/alpha)^(1/(alpha-1))*h))+(1-delta)),0.2,options);
R6LOG = [R6LOG sprintf('call h=%.17g nfev=%d\n', h, R6N-n0)];
end
