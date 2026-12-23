var c k i a mu l; varexo e; parameters al be de ga ph; al=0.33;be=0.96;de=0.1;ga=2;ph=0.8;
model; c^(-ga)-mu=be*(c(+1)^(-ga)*(1-de+al*exp(a(+1))*k^(al-1))-(1-de)*mu(+1)); c+i=exp(a)*k(-1)^al; k=(1-de)*k(-1)+i;
[mcp='i > 0.98*0.353288'] mu=0; a=ph*a(-1)+e; [mcp='l < 0.01'] l = 0.3*l(-1)+0.5*a+0.2*l(+1); end;
initval; e=0; k=3.5; c=1.1; i=0.35; a=0; mu=0; l=0; end; steady;
shocks; var e; periods 1 5; values -0.08 0.1; end;
perfect_foresight_setup(periods=40);
perfect_foresight_solver(lmmcp);
