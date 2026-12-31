var y p r rn a u; varexo ey ep er; parameters be si ka fp fy rho ra ru rlb hb;
be=0.99; si=1.5; ka=0.03; fp=1.8; fy=0.15; rho=0.6; ra=0.8; ru=0.5; rlb=-0.01; hb=0.2;
model; #rgap = r - p(+1);
y = hb*y(-1) + (1-hb)*y(+1) - 1/si*rgap + a; p = be*p(+1) + ka*y + u;
rn = rho*r(-1) + (1-rho)*(fp*p + fy*y) + er;
[name='rate', relax='elb'] r = rn; [name='rate', bind='elb'] r = rlb;
a = ra*a(-1) + ey; u = ru*u(-1) + ep;  end;
occbin_constraints; name 'elb'; bind rn < rlb; relax rn > rlb; end;
steady_state_model; y=0; p=0; r=0; rn=0; a=0; u=0;  end; steady;
shocks; var ey; stderr 0.012; var ep; stderr 0.003; var er; stderr 0.002;  end;
shocks(surprise); var ey; periods 1; values -0.05; end;
occbin_setup(simul_maxit=2);
options_.noprint=true;
[drx,tmp]=occbin.solver(M_,options_,oo_.dr,oo_.steady_state,oo_.exo_steady_state,oo_.exo_det_steady_state);
oo_.x=tmp.error_flag; tmp, drx, fieldnames(tmp)
occbin_solver; oo_.occbin.simul
