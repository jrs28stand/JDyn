var y p r rn a u; varexo ey ep er;
 parameters be si ka fp fy rho ra ru rlb hb;
be=0.99; si=1.5; ka=0.03; fp=1.8; fy=0.15; rho=0.6; ra=0.8; ru=0.5; rlb=-0.01; hb=0.2;
model; #rgap = r - p(+1);
y = hb*y(-1) + (1-hb)*y(+1) - 1/si*rgap + a; p = be*p(+1) + ka*y + u;
rn = rho*r(-1) + (1-rho)*(fp*p + fy*y) + er;
[name='rate', relax='elb'] r = rn; [name='rate', bind='elb'] r = rlb;
a = ra*a(-1) + ey; u = ru*u(-1) + ep;  end;
occbin_constraints; name 'elb'; bind rn < rlb; relax rn > rlb; end;
steady_state_model; y=0; p=0; r=0; rn=0; a=0; u=0;  end; steady;
shocks; var ey; stderr 0.012; var ep; stderr 0.003; var er; stderr 0.002;  end;
options_.nograph=true;
varobs rn y p;
occbin_setup(likelihood_piecewise_kalman_filter,smoother_piecewise_kalman_filter);
options_.occbin.smoother.plot=0;
options_.occbin.zz=1;
options_.occbin.simul.maxit=30;
shocks(surprise); var ep; periods 2; values 0.002; end;
occbin_setup;
// OCCPROBE 1
options_.occbin.simul.curb_retrench=false;
shocks(surprise,overwrite); var ey; periods 1 2; values -0.05 -0.03; end; occbin_setup(simul_periods=25);
// OCCPROBE 2
options_.occbin.simul.yy=2;
options_.occbin.simul.maxit=30;
shock_decomposition(datafile=DD_nk,parameter_set=calibration,nograph) y;
// OCCPROBE 3
options_.occbin.simul.periods=33;
occbin_solver(simul_periods=15);
// OCCPROBE 4
options_.nobs=NaN;
options_.occbin.simul.SHOCKS=[-0.04 0 0];options_.occbin.simul.exo_pos=1:3;
options_.occbin.simul.curb_retrench=false;
occbin_setup(simul_maxit=20,simul_periods=30);
// OCCPROBE 5
options_.nobs=NaN; options_.first_obs=1;
// OCCPROBE 6
