var y c; varexo_det d; varexo e; parameters r; r=0.5;
model; log(y/2)=r*log(y(-1)/2)+0.3*log(y(+1)/2)+e+d; c=0.5*y+0.1*c(-1)+0.2*d; end;
initval; y=2; c=1.2; d=0; end;
steady;
shocks; var e; stderr 0.1; var d; periods 1:3; values 0.1; end;
varobs y;
estimated_params; r, 0.5, beta_pdf, 0.5, 0.1; stderr e, 0.1, inv_gamma_pdf, 0.1, inf; end;
estimation(datafile='d.m',loglinear,mode_compute=4,mh_replic=0,forecast=4,plot_priors=0,nograph) y c;
