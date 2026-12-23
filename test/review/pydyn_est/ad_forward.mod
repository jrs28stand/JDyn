var y pi_ x yo po; varexo e u; parameters a b; a=0.7; b=0.4;
model; y=a*y(+1)+e; pi_=b*pi_(+1)+0.3*a*y+u; x=y+pi_; yo=y+0.3; po=pi_; end;
steady_state_model; y=0; pi_=0; x=0; yo=0.3; po=0; end;
shocks; var e; stderr 0.9; var u; stderr 0.5; end;
varobs yo;
estimated_params; a, 0.6, normal_pdf, 0.7, 0.05; stderr e, 0.9, normal_pdf, 0.9, 0.2; end;
estimation(datafile=d,mode_compute=4,mh_replic=0,nograph,analytic_derivation) yo;
