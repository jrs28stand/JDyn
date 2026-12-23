var y pi x; varexo e u; parameters a b; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; pi=b*pi(-1)+0.3*y+u; x=y+pi; end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
varobs y pi;
estimated_params; a, 0.7, normal_pdf, 0.7, 0.1; b, 0.4, normal_pdf, 0.4, 0.1; end;
estimation(datafile=dlp,mode_compute=4,mh_replic=0,lik_init=4,nograph) y;
