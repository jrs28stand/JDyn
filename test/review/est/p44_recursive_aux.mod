var y p x; varexo e u; parameters a b; a=0.7; b=0.4;
model(linear); y=a*y(-1)+e; p=b*p(-1)+0.3*y+u; x=y+p(-2); end;
shocks; var e; stderr 0.3; var u; stderr 0.2; end;
varobs y p;
estimated_params; a, 0.7, normal_pdf, 0.7, 0.1; b, 0.4, normal_pdf, 0.4, 0.1; end;
estimation(datafile=dl,mode_compute=4,mh_replic=0,nobs=[60 80],forecast=4,consider_all_endogenous,nograph);
