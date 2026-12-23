var y x2; varexo x w; parameters a b; a=0.5; b=1;
model; y=a*y(-1)+x^2+w; x2=b*y^2+0.1*x2(-1); end;
initval; x=1; w=0.5; y=3; x2=9; end;
homotopy_setup; x, 1, 2; b, 1.5; end;
steady(homotopy_mode=3,homotopy_steps=20);
stoch_simul(order=1,irf=0,nomoments,nograph);
