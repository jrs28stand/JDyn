var y x w; varexo e u; parameters a b; a=0.6; b=0.3; model; y = 0.1 + a*y(-1)^0.9 + b*x(-3) + e + 0.2*u(-2); x = 0.5*x(-1)+u+0.1*w^2; w = 0.4*w(-1)+0.2*y+0.1*u; end;
initval; y=0.3; x=0.1; w=0.2; e=0; u=0; end;
steady;
shocks; var e; stderr 0.05; var u; stderr 0.02; corr e,u=0.2; end;
init=dseries([0.3 0.1 0.2 0 0; 0.4 0.2 0.1 0.1 0; 0.35 0.15 0.2 0 0.1; 0.33 0.12 0.2 0.05 0.1],2000Q1,{'y';'x';'w';'e';'u'});
ff=backward_model_forecast(init,{'y';'x'},6,true);
oo_.p=ff.pointforecast.data; oo_.m=ff.meanforecast.data; oo_.u=1;
