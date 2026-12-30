var x q w y1 y2; varexo e u v; varobs y1 y2; parameters a; a=0.5;
model; q=0.6*q(-1)+e; x=0.7*x(-1)+u+a*q(-1)+0.05*x(-1)^2+0.04*x(+1)^2; w=0.8*w(-1)+v+0.1*q(-1)+0.06*w(+1)^2; y1=x+q+0.5*w; y2=x-0.4*q+w; 
end;
steady_state_model; x=0; q=0; w=0; y1=0; y2=0;  end;
shocks; var e; stderr 0.6; var u; stderr 0.5; var v; stderr 0.5; var y1; stderr 0.5; var y2; stderr 0.4; end;
estimated_params; a, 0.5, normal_pdf, 0.5, 0.1; end;
filter_initial_state; q(0)=1.5; x(0)=-0.8; end;

