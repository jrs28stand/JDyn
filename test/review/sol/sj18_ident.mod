@#include "rbc.inc"
estimated_params; alp, 0.33, normal_pdf, 0.33, 0.05; rho, 0.8, beta_pdf, 0.7, 0.1; end;
varobs y c;
initval; k=30; y=14; c=1.1; end;
identification(order=1,no_identification_strength,nograph);
