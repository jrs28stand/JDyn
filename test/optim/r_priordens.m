% Octave 8.4 references for test/test_optimizers_exact.jl: Dynare 7.2's priordens.m on random mixed-shape priors.
% usage: octave --no-gui r_priordens.m  (reads priordens_in.mat written by the test generator, writes priordens.mat)
addpath('/root/ref/dynare-7.2/matlab'); addpath('/root/ref/stubs'); dynare_config;
load priordens_in.mat
for k=1:rows(S)
  V(k,1) = priordens(X(k,:)', S(k,:)', P6(k,:)', P7(k,:)', P3(k,:)', P4(k,:)');
end
save('-v7', 'priordens.mat', 'S', 'P3', 'P4', 'P6', 'P7', 'X', 'V');
