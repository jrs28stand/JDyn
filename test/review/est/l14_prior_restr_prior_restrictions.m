function lp = l14_prior_restr_prior_restrictions(M_, dr, ss, xs, xds, options_, dataset_, dataset_info)
k = find(strcmp(M_.endo_names(dr.order_var), 'p'));
lp = -50*(dr.ghx(k,1)-0.05)^2 - 20*(M_.params(4)-0.6)^2;
