var y; varexo e; parameters r; r = 0.5;
model; y = r*y(-1) + e; end;
shocks; var e; stderr 0.1; end;
estimated_params; r, 0.6, beta_pdf, 0.6, 0.1; end;
varobs y;
data(file='two_sheets.xlsx', xls_sheet=second, xls_range=A1:B26);
estimation(mode_compute=0, mh_replic=0, cova_compute=0, smoother, nograph) y;
