Octave 8.4 / Dynare 7.2 references for test/test_parity6.jl.
fis.mod: fs2000 with a `filter_initial_state` block, `estimation(mode_compute=0, ...)`. Dynare's "Initial value of the log posterior (or likelihood)" at the
initial values (printed to 4 decimals; `dynare fis -DFIS -DLIKINIT=<1|2>`, with and without -DFIS):
  FIS lik_init=1  396.4723     no FIS lik_init=1  987.5396
  FIS lik_init=2  955.2318     no FIS lik_init=2  971.1550
