# Balanced growth path (`bgp.write`)

A port of Dynare 7.2's `matlab/+bgp/write.m` (through pydyn's `pydyn/bgp.py`): `JDynCore/src/bgp.jl`. The trend variables of the
preprocessor (`trend_var`, `log_trend_var`, `var(deflator=)`) are a separate thing.

## From a .mod file

`bgp.write(M_);` writes `+<fname>/bgpfun.m` beside the .mod file: the model in two consecutive periods, in the levels `y` and
growth factors `g` of the endogenous variables (shocks at zero, multiplicative trends). It is called as in Dynare:

```
verbatim;
bgp.write(M_);
options = optimset('Jacobian', 'on', 'TolFun', 1e-8, 'TolX', 1e-8);
[z, fval, exitflag] = fsolve(@nk.bgpfun, [ones(M_.endo_nbr,1); ones(M_.endo_nbr,1)], options);
end;
```

## From Julia

`F, JAC = JDyn.bgpfun(ws.model, z)` with `z = [y; g]`, for any solver. It uses the parameters in full.

## Closeness to Dynare

In Octave mode the generated function is interpreted line by line and `fsolve` is Octave's: F, JAC, the solution, `exitflag` and
the number of iterations are bit-identical (`test/test_bgp.jl`: Dynare's four test models, a purely backward, a purely forward one
and a tiny parameter). Levels of growing variables are not identified, only their ratios, so the Jacobian is singular at a solution
and in default mode (LAPACK's linear algebra) the solver can stop at other levels.

## Differences

- `bgp.write` for another model's `M_` is refused.
- A trial point of `fsolve` where the residuals are complex (a negative level under a power) stops the statement: the interpreter
  has no complex numbers.

## Dynare 7.2 behaviour awaiting a ruling

- `bgp_params_12_decimals` (pydyn's key): `write.m` prints the parameters into `bgpfun.m` with `%16.12f`, so digits after the
  twelfth decimal are lost and a parameter below 5e-13 becomes 0. JDyn does as Dynare in both modes; `JDyn.bgpfun` does not round.
