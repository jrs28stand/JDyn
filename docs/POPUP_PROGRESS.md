# Popup figures (display=) progress

## Rule (implemented)
Dynare 7.2: figures are made unless `nograph`, shown unless `nodisplay` (dyn_figure.m), saved in `graph_format` (dyn_saveas.m).
JDyn keeps `plots=false` (no files) as the default and adds `display::Union{Symbol,Bool}=:auto`:
- `display` resolves at the call: `true`/`false`, or `:auto` = `isinteractive()` (overridable for tests by `JDyn._INTERACTIVE[]`).
- Figures are made if `plots` or the resolved `display`, unless `nograph` (statement option or `options_.nograph`).
- Files only with `plots=true`; shown iff resolved `display` and not `nodisplay` (statement option or `options_.nodisplay`).
- Re-run commands (`stoch_simul!`, `forecast!`, `conditional_forecast!`, `estimation!`, `calib_smoother!`): `display` kw; with
  `plots=nothing, display=nothing` they inherit (estimation, smoother) or draw nothing (stoch_simul!, forecast!, as before).
- Showing (`show_figures`, src/figures.jl): test hook `JDyn._DISPLAY_HOOK[]`; Plots.jl loaded -> `display(plot)`
  (`_display_figure_plots` in ext/); else SVG to `tempdir()/jdyn-figures-<pid>` opened with `cmd /c start ""` / `open` / `xdg-open`
  (absent: one warning). Errors in showing are warnings.
- MATLAB-code figures (src/matlab/graphics.jl): `display=true` -> `graphics=:display`, `false` -> `:files`; `:auto` uses
  `_is_interactive()`. Only shown with Plots.jl loaded (no SVG fallback for GFigure): open item.
- Acceptance worker sets `JD._INTERACTIVE[] = false`.

## Log
- Implemented, tests in test/test_plots.jl ("display: ..."), README "Figures", STATUS line.
