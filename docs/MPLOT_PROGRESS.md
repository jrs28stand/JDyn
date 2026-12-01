# MATLAB graphics (branch `mplot`)

Done: src/matlab/graphics.jl (figure model, handles, builtins, print/saveas/exportgraphics, display), ext/JDynPlotsExt.jl
(`_render_mfigure_plots`, `_display_mfigure_plots`), hooks in interp.jl `command()`, parser COMMAND_WORDS (cla, orient),
`run_matlab(...; graphics=)` returning `figures`, `dynare(...; graphics=)`, README paragraph. Own model (GFigure/GAxes/GLine)
rather than `Figure`/`Curve`: those lack styles, markers, limits, labels, subplot positions.
Tested: test/test_matlab_graphics.jl (handles, model, command syntax, driver helper plotting oo_ IRFs, Plots png/pdf/eps/svg).
Behaviour notes: graphics enabled only when results run (ALLOW_RANDOM, i.e. inside dynare()) or in the driver interpreter;
model-load time still refuses plotting. No Plots: print/saveas refuse in a driver, warn in .mod lines.
Not supported (warn once): surf/mesh/contour/hist/colormap/annotation/errorbar/fill/patch, subplot spans, mixed subplot grids,
dseries plot (was silently a no-op), tex beyond Greek letters. Octave/MATLAB `plot` without hold resets title/labels.
Workflow note: Revise via a fifo-fed long-lived julia session did not work for me (the session never became responsive);
I used JDYN_PRECOMPILE_WORKLOAD=none and one-shot runs (~2 min precompile after src edits).
Full suite: first run OOM-killed (exit 137, shared box) during test_parity2_results.jl with no failures before it; the last 4 files re-run alone, all passed. Left: nothing planned.
