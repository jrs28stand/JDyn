# Colours of the figures

JDyn's own addition, with the names and colours of pydyn's: Dynare has no such option. It covers the figures that tell shocks,
groups, variables or regimes apart by colour: shock decompositions (all variants, also expanded groups and detail figures),
OccBin's regimes, `plot_contributions`, the series of a report's graphs, and trace plots of several chains. Impulse responses,
forecasts and lines that a `.mod` file draws itself with `plot` keep their colours.

![The main lists at 25 categories](palettes.png)

*`JDyn.Palettes.swatches("palettes.svg"; n=25)` draws this picture; a list with fewer colours ends early.*

## Choosing a list

For a whole run:

```matlab
options_.palette = 'okabe_ito';              // in the .mod file
```
```julia
dynare("model.mod"; palette="okabe_ito")
```

For one figure: the option `colormap` of `plot_shock_decomposition` (and of its realtime and squeezed variants) takes the
name of a list, or of a variable of the workspace that holds an n x 3 matrix. From Julia:
`plot_shock_decomposition(m, dec; palette="Dark2")`, `trace_figures(est, mc; chains=1:4, palette=...)`, `report(palette=...)`.

A list may be:

| list | colours | colour-blind safe |
|---|---|---|
| `okabe_ito` | 8 | yes, designed for it |
| `petroff6`, `petroff8`, `petroff10` | 6, 8, 10 | designed with accessibility in mind |
| `Dark2`, `Set2` | 8 | only for up to 3 categories (ColorBrewer's rating) |
| `Paired` | 12 | only for up to 4 categories (ColorBrewer's rating) |
| `pydyn` (pydyn's first eight) | 8 | neighbouring colours checked |
| `tab10`; `tab20`, `tab20b`, `tab20c` | 10; 20 | no |
| `Set1`, `Pastel1`; `Accent`, `Pastel2`; `Set3` | 9; 8; 12 | no |
| `lines` (MATLAB's), `distinguishable` (Dynare's `distinguishable_colors`) | 7; any | no |
| `viridis`, `cividis` and other continuous maps, `parula`, `greyscale` | any (evenly spaced) | `viridis` and `cividis` are built for it, but neighbours get close with many categories |

Every other name that matplotlib 3.11 knows works too, `..._r` for the reverse included: `JDyn.Palettes.names()` lists the 190. A list
can also be a vector of colours (`"#rrggbb"`, a colour's name, three numbers) or a scheme of ColorSchemes.jl.

In the decomposition figures the greys of a named list (`tab10`, `tab20`, `Set1`, `Set2`, `Dark2`, ...) are left to "Initial values",
"All shocks" and "Others": the list then counts as that much shorter. A matrix or a list of your own is taken as it is.

## Own lists and fixed colours

```matlab
options_.palettes.house = {'#003366', '#cc6600', '#339966'};
options_.palette = 'house';
options_.palette_pins.eps_m = 'red';         // this shock or group is always red
```
```julia
JDyn.Palettes.register!("house", ["#003366", "#cc6600", "#339966"])
JDyn.Palettes.pin!("eps_m", "red")           # for the Julia session; JDyn.Palettes.unpin!() takes it back
dynare("model.mod"; palette="house", palette_pins=Dict("eps_m" => "red"))
```

A colour of the list that is close to a pinned one is skipped.

## Which colour a shock gets

A colour belongs to the shock (or group, or variable), not to its place in a figure: the i-th shock of the model has the i-th colour
of the list, also when other shocks are left out.

## Too few colours

Too few colours never stop a run, and colours never repeat unnoticed.

- No list chosen, figures of a `.mod` file's `plot_shock_decomposition` and `initial_condition_decomposition`: Dynare's twenty colours, in
  the order of the components, "Initial values" (or "All shocks") being the last of them. With more than 20 components, and in screened
  figures, "Initial values" is grey, two other colours take the place of the two greys of the list, and further colours follow, hatched
  from the 21st on. The detail figure keeps Dynare's two greys.
- No list chosen, other figures, and decompositions drawn from Julia: JDyn's eight colours, then further ones of moderate strength,
  hatched from the 13th on; with more than eight components "Initial values" is grey.
- A chosen list that is too short: the colours start again, hatched, and one warning per run says how many colours the list has and
  how many are needed. Lines (reports, trace plots) are dashed or dotted instead.

Colours are hard to tell apart beyond about twelve categories; a `shock_groups` block with `use_shock_groups` reads better.

## The same figure in pydyn

A chosen list, pinned colours and lists of your own give the same colours in both. So do the decomposition figures of a `.mod` file
that chooses none: both have Dynare's (`test/ref_palettes/decomposition.json` holds pydyn's for 3 to 45 components). Without a choice
the figures drawn from Julia or Python keep the colours of each port.

## Where the colours come from

`JDynCore/src/palettes.jl`; the lists of matplotlib are in `JDynCore/src/data/palettes.txt`, written by `tools/dev/make_palettes.py`
and read when a figure first asks for one, so that `using JDyn` is not slower. ColorSchemes.jl was not used: it lacks `Dark2`, `Set1`,
`Paired`, `petroff` and others under these names, has other values for most of the continuous maps, and would add 0.2 s to the start.
