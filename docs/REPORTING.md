# Reports (LaTeX / PDF)

A port of Dynare 7.2's reporting toolbox (`report` with its pages, sections, graphs, tables, series, paragraphs and vertical
space) and of `create_sur_report`, through pydyn's `pydyn/reporting`: `JDynCore/src/reporting.jl`, `reporting_matlab.jl`. It
writes LaTeX source (pgfplots/TikZ) and runs pdflatex.

## In a .mod file

Dynare's syntax works as it is:

```
r = report();
r = r.addPage('title', {'Results'}, 'titleFormat', {'\large\bfseries'});
r.addSection('cols', 2);
r.addGraph('data', dseries(y_e, 2000Q1, 'y'), 'title', 'output');
r.addTable('range', 2000Q1:2004Q4);
r.addSeries('data', dseries(y_e, 2000Q1, 'y'));
r.write();
r.compile();
```

The object is a handle, as in Dynare: `r.addPage()` and `r = r.addPage()` are the same, calls can be chained and `write(r)` is
`r.write()`. Files are written where Dynare writes them (relative paths start at the .mod file's folder).

## From Julia

```julia
y = JDyn.dseries(values, "2000Q1", ["y"])
r = JDyn.report(title="Forecast", directory="out")
r.addPage(title="Output").addSection(cols=2)
r.addGraph(data=y, title="y", shade=JDyn.dates("2003Q1", "2004Q4"))
r.addTable(data=y, precision=2)
r.compile()
```

Methods and option names are Dynare's; options are keywords. Every option of the manual's "Reporting" chapter is there; unknown
options and wrong values stop with Dynare's messages. `compile('showReport', ...)` is accepted and nothing is opened.

## Closeness to Dynare

With `replicate_dynare_bugs` the `.tex` files are those Dynare writes under Octave on the same system, byte for byte apart from dates and times
(`test/test_reporting.jl`: every element and option, and Dynare's example `collard_2001_reporting.mod`). As in Dynare they
depend on the operating system (on Windows and macOS pgfplots' `fillbetween` draws the fan charts; that text has not been
compared with Dynare).

## Differences and refusals

- `compile` needs LaTeX. Without pdflatex it says so; the `.tex` files stay.
- From a .mod file the only program that may be named as `compiler` is pdflatex, lualatex or xelatex, and it runs with
  `-no-shell-escape -interaction=nonstopmode`, which Dynare does not pass. From Julia there are no such limits.

- `report(...; replicate_dynare_bugs, palette, palette_pins)` are JDyn's own keywords. `palette` colours the series that set no colour
  themselves ([PALETTES.md](PALETTES.md)); in a .mod file `options_.palette` and `options_.palette_pins` do.

## Dynare's bugs

JDyn corrects these and warns when a run reaches one; `replicate_dynare_bugs=true` (of `dynare` or `report`) gives Dynare's result. Details:
the README's section on Dynare's bugs.

| bug | Dynare 7.2 | JDyn |
|---|---|---|
| `report-writecsv-file-name` | `writeCSV` writes to the current folder, as `dynare_series.csv` when no name is given | `<directory>/<graphDirName or tableDirName>/<name>.csv` |
| `report-compile-errors-ignored` | with `showOutput`, a failed LaTeX run is reported as a success | an error |
| `report-vspace-ends-section` | `addVspace` in a section of several columns drops every later element | the section goes on |
| `report-data-table-title-dropped` | a table filled with `addData` has no title | the title is printed |
| `report-latex-page-path` | a `latex` page does not compile unless `directory` is `.` | it compiles |
| `report-graph-without-options` | a graph added without any option stops the run | written |
| `report-fan-chart-renames-series` | a fan chart renames the caller's series to `1`, `2`, ... | names kept |
| `report-sur-column-names` | `create_sur_report` always stops | the report is made |
