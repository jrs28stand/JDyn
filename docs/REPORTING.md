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

The `.tex` files are those Dynare writes under Octave on the same system, byte for byte apart from dates and times
(`test/test_reporting.jl`: every element and option, and Dynare's example `collard_2001_reporting.mod`). As in Dynare they
depend on the operating system (on Windows and macOS pgfplots' `fillbetween` draws the fan charts; that text has not been
compared with Dynare).

## Differences and refusals

- `compile` needs LaTeX. Without pdflatex it says so; the `.tex` files stay.
- From a .mod file the only program that may be named as `compiler` is pdflatex, lualatex or xelatex, and it runs with
  `-no-shell-escape -interaction=nonstopmode`, which Dynare does not pass. From Julia there are no such limits.

## Dynare 7.2 behaviour awaiting a ruling

JDyn does as Dynare does in both modes (keys as in pydyn's `docs/REPORTING.md`):

| key | Dynare 7.2 | proposal |
|---|---|---|
| `create_sur_report_column_names` | `create_sur_report` always stops: `column_names is not a recognized option` | make the report |
| `report_writecsv_file_name` | `writeCSV` writes to the current folder, `dynare_series.csv` when no name is given | `<dirName>/<name>.csv` |
| `report_compile_errors_ignored` | under Octave with `showOutput`, a failed LaTeX run is reported as a success | an error |
| `report_vspace_ends_section` | `addVspace` in a section of several columns drops every later element | the section goes on |
| `report_data_table_title_dropped` | a table filled with `addData` has no title | print it |
| `report_latex_page_path` | a `latex` page is `\input` with `directory` in front, so compiling fails unless it is `.` | path relative to it |
| `report_graph_without_options` | `addGraph()` with no option cannot be written | write it |
| `report_fan_chart_renames_series` | a fan chart renames the caller's series to `1`, `2`, ... | keep the names |
