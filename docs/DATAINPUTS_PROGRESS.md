# datainputs round (refusals r1, 15 Dec): spreadsheet data files and data(series=...)

Branch `datainputs` from local main 2fdc4f4. Dev runner /tmp/jr-data; acceptance out dir /home/claude/accept_data (ACCEPT_TAG=data).

## Implemented
- `JDynCore/src/xlsx.jl` (new): .xlsx reader without a new dependency (zip central directory + a small inflate + regexes over the
  workbook XML), Dynare's `load_xls_file_data.m` rules with Octave's xlsread (`num` = smallest numeric rectangle of the range, `txt` = text
  rectangle anchored at the range's top left; first column dates iff text in the first column; first row names). `xls_sheet` (number or
  name) and `xls_range` (`a1:b54`). Date-typed cells, errors in the zip, `.xls` (binary; Octave's io package does not read it either),
  unknown sheet or range are refused with a message. Values on the three Dynare files equal pydyn's reader (sums to 1e-15).
- `load_data` reads `.xlsx` (extension optional now also tries `.xls`/`.xlsx`); `xls_sheet`/`xls_range` of `estimation` and of
  `calib_smoother`/`smooth` are honoured (they were silently ignored cosmetic options before).
- `data(file=x.xlsx, xls_sheet=, xls_range=, first_obs=, ...)`: start date from the first column of the sheet.
- `data(series=<dseries>)`: the dseries of the workspace (makedataset.m's new interface): first_obs/last_obs/nobs as dates counted from the
  dseries' first date, set_time rule for a dseries starting at 1Y, errors as makedataset.m ("is unknown!", "has to be a dseries object!",
  last_obs beyond the data). The smoother run after an estimation, and `calib_smoother`, read the same dataset (`smooth(m, data; ...)`
  also accepts `data=` as a keyword, `_data_source` of the Estimation options). `calib_smoother` also applies `data(file=...)` now.
- `dseries('x.xlsx')` reads the first sheet whole (Dynare's load_data.m takes options_.xls_sheet/xls_range from the base workspace: not
  mirrored), `.xls` refused.
- Tests: test/test_datainputs.jl (fixtures test/data/datainputs).
