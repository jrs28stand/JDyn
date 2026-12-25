# Long runs: speed and memory

Tests of 25 December 2026 on a machine with 2 cores and 8 GB. They look for what short tests cannot show: memory that grows, files left open, temporary files left behind,
and calls that become slower with time. Not part of the test suite (they take about an hour).

## The same file many times in one session

Each file was run with `dynare()` 60 to 300 times in one Julia process.

| File | Runs | Time of a run, second and last | Resident memory, second and last run |
|---|---|---|---|
| `particle/dsge_base_cpf` | 60 | 0.74 / 0.76 s | 969 / 962 MB |
| `deterministic_simulations/rbc_det1` (bytecode) | 200 | 0.027 / 0.025 s | 927 / 943 MB |
| `ep/rbc2` | 150 | 0.12 / 0.11 s | 971 / 978 MB |
| `estimation/fs2000_with_weibull_prior` | 60 | 2.5 / 3.4 s (2.5 to 3.4 throughout, another job was running) | 959 / 1,106 MB (1,172 MB at run 50) |
| `fs2000k3_p` (order 3) | 200 | 0.05 / 0.06 s | 944 / 943 MB |
| `occbin/filter/NKM_0_std_shocks` | 150 | 0.27 / 0.29 s | 1,016 / 1,080 MB (1,107 MB at run 125) |
| `steady_state/fs2000_ssfile` | 300 | 0.033 / 0.034 s | 935 / 1,000 MB |

Memory levels off, no file stays open. One leak was found and corrected: a model solved by bytecode left one temporary folder for each run (it is now removed with the model).

## Many different files in one session

182 files of Dynare's test suite one after the other: resident memory 0.92 GB at the start and 1.14 GB at the end (1.12 GB after `JDyn.release!()`). The
model cache (32 models) and compiled code account for it.

## A long estimation

Smets and Wouters (2007): 40 variables, 36 parameters, 230 quarters; mode search with csminwel, 2 chains of 50,000 draws, theoretical moments, impulse responses and
smoother over 1,200 posterior draws. Seconds without loading (JDyn loads in about 5 s, pydyn in 1 to 2 s):

| | Run | Log posterior at the mode | Marginal density (harmonic mean) |
|---|---|---|---|
| JDyn, one thread (`julia`) | 200 | -1484.27887 | -1571.267 |
| JDyn, two threads (`julia -t 2`) | 129 | -1484.27887 | -1571.267 |
| pydyn, its chains in two processes | 123 | -1484.27887 | -1571.267 |

One and two threads give the same numbers bit for bit. Before the changes of this round (docs/RUNTIME_PERF.md) JDyn needed 290 s, though in a run with other settings for the
random numbers and beside another job. Memory stayed at 1.0 GB during the chains (1.25 GB at the end).

With JDyn's default random seed csminwel stops too early on this model (-1494.6; it warns, and the Hessian there is of no use); six other seeds reach the mode. Dynare's
algorithm behaves the same way for an unlucky seed. For a model of this size another optimiser is the safer choice (`mode_compute=5` or `9`).
