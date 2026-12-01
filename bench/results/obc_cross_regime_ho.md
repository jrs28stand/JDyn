Task 3 (before the December 2026 rule; 0.1 s integer search inside cubature, per-period 0.5% rule):

| case | periods with a wedge | relevant pts | dropped a/b/c JDyn | dropped a/b/c pydyn | max abs path diff | max abs wedge diff | periods with diff > 1e-8 | relevant equal | classes equal | JDyn s | pydyn s | load (1 min) JDyn / pydyn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nk_o2_c9 | 60/60 | 39860 | 0/0/0 | 0/0/0 | 5.55e-16 | 4.86e-16 | 0 | true | true | 0.507 | 0.734 | 0.30 / 0.30 |
| nkm_lcp_c9 | 60/60 | 20120 | 0/0/0 | 0/0/0 | 6.70e-13 | 6.32e-14 | 0 | true | true | 0.054 | 0.133 | 0.36 / 0.36 |
| nkm_o2 | 17/150 | 0 | 0/0/0 | 0/0/0 | 2.49e-14 | 1.09e-15 | 0 | true | true | 0.001 | 0.029 | 0.36 / 0.36 |
| nkm_o2_c9 | 60/60 | 20123 | 0/0/6 | 0/0/6 | 7.67e-13 | 6.95e-14 | 0 | true | true | 1.298 | 1.034 | 0.49 / 0.49 |
| zlb2_lcp_c7 | 40/40 | 7924 | 0/28/0 | 0/28/0 | 3.11e-15 | 3.11e-15 | 0 | true | true | 0.048 | 0.327 | 0.49 / 0.49 |
| zlb2m_o2 | 29/150 | 0 | 0/0/0 | 0/0/0 | 2.43e-17 | 9.54e-18 | 0 | true | true | 0.001 | 0.013 | 0.53 / 0.53 |
| zlb2m_o2_c9 | 60/60 | 18392 | 0/0/3 | 0/0/3 | 5.20e-17 | 2.78e-17 | 0 | true | true | 0.736 | 0.834 | 0.53 / 0.53 |

Task 4 (1-2 Dec 2026): split rule and integer search off in the regime formulation. Same root and points injected (JDyn's); pydyn at 6c285af. 'decision' is what JDyn did; the next column checks that pydyn did the same (raise or not, period, scope, counts a/b/c, cumulative relevant points, number of completed periods in `partial`). The machine had a Julia test run in parallel (load 1.0 to 1.8), so seconds are indicative only.

| case | periods with a wedge | relevant pts | dropped a/b/c JDyn | dropped a/b/c pydyn | max abs path diff | max abs wedge diff | periods with diff > 1e-8 | relevant and running totals equal | classes equal | decision JDyn | decision equal (period, scope, counts, partial) | JDyn s | pydyn s | load (1 min) JDyn / pydyn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nkm_c9_rule | 60/60 | 20123 | 0/0/6 | 0/0/6 | 7.67e-13 | 6.95e-14 | 0 | true | true | completes | true | 0.485 | 0.422 | 1.08 / 1.08 |
| nkm_c11_rule | 60/60 | 80792 | 0/0/15 | 0/0/15 | 8.83e-13 | 7.26e-14 | 0 | true | true | completes | true | 1.331 | 2.075 | 1.33 / 1.33 |
| zlb2m_c9_rule | 60/60 | 18392 | 0/0/3 | 0/0/3 | 5.20e-17 | 2.78e-17 | 0 | true | true | completes | true | 0.751 | 0.834 | 1.30 / 1.30 |
| zlb2m_c11_rule | 40/40 | 63193 | 0/0/46 | 0/0/46 | 5.20e-17 | 2.78e-17 | 0 | true | true | completes | true | 2.361 | 2.091 | 1.38 / 1.38 |
| nkm_c11_run_rule | 34/100 | 5219 | 0/0/4 | 0/0/4 | 1.15e-13 | 1.66e-14 | 0 | true | true | raises run at 34 | true | 0.374 | 0.581 | 1.51 / 1.51 |
| nkm_c11_strict_rule | 4/100 | 538 | 0/0/0 | 0/0/0 | 1.29e-14 | 1.89e-15 | 0 | true | true | raises period at 5 | true | 0.042 | 0.085 | 1.51 / 1.51 |
| nkm_c9_period_rule | 32/100 | 865 | 0/0/0 | 0/0/0 | 5.24e-14 | 7.10e-15 | 0 | true | true | raises period at 33 | true | 0.088 | 0.122 | 1.55 / 1.55 |
| zlb2m_c11_run_rule | 6/40 | 8513 | 0/0/11 | 0/0/11 | 3.12e-17 | 1.39e-17 | 0 | true | true | raises run at 6 | true | 0.264 | 0.321 | 1.58 / 1.58 |
| zlb2_lcp_c7_rule | 60/60 | 12513 | 0/30/0 | 0/30/0 | 5.33e-15 | 4.88e-15 | 0 | true | true | raises run at 60 | true | 0.124 | 0.446 | 1.55 / 1.55 |
| zlb2_lcp_c7_run_rule | 5/60 | 1275 | 0/4/0 | 0/4/0 | 1.96e-15 | 1.78e-15 | 0 | true | true | raises run at 5 | true | 0.011 | 0.069 | 1.59 / 1.59 |
| bf_c9_rule | 57/200 | 31003 | 0/0/132 | 0/0/132 | 6.94e-16 | 9.02e-17 | 0 | true | true | raises period at 58 | true | 0.674 | 1.107 | 1.58 / 1.58 |
| bf_c11_rule | 73/120 | 157092 | 0/0/725 | 0/0/725 | 6.80e-16 | 1.08e-16 | 0 | true | true | raises period at 74 | true | 4.360 | 5.420 | 1.69 / 1.69 |
| bf_c9_relaxed_rule | 40/40 | 22765 | 0/0/87 | 0/0/87 | 5.27e-16 | 8.85e-17 | 0 | true | true | completes | true | 0.407 | 0.633 | 1.81 / 1.81 |
| nkm_o2 | 17/150 | 0 | 0/0/0 | 0/0/0 | 2.49e-14 | 1.10e-15 | 0 | true | true | completes | true | 0.027 | 0.012 | 0.96 / 0.96 |
| zlb2m_o2 | 29/150 | 0 | 0/0/0 | 0/0/0 | 2.43e-17 | 9.54e-18 | 0 | true | true | completes | true | 0.002 | 0.015 | 0.96 / 0.96 |
| nk_o2_c9 | 60/60 | 39860 | 0/0/0 | 0/0/0 | 5.55e-16 | 4.86e-16 | 0 | true | true | completes | true | 0.627 | 0.963 | 1.04 / 1.04 |
| nkm_lcp_c9 | 60/60 | 20120 | 0/0/0 | 0/0/0 | 6.70e-13 | 6.32e-14 | 0 | true | true | completes | true | 0.084 | 0.232 | 1.04 / 1.04 |
| nkm_o2_c9 | 60/60 | 20123 | 0/0/6 | 0/0/6 | 7.69e-13 | 6.96e-14 | 0 | true | true | completes | true | 0.350 | 0.432 | 1.04 / 1.04 |
| zlb2m_o2_c9 | 60/60 | 18392 | 0/0/3 | 0/0/3 | 5.20e-17 | 2.78e-17 | 0 | true | true | completes | true | 0.487 | 0.844 | 1.04 / 1.04 |
| zlb2_lcp_c7 | 40/40 | 7924 | 0/28/0 | 0/28/0 | 3.11e-15 | 3.11e-15 | 0 | true | true | completes | true | 0.099 | 0.395 | 1.03 / 1.03 |
