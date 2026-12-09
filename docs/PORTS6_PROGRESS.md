# PORTS6 progress (9-10 Dec)
Branch ports6 from 393110f. Dev runner /tmp/jr-ports6, acceptance out /home/claude/accept_ports6. Tests: test/test_ports6.jl.

## Item 1: mh-init-previous-mcmc-multichain-seeds -- DONE
Registered (dynare_bugs.jl, README regenerated). `_previous_mcmc_init` (mcmc_stage.jl) calls `dynare_bug(id, replicate)` when the (possibly
switched) Nblck > 1; replicate stops with Octave's message ("invalid dot name structure assignment because the structure array is empty ...").
Corrected: per-chain seeds (JDyn's history records already carry algo/global_stream for every chain). Test: two-chain AR(1) run of the
fs2000_init_from_previous pattern, both modes (6 passes).
