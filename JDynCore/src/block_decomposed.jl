# solve_block_decomposed_problem.m with the bytecode option (stack_solve_algo 1 and 6): see below.
function solve_block_decomposed_problem(s::PFSim, endo, exo, ss, periods)
    throw(BytecodeError("stack_solve_algo=$(s.o["stack_solve_algo"]) with model(block, bytecode) is not ported yet"))
end
