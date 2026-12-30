# Dynare 7.2's get_error_message.m and print_info.m as data: the text of every info code, as Octave 8.4 prints it (the messages that
# contain no number are copied from Octave's own output for each code, see test/test_r6.jl and test/data/dynare_errors/).
#
#     dynare_error_message(info; linear=false, qz_zero_threshold=1e-6, param_names=String[]) -> String
#     print_info(info; noprint=false, kw...)    # error(message) unless noprint, as print_info.m
#
# `info` is the vector resol / evaluate_steady_state / dsge_likelihood return: info[1] the code, info[2], info[3] the numbers some of the
# messages quote (2: dgges info and n; 8: the indices of the NaN parameters; 20/21: the residual sums; 51: the dsge_var weights).

const _DYNARE_ERROR_MESSAGES = Dict{Int,String}(
    1 => "The model doesn't determine the current variable uniquely.",
    3 => "Blanchard & Kahn conditions are not satisfied: no stable equilibrium.",
    4 => "Blanchard & Kahn conditions are not satisfied: indeterminacy.",
    5 => "Blanchard & Kahn conditions are not satisfied: indeterminacy due to rank failure.",
    6 => "The Jacobian matrix evaluated at the steady state contains elements that are not real or are infinite.",
    9 => "k_order_pert was unable to compute the solution",
    10 => "The Jacobian of the dynamic model contains Inf. For more information, use options_.debug.",
    11 => "The Hessian of the dynamic model used for second order solutions must not contain Inf",
    12 => "The Hessian of the dynamic model used for second order solutions must not contain NaN",
    19 => "The steadystate file did not compute the steady state",
    22 => "The steady state has NaNs or Inf.",
    23 => "Parameters have been updated in the steadystate routine and some have complex values.",
    24 => "Parameters have been updated in the steadystate routine and some are NaNs or Inf.",
    25 => "The solution to the static equations is not a steady state of the dynamic model: verify that the equations tagged by [static] and [dynamic] are consistent",
    26 => "The loglinearization of the model cannot be performed, because the steady state is not strictly positive.",
    30 => "Ergodic variance can't be computed.",
    40 => "Prior density is Inf",
    41 => "one (many) parameter(s) do(es) not satisfy the lower bound",
    42 => "one (many) parameter(s) do(es) not satisfy the upper bound",
    43 => "Covariance matrix of structural shocks is not positive definite",
    44 => "The covariance matrix of the measurement errors is not positive definite.",
    45 => "Likelihood is not a number (NaN)",
    46 => "Likelihood is a complex number",
    47 => "Prior density is not a number (NaN)",
    48 => "Prior density is a complex number",
    49 => "The model violates one (many) endogenous prior restriction(s)",
    50 => "Likelihood is Inf",
    52 => "You are estimating a DSGE-VAR model, but the implied covariance matrix of the VAR's innovations, based on artificial and actual sample is not positive definite!",
    53 => "You are estimating a DSGE-VAR model, but the implied covariance matrix of the VAR's innovations, based on the artificial sample, is not positive definite!",
    55 => "Fast Kalman filter only works with stationary models [lik_init=1] or stationary observables for non-stationary models [lik_init=3]",
    56 => "Cannot compute the CSN density due to error in the computation of the Gaussian probability density function",
    57 => "Cannot compute the CSN density due to error in the computation of the bottom Gaussian cumulative distribution function",
    58 => "Cannot compute the CSN density due to error in the computation of the top Gaussian cumulative distribution function",
    60 => "The variance of the forecast error remains singular until the end of the sample",
    61 => "Discretionary policy: maximum number of iterations has been reached. Procedure failed.",
    62 => "Discretionary policy: some eigenvalues greater than options_.qz_criterium. Model potentially unstable.",
    63 => "Discretionary policy: NaN elements are present in the solution. Procedure failed.",
    64 => "discretionary_policy: the derivatives of the objective function contain NaN.",
    65 => "discretionary_policy: the model must be written in deviation form and not have constant terms or an analytical steady state meeds to be provided.",
    66 => "discretionary_policy: the objective function must have zero first order derivatives.",
    71 => "Calibrated covariance of the structural errors implies correlation larger than +-1.",
    72 => "Calibrated covariance of the measurement errors implies correlation larger than +-1.",
    81 => "Ramsey: The solution to the static first order conditions for optimal policy could not be found. Either the model doesn't have a steady state, there are an infinity of steady states,  or the guess values are too far from the solution",
    82 => "Ramsey: The steady state computation resulted in NaN in the static first order conditions for optimal policy",
    83 => "Ramsey: The steady state computation resulted in NaN in the auxiliary equations for optimal policy",
    84 => "Ramsey: The steady state file computation for the Ramsey problem resulted in NaNs at the initial values of the instruments",
    85 => "Ramsey: The steady state file does not solve the static first order conditions conditional on the instruments.",
    86 => "Ramsey: The steady state file provides complex numbers conditional on the instruments.",
    87 => "Ramsey: The maximum number of iterations has been reached. Try increasing maxit.",
    102 => "Aim: roots not correctly computed by real_schur",
    103 => "Aim: too many explosive roots: no stable equilibrium",
    104 => "Aim: too few explosive roots: indeterminacy",
    105 => "Aim: q(:,right) is singular",
    135 => "Aim: too many explosive roots, and q(:,right) is singular",
    145 => "Aim: too few explosive roots, and q(:,right) is singular",
    161 => "Aim: too many exact shiftrights",
    162 => "Aim: too many numeric shiftrights",
    163 => "Aim: A is NaN or Inf.",
    164 => "Aim: Problem in SPEIG.",
    174 => "OSR: the loss is Inf",
    175 => "OSR: the loss is NaN",
    176 => "OSR: the loss is a complex number",
    177 => "method_of_moments: the sum of squared residuals is Inf",
    178 => "method_of_moments: the sum of squared residuals is NaN",
    179 => "method_of_moments: the sum of squared residuals is a complex number",
    180 => "SMM: simulation resulted in NaN/Inf. You may need to enable pruning.",
    181 => "IRF Matching: simulated IRFs were explosive. Either reduce the shock size, use pruning, or set the approximation order to 1.",
    182 => "IRF Matching: transformations in irf_matching_file returned with an error.",
    201 => "Particle Filter: Initial covariance of the states is not positive definite. Try a different nonlinear_filter_initialization",
    202 => "Particle Filter: Initial covariance of the states based on simulation resulted in NaN/Inf. Use pruning or try a different nonlinear_filter_initialization",
    300 => "IVF: The likelihood is a complex number.",
    301 => "IVF: The likelihood is Inf.",
    302 => "IVF: The likelihood is NaN.",
    303 => "IVF: The residuals are not 0.",
    304 => "IVF: The solver returned with an error code.",
    305 => "IVF: The returned shocks are bigger than 1e8.",
    310 => "OccBin: Simulation terminated with periodic solution (no convergence).",
    311 => "OccBin: Simulation did not converge, increase maxit or check_ahead_periods.",
    312 => "OccBin: Constraint(s) are binding at the end of the sample.",
    313 => "OccBin: Simulation did not converge -- infinite loop of guess regimes",
    314 => "OccBin: the decision rules of a regime guess explode (JDyn's and pydyn's option max_rule_size): the constraint does not let go at these parameters, or there is no stable path back.",
    320 => "Piecewise linear Kalman filter: There was a problem in obtaining the likelihood.",
    321 => "OccBin: there was a problem in running the smoother. Simulation within smoother failed.",
    322 => "OccBin: smoother did not converge.",
    323 => "Piecewise linear Kalman filter: the likelihood is NaN.",
    324 => "Piecewise linear Kalman filter: updated state vector is NaN.",
    325 => "Piecewise linear Kalman filter: filter covariance NaN.",
    326 => "Piecewise linear Kalman filter: the forecast error variance became singular, maybe because a shop dropped out in a regime.",
    327 => "OccBin: there was a problem in running the smoother redux. Simulation within smoother redux failed.",
    330 => "Piecewise linear Kalman filter: update step did not reach a fixed point (periodic loop).",
    331 => "Piecewise linear Kalman filter: update step did not reach a fixed point (max number of iterations reached).",
    401 => "Cycle reduction reached the iteration limit. Try increasing maxit.",
    402 => "Cycle reduction terminated with NaN/Inf.",
    403 => "Cycle reduction converged to a solution that does not solve the matrix equation.",
    411 => "Logarithmic reduction reached the iteration limit. Try increasing maxit.",
    412 => "Logarithmic reduction terminated with NaN/Inf.",
    413 => "Logarithmic reduction converged to a solution that does not solve the matrix equation.",
    420 => "Kalman filter: Finf is rank-deficient in diffuse period. This may indicate co-integration or fewer stochastic trends than observables.",
    421 => "Kalman filter: Fstar is rank-deficient when Finf=0 in diffuse period.",
    422 => "Kalman filter: F is singular in stationary period. Stochastic singularity detected.",
)

# Octave's printf("%d") of a value that is not an integer prints it in a shortest-round-trip style format
_ml_d(x::Real) = isinteger(x) ? string(Int(x)) : string(Float64(x))

"""
    dynare_error_message(info; linear=false, qz_zero_threshold=1e-6, param_names=String[]) -> String

`get_error_message(info, options_)`: the message of the code `info[1]` (`info[2:end]` complete the messages of codes 2, 8, 20, 21 and 51;
`options_.linear` and `options_.qz_zero_threshold` those of 20 and 7; `M_.param_names` that of 8). Code 0 gives the empty string, a code
Dynare has no message for the text Dynare gives for it.
"""
function dynare_error_message(info::AbstractVector; linear::Bool=false, qz_zero_threshold::Real=1e-6, param_names::AbstractVector=String[])
    isempty(info) && throw(ArgumentError("dynare_error_message: info is empty"))
    c = info[1]
    isinteger(c) || return "This case shouldn't happen. Contact the authors of Dynare"
    c = Int(c)
    i2 = length(info) >= 2 ? info[2] : NaN
    i3 = length(info) >= 3 ? info[3] : NaN
    c == 0 && return ""
    if c == 2
        return "The generalized Schur (QZ) decomposition failed. For more information, see the documentation for Lapack function dgges: info=$(_ml_d(i2)), n=$(_ml_d(i3)). You can also run model_diagnostics to get more information on what may cause this problem."
    elseif c == 7
        return "One of the eigenvalues is close to 0/0 (the absolute value of numerator and denominator is smaller than $(@sprintf("%5.4f", qz_zero_threshold))!\n If you believe that the model has a unique solution you can try to reduce the value of qz_zero_threshold."
    elseif c == 8
        if length(info) >= 2 && info[2] != 0
            names = String[String(param_names[Int(info[k])]) for k in 2:length(info)]
            return "The Jacobian contains NaNs because the following parameters are NaN: " * join(names, ", ")
        end
        return "The Jacobian contains NaNs. For more information, use options_.debug."
    elseif c == 20
        return linear ?
            "Impossible to find the steady state (the sum of squared residuals of the static equations is $(@sprintf("%5.4f", i2))). Either the model doesn't have a steady state or there are an infinity of steady states. Check whether your model is truly linear or whether there is a mistake in linearization." :
            "Impossible to find the steady state (the sum of squared residuals of the static equations is $(@sprintf("%5.4f", i2))). Either the model doesn't have a steady state, there are an infinity of steady states, or the guess values are too far from the solution"
    elseif c == 21
        return "The steady state is complex (the sum of square residuals of imaginary parts of the steady state is $(@sprintf("%5.4f", i2)))"
    elseif c == 51
        return "\n The dsge_prior_weight is dsge_var=$(@sprintf("%5.4f", i2)), but must be at least $(@sprintf("%5.4f", i3)) for the prior to be proper.\n You are estimating a DSGE-VAR model, but the value of the dsge prior weight is too low!"
    end
    get(_DYNARE_ERROR_MESSAGES, c, "This case shouldn't happen. Contact the authors of Dynare")
end
dynare_error_message(info::Real; kw...) = dynare_error_message([info]; kw...)

"The error Dynare's print_info raises (`error(message)`): the message is `dynare_error_message(info)`."
struct DynareInfoError <: Exception
    info::Vector{Float64}
    msg::String
end
Base.showerror(io::IO, e::DynareInfoError) = print(io, e.msg)

"`print_info(info, noprint, options_)`: stops with Dynare's message unless `noprint`."
function print_info(info::AbstractVector; noprint::Bool=false, kw...)
    noprint && return nothing
    throw(DynareInfoError(Float64.(info), dynare_error_message(info; kw...)))
end
