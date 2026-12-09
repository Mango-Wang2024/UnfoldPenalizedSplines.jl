module REML

using LinearAlgebra
import NLopt
export CrossProducts, fit_reml

"""
    CrossProducts(XtX, nobs, fixed, random; bases=nothing)

The part of the data that REML needs, without the data rows. It's built once and
shared by every channel and time point that uses the same design matrix `X`.

- `XtX` is `X'X`, the cross-products of all columns of `X`;
- `nobs` is the number of rows of `X`;
- `fixed` lists the unpenalized columns;
- `random[j]` lists the penalized columns of spline `j`. They share one variance.

Every column must be either fixed or in exactly one random block.

`bases[j]`, if given and not `nothing`, makes block `j` adaptive: a matrix with one
row per column of `random[j]` and one column per basis function `b_k`. Column `c` of
the block then has its own scale `θ_c = exp(Σ_k γ_k b_k(c))`, with weights `γ` from REML,
instead of one `θ_j` for the whole block.

Internally the columns are reordered into `W = [Z_1 … Z_m X_f]`, the order used by
MixedModels.jl. `columns[i]` is the column of `X` stored at position `i` of `W`.
"""
struct CrossProducts
    gram::Matrix{Float64}
    columns::Vector{Int}
    blocks::Vector{UnitRange{Int}}
    bases::Vector{Union{Nothing,Matrix{Float64}}}
    nfixed::Int
    nobs::Int
end

function CrossProducts(XtX::AbstractMatrix, nobs::Integer, fixed::AbstractVector{<:Integer},
                       random::AbstractVector{<:AbstractVector{<:Integer}}; bases=nothing)
    columns = vcat(random..., fixed)
    sort(columns) == 1:size(XtX, 2) && size(XtX, 1) == size(XtX, 2) ||
        throw(ArgumentError("Each column must be fixed or in exactly one random block"))
    (isempty(fixed) || isempty(random) || any(isempty, random)) &&
        throw(ArgumentError("Require fixed columns and at least one non-empty random block"))
    nobs > length(columns) ||
        throw(ArgumentError("Require more observations than fixed and penalized columns"))
    gram = Matrix{Float64}(XtX[columns, columns])
    all(isfinite, gram) || throw(ArgumentError("Model inputs must be finite"))
    q = length(columns) - length(fixed)
    isposdef(Symmetric(gram[q+1:end, q+1:end])) ||
        throw(ArgumentError("Fixed-effect columns must be linearly independent"))
    stops = cumsum(length.(random))
    blocks = [(stop - length(r) + 1):stop for (stop, r) in zip(stops, random)]
    bases = Union{Nothing,Matrix{Float64}}[isnothing(bases) ? nothing : bases[j]
                                           for j in eachindex(random)]
    all(j -> isnothing(bases[j]) || size(bases[j], 1) == length(random[j]), eachindex(random)) ||
        throw(DimensionMismatch("bases[j] needs one row per column of random[j]"))
    return CrossProducts(gram, columns, blocks, bases, length(fixed), nobs)
end

"""
    fit_reml(cp, Xty, yty)

Fit the linear mixed model

    y = X_f β + Σ_j Z_j u_j + ε,    u_j ~ N(0, σ²θ_j² I),    ε ~ N(0, σ² I)

by REML, from `cp = CrossProducts(...)`, `Xty = X'y` and `yty = y'y`.

Returns the coefficients in the column order of `X` (`β` for fixed columns, `u_j`
for random ones), and for each spline `θ_j`, `λ_j = 1/θ_j²` and `r²_j = σ²θ_j²`.
For an adaptive block these are vectors with one entry per column of the block.

The objective, optimizer and settings are those of MixedModels.jl 5.9: the profiled
REML criterion from one Cholesky factorization (Bates et al. 2015, J. Stat. Softw.
67(1), section 3), NEWUOA (BOBYQA for one spline), and a near-zero `θ_j` set to zero
when that does not worsen the criterion.

With adaptive blocks, the model with one `θ_j` per block is fitted first. Its solution
is a model with equal weights `γ = log θ_j` (the basis functions sum to 1), so the
adaptive fit starts there and can only improve the criterion.
"""
function fit_reml(cp::CrossProducts, Xty::AbstractVector, yty::Real)
    length(Xty) == length(cp.columns) || throw(DimensionMismatch("X'y has the wrong length"))
    Wty = Vector{Float64}(Xty[cp.columns])
    all(isfinite, Wty) && isfinite(yty) || throw(ArgumentError("Responses must be finite"))
    k = length(cp.columns)
    A = Matrix{Float64}(undef, k + 1, k + 1)

    θ, status, evaluations = optimize_single(cp, A, Wty, yty)
    p = θ
    if any(!isnothing, cp.bases)
        p, status, more = optimize_adaptive(cp, A, Wty, yty, θ)
        evaluations += more
    end

    objective = reml_criterion!(A, cp, p, Wty, yty)  # leaves the Cholesky factor in A
    U = UpperTriangular(view(A, 1:k, 1:k))
    solution = U \ A[1:k, k+1]  # spherical random effects, then β
    scales = block_scales(cp, p)
    for (block, t) in zip(cp.blocks, scales)
        solution[block] .*= t
    end
    scales = [abs.(t) for t in scales]  # the criterion depends on θ² only
    coef = zeros(k)
    coef[cp.columns] = solution
    sigma2 = A[k+1, k+1]^2 / (cp.nobs - cp.nfixed)
    return (; coef, theta=scales, lambda=[inv.(t .^ 2) for t in scales],
             r2=[sigma2 .* t .^ 2 for t in scales], sigma2, objective, parameters=p,
             status, evaluations)
end

# One θ per block (adaptive blocks included), exactly as MixedModels.
function optimize_single(cp::CrossProducts, A, Wty, yty)
    single = CrossProducts(cp.gram, cp.columns, cp.blocks, fill(nothing, length(cp.blocks)),
                           cp.nfixed, cp.nobs)
    criterion(θ) = reml_criterion!(A, single, θ, Wty, yty)
    m = length(cp.blocks)
    θ0 = ones(m)
    finitial = criterion(θ0)
    opt = NLopt.Opt(m == 1 ? :LN_BOBYQA : :LN_NEWUOA, m)
    set_tolerances!(opt, m)
    # As MixedModels: a failed factorization returns the starting value, not Inf.
    NLopt.min_objective!(opt, (θ, _) -> something(criterion(θ), finitial))
    fmin, θ, status = NLopt.optimize(opt, θ0)
    check_status(status)

    # The criterion depends on θ² only; MixedModels then zeroes θ below 1e-3
    # if the criterion rises by at most 1e-5.
    θ = abs.(θ)
    θzero = [0 < t < 1e-3 ? 0.0 : t for t in θ]
    if θzero != θ
        fzero = criterion(θzero)
        if fzero !== nothing && fzero <= fmin + 1e-5
            θ, fmin = θzero, fzero
        end
    end
    return θ, status, NLopt.numevals(opt)
end

# Plain blocks keep their θ as a parameter; adaptive blocks get weights γ, started
# from the single-θ solution (a θ of 0 starts from a small positive value).
function optimize_adaptive(cp::CrossProducts, A, Wty, yty, θ)
    p0 = reduce(vcat, [isnothing(b) ? [θ[j]] : fill(log(max(θ[j], 1e-4)), size(b, 2))
                       for (j, b) in enumerate(cp.bases)])
    step = reduce(vcat, [isnothing(b) ? [max(θ[j] / 2, 1e-3)] : ones(size(b, 2))
                         for (j, b) in enumerate(cp.bases)])
    criterion(p) = reml_criterion!(A, cp, p, Wty, yty)
    finitial = criterion(p0)
    opt = NLopt.Opt(length(p0) == 1 ? :LN_BOBYQA : :LN_NEWUOA, length(p0))
    set_tolerances!(opt, length(p0))
    NLopt.initial_step!(opt, step)
    NLopt.min_objective!(opt, (p, _) -> something(criterion(p), finitial))
    fmin, p, status = NLopt.optimize(opt, p0)
    check_status(status)
    return p, status, NLopt.numevals(opt)
end

function set_tolerances!(opt, m)
    NLopt.ftol_rel!(opt, 1e-12)
    NLopt.ftol_abs!(opt, 1e-8)
    NLopt.xtol_rel!(opt, 0.0)
    NLopt.xtol_abs!(opt, fill(1e-10, m))
end

# As MixedModels: roundoff-limited is accepted with a warning. It was seen with a
# single spline whose θ runs to 0 (λ = Inf, the spline is a straight line).
function check_status(status)
    status == :ROUNDOFF_LIMITED && @warn "REML optimization was roundoff limited"
    status in (:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED, :ROUNDOFF_LIMITED) ||
        error("REML optimization did not converge: $status")
end

# The scale of each random column, per block: one θ_j (plain), or exp.(basis * γ) (adaptive).
function block_scales(cp::CrossProducts, p)
    scales = Union{Float64,Vector{Float64}}[]
    i = 0
    for b in cp.bases
        if isnothing(b)
            push!(scales, p[i+1])
            i += 1
        else
            push!(scales, exp.(b * p[i+1:i+size(b, 2)]))
            i += size(b, 2)
        end
    end
    return all(t -> t isa Float64, scales) ? Float64.(scales) : scales
end

"""
Profiled REML criterion (-2 log restricted likelihood) at parameters `θ`: one θ per
plain block, and the weights γ of each adaptive block (see `block_scales`).

With `D` scaling each random column by its block's θ, it factorizes

    A = [ D W'W D + [I 0; 0 0]   D W'y ]
        [ y'W D                  y'y   ]  = U'U

and returns `log|U_ZZ|² + log|U_XX|² + (n-p)(1 + log(2π r²/(n-p)))`, where `r²`,
the penalized residual sum of squares, is the last diagonal element of `U` squared.
Returns `nothing` if the factorization fails.
"""
function reml_criterion!(A, cp::CrossProducts, θ, Wty, yty)
    k = length(cp.columns)
    q = k - cp.nfixed
    d = ones(k)
    for (block, t) in zip(cp.blocks, block_scales(cp, θ))
        d[block] .= t
    end
    @views begin
        A[1:k, 1:k] .= d .* cp.gram .* d'
        A[1:k, k+1] .= d .* Wty
    end
    A[k+1, k+1] = yty
    for i in 1:q
        A[i, i] += 1
    end
    factor = cholesky!(Symmetric(A, :U); check=false)
    issuccess(factor) || return nothing
    logdet = 2 * sum(i -> log(A[i, i]), 1:k)
    dof = cp.nobs - cp.nfixed
    pwrss = A[k+1, k+1]^2
    return logdet + dof * (1 + log(2π) + log(pwrss / dof))
end

end
