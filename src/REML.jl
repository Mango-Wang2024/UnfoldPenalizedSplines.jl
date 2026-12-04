module REML

using LinearAlgebra
import NLopt
export CrossProducts, fit_reml

"""
    CrossProducts(XtX, nobs, fixed, random)

The part of the data that REML needs, without the data rows. It's built once and
shared by every channel and time point that uses the same design matrix `X`.

- `XtX` is `X'X`, the cross-products of all columns of `X`;
- `nobs` is the number of rows of `X`;
- `fixed` lists the unpenalized columns;
- `random[j]` lists the penalized columns of spline `j`. They share one variance.

Every column must be either fixed or in exactly one random block.

Internally the columns are reordered into `W = [Z_1 … Z_m X_f]`, the order used by
MixedModels.jl. `columns[i]` is the column of `X` stored at position `i` of `W`.
`scale[j]` is the root mean square of the entries of block `j`'s columns.
"""
struct CrossProducts
    gram::Matrix{Float64}
    columns::Vector{Int}
    blocks::Vector{UnitRange{Int}}
    scale::Vector{Float64}
    nfixed::Int
    nobs::Int
end

function CrossProducts(XtX::AbstractMatrix, nobs::Integer, fixed::AbstractVector{<:Integer},
                       random::AbstractVector{<:AbstractVector{<:Integer}})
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
    scale = [sqrt(sum(gram[i, i] for i in block) / (length(block) * nobs)) for block in blocks]
    all(>(0), scale) || throw(ArgumentError("Penalized columns must not all be zero"))
    return CrossProducts(gram, columns, blocks, scale, length(fixed), nobs)
end

"""
    fit_reml(cp, Xty, yty)

Fit the linear mixed model

    y = X_f β + Σ_j Z_j u_j + ε,    u_j ~ N(0, σ²θ_j² I),    ε ~ N(0, σ² I)

by REML, from `cp = CrossProducts(...)`, `Xty = X'y` and `yty = y'y`.

Returns the coefficients in the column order of `X` (`β` for fixed columns, `u_j`
for random ones), and for each block `θ_j`, `λ_j = 1/θ_j²` and `r²_j = σ²θ_j²`.

The criterion is MixedModels.jl's profiled REML criterion from one Cholesky
factorization (Bates et al. 2015, J. Stat. Softw. 67(1), section 3), minimized with
NLopt's NEWUOA (BOBYQA for one block) and MixedModels 5.9's tolerances.

The optimizer works on `ρ_j = log(scale_j θ_j)`, starting at `ρ = 0`. Blocks can need
θ values orders of magnitude apart (t2 time smoothing: about 1e-4 to 1e-1), and NEWUOA
on θ itself then stalls. Rescaling each block to unit root-mean-square columns follows
mgcv's t2 (`nat.param` with `unit.fnorm`); the log scale follows nlme, which mgcv::gamm
uses. A block with `scale_j θ_j < 1e-3` is set to zero if that raises the criterion by
at most 1e-5, as in MixedModels.
"""
function fit_reml(cp::CrossProducts, Xty::AbstractVector, yty::Real)
    length(Xty) == length(cp.columns) || throw(DimensionMismatch("X'y has the wrong length"))
    Wty = Vector{Float64}(Xty[cp.columns])
    all(isfinite, Wty) && isfinite(yty) || throw(ArgumentError("Responses must be finite"))
    k = length(cp.columns)
    A = Matrix{Float64}(undef, k + 1, k + 1)
    criterion(θ) = reml_criterion!(A, cp, θ, Wty, yty)

    m = length(cp.blocks)
    theta(ρ) = exp.(ρ) ./ cp.scale
    ρ0 = zeros(m)
    finitial = criterion(theta(ρ0))
    opt = NLopt.Opt(m == 1 ? :LN_BOBYQA : :LN_NEWUOA, m)
    NLopt.ftol_rel!(opt, 1e-12)
    NLopt.ftol_abs!(opt, 1e-8)
    NLopt.xtol_rel!(opt, 0.0)
    NLopt.xtol_abs!(opt, fill(1e-10, m))
    # As MixedModels: a failed factorization returns the starting value, not Inf.
    NLopt.min_objective!(opt, (ρ, _) -> something(criterion(theta(ρ)), finitial))
    fmin, ρ, status = NLopt.optimize(opt, ρ0)
    status in (:SUCCESS, :STOPVAL_REACHED, :FTOL_REACHED, :XTOL_REACHED) ||
        error("REML optimization did not converge: $status")

    # A variance at zero is reached only as ρ → -∞; set it to zero when that's no worse.
    θ = theta(ρ)
    θzero = [exp(r) < 1e-3 ? 0.0 : t for (r, t) in zip(ρ, θ)]
    if θzero != θ
        fzero = criterion(θzero)
        if fzero !== nothing && fzero <= fmin + 1e-5
            θ, fmin = θzero, fzero
        end
    end

    objective = criterion(θ)  # also leaves the Cholesky factor of the final θ in A
    U = UpperTriangular(view(A, 1:k, 1:k))
    solution = U \ A[1:k, k+1]  # spherical random effects, then β
    for (block, t) in zip(cp.blocks, θ)
        solution[block] .*= t
    end
    coef = zeros(k)
    coef[cp.columns] = solution
    sigma2 = A[k+1, k+1]^2 / (cp.nobs - cp.nfixed)
    return (; coef, theta=θ, lambda=inv.(θ .^ 2), r2=sigma2 .* θ .^ 2, sigma2, objective,
             status, evaluations=NLopt.numevals(opt))
end

"""
Profiled REML criterion (-2 log restricted likelihood) at relative scales `θ`.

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
    for (block, t) in zip(cp.blocks, θ)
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
