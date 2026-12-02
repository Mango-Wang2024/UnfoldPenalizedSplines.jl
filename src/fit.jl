"""
The design matrix with the column groups the REML solver needs.

`X` is Unfold's matrix, unchanged. The solver fits `X * transform`, whose columns are
`fixed` (unpenalized) or in one of the `random` blocks; each block has an identity
penalty and its own smoothing strength. `components[j]` names the predictor of block `j`
and `penalties[j]` its direction ("x", "time" or "x × time"). Without time smoothing,
`transform` is the identity.
"""
struct REMLAdapter{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    X::M
    transform::SparseMatrixCSC{Float64,Int}
    fixed::Vector{Int}
    random::Vector{Vector{Int}}
    components::Vector{String}
    penalties::Vector{String}
end

function REMLAdapter(X::AbstractMatrix, forms::AbstractVector{<:StatsModels.FormulaTerm})
    random = Vector{Int}[]
    components = String[]
    penalties = String[]
    rows, cols, values = Int[], Int[], Float64[]  # transform entries, added per t2 spline
    offset = 0
    for form in forms
        names = StatsModels.coefnames(form.rhs)
        # Expanded column names are "event : predictor column : lag".
        expanded = form.rhs isa Unfold.TimeExpandedTerm
        base_names = expanded ? [split(name, " : ")[2] for name in names] : names
        for t in spline_terms(StatsModels.collect_matrix_terms(form.rhs))
            predictor = string(only(StatsModels.termvars(t)))
            # index[b, ℓ]: spline column b (1 = unpenalized) at time-basis column ℓ.
            index = permutedims(reduce(hcat,
                [findall(==(name), base_names) for name in StatsModels.coefnames(t)])) .+ offset
            if expanded && t.time
                split_t2 = t2_split(index)
                for row in eachrow(index), (j, c) in pairs(row), (i, r) in pairs(row)
                    push!(rows, r); push!(cols, c); push!(values, split_t2.C[i, j])
                end
                append!(random, split_t2.random)
                append!(penalties, split_t2.penalties)
                append!(components, fill(predictor, length(split_t2.random)))
            else
                push!(random, sort(vec(index[2:end, :])))
                push!(penalties, "x")
                push!(components, predictor)
            end
        end
        offset += length(names)
    end
    # Columns without time smoothing keep the identity.
    untouched = setdiff(axes(X, 2), rows)
    append!(rows, untouched); append!(cols, untouched); append!(values, ones(length(untouched)))
    transform = sparse(rows, cols, values, size(X, 2), size(X, 2))
    fixed = setdiff(collect(axes(X, 2)), reduce(vcat, random; init=Int[]))
    return REMLAdapter(X, transform, fixed, random, components, penalties)
end

# Unfold's fit! calls this hook right before the solver; `modelmatrix(uf)` stays a plain matrix.
# The second method keeps a model with several pspl terms from wrapping the matrix twice.
Unfold.prepare_solver_matrix(::PenalizedSplineTerm, X::AbstractMatrix, forms) =
    REMLAdapter(X, forms)
Unfold.prepare_solver_matrix(::PenalizedSplineTerm, X::REMLAdapter, forms) = X

# Keep Unfold's normal dimension checks, row alignment and prediction operations.
Base.size(adapter::REMLAdapter) = size(adapter.X)
Base.getindex(adapter::REMLAdapter, indices...) = getindex(adapter.X, indices...)
function Base.getindex(adapter::REMLAdapter, rows::AbstractVector, ::Colon)
    return REMLAdapter(adapter.X[rows, :], adapter.transform, adapter.fixed, adapter.random,
                       adapter.components, adapter.penalties)
end
Base.Matrix(adapter::REMLAdapter) = Matrix(adapter.X)
Base.Matrix{T}(adapter::REMLAdapter) where {T} = Matrix{T}(adapter.X)

Unfold.solver_default(adapter::REMLAdapter, data::AbstractMatrix; kwargs...) =
    solve_reml(adapter, data)
Unfold.solver_default(adapter::REMLAdapter, data::AbstractArray{T,3}; kwargs...) where {T} =
    solve_reml(adapter, data)

function solve_reml(adapter::REMLAdapter, data::AbstractArray{T,N}) where {T,N}
    X, transform = adapter.X, adapter.transform
    # REML needs only X'X, X'y and y'y. X'X is computed once, from the sparse X of a
    # continuous model, and shared by every channel and epoched time point. The solver
    # fits X*transform, from transform'X'X*transform and transform'X'y, without forming
    # the dense X*transform.
    crossproducts = REML.CrossProducts(transform' * (X' * X) * transform, size(X, 1),
                                       adapter.fixed, adapter.random)
    channels = size(data, 1)
    times = N == 3 ? size(data, 2) : 1
    shape = N == 3 ? (channels, times, size(X, 2)) : (channels, size(X, 2))
    coefficients = zeros(Float64, shape)
    fits = Matrix{NamedTuple}(undef, channels, times)
    for ch in 1:channels, t in 1:times
        y = Vector{Float64}(N == 3 ? view(data, ch, t, :) : view(data, ch, :))
        fitted = REML.fit_reml(crossproducts, transform' * (X' * y), dot(y, y))
        # Map back to coefficients of X, for Unfold's predict and coeftable.
        coef = transform * fitted.coef
        if N == 3
            coefficients[ch, t, :] = coef
        else
            coefficients[ch, :] = coef
        end
        fits[ch, t] = (; lambda=fitted.lambda, r2=fitted.r2, sigma2=fitted.sigma2,
                        objective=fitted.objective, status=fitted.status,
                        evaluations=fitted.evaluations)
    end
    info = (; method=:REML, components=adapter.components, penalties=adapter.penalties, fits)
    return Unfold.LinearModelFit{Float64,N}(; estimate=coefficients, info)
end

# feature-bychannel supplies one matrix per channel to the default solver.
function Unfold.solver_default(adapters::AbstractVector{<:REMLAdapter},
                               data::AbstractArray{T,3}; kwargs...) where {T}
    results = [Unfold.solver_default(adapter, view(data, ch:ch, :, :); kwargs...)
               for (ch, adapter) in enumerate(adapters)]
    coefficients = cat((result.estimate for result in results)...; dims=1)
    fits = vcat((result.info.fits for result in results)...)
    info = (; method=:REML, components=first(adapters).components,
             penalties=first(adapters).penalties, fits)
    return Unfold.LinearModelFit{Float64,3}(; estimate=coefficients, info)
end

"""
    smoothing_parameters(uf)

Return the fitted lambda, spline variance and noise variance for each smoothing
strength, channel and epoched time point. `penalty` says what each lambda smooths:
"x" (across predictor values) and, for a time-expanded `pspl` with `time=true`,
"time" and "x × time" (see `pspl`). For a time-expanded fit, `time` is missing.
"""
function smoothing_parameters(uf::Unfold.UnfoldModel)
    info = Unfold.modelfit(uf).info
    blocks = info isa NamedTuple ? [info] : info
    continuous = Unfold.SimpleTraits.istrait(Unfold.ContinuousTimeTrait{typeof(uf)})
    rows = NamedTuple[]
    for (event, block) in enumerate(blocks)
        block isa NamedTuple && block.method == :REML || continue
        for ch in axes(block.fits, 1), t in axes(block.fits, 2), j in eachindex(block.components)
            fitted = block.fits[ch, t]
            time = continuous ? missing : last(last(Unfold.design(uf)[event]))[t]
            push!(rows, (; event=continuous ? "combined" : string(first(Unfold.design(uf)[event])),
                          channel=ch, time, predictor=block.components[j],
                          penalty=block.penalties[j], lambda=fitted.lambda[j], r2=fitted.r2[j], sigma2=fitted.sigma2))
        end
    end
    return DataFrame(rows)
end
