struct REMLAdapter{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    X::M
    fixed::Vector{Int}
    random::Vector{Vector{Int}}
    components::Vector{String}
    # Adaptive splines only: the lag (in seconds) of each column in `random[j]`.
    lags::Vector{Union{Nothing,Vector{Float64}}}
    adaptive::Vector{Int}
end

function REMLAdapter(X::AbstractMatrix, forms::AbstractVector{<:StatsModels.FormulaTerm})
    random = Vector{Int}[]
    components = String[]
    lags = Union{Nothing,Vector{Float64}}[]
    adaptive = Int[]
    offset = 0
    for form in forms
        names = StatsModels.coefnames(form.rhs)
        # Expanded column names are "event : predictor column : lag".
        base_names = form.rhs isa Unfold.TimeExpandedTerm ?
            [split(name, " : ")[2] for name in names] : names
        for t in spline_terms(StatsModels.collect_matrix_terms(form.rhs))
            penalized = Set(StatsModels.coefnames(t)[2:end])
            columns = findall(in(penalized), base_names)
            push!(random, columns .+ offset)
            push!(components, string(only(StatsModels.termvars(t))))
            push!(adaptive, t.adaptive)
            if t.adaptive != 0
                form.rhs isa Unfold.TimeExpandedTerm || throw(ArgumentError(
                    "Adaptive smoothing (pspl(x, k, K)) needs a continuous, time-expanded model"))
                push!(lags, [parse(Float64, split(names[c], " : ")[3]) for c in columns])
            else
                push!(lags, nothing)
            end
        end
        offset += length(names)
    end
    fixed = setdiff(collect(axes(X, 2)), reduce(vcat, random; init=Int[]))
    return REMLAdapter(X, fixed, random, components, lags, adaptive)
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
    return REMLAdapter(adapter.X[rows, :], adapter.fixed, adapter.random, adapter.components,
                       adapter.lags, adapter.adaptive)
end
Base.Matrix(adapter::REMLAdapter) = Matrix(adapter.X)
Base.Matrix{T}(adapter::REMLAdapter) where {T} = Matrix{T}(adapter.X)

Unfold.solver_default(adapter::REMLAdapter, data::AbstractMatrix; kwargs...) =
    solve_reml(adapter, data)
Unfold.solver_default(adapter::REMLAdapter, data::AbstractArray{T,3}; kwargs...) where {T} =
    solve_reml(adapter, data)

function solve_reml(adapter::REMLAdapter, data::AbstractArray{T,N}) where {T,N}
    X = adapter.X
    # REML needs only X'X, X'y and y'y. X'X is computed once, from the sparse X of a
    # continuous model, and shared by every channel and epoched time point.
    bases = [K == 0 ? nothing : K == -1 ? lag_indicators(l) : lag_basis(l, K) for (l, K) in zip(adapter.lags, adapter.adaptive)]
    crossproducts = REML.CrossProducts(X' * X, size(X, 1), adapter.fixed, adapter.random; bases)
    channels = size(data, 1)
    times = N == 3 ? size(data, 2) : 1
    shape = N == 3 ? (channels, times, size(X, 2)) : (channels, size(X, 2))
    coefficients = zeros(Float64, shape)
    fits = Matrix{NamedTuple}(undef, channels, times)
    for ch in 1:channels, t in 1:times
        y = Vector{Float64}(N == 3 ? view(data, ch, t, :) : view(data, ch, :))
        # Coefficients come back in Unfold's column order, for its predict and coeftable.
        fitted = REML.fit_reml(crossproducts, X' * y, dot(y, y))
        if N == 3
            coefficients[ch, t, :] = fitted.coef
        else
            coefficients[ch, :] = fitted.coef
        end
        fits[ch, t] = (; lambda=fitted.lambda, r2=fitted.r2, sigma2=fitted.sigma2,
                        objective=fitted.objective, status=fitted.status,
                        evaluations=fitted.evaluations)
    end
    info = (; method=:REML, components=adapter.components, lags=adapter.lags, fits)
    return Unfold.LinearModelFit{Float64,N}(; estimate=coefficients, info)
end

# feature-bychannel supplies one matrix per channel to the default solver.
function Unfold.solver_default(adapters::AbstractVector{<:REMLAdapter},
                               data::AbstractArray{T,3}; kwargs...) where {T}
    results = [Unfold.solver_default(adapter, view(data, ch:ch, :, :); kwargs...)
               for (ch, adapter) in enumerate(adapters)]
    coefficients = cat((result.estimate for result in results)...; dims=1)
    fits = vcat((result.info.fits for result in results)...)
    info = (; method=:REML, components=first(adapters).components, lags=first(adapters).lags, fits)
    return Unfold.LinearModelFit{Float64,3}(; estimate=coefficients, info)
end

"""
    smoothing_parameters(uf)

Return the fitted lambda, spline variance and noise variance for each spline,
channel and epoched time point. For a time-expanded fit, each spline shares one
lambda across its lag columns; `time` is missing in the returned table. An adaptive
spline (`pspl(x, k, K)`) has one row per lag instead, with the lag in `time`.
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
            eventname = continuous ? "combined" : string(first(Unfold.design(uf)[event]))
            if fitted.lambda[j] isa AbstractVector
                # Adaptive: the columns of one lag share a lambda; report it once per lag.
                lags = block.lags[j]
                for lag in unique(lags)
                    c = findfirst(==(lag), lags)
                    push!(rows, (; event=eventname, channel=ch, time=lag,
                                  predictor=block.components[j], lambda=fitted.lambda[j][c],
                                  r2=fitted.r2[j][c], sigma2=fitted.sigma2))
                end
                continue
            end
            time = continuous ? missing : last(last(Unfold.design(uf)[event]))[t]
            push!(rows, (; event=eventname, channel=ch, time, predictor=block.components[j],
                          lambda=fitted.lambda[j], r2=fitted.r2[j], sigma2=fitted.sigma2))
        end
    end
    return DataFrame(rows)
end
