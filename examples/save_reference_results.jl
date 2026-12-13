# Fits the three stick-function models once and saves their results, so that
# comparison notebooks (time_spline.jl) do not have to refit them.
#   julia --project=<env with Unfold, UnfoldSim, UnfoldPenalizedSplines, DataFrames, CSV> save_reference_results.jl
using Unfold, UnfoldSim, UnfoldPenalizedSplines, DataFrames, CSV
include(joinpath(@__DIR__, "tutorial_simulation.jl"))

basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)
models = [
    "One λ" => @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)),
    "Smooth λ curve" => @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)),
    "One λ per lag" => @formula(0 ~ 1 + pspl(x1, 20, -1) + pspl(x2, 20, -1)),
]
x1_effects, x2_effects, lambdas, fits = DataFrame(), DataFrame(), DataFrame(), DataFrame()
for (name, f) in models
    m = @timed fit(UnfoldModel, f, evts, data, basis)
    info = only(Unfold.modelfit(m.value).info.fits)
    e1 = effects(Dict(:x1 => x1_grid, :x2 => [0.5]), m.value)
    e2 = effects(Dict(:x2 => collect(range(0, 1; length=11)), :x1 => [0.0]), m.value)
    append!(x1_effects, insertcols(e1[:, [:time, :x1, :yhat]], :model => name); promote=true)
    append!(x2_effects, insertcols(e2[:, [:time, :x2, :yhat]], :model => name); promote=true)
    append!(lambdas, insertcols(smoothing_parameters(m.value)[:, [:time, :predictor, :lambda]], :model => name); promote=true)
    push!(fits, (model=name, reml_criterion=info.objective, seconds=m.time, evaluations=info.evaluations))
    println(name, ": ", round(m.time; digits=1), " s")
end
out = joinpath(@__DIR__, "data", "reference_results")
mkpath(out)
CSV.write(joinpath(out, "x1_effects.csv"), x1_effects)
CSV.write(joinpath(out, "x2_effects.csv"), x2_effects)
CSV.write(joinpath(out, "lambdas.csv"), lambdas)
CSV.write(joinpath(out, "fits.csv"), fits)
