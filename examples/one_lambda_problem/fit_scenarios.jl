# The one-λ problem: one λ is shared by all lags, so a long baseline without any
# effect pushes λ up and the P300 gets oversmoothed. This script simulates EEG
# where that should be visible (S-shaped effect of x1 on the P300, -0.5 s
# baseline), fits the competing models once and saves their results as CSV in
# results/, so the notebook only reads them.
#
#   julia --project=<env with Unfold, UnfoldSim, UnfoldPenalizedSplines, BSplineKit, DataFrames, CSV> fit_scenarios.jl
#   julia --project=<env> fit_scenarios.jl per_lag <scenario>   # adds one λ per lag for one scenario
#   julia --project=<env> fit_scenarios.jl combined             # adds the λ spline on 30 spline basis functions
# Each run writes its own files, so earlier fits are never repeated.
using Unfold, UnfoldSim, UnfoldPenalizedSplines, BSplineKit, DataFrames, CSV

const τ = (-0.5, 0.5)
const sfreq = 100
const p3_coefs = [5, 1.5, 0.2, -0.08]   # P300 amplitude 5 + 1.5x + 0.2x² - 0.08x³
const scenarios = [
    (name="white_25", noise=UnfoldSim.WhiteNoise(noiselevel=8), repeats=25),
    (name="white_10", noise=UnfoldSim.WhiteNoise(noiselevel=8), repeats=10),
    (name="pink_25", noise=UnfoldSim.PinkNoise(noiselevel=8), repeats=25),
    (name="pink_10", noise=UnfoldSim.PinkNoise(noiselevel=8), repeats=10),
]
models = [
    ("One λ", @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), firbasis(τ=τ, sfreq=sfreq; interpolate=false)),
    ("λ spline", @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)), firbasis(τ=τ, sfreq=sfreq; interpolate=false)),
    # 30 functions as on the tutorial data; 50 keeps the tutorial's spacing (one per 20 ms) on this longer window.
    ("30 spline basis functions", @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), Unfold.splinebasis(τ, sfreq, 30, "event")),
    ("50 spline basis functions", @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), Unfold.splinebasis(τ, sfreq, 50, "event")),
]
combined_model = ("λ spline + 30 spline basis functions", @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)), Unfold.splinebasis(τ, sfreq, 30, "event"))
per_lag_model = ("One λ per lag", @formula(0 ~ 1 + pspl(x1, 20, -1) + pspl(x2, 20, -1)), firbasis(τ=τ, sfreq=sfreq; interpolate=false))

components = [
    (p100(; sfreq), @formula(0 ~ 1), [5]),
    (n170(; sfreq), @formula(0 ~ 1 + condition), [5, 3]),
    (p300(; sfreq), @formula(0 ~ 1 + continuous + continuous^2 + continuous^3), p3_coefs),
]

function simulate(s)
    design = UnfoldSim.RepeatDesign(UnfoldSim.SingleSubjectDesign(; conditions=Dict(
        :condition => ["car", "face"], :continuous => collect(range(-5, 5; length=40))),
        event_order_function=UnfoldSim.shuffle), s.repeats)
    data, evts = UnfoldSim.predef_eeg(UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent,
        [(c..., Dict(), 0) for c in components]; noise=s.noise)
    evts.x1 = evts.continuous
    evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
    return data, evts
end

shape(b, t) = t < 0 || round(Int, sfreq * t) + 1 > length(b) ? 0.0 : b[round(Int, sfreq * t) + 1]
p1, n1, p3 = first.(components)
# Averaged over both conditions; x2 does not appear (true effect zero).
true_effect(t, x) = 5shape(p1, t) + 6.5shape(n1, t) + (p3_coefs' * [1, x, x^2, x^3]) * shape(p3, t)

const x1_grid = collect(range(-5, 5; length=21))
const x2_grid = collect(range(0, 1; length=11))
out = joinpath(@__DIR__, "results")
mkpath(out)

function fit_and_save(selected_models, tag)
    x1_effects, x2_effects, lambdas, fits = DataFrame(), DataFrame(), DataFrame(), DataFrame()
    for s in scenarios
        tag == "per_lag" && s.name != ARGS[2] && continue
        data, evts = simulate(s)
        for (name, f, basis) in selected_models
            m = @timed fit(UnfoldModel, f, evts, data, basis)
            info = only(Unfold.modelfit(m.value).info.fits)
            e1 = effects(Dict(:x1 => x1_grid, :x2 => [0.5]), m.value)[:, [:time, :x1, :yhat]]
            e2 = effects(Dict(:x2 => x2_grid, :x1 => [0.0]), m.value)[:, [:time, :x2, :yhat]]
            sp = smoothing_parameters(m.value)[:, [:time, :predictor, :lambda]]
            append!(x1_effects, insertcols(e1, :scenario => s.name, :model => name); promote=true)
            append!(x2_effects, insertcols(e2, :scenario => s.name, :model => name); promote=true)
            append!(lambdas, insertcols(sp, :scenario => s.name, :model => name); promote=true)
            push!(fits, (scenario=s.name, model=name, reml_criterion=info.objective,
                         seconds=m.time, evaluations=info.evaluations))
            println(s.name, " | ", name, ": ", round(m.time; digits=1), " s")
        end
    end
    CSV.write(joinpath(out, "x1_effects_$tag.csv"), x1_effects)
    CSV.write(joinpath(out, "x2_effects_$tag.csv"), x2_effects)
    CSV.write(joinpath(out, "lambdas_$tag.csv"), lambdas)
    CSV.write(joinpath(out, "fits_$tag.csv"), fits)
end

if isempty(ARGS)
    times = range(τ...; step=1 / sfreq)
    CSV.write(joinpath(out, "truth.csv"),
              DataFrame([(time=t, x1=x, yhat=true_effect(t, x)) for x in x1_grid for t in times]))
    fit_and_save(models, "main")
elseif ARGS[1] == "per_lag"
    fit_and_save([per_lag_model], "per_lag")
elseif ARGS[1] == "combined"
    fit_and_save([combined_model], "combined")
end
