### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 7bb2a462-f1e9-4d21-95ad-af12f1265b12
begin
    using Pkg
    Pkg.activate(mktempdir())
    Pkg.add([
        Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/Unfold.jl.git"),
        Pkg.PackageSpec(url="https://github.com/unfoldtoolbox/UnfoldSim.jl",
                        rev="994f253c2fa0d918357c94180b206732e0b7b2ae"),
        Pkg.PackageSpec(name="BSplineKit"),
        Pkg.PackageSpec(name="CairoMakie"),
        Pkg.PackageSpec(name="UnfoldMakie"),
        Pkg.PackageSpec(name="DataFrames"),
        Pkg.PackageSpec(name="CSV"),
    ])
    # The package from this folder's repository (branch time-spline-basis).
    Pkg.develop(path=dirname(@__DIR__))
end

# ╔═╡ f362c7c0-2c25-4eec-abfe-ffd6a200cf46
using Unfold, UnfoldSim, UnfoldPenalizedSplines, BSplineKit, CairoMakie, UnfoldMakie, DataFrames, CSV

# ╔═╡ b4732842-11b1-4fa2-aecc-5c411b77fcbb
md"""
# Time splines instead of stick functions

So far every model described the response over time with **stick functions**: one column per lag, 61 lags from −100 to +500 ms. Unfold can instead use a **time-spline basis** (`splinebasis`): a few smooth bumps over the window, so the response is smooth over time by construction.

Models compared (all on the tutorial's data, pink noise):

- **One λ**, **Smooth λ curve** (`pspl(x, 20, 5)`) and **One λ per lag** (`pspl(x, 20, -1)`): stick functions. Their results are loaded from `data/reference_results/` (made once by `save_reference_results.jl`), not refitted.
- **Time spline, nb bumps**: `pspl(x, 20)` (one λ) with `splinebasis` of 10, 20 or 30 bumps. Fitted here.

**Question:** does a smooth time basis get the effects closer to the truth? x₁ changes the P300 only; x₂ has no effect at all.
"""

# ╔═╡ 74ff4ea0-f37e-400d-b1f0-c9196d131763
md"""
## 1. Simulate the EEG

Exactly the tutorial's simulation (same seed as the reference results): 40 values of x₁ × 25 repetitions at 100 Hz, pink noise at level 8.
"""

# ╔═╡ 379c5a9a-d871-4b51-a16a-dc57e19b3a42
begin
    design = UnfoldSim.RepeatDesign(
        UnfoldSim.SingleSubjectDesign(;
            conditions = Dict(
                :condition => ["car", "face"],
                :continuous => collect(range(-5, 5; length=40)),
            ),
            event_order_function = UnfoldSim.shuffle,
        ),
        25,
    )
    p1 = (p100(; sfreq=100), @formula(0 ~ 1), [5], Dict(), 0)
    n1 = (n170(; sfreq=100), @formula(0 ~ 1 + condition), [5, 3], Dict(), 0)
    p3 = (p300(; sfreq=100), @formula(0 ~ 1 + continuous + continuous^2), [5, 1, 0.2], Dict(), 0)
end

# ╔═╡ 6d95022d-d26c-4054-87c0-c2916eefa957
begin
    data, evts = UnfoldSim.predef_eeg(
        UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3];
        noiselevel=8,
    )
    evts.x1 = evts.continuous
    evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
end

# ╔═╡ f47f6e53-b7d5-4152-b29d-74a8e5fa86ef
begin
    shape(b, t) = t < 0 || round(Int, 100t) + 1 > length(b) ? 0.0 : b[round(Int, 100t) + 1]
    times = range(-0.1, 0.5; step=0.01)
    p300_window = extrema(filter(t -> shape(p3[1], t) > 0.05maximum(p3[1]), times))
    x1_grid = collect(range(-2, 2; length=21))
    # Averaged over both conditions; x2 does not appear (true effect zero).
    true_effect(t, x) = 5shape(p1[1], t) + 6.5shape(n1[1], t) +
                        (5 + x + 0.2x^2) * shape(p3[1], t)
    truth = DataFrame([(time=t, x1=x, yhat=true_effect(t, x)) for x in x1_grid for t in times])
end

# ╔═╡ 237b38f6-c0b5-496e-976c-03fc52ee3cfa
md"""
## 2. What the time-spline basis looks like

Each line is one column of the basis for one event: a bump over the 61 lags. With stick functions each column would be a single 1 at one lag.
"""

# ╔═╡ f212590f-acf7-40f6-b383-60fed0ea9367
let
    b = Unfold.splinebasis((-0.1, 0.5), 100, 20, "event")
    k = b.kernel(0.0)
    fig = Figure(size=(950, 300))
    ax = Axis(fig[1, 1]; xlabel="time after event (s)", ylabel="basis value",
              title="20 time-spline bumps (one column each)")
    for j in axes(k, 2)
        lines!(ax, b.times, k[:, j]; linewidth=1.5)
    end
    fig
end

# ╔═╡ 0e9b7a8c-31ca-4887-8a57-63b0fa24fc9c
md"""
## 3. Fit the time-spline models

Same formula as the one-λ model, only the basis changes. Fit times include compilation for the first model.
"""

# ╔═╡ c504db35-573c-4171-aae4-4a1bfdd49b61
time_fits = [
    "Time spline, $nb bumps" => @timed(fit(UnfoldModel,
        @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), evts, data,
        Unfold.splinebasis((-0.1, 0.5), 100, nb, "event")))
    for nb in (10, 20, 30)
]

# ╔═╡ 2ca99702-4186-49b0-94c9-c94e798b836b
begin
    reference = joinpath(@__DIR__, "data", "reference_results")
    ref_x1 = CSV.read(joinpath(reference, "x1_effects.csv"), DataFrame)
    ref_x2 = CSV.read(joinpath(reference, "x2_effects.csv"), DataFrame)
    ref_fits = CSV.read(joinpath(reference, "fits.csv"), DataFrame)
    ref_lambdas = CSV.read(joinpath(reference, "lambdas.csv"), DataFrame)
    model_names = [ref_fits.model; first.(time_fits)]
    colors = Dict("One λ" => :steelblue, "Smooth λ curve" => :black, "One λ per lag" => :crimson,
                  "Time spline, 10 bumps" => :orange, "Time spline, 20 bumps" => :darkorange3,
                  "Time spline, 30 bumps" => :sienna4)
end

# ╔═╡ f1afb6d3-d5ce-4da5-9fb8-1e56ede6e244
x1_effects = vcat(ref_x1,
    [insertcols(effects(Dict(:x1 => x1_grid, :x2 => [0.5]), f.value)[:, [:time, :x1, :yhat]],
                :model => name) for (name, f) in time_fits]...)

# ╔═╡ 18ffde50-23b6-4dba-8718-fbbe8cd3ad22
x2_effects = vcat(ref_x2,
    [insertcols(effects(Dict(:x2 => collect(range(0, 1; length=11)), :x1 => [0.0]), f.value)[:, [:time, :x2, :yhat]],
                :model => name) for (name, f) in time_fits]...)

# ╔═╡ c1e08d48-5b5c-417c-83be-7190481439ed
md"""
## 4. Effect of x₁ against the truth

21 values of x₁ from −2 to 2, with x₂ held at 0.5. The lines should spread apart only around the P300, as in the truth panel.
"""

# ╔═╡ 9cc74678-8f3b-44fc-b5c3-04df99cfb4d8
let
    shown = ["Truth", "One λ", "Smooth λ curve", "Time spline, 10 bumps", "Time spline, 20 bumps", "Time spline, 30 bumps"]
    both = vcat(insertcols(truth, :model => "Truth"), x1_effects; cols=:union)
    both = both[in(shown).(both.model), :]
    plot_erp!(Figure(size=(1500, 380)), both;
        mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(shown)))
end

# ╔═╡ d304608a-a6b6-42a4-8966-8e09a2bbb271
md"""
## 5. Effect of x₂

11 values of x₂ from 0 to 1, with x₁ held at 0. The truth is one line, so **every visible spread is an error**.
"""

# ╔═╡ 0629cb29-c225-4f82-9a18-c81b4f03e7a7
let
    shown = ["One λ", "Smooth λ curve", "Time spline, 10 bumps", "Time spline, 20 bumps", "Time spline, 30 bumps"]
    plot_erp!(Figure(size=(1400, 380)), x2_effects[in(shown).(x2_effects.model), :];
        mapping=(; y=:yhat, color=:x2, group=:x2 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(shown)))
end

# ╔═╡ 5b3830b8-67cc-428c-8cc8-6c4ab0d9deee
md"""
## 6. Final comparison

Error of the x₁ effect to the truth over time (root-mean-square over the 21 x₁ values, µV). Lower is better. Stick-function models are dashed.
"""

# ╔═╡ 2a027a64-c999-440c-a690-ccfc8bd4667f
let
    fig = Figure(size=(1000, 400))
    ax = Axis(fig[1, 1]; xlabel="time (s)", ylabel="x₁ error to truth (µV)")
    vspan!(ax, p300_window...; color=(:orange, 0.15))
    for name in model_names
        e = x1_effects[x1_effects.model .== name, :]
        err = combine(groupby(e, :time),
                      [:time, :x1, :yhat] => ((t, x, y) -> sqrt(sum(abs2, y .- true_effect.(t, x)) / length(y))) => :rmse)
        lines!(ax, err.time, err.rmse; color=colors[name], linewidth=2, label=name,
               linestyle=startswith(name, "Time") ? :solid : :dash)
    end
    Legend(fig[1, 2], ax)
    fig
end

# ╔═╡ 81d96f2d-f391-4e83-83bd-25512ddc71a6
scores = let
    function x1_error(name, window)
        e = x1_effects[x1_effects.model .== name, :]
        keep = window[1] .<= e.time .<= window[2]
        return round(sqrt(sum(abs2, e.yhat[keep] .- true_effect.(e.time[keep], e.x1[keep])) / count(keep)); digits=2)
    end
    function x2_spread(name)
        e = x2_effects[x2_effects.model .== name, :]
        return round(maximum(g -> maximum(g.yhat) - minimum(g.yhat), groupby(e, :time)); digits=2)
    end
    lambda(f, x) = only(filter(r -> r.predictor == x, smoothing_parameters(f.value)).lambda)
    DataFrame(
        model = model_names,
        x1_error_all = [x1_error(n, (-0.1, 0.5)) for n in model_names],
        x1_error_baseline = [x1_error(n, (-0.1, -0.01)) for n in model_names],
        x1_error_P300 = [x1_error(n, p300_window) for n in model_names],
        x2_spread = [x2_spread(n) for n in model_names],
        columns_per_spline = [fill(19 * 61, 3); [19 * nb for nb in (10, 20, 30)]],
        lambda_x1 = [round(only(ref_lambdas.lambda[(ref_lambdas.model .== "One λ") .& (ref_lambdas.predictor .== "x1")]); sigdigits=3);
                     fill(missing, 2); [round(lambda(f, "x1"); sigdigits=3) for (_, f) in time_fits]],
        seconds = [round.(ref_fits.seconds; digits=1); [round(f.time; digits=1) for (_, f) in time_fits]],
    )
end

# ╔═╡ 05203dd1-1702-4f0d-bdff-8cdbce617595
md"""
## Result

| | One λ | Smooth λ curve | One λ per lag | Time spline 10 | Time spline 20 | Time spline 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| x₁ error, whole window (µV) | $(scores.x1_error_all[1]) | $(scores.x1_error_all[2]) | $(scores.x1_error_all[3]) | $(scores.x1_error_all[4]) | $(scores.x1_error_all[5]) | $(scores.x1_error_all[6]) |
| x₁ error, baseline (µV) | $(scores.x1_error_baseline[1]) | $(scores.x1_error_baseline[2]) | $(scores.x1_error_baseline[3]) | $(scores.x1_error_baseline[4]) | $(scores.x1_error_baseline[5]) | $(scores.x1_error_baseline[6]) |
| x₁ error, P300 band (µV) | $(scores.x1_error_P300[1]) | $(scores.x1_error_P300[2]) | $(scores.x1_error_P300[3]) | $(scores.x1_error_P300[4]) | $(scores.x1_error_P300[5]) | $(scores.x1_error_P300[6]) |
| x₂ spread (µV) | $(scores.x2_spread[1]) | $(scores.x2_spread[2]) | $(scores.x2_spread[3]) | $(scores.x2_spread[4]) | $(scores.x2_spread[5]) | $(scores.x2_spread[6]) |
| Columns per spline | $(scores.columns_per_spline[1]) | $(scores.columns_per_spline[2]) | $(scores.columns_per_spline[3]) | $(scores.columns_per_spline[4]) | $(scores.columns_per_spline[5]) | $(scores.columns_per_spline[6]) |
| λ of x₁ | $(scores.lambda_x1[1]) | per lag | per lag | $(scores.lambda_x1[4]) | $(scores.lambda_x1[5]) | $(scores.lambda_x1[6]) |
| Fit time (s) | $(scores.seconds[1]) | $(scores.seconds[2]) | $(scores.seconds[3]) | $(scores.seconds[4]) | $(scores.seconds[5]) | $(scores.seconds[6]) |

Fit times of the stick-function models come from `save_reference_results.jl`; the first time-spline fit includes compilation.

**30 bumps is the best model so far.** It has the lowest x₁ error over the whole window, at the P300 and (tied) in the baseline, and the smallest x₂ spread, with half the columns of the stick functions.

**Too few bumps hurt.** 10 and 20 bumps cannot follow the sharp P100 and N170, so the ERP itself is misfitted. REML then picks a much smaller λ (455 and 1530 instead of about 1.6e5), the x₁ splines become wiggly, and the lines lose their order (visible in section 4). With 10 bumps the error is about 3 times that of the stick functions.

**So the number of bumps matters more than the λ setting.** The next things to try: more bumps (40, 50) to see where the error stops falling, and the λ spline on top of 30 bumps.
"""

# ╔═╡ Cell order:
# ╠═7bb2a462-f1e9-4d21-95ad-af12f1265b12
# ╠═f362c7c0-2c25-4eec-abfe-ffd6a200cf46
# ╟─b4732842-11b1-4fa2-aecc-5c411b77fcbb
# ╟─74ff4ea0-f37e-400d-b1f0-c9196d131763
# ╠═379c5a9a-d871-4b51-a16a-dc57e19b3a42
# ╠═6d95022d-d26c-4054-87c0-c2916eefa957
# ╠═f47f6e53-b7d5-4152-b29d-74a8e5fa86ef
# ╟─237b38f6-c0b5-496e-976c-03fc52ee3cfa
# ╠═f212590f-acf7-40f6-b383-60fed0ea9367
# ╟─0e9b7a8c-31ca-4887-8a57-63b0fa24fc9c
# ╠═c504db35-573c-4171-aae4-4a1bfdd49b61
# ╠═2ca99702-4186-49b0-94c9-c94e798b836b
# ╠═f1afb6d3-d5ce-4da5-9fb8-1e56ede6e244
# ╠═18ffde50-23b6-4dba-8718-fbbe8cd3ad22
# ╟─c1e08d48-5b5c-417c-83be-7190481439ed
# ╠═9cc74678-8f3b-44fc-b5c3-04df99cfb4d8
# ╟─d304608a-a6b6-42a4-8966-8e09a2bbb271
# ╠═0629cb29-c225-4f82-9a18-c81b4f03e7a7
# ╟─5b3830b8-67cc-428c-8cc8-6c4ab0d9deee
# ╠═2a027a64-c999-440c-a690-ccfc8bd4667f
# ╠═81d96f2d-f391-4e83-83bd-25512ddc71a6
# ╟─05203dd1-1702-4f0d-bdff-8cdbce617595
