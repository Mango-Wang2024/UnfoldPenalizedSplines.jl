### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 739273ce-944e-44f8-8b9d-1536cb7f173d
begin
    using Pkg
    Pkg.activate(mktempdir())
    Pkg.add(["CSV", "DataFrames", "CairoMakie", "UnfoldMakie"])
end

# ╔═╡ e45cbb46-b179-4904-bedb-e430f359bcde
using CSV, DataFrames, CairoMakie, UnfoldMakie

# ╔═╡ 7f22a2e8-b9a0-4e0e-b6e5-577c59b1aff6
md"""
# The one-λ problem

In a continuous model one λ is shared by all lags. A long baseline without any effect pushes that λ up, so the P300, where x₁ does act, gets oversmoothed. This notebook tests three answers to that problem on EEG simulated so that the problem should be visible:

- **One λ** (`pspl(x, 20)`, stick functions): the problem itself.
- **λ spline** (`pspl(x, 20, 5)`, stick functions): λ changes smoothly over the lags.
- **30 / 50 spline basis functions** (`pspl(x, 20)` with Unfold's `splinebasis`): one λ, but the response is smooth over time. 50 keeps the tutorial's spacing (one function per 20 ms) on this 1 s window.
- **λ spline + 30 spline basis functions** (`pspl(x, 20, 5)` with `splinebasis`): both fixes together.
- **One λ per lag** (`pspl(x, 20, -1)`), only for white noise with 10 repeats, as a check on the λ spline.

**Simulation** (all in `fit_scenarios.jl`, which fits every model once and saves the results read here):

- P300 amplitude depends on x₁ as an S-shape: 5 + 1.5x + 0.2x² − 0.08x³, with x₁ from −5 to 5 (UnfoldSim's polynomial terms).
- Window −0.5 to 0.5 s: half of the lags are baseline.
- Four scenarios: white or pink noise (level 8) × 25 or 10 repeats of the 80 conditions.
- x₂ is random and has no effect.
"""

# ╔═╡ b65d8627-9cfd-4626-941c-7a31a9001f47
begin
    results = joinpath(@__DIR__, "results")
    read(name) = CSV.read(joinpath(results, name), DataFrame)
    # Every run of fit_scenarios.jl (main, per_lag, combined, ...) saved its own files; read them all.
    runs = [m[1] for m in match.(Ref(r"^fits_(.+)\.csv$"), readdir(results)) if !isnothing(m)]
    all_runs(name) = vcat([read("$(name)_$(r).csv") for r in sort(runs; by=r -> r != "main")]...; cols=:union)
    x1_effects, x2_effects, lambdas, fits = all_runs("x1_effects"), all_runs("x2_effects"), all_runs("lambdas"), all_runs("fits")
    truth = read("truth.csv")
    # Same time grid everywhere (avoids float noise when joining on time).
    for d in (x1_effects, x2_effects, truth)
        d.time = round.(d.time; digits=3)
    end
    scenarios = ["white_25", "white_10", "pink_25", "pink_10"]
    titles = Dict("white_25" => "white noise, 25 repeats", "white_10" => "white noise, 10 repeats",
                  "pink_25" => "pink noise, 25 repeats", "pink_10" => "pink noise, 10 repeats")
    models = unique(fits.model)
    colors = Dict("One λ" => :steelblue, "λ spline" => :black, "One λ per lag" => :crimson,
                  "30 spline basis functions" => :orange, "50 spline basis functions" => :sienna4,
                  "λ spline + 30 spline basis functions" => :purple)
    # Where x1 acts: the truth for x1 = 5 and x1 = -5 differ by more than 5 % of the largest difference.
    p300_window = let
        d = combine(groupby(truth, :time), :yhat => (y -> maximum(y) - minimum(y)) => :spread)
        extrema(d.time[d.spread .> 0.05maximum(d.spread)])
    end
end

# ╔═╡ 64ccb25c-31d7-4776-8e63-912758e48938
md"""
## 1. Effect of x₁ over time

21 values of x₁ from −5 to 5, with x₂ held at 0.5. The lines should spread apart only around the P300, in the order of the truth panel.
"""

# ╔═╡ a309929a-8a34-4ab6-b8db-57e2d0b9785a
erp_plot(scenario) = let
    # Only the models fitted for this scenario (one λ per lag exists for white noise, 10 repeats only).
    shown = ["Truth"; filter(in(unique(x1_effects.model[x1_effects.scenario .== scenario])), models)]
    e = x1_effects[(x1_effects.scenario .== scenario) .& in(shown).(x1_effects.model), [:time, :x1, :yhat, :model]]
    d = vcat(insertcols(truth, :model => "Truth"), e)
    fig = Figure(size=(320 * length(shown), 380))
    plot_erp!(fig, d; mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                                col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(shown)))
    fig
end

# ╔═╡ e5141647-bdfd-4a42-9fe2-ba0221bef3a4
md"### White noise, 25 repeats"

# ╔═╡ ebbd5560-945f-4ca3-82ec-2a6bdcef69e7
erp_plot("white_25")

# ╔═╡ 91d0dff7-bbc4-4911-ba7f-e440b43d752e
md"### White noise, 10 repeats"

# ╔═╡ f035b97b-bb6c-4175-9cad-cd44532594e3
erp_plot("white_10")

# ╔═╡ 5dcf45a0-0c36-48a5-997a-95b8eed756a2
md"### Pink noise, 25 repeats"

# ╔═╡ aebd2a09-482d-4aaf-9792-b8496e34b8e1
erp_plot("pink_25")

# ╔═╡ a22a1107-9d2b-4543-b2dd-93ab8f3afe17
md"### Pink noise, 10 repeats"

# ╔═╡ 092f68e1-5ea9-48e1-bd72-85582205fba0
erp_plot("pink_10")

# ╔═╡ bda184be-a812-447a-8c5f-a1203059ec52
md"""
## 2. The spline in x₁ at the P300 peak

Effect of x₁ at 0.3 s against x₁, with the truth in grey. Oversmoothing shows as a flattened S.
"""

# ╔═╡ b2f7fe12-736c-4334-8385-0af3b6c22326
let
    fig = Figure(size=(1100, 800))
    t0 = 0.3
    for (i, s) in enumerate(scenarios)
        ax = Axis(fig[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title=titles[s], xlabel="x₁", ylabel="effect at 0.3 s (µV)")
        tr = truth[isapprox.(truth.time, t0), :]
        lines!(ax, tr.x1, tr.yhat; color=(:grey, 0.6), linewidth=6, label="Truth")
        for m in models
            e = x1_effects[(x1_effects.scenario .== s) .& (x1_effects.model .== m) .& isapprox.(x1_effects.time, t0), :]
            lines!(ax, e.x1, e.yhat; color=colors[m], linewidth=2, label=m)
        end
        i == 2 && axislegend(ax; position=:lt, framevisible=false)
    end
    fig
end

# ╔═╡ f03180b0-f286-4641-a22d-25c61145b28d
md"""
## 3. λ of x₁ over time

One λ is a dashed line (one value for the whole window). The λ spline gives one value per lag. The orange band is where x₁ acts.
"""

# ╔═╡ 4bf0012e-cada-4a56-9ef1-c110e7981772
let
    fig = Figure(size=(1100, 700))
    for (i, s) in enumerate(scenarios)
        ax = Axis(fig[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title=titles[s], xlabel="time (s)", ylabel="λ of x₁", yscale=log10)
        vspan!(ax, p300_window...; color=(:orange, 0.15))
        for m in models
            l = lambdas[(lambdas.scenario .== s) .& (lambdas.model .== m) .& (lambdas.predictor .== "x1"), :]
            nrow(l) == 0 && continue
            if ismissing(l.time[1])
                hlines!(ax, l.lambda; color=colors[m], linestyle=:dash, linewidth=2, label=m)
            else
                lines!(ax, l.time, l.lambda; color=colors[m], linewidth=2, label=m)
            end
        end
        i == 2 && axislegend(ax; position=:rt, framevisible=false)
    end
    fig
end

# ╔═╡ 5a63275b-93ff-4c72-9a31-edd9766896d7
md"""
## 4. Error to the truth over time

Root-mean-square over the 21 x₁ values (µV). Lower is better.
"""

# ╔═╡ 687c3696-f7dd-4471-a8dd-2e58b0ec788a
rmse(t, x, y) = sqrt(sum(abs2, y .- t) / length(y))

# ╔═╡ 08f11d55-b2f1-4d21-baaa-5752bb14c559
x1_errors = let
    j = innerjoin(x1_effects, rename(truth, :yhat => :truth); on=[:time, :x1])
    combine(groupby(j, [:scenario, :model, :time]), [:truth, :x1, :yhat] => rmse => :rmse)
end

# ╔═╡ a9746653-084d-4070-a908-2a839e3b0f28
let
    fig = Figure(size=(1200, 700))
    for (i, s) in enumerate(scenarios)
        ax = Axis(fig[(i - 1) ÷ 2 + 1, (i - 1) % 2 + 1]; title=titles[s], xlabel="time (s)", ylabel="x₁ error (µV)")
        vspan!(ax, p300_window...; color=(:orange, 0.15))
        for m in models
            e = x1_errors[(x1_errors.scenario .== s) .& (x1_errors.model .== m), :]
            nrow(e) == 0 && continue
            lines!(ax, e.time, e.rmse; color=colors[m], linewidth=2, label=m)
        end
        i == 2 && axislegend(ax; position=:lt, framevisible=false)
    end
    fig
end

# ╔═╡ a5c1a34c-c30a-49cf-a288-579f70ac9d41
md"""
## 5. Scores
"""

# ╔═╡ 900fe891-5ae1-4b49-a7e1-f693682a59a3
scores = let
    j = innerjoin(x1_effects, rename(truth, :yhat => :truth); on=[:time, :x1])
    err(d, lo, hi) = (k = lo .<= d.time .<= hi; round(rmse(d.truth[k], d.x1[k], d.yhat[k]); digits=2))
    rows = []
    for g in groupby(j, [:scenario, :model])
        s, m = g.scenario[1], g.model[1]
        x2 = x2_effects[(x2_effects.scenario .== s) .& (x2_effects.model .== m), :]
        f = only(eachrow(fits[(fits.scenario .== s) .& (fits.model .== m), :]))
        push!(rows, (scenario=s, model=m, x1_error_all=err(g, -0.5, 0.5),
                     x1_error_baseline=err(g, -0.5, -0.01), x1_error_P300=err(g, p300_window...),
                     x2_spread=round(maximum(d -> maximum(d.yhat) - minimum(d.yhat), groupby(x2, :time)); digits=2),
                     seconds=round(f.seconds; digits=1)))
    end
    sort(DataFrame(rows), [order(:scenario, by=s -> findfirst(==(s), scenarios)), order(:model, by=m -> findfirst(==(m), models))])
end

# ╔═╡ 57f964f1-5c10-4d21-8622-4cc25d9d97c1
md"""
## Result

Errors in µV (x₁: root-mean-square to the truth; x₂: largest spread, truth 0). Full numbers in `scores` above.

**1. The one-λ problem is real here.** In every scenario one λ flattens the S-shape at the P300 (section 2): it misses the dip near x₁ = −2 and the peak near x₁ = 3.5.

**2. The λ spline fixes part of it, in every scenario.** P300 error with white noise 0.52 → 0.46 (25 repeats) and 0.88 → 0.71 (10 repeats); with pink noise 0.80 → 0.72 and 1.09 → 0.97. Its fits take 4–10 minutes.

**3. One λ per lag is no better than the λ spline** (white noise, 10 repeats): P300 0.75 vs 0.71, whole window 0.56 vs 0.49, x₂ spread 3.89 vs 2.80, and 13 minutes to fit. Its REML criterion is the best, so the extra freedom fits the noise, not the effect. The smooth λ spline is enough.

**4. With white noise, 30 spline basis functions over time are clearly the best:** P300 error 0.26 (25 repeats) and 0.38 (10 repeats), less than half of one λ, x₂ spread smallest, and only seconds to fit. With pink noise they lose this lead (30 functions: P300 0.82 and 0.77; 50 functions: 0.67 and 0.72, best but close to the λ spline).

**5. λ spline + 30 spline basis functions works, and is fast** (4–25 s, λ read at each spline basis function). With white noise it is the best model: P300 error 0.25 (25 repeats) and 0.32 (10 repeats), whole window 0.21 and 0.28. Its λ is huge in the baseline and low at the P300, as intended. The x₂ spread is not better than with 30 spline basis functions alone (1.36 vs 0.69 with 25 repeats). With pink noise it does not help (P300 0.90 and 0.80).

**For the talk:** white noise with 10 repeats shows the problem and both fixes most clearly (sections 1 and 2).
"""

# ╔═╡ Cell order:
# ╠═739273ce-944e-44f8-8b9d-1536cb7f173d
# ╠═e45cbb46-b179-4904-bedb-e430f359bcde
# ╟─7f22a2e8-b9a0-4e0e-b6e5-577c59b1aff6
# ╠═b65d8627-9cfd-4626-941c-7a31a9001f47
# ╟─64ccb25c-31d7-4776-8e63-912758e48938
# ╠═a309929a-8a34-4ab6-b8db-57e2d0b9785a
# ╟─e5141647-bdfd-4a42-9fe2-ba0221bef3a4
# ╠═ebbd5560-945f-4ca3-82ec-2a6bdcef69e7
# ╟─91d0dff7-bbc4-4911-ba7f-e440b43d752e
# ╠═f035b97b-bb6c-4175-9cad-cd44532594e3
# ╟─5dcf45a0-0c36-48a5-997a-95b8eed756a2
# ╠═aebd2a09-482d-4aaf-9792-b8496e34b8e1
# ╟─a22a1107-9d2b-4543-b2dd-93ab8f3afe17
# ╠═092f68e1-5ea9-48e1-bd72-85582205fba0
# ╟─bda184be-a812-447a-8c5f-a1203059ec52
# ╠═b2f7fe12-736c-4334-8385-0af3b6c22326
# ╟─f03180b0-f286-4641-a22d-25c61145b28d
# ╠═4bf0012e-cada-4a56-9ef1-c110e7981772
# ╟─5a63275b-93ff-4c72-9a31-edd9766896d7
# ╠═687c3696-f7dd-4471-a8dd-2e58b0ec788a
# ╠═08f11d55-b2f1-4d21-baaa-5752bb14c559
# ╠═a9746653-084d-4070-a908-2a839e3b0f28
# ╟─a5c1a34c-c30a-49cf-a288-579f70ac9d41
# ╠═900fe891-5ae1-4b49-a7e1-f693682a59a3
# ╟─57f964f1-5c10-4d21-8622-4cc25d9d97c1
