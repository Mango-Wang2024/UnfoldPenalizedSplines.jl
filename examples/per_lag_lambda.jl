### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ba6a5f34-3297-4d5a-ba08-14b3380885ab
begin
    using Pkg
    Pkg.activate(mktempdir())
    Pkg.add([
        Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/Unfold.jl.git"),
        Pkg.PackageSpec(url="https://github.com/unfoldtoolbox/UnfoldSim.jl",
                        rev="994f253c2fa0d918357c94180b206732e0b7b2ae"),
        Pkg.PackageSpec(name="CairoMakie"),
        Pkg.PackageSpec(name="UnfoldMakie"),
        Pkg.PackageSpec(name="DataFrames"),
    ])
    # The package from this folder's repository (branch per-lag-lambda).
    Pkg.develop(path=dirname(@__DIR__))
end

# ╔═╡ 38bc4928-1f0e-44c1-a119-7d9843197f30
using Unfold, UnfoldSim, UnfoldPenalizedSplines, CairoMakie, UnfoldMakie, DataFrames

# ╔═╡ 1cc7c801-e5e1-4037-9ade-32d6976502a2
md"""
# One λ per lag: does free smoothing over time help?

In a continuous model every spline column is copied once per lag (61 lags from −100 to +500 ms). Three ways to set the smoothing strength λ over these lags:

- **One λ** (`pspl(x, 20)`): one λ for the whole window.
- **Smooth λ curve** (`pspl(x, 20, 5)`): λ follows a smooth curve over the lags, built from 5 B-splines over time.
- **One λ per lag** (`pspl(x, 20, -1)`): every lag gets its own λ, with no link between neighbouring lags (61 λ per spline).

**Question:** on the tutorial's data (pink noise), which one gets closest to the truth? x₁ changes the P300 only; x₂ has no effect at all.
"""

# ╔═╡ 4d0637c9-db93-4bb1-9d6c-6d483706fa79
md"""
## 1. Simulate the EEG

Exactly the tutorial's simulation: 40 values of x₁ × 25 repetitions at 100 Hz, pink noise at level 8.
"""

# ╔═╡ a3176055-9b2e-44c1-9e9d-66f2fb36f265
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

# ╔═╡ d3a952f8-ce8f-4d7f-b40d-9af62de5811d
begin
    data, evts = UnfoldSim.predef_eeg(
        UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3];
        noiselevel=8,
    )
    evts.x1 = evts.continuous
    evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
end

# ╔═╡ a14260c3-b7df-41da-9a23-4e939769714e
md"""
## 2. Fit the three models

The formulas differ only in the third argument of `pspl`. The per-lag fit has 122 λ to estimate (61 per spline), so it takes about 2 minutes.
"""

# ╔═╡ 88e5421f-c9bc-4d13-853e-c98fcdd43740
basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)

# ╔═╡ 04c0e0e3-7671-4240-8fba-ad0312d1bca9
fits = [
    "One λ" => @timed(fit(UnfoldModel,
        @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), evts, data, basis)),
    "Smooth λ curve" => @timed(fit(UnfoldModel,
        @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)), evts, data, basis)),
    "One λ per lag" => @timed(fit(UnfoldModel,
        @formula(0 ~ 1 + pspl(x1, 20, -1) + pspl(x2, 20, -1)), evts, data, basis)),
]

# ╔═╡ a59960b2-02ca-4e8f-a588-96a0a7c083c6
begin
    shape(b, t) = t < 0 || round(Int, 100t) + 1 > length(b) ? 0.0 : b[round(Int, 100t) + 1]
    times = range(-0.1, 0.5; step=0.01)
    p300_window = extrema(filter(t -> shape(p3[1], t) > 0.05maximum(p3[1]), times))
    x1_grid = collect(range(-2, 2; length=21))
    # Averaged over both conditions; x2 does not appear (true effect zero).
    true_effect(t, x) = 5shape(p1[1], t) + 6.5shape(n1[1], t) +
                        (5 + x + 0.2x^2) * shape(p3[1], t)
    truth = DataFrame([(time=t, x1=x, yhat=true_effect(t, x)) for x in x1_grid for t in times])
    colors = Dict("One λ" => :steelblue, "Smooth λ curve" => :black, "One λ per lag" => :crimson)
end

# ╔═╡ 375ea78e-fe0d-4d9c-a002-b9e325e70799
md"""
## 3. λ over time

Large λ: the spline is pressed towards a straight line in x at that lag. Small λ: it may bend. The orange band is the true P300.
"""

# ╔═╡ d3fbeefc-610e-49d3-9215-628f45418647
let
    fig = Figure(size=(950, 360))
    for (i, x) in enumerate(["x1", "x2"])
        ax = Axis(fig[1, i]; title=x == "x1" ? "x₁ (effect on the P300)" : "x₂ (no effect)",
                  xlabel="time (s)", ylabel="λ", yscale=log10)
        vspan!(ax, p300_window...; color=(:orange, 0.15))
        for (name, f) in fits
            sp = smoothing_parameters(f.value)
            sp = sp[sp.predictor .== x, :]
            if ismissing(sp.time[1])
                hlines!(ax, sp.lambda; color=colors[name], linestyle=:dash, linewidth=2, label=name)
            else
                lines!(ax, sp.time, sp.lambda; color=colors[name], linewidth=2, label=name)
            end
        end
        i == 2 && Legend(fig[1, 3], ax)
    end
    fig
end

# ╔═╡ 9ff4cd2d-b271-490b-a693-49b2dabcc04a
md"""
## 4. Effect of x₁ against the truth

21 values of x₁ from −2 to 2, with x₂ held at 0.5. The lines should spread apart only around the P300, as in the truth panel.
"""

# ╔═╡ 6ec0ebd6-7085-4a49-bb6c-fdcb66290f8d
x1_effects = vcat(
    [insertcols(effects(Dict(:x1 => x1_grid, :x2 => [0.5]), f.value), :model => name)
     for (name, f) in fits]...)

# ╔═╡ 9495afab-f20d-4083-8c5b-e9b21f01801e
let
    order = ["Truth"; first.(fits)]
    both = vcat(insertcols(truth, :model => "Truth"), x1_effects; cols=:union)
    plot_erp!(Figure(size=(1300, 380)), both;
        mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(order)))
end

# ╔═╡ cdfdf238-ac15-4ef2-aa7e-d3e5adcabb0b
md"""
## 5. Effect of x₂

11 values of x₂ from 0 to 1, with x₁ held at 0. The truth is one line, so **every visible spread is an error**.
"""

# ╔═╡ 09705dab-31d8-4e1b-970b-c9152c642c8d
x2_effects = vcat(
    [insertcols(effects(Dict(:x2 => collect(range(0, 1; length=11)), :x1 => [0.0]), f.value),
                :model => name)
     for (name, f) in fits]...)

# ╔═╡ 31de7ccc-ce2b-4bea-994d-26054018e22b
plot_erp!(Figure(size=(1100, 380)), x2_effects;
    mapping=(; y=:yhat, color=:x2, group=:x2 => nonnumeric,
              col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(first.(fits))))

# ╔═╡ f71f9bec-ccb9-4fcf-a7a5-35c7d68e05bc
md"""
## 6. Final comparison

Error of the x₁ effect to the truth over time (root-mean-square over the 21 x₁ values, µV). Lower is better.
"""

# ╔═╡ 4b4bec4d-f18f-4e2d-b79d-3ca7819e4000
let
    fig = Figure(size=(950, 380))
    ax = Axis(fig[1, 1]; xlabel="time (s)", ylabel="x₁ error to truth (µV)")
    vspan!(ax, p300_window...; color=(:orange, 0.15))
    for name in first.(fits)
        e = x1_effects[x1_effects.model .== name, :]
        err = combine(groupby(e, :time),
                      [:time, :x1, :yhat] => ((t, x, y) -> sqrt(sum(abs2, y .- true_effect.(t, x)) / length(y))) => :rmse)
        lines!(ax, err.time, err.rmse; color=colors[name], linewidth=2, label=name)
    end
    Legend(fig[1, 2], ax)
    fig
end

# ╔═╡ 6b2b1255-a98a-4aec-9aa0-2d1cd8b1532d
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
    info(f) = only(Unfold.modelfit(f.value).info.fits)
    DataFrame(
        model = first.(fits),
        x1_error_all = [x1_error(n, (-0.1, 0.5)) for n in first.(fits)],
        x1_error_baseline = [x1_error(n, (-0.1, -0.01)) for n in first.(fits)],
        x1_error_P300 = [x1_error(n, p300_window) for n in first.(fits)],
        x2_spread = [x2_spread(n) for n in first.(fits)],
        reml_criterion = [round(info(f).objective; digits=1) for (_, f) in fits],
        seconds = [round(f.time; digits=1) for (_, f) in fits],
        evaluations = [info(f).evaluations for (_, f) in fits],
    )
end

# ╔═╡ 89736cbb-6ce4-4835-8bb1-5304b96d6f0e
md"""
## Result

| | One λ | Smooth λ curve | One λ per lag |
| --- | ---: | ---: | ---: |
| x₁ error, whole window (µV) | $(scores.x1_error_all[1]) | $(scores.x1_error_all[2]) | $(scores.x1_error_all[3]) |
| x₁ error, baseline (µV) | $(scores.x1_error_baseline[1]) | $(scores.x1_error_baseline[2]) | $(scores.x1_error_baseline[3]) |
| x₁ error, P300 band (µV) | $(scores.x1_error_P300[1]) | $(scores.x1_error_P300[2]) | $(scores.x1_error_P300[3]) |
| x₂ spread (µV) | $(scores.x2_spread[1]) | $(scores.x2_spread[2]) | $(scores.x2_spread[3]) |
| REML criterion | $(scores.reml_criterion[1]) | $(scores.reml_criterion[2]) | $(scores.reml_criterion[3]) |
| Fit time (s) | $(scores.seconds[1]) | $(scores.seconds[2]) | $(scores.seconds[3]) |

**One λ per lag ends up almost exactly where the smooth λ curve does.** Its λ jumps from lag to lag (up to 10⁹ at some baseline lags), but around the P300 it is low, like the smooth curve, so the P300 error drops from 0.55 to 0.50 µV, and the whole-window error stays at 0.44 µV.

**Freedom does not buy accuracy here.** 61 λ per spline fit the data a little better (lower REML criterion), but the effects do not get closer to the truth, and the fit is several times slower than the smooth curve. The smooth λ curve gets the same result with 5 parameters per spline.
"""

# ╔═╡ Cell order:
# ╟─1cc7c801-e5e1-4037-9ade-32d6976502a2
# ╠═ba6a5f34-3297-4d5a-ba08-14b3380885ab
# ╠═38bc4928-1f0e-44c1-a119-7d9843197f30
# ╟─4d0637c9-db93-4bb1-9d6c-6d483706fa79
# ╠═a3176055-9b2e-44c1-9e9d-66f2fb36f265
# ╠═d3a952f8-ce8f-4d7f-b40d-9af62de5811d
# ╟─a14260c3-b7df-41da-9a23-4e939769714e
# ╠═88e5421f-c9bc-4d13-853e-c98fcdd43740
# ╠═04c0e0e3-7671-4240-8fba-ad0312d1bca9
# ╠═a59960b2-02ca-4e8f-a588-96a0a7c083c6
# ╟─375ea78e-fe0d-4d9c-a002-b9e325e70799
# ╠═d3fbeefc-610e-49d3-9215-628f45418647
# ╟─9ff4cd2d-b271-490b-a693-49b2dabcc04a
# ╠═6ec0ebd6-7085-4a49-bb6c-fdcb66290f8d
# ╠═9495afab-f20d-4083-8c5b-e9b21f01801e
# ╟─cdfdf238-ac15-4ef2-aa7e-d3e5adcabb0b
# ╠═09705dab-31d8-4e1b-970b-c9152c642c8d
# ╠═31de7ccc-ce2b-4bea-994d-26054018e22b
# ╟─f71f9bec-ccb9-4fcf-a7a5-35c7d68e05bc
# ╠═4b4bec4d-f18f-4e2d-b79d-3ca7819e4000
# ╠═6b2b1255-a98a-4aec-9aa0-2d1cd8b1532d
# ╟─89736cbb-6ce4-4835-8bb1-5304b96d6f0e
