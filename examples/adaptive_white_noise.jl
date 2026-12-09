### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ ba60ca79-76d8-41e9-9d95-bd97be6b11d4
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
    # The package from this folder's repository (branch adaptive-smoothing).
    Pkg.develop(path=dirname(@__DIR__))
end

# ╔═╡ d4214938-673f-43be-a9c5-65fb6aa52f38
using Unfold, UnfoldSim, UnfoldPenalizedSplines, CairoMakie, UnfoldMakie, DataFrames

# ╔═╡ 03c2e8ce-fd32-4e90-bcd1-7c232a20ea59
md"""
# Adaptive smoothing with white noise: one λ or a λ that changes over time

In a continuous model every spline column is copied once per lag (61 lags from −100 to +500 ms here).

- **One λ** (`pspl(x, 20)`, the default): one smoothing strength for the whole window. A long stretch without an effect, such as the baseline, pulls this λ up and can flatten the real effect.
- **Adaptive** (`pspl(x, 20, 5)`): λ follows a smooth curve over the lags, built from 5 B-splines over time whose weights REML estimates. λ can then be large where x has no effect and small where it has one.

**Question:** with white noise instead of the tutorial's pink noise, does adaptive smoothing get closer to the truth? The same comparison with pink noise is in `adaptive_pink_noise.jl`.

The simulation is known: x₁ changes the P300 only, and x₂ has no effect at all.
"""

# ╔═╡ 357fce63-0116-43da-8954-e46172fe4946
md"""
## 1. Simulate the EEG

The tutorial's simulation (40 values of x₁ × 25 repetitions at 100 Hz), but with **white noise** at level 8 instead of pink noise. x₁ has a quadratic effect on the P300; x₂ is random and has no effect.
"""

# ╔═╡ 34333080-6bb1-40b4-b6d3-c75c05f9d5c2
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

# ╔═╡ b84d01c9-b0db-416b-89e1-d238c3cdee57
begin
    data, evts = UnfoldSim.predef_eeg(
        UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3];
        noise=UnfoldSim.WhiteNoise(noiselevel=8),
    )
    evts.x1 = evts.continuous
    evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
end

# ╔═╡ 85cd1aa7-e03f-4b24-b44e-975000e6c260
md"""
## 2. Fit with one λ and with adaptive smoothing

The formulas differ only in the third argument of `pspl`: the number of B-splines over time (5). `@timed` records each fit's run time; the first fit also includes compiling the code.
"""

# ╔═╡ e2f2ecfa-db30-4eb1-9914-e2c25f1da26b
basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)

# ╔═╡ 27e5a206-ccba-4649-bb8a-343b01550e16
one_lambda = @timed fit(UnfoldModel,
    @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), evts, data, basis)

# ╔═╡ 8689719e-c346-4752-beac-91bc5b8a89c0
adaptive = @timed fit(UnfoldModel,
    @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)), evts, data, basis)

# ╔═╡ 6746e1f8-fdcb-4df3-9072-c23373d37de7
fits = ["One λ" => one_lambda, "Adaptive" => adaptive]

# ╔═╡ bc8471fe-99d2-42e7-9508-89ec1f98d51f
md"""
## 3. λ over time

Large λ: the spline is pressed towards a straight line in x at that time. Small λ: it may bend. The shaded band is where the true P300 is.
"""

# ╔═╡ 06d5a848-245c-4714-abf5-e4659138b759
begin
    # component shape at time t (zero before the event and after the component ends)
    shape(b, t) = t < 0 || round(Int, 100t) + 1 > length(b) ? 0.0 : b[round(Int, 100t) + 1]
    times = range(-0.1, 0.5; step=0.01)
    p300_window = extrema(filter(t -> shape(p3[1], t) > 0.05maximum(p3[1]), times))
end

# ╔═╡ e2f61c71-3865-42cd-b07e-8fedb6bf3667
let
    single = smoothing_parameters(one_lambda.value)
    curve = smoothing_parameters(adaptive.value)
    fig = Figure(size=(900, 350))
    for (i, x) in enumerate(["x1", "x2"])
        ax = Axis(fig[1, i]; title=x == "x1" ? "x₁ (effect on the P300)" : "x₂ (no effect)",
                  xlabel="time (s)", ylabel="λ", yscale=log10)
        vspan!(ax, p300_window...; color=(:orange, 0.15))
        c = curve[curve.predictor .== x, :]
        lines!(ax, c.time, c.lambda; color=:black, linewidth=2, label="Adaptive")
        hlines!(ax, single.lambda[single.predictor .== x]; color=:steelblue,
                linestyle=:dash, linewidth=2, label="One λ")
        i == 2 && axislegend(ax; position=:lt)
    end
    fig
end

# ╔═╡ 31d5a576-c7ed-476e-b96e-786b19ba08ea
md"""
## 4. The truth

Averaged over the two conditions, the true response at time t for a value x₁ is

true(t, x₁) = 5 · P100(t) + 6.5 · N170(t) + (5 + x₁ + 0.2 x₁²) · P300(t)

x₂ does not appear: its true effect is zero.
"""

# ╔═╡ 0c883e47-13af-45ab-8f7b-6509e8c3337d
begin
    x1_grid = collect(range(-2, 2; length=21))
    true_effect(t, x) = 5shape(p1[1], t) + 6.5shape(n1[1], t) +
                        (5 + x + 0.2x^2) * shape(p3[1], t)
    truth = DataFrame([(time=t, x1=x, yhat=true_effect(t, x)) for x in x1_grid for t in times])
end

# ╔═╡ 141638cd-1549-41c5-a737-a25039b5c4a2
md"""
## 5. Effect of x₁

21 values of x₁ from −2 to 2, with x₂ held at 0.5, as in the tutorial. The lines should spread apart only around the P300, as in the truth panel.
"""

# ╔═╡ fa071fd5-9321-43cf-bfef-8c4cc79f0a55
x1_effects = vcat(
    [insertcols(effects(Dict(:x1 => x1_grid, :x2 => [0.5]), f.value), :model => name)
     for (name, f) in fits]...)

# ╔═╡ ee71a00d-ab66-45d8-9466-96f08e26fc85
let
    order = ["Truth"; first.(fits)]
    both = vcat(insertcols(truth, :model => "Truth"), x1_effects; cols=:union)
    plot_erp!(Figure(size=(1100, 380)), both;
        mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(order)))
end

# ╔═╡ c4c69603-0466-4cff-bda7-e45f8e5a09d4
md"""
## 6. Effect of x₂

11 values of x₂ from 0 to 1, with x₁ held at 0. The truth is one line for all x₂ values, so **every visible spread is an error**.
"""

# ╔═╡ 71630bb3-bce6-4143-a6f8-2588370e296c
x2_effects = vcat(
    [insertcols(effects(Dict(:x2 => collect(range(0, 1; length=11)), :x1 => [0.0]), f.value),
                :model => name)
     for (name, f) in fits]...)

# ╔═╡ ec29c62e-9d85-4e08-98ea-a8bad4923f6d
plot_erp!(Figure(size=(800, 380)), x2_effects;
    mapping=(; y=:yhat, color=:x2, group=:x2 => nonnumeric,
              col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(first.(fits))))

# ╔═╡ 5e6f7a8b-9c0d-4e1f-8a2b-3c4d5e6f7a81
md"""
## 7. In numbers

- **x₁ error**: root-mean-square difference to the truth (µV), over the whole window, the baseline (< 0 s) and the P300 band.
- **x₂ spread**: the largest gap between the x₂ lines at any time point (µV); the truth is 0.
- **REML criterion** (−2 log restricted likelihood): lower fits the data better. Adaptive starts from the one-λ solution, so it can only go down.
- **seconds** and **evaluations** (how often REML evaluated its criterion; adaptive includes the one-λ fit it starts from).
"""

# ╔═╡ 6f7a8b9c-0d1e-4f2a-9b3c-4d5e6f7a8b92
scores = let
    function x1_error(name, window)
        e = sort(x1_effects[x1_effects.model .== name, :], [:x1, :time])
        t = sort(truth, [:x1, :time])
        keep = window[1] .<= t.time .<= window[2]
        return round(sqrt(sum(abs2, e.yhat[keep] .- t.yhat[keep]) / count(keep)); digits=2)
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

# ╔═╡ 7a8b9c0d-1e2f-4a3b-8c4d-5e6f7a8b9ca3
md"""
## Result: tutorial window

| | One λ | Adaptive |
| --- | ---: | ---: |
| x₁ error, whole window (µV) | $(scores.x1_error_all[1]) | $(scores.x1_error_all[2]) |
| x₁ error, baseline (µV) | $(scores.x1_error_baseline[1]) | $(scores.x1_error_baseline[2]) |
| x₁ error, P300 band (µV) | $(scores.x1_error_P300[1]) | $(scores.x1_error_P300[2]) |
| x₂ spread (µV) | $(scores.x2_spread[1]) | $(scores.x2_spread[2]) |
| REML criterion | $(scores.reml_criterion[1]) | $(scores.reml_criterion[2]) |
| Fit time (s) | $(scores.seconds[1]) | $(scores.seconds[2]) |

**The λ curve is much cleaner than with pink noise.** For x₁, λ is about 10¹¹ in the baseline and lowest (about 5 × 10⁴) around 0.3 s, at the P300. x₂'s λ stays above 10¹⁰ in most of the window.

**The baseline improves clearly.** The x₁ error before the event drops from 0.28 to 0.17 µV: in the plot, the adaptive lines lie on top of each other there. Over the whole window the error drops from 0.32 to 0.29 µV.

**The P300 gets a little worse** (0.33 → 0.38 µV). There adaptive λ is about 3 times smaller than the single λ, so the spline follows more of the noise. The true P300 effect is a gentle quadratic, which a larger λ would describe well enough.

**Cost:** about 4 times slower than one λ (see the table).
"""

# ╔═╡ 143fa7d6-07ad-402b-8dc7-e7108e48d8f9
md"""
## 8. A longer baseline

A long stretch without an effect should pull the single λ up and flatten the P300 ("baseline dilution"). Adaptive smoothing should not care.

Same data, same formulas, but the window now starts at −500 ms: 50 of the 101 lags are before the event (before: 10 of 61). The fits take longer, because there are more columns.
"""

# ╔═╡ 0cb8ad74-00c0-40af-896c-2db6e83eeb13
long_basis = firbasis(τ=(-0.5, 0.5), sfreq=100; interpolate=false)

# ╔═╡ e97acf1b-0810-4572-8a44-b6fa11d9b31a
long_one_lambda = @timed fit(UnfoldModel,
    @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20)), evts, data, long_basis)

# ╔═╡ c1a27f50-61bf-42d5-81bf-07922fe01da8
long_adaptive = @timed fit(UnfoldModel,
    @formula(0 ~ 1 + pspl(x1, 20, 5) + pspl(x2, 20, 5)), evts, data, long_basis)

# ╔═╡ 0b5ffcac-3866-407c-b95b-e4dc7554d2a2
md"""
λ of x₁ over time, for both windows. Dashed: the tutorial window (−100 to 500 ms); solid: the long window.
"""

# ╔═╡ cf2cf526-1a29-4ab4-bf97-750f97c354c2
let
    fig = Figure(size=(800, 380))
    ax = Axis(fig[1, 1]; title="λ of x₁", xlabel="time (s)", ylabel="λ", yscale=log10)
    vspan!(ax, p300_window...; color=(:orange, 0.15))
    for (f, style, window) in [(one_lambda, :dash, "−100 ms"), (long_one_lambda, :solid, "−500 ms")]
        sp = smoothing_parameters(f.value)
        hlines!(ax, sp.lambda[sp.predictor .== "x1"]; color=:steelblue, linestyle=style,
                linewidth=2, label="One λ, window from $window")
    end
    for (f, style, window) in [(adaptive, :dash, "−100 ms"), (long_adaptive, :solid, "−500 ms")]
        sp = smoothing_parameters(f.value)
        c = sp[sp.predictor .== "x1", :]
        lines!(ax, c.time, c.lambda; color=:black, linestyle=style, linewidth=2,
               label="Adaptive, window from $window")
    end
    Legend(fig[1, 2], ax)
    fig
end

# ╔═╡ 2d4e6f80-91a2-4b3c-8d5e-6f708192a3b4
md"""
Effect of x₁ with the long window: 21 values of x₁ from −2 to 2, with x₂ held at 0.5, as in section 5. The truth is zero before the event.
"""

# ╔═╡ 3e5f7091-a2b3-4c4d-9e6f-708192a3b4c5
let
    long_times = range(-0.5, 0.5; step=0.01)
    long_truth = DataFrame([(time=t, x1=x, yhat=true_effect(t, x), model="Truth")
                            for x in x1_grid for t in long_times])
    fitted = [insertcols(effects(Dict(:x1 => x1_grid, :x2 => [0.5]), f.value), :model => name)
              for (name, f) in ["One λ" => long_one_lambda, "Adaptive" => long_adaptive]]
    both = vcat(long_truth, fitted...; cols=:union)
    plot_erp!(Figure(size=(1100, 380)), both;
        mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(["Truth", "One λ", "Adaptive"])))
end

# ╔═╡ 4912ff7f-105b-41d3-a8a8-8d59874f8c73
md"""
Root-mean-square error of the x₁ effect to the truth (µV), in the P300 band and over the tutorial's window (−100 to 500 ms), so that both windows are scored on the same time points. `λ at 0.3 s` is the smoothing strength of x₁ at the P300 peak.
"""

# ╔═╡ fb6537ee-9019-46aa-9393-ee2047dcd294
long_scores = let
    function x1_error(model, window)
        e = effects(Dict(:x1 => x1_grid, :x2 => [0.5]), model)
        keep = window[1] .<= e.time .<= window[2]
        error = e.yhat[keep] .- true_effect.(e.time[keep], e.x1[keep])
        return round(sqrt(sum(abs2, error) / count(keep)); digits=2)
    end
    function lambda_at_p300(model)
        sp = smoothing_parameters(model)
        sp = sp[sp.predictor .== "x1", :]
        ismissing(sp.time[1]) && return round(only(sp.lambda); sigdigits=3)
        return round(sp.lambda[argmin(abs.(sp.time .- 0.3))]; sigdigits=3)
    end
    runs = [("One λ", "−100 ms", one_lambda), ("Adaptive", "−100 ms", adaptive),
            ("One λ", "−500 ms", long_one_lambda), ("Adaptive", "−500 ms", long_adaptive)]
    DataFrame(
        model = [r[1] for r in runs],
        window_from = [r[2] for r in runs],
        lambda_at_03s = [lambda_at_p300(r[3].value) for r in runs],
        x1_error_P300 = [x1_error(r[3].value, p300_window) for r in runs],
        x1_error_tutorial_window = [x1_error(r[3].value, (-0.1, 0.5)) for r in runs],
        seconds = [round(r[3].time; digits=1) for r in runs],
    )
end

# ╔═╡ 7a752505-e850-4975-aecb-312f8237a511
md"""
## Result: longer baseline

| | One λ | Adaptive |
| --- | ---: | ---: |
| λ of x₁ at 0.3 s, window from −100 ms | $(long_scores.lambda_at_03s[1]) | $(long_scores.lambda_at_03s[2]) |
| λ of x₁ at 0.3 s, window from −500 ms | $(long_scores.lambda_at_03s[3]) | $(long_scores.lambda_at_03s[4]) |
| x₁ error in the P300 band, from −100 ms (µV) | $(long_scores.x1_error_P300[1]) | $(long_scores.x1_error_P300[2]) |
| x₁ error in the P300 band, from −500 ms (µV) | $(long_scores.x1_error_P300[3]) | $(long_scores.x1_error_P300[4]) |

**Baseline dilution shows again, and adaptive smoothing is immune to it.** With the longer baseline, the single λ of x₁ rises by about 55 % (1.64 × 10⁵ → 2.54 × 10⁵), and its P300 error grows from 0.33 to 0.35 µV. The adaptive λ at the P300 does not move (4.7 × 10⁴ both times), and neither does its error (0.38 µV). In the plot, the two adaptive curves overlap from 0 s on.

**But adaptive still has the larger P300 error** here (0.38 vs 0.35 µV). It wins on the window as a whole (0.29 vs 0.32 µV), mainly because it keeps the baseline flat.

So with white noise, adaptive smoothing does what it was designed for: it keeps the P300's smoothing strength independent of the baseline and presses the baseline flat. At the P300 itself, its smaller λ costs a little accuracy on this data.
"""

# ╔═╡ Cell order:
# ╟─03c2e8ce-fd32-4e90-bcd1-7c232a20ea59
# ╠═ba60ca79-76d8-41e9-9d95-bd97be6b11d4
# ╠═d4214938-673f-43be-a9c5-65fb6aa52f38
# ╟─357fce63-0116-43da-8954-e46172fe4946
# ╠═34333080-6bb1-40b4-b6d3-c75c05f9d5c2
# ╠═b84d01c9-b0db-416b-89e1-d238c3cdee57
# ╟─85cd1aa7-e03f-4b24-b44e-975000e6c260
# ╠═e2f2ecfa-db30-4eb1-9914-e2c25f1da26b
# ╠═27e5a206-ccba-4649-bb8a-343b01550e16
# ╠═8689719e-c346-4752-beac-91bc5b8a89c0
# ╠═6746e1f8-fdcb-4df3-9072-c23373d37de7
# ╟─bc8471fe-99d2-42e7-9508-89ec1f98d51f
# ╠═06d5a848-245c-4714-abf5-e4659138b759
# ╠═e2f61c71-3865-42cd-b07e-8fedb6bf3667
# ╟─31d5a576-c7ed-476e-b96e-786b19ba08ea
# ╠═0c883e47-13af-45ab-8f7b-6509e8c3337d
# ╟─141638cd-1549-41c5-a737-a25039b5c4a2
# ╠═fa071fd5-9321-43cf-bfef-8c4cc79f0a55
# ╠═ee71a00d-ab66-45d8-9466-96f08e26fc85
# ╟─c4c69603-0466-4cff-bda7-e45f8e5a09d4
# ╠═71630bb3-bce6-4143-a6f8-2588370e296c
# ╠═ec29c62e-9d85-4e08-98ea-a8bad4923f6d
# ╟─5e6f7a8b-9c0d-4e1f-8a2b-3c4d5e6f7a81
# ╠═6f7a8b9c-0d1e-4f2a-9b3c-4d5e6f7a8b92
# ╟─7a8b9c0d-1e2f-4a3b-8c4d-5e6f7a8b9ca3
# ╟─143fa7d6-07ad-402b-8dc7-e7108e48d8f9
# ╠═0cb8ad74-00c0-40af-896c-2db6e83eeb13
# ╠═e97acf1b-0810-4572-8a44-b6fa11d9b31a
# ╠═c1a27f50-61bf-42d5-81bf-07922fe01da8
# ╟─0b5ffcac-3866-407c-b95b-e4dc7554d2a2
# ╠═cf2cf526-1a29-4ab4-bf97-750f97c354c2
# ╟─2d4e6f80-91a2-4b3c-8d5e-6f708192a3b4
# ╠═3e5f7091-a2b3-4c4d-9e6f-708192a3b4c5
# ╟─4912ff7f-105b-41d3-a8a8-8d59874f8c73
# ╠═fb6537ee-9019-46aa-9393-ee2047dcd294
# ╟─7a752505-e850-4975-aecb-312f8237a511
