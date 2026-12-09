### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ 95b253de-25ec-44bf-b2ee-f70f8221534f
begin
    using Pkg
    Pkg.activate(mktempdir())
    Pkg.add([
        Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/Unfold.jl.git"),
        Pkg.PackageSpec(url="https://github.com/unfoldtoolbox/UnfoldSim.jl",
                        rev="994f253c2fa0d918357c94180b206732e0b7b2ae"),
        Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/UnfoldPenalizedSplines.jl",
                        rev="t2-time-smoothing"),
        Pkg.PackageSpec(name="CairoMakie"),
        Pkg.PackageSpec(name="UnfoldMakie"),
        Pkg.PackageSpec(name="DataFrames"),
    ])
end

# ╔═╡ 26d6375c-effd-4eb2-9f09-0173ecca1f7c
using Unfold, UnfoldSim, UnfoldPenalizedSplines, CairoMakie, UnfoldMakie, DataFrames

# ╔═╡ 1172eaf8-8999-44a6-a915-27553dc52ac7
md"""
# t2 time smoothing with pink and white noise

**Question:** does t2 time smoothing help, and does the answer depend on the kind of noise?

We fit the tutorial's continuous EEG three times:

| Fit | Noise | Formula |
| --- | --- | --- |
| **Without t2** | pink (tutorial default) | `pspl(x1, 20) + pspl(x2, 20)` |
| **t2, pink** | pink (tutorial default) | `pspl(x1, 20, true) + pspl(x2, 20, true)` |
| **t2, white** | white | `pspl(x1, 20, true) + pspl(x2, 20, true)` |

Without t2, each spline has one λ and the lags are not tied together. With t2, each spline also is smoothed over time and gets three λ (blocks "x", "time" and "x × time").

The simulation is known, so we compare each fit with the **truth**:
- x₁ has a curved effect on the P300 only;
- x₂ has no effect at all, so any spread between its lines is an error.
"""

# ╔═╡ c7cf62a3-8023-4d6c-9982-ecfaf8d2c45e
md"""
## 1. Simulate the EEG twice

Same events, same ERP components and same noise level (8) as the tutorial. Only the noise type differs.
"""

# ╔═╡ 37e42ecd-3952-47f5-bf9d-502096be1f0a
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

# ╔═╡ 24f0a613-f80a-44ab-b16d-aaa6cb40c594
function simulate(noise)
    data, evts = UnfoldSim.predef_eeg(
        UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3];
        noise,
    )
    evts.x1 = evts.continuous
    evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
    return data, evts
end

# ╔═╡ 4d6e0cae-005a-4774-9a15-74c853a5754c
begin
    data_pink, evts = simulate(UnfoldSim.PinkNoise(noiselevel=8))
    data_white, evts_white = simulate(UnfoldSim.WhiteNoise(noiselevel=8))
    @assert evts == evts_white  # the events are the same in both recordings
end

# ╔═╡ 6580589e-f92f-4030-aca3-cf426ffc37c1
md"""
The first 3 seconds of each recording. Pink noise has slow drifts, like real EEG. White noise jumps independently from sample to sample.
"""

# ╔═╡ e9f0be2f-49a0-46bd-bfac-55e6f61bdb70
let
    fig = Figure(size=(900, 300))
    for (i, (name, d)) in enumerate(["Pink noise" => data_pink, "White noise" => data_white])
        ax = Axis(fig[1, i]; title=name, xlabel="time (s)", ylabel="µV")
        lines!(ax, (0:299) ./ 100, d[1:300]; color=:gray30)
    end
    linkyaxes!(fig.content...)
    fig
end

# ╔═╡ 187c8956-cabc-4a3a-8c34-cac0180fd760
md"""
## 2. Fit the three models

`@timed` records each fit's run time. The first fit also includes compiling the code.
"""

# ╔═╡ 6a1d86a2-17fb-4228-9344-7304e3dd46ad
begin
    basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)
    formula = @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20))
    formula_t2 = @formula(0 ~ 1 + pspl(x1, 20, true) + pspl(x2, 20, true))
end

# ╔═╡ cba0daa4-894e-4b14-92f5-2fdf098b4a86
without_t2 = @timed fit(UnfoldModel, formula, evts, data_pink, basis)

# ╔═╡ e6919cd5-9e75-4fc5-9114-b2389f2279c7
t2_pink = @timed fit(UnfoldModel, formula_t2, evts, data_pink, basis)

# ╔═╡ 0bc87f05-3541-4933-b1f6-374781b7926f
t2_white = @timed fit(UnfoldModel, formula_t2, evts, data_white, basis)

# ╔═╡ 3ad82338-47b9-4de5-8fc9-8c45f9d70864
fits = ["Without t2" => without_t2, "t2, pink" => t2_pink, "t2, white" => t2_white]

# ╔═╡ c4430965-3613-43d0-9151-6a5dcb2e78c1
md"""
## 3. The truth

The simulation adds three components. Averaged over the two conditions, the true response at time t for a value x₁ is

true(t, x₁) = 5 · P100(t) + 6.5 · N170(t) + (5 + x₁ + 0.2 x₁²) · P300(t)

x₂ does not appear: its true effect is zero.
"""

# ╔═╡ 83a0a212-23a3-488d-892a-211129b534a6
begin
    x1_grid = collect(range(-2, 2; length=21))
    times = range(-0.1, 0.5; step=0.01)
    # component shape at time t (zero before the event and after the component ends)
    shape(b, t) = t < 0 || round(Int, 100t) + 1 > length(b) ? 0.0 : b[round(Int, 100t) + 1]
    true_effect(t, x) = 5shape(p1[1], t) + 6.5shape(n1[1], t) +
                        (5 + x + 0.2x^2) * shape(p3[1], t)
    truth = DataFrame([(time=t, x1=x, yhat=true_effect(t, x)) for x in x1_grid for t in times])
end

# ╔═╡ e143ea61-1c8e-4ed2-be69-f280225b5a4b
md"""
## 4. Effect of x₁

21 values of x₁ from −2 to 2, with x₂ held at 0.5, as in the tutorial. The fits should look like the truth panel: lines spread apart only around the P300 (0.25–0.45 s).
"""

# ╔═╡ 47cfbc7f-424f-415e-b114-5b1a6d77afa5
x1_effects = vcat(
    [insertcols(effects(Dict(:x1 => x1_grid, :x2 => [0.5]), f.value), :model => name)
     for (name, f) in fits]...)

# ╔═╡ a2a123e2-744a-45b4-9b05-bc1bd20e0033
let
    order = ["Truth"; first.(fits)]
    both = vcat(insertcols(truth, :model => "Truth"), x1_effects; cols=:union)
    plot_erp!(Figure(size=(1200, 380)), both;
        mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
                  col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(order)))
end

# ╔═╡ 1f017d6b-8ad6-4f55-9fea-ab374351395e
md"""
## 5. Effect of x₂

11 values of x₂ from 0 to 1, with x₁ held at 0. The truth is one line for all x₂ values, so **every visible spread is an error**.
"""

# ╔═╡ 1de958e8-ad10-44a7-b3c3-dc90859f248a
x2_effects = vcat(
    [insertcols(effects(Dict(:x2 => collect(range(0, 1; length=11)), :x1 => [0.0]), f.value),
                :model => name)
     for (name, f) in fits]...)

# ╔═╡ ae0516e2-f7d6-41ea-aaab-0f148b7c1e47
plot_erp!(Figure(size=(900, 380)), x2_effects;
    mapping=(; y=:yhat, color=:x2, group=:x2 => nonnumeric,
              col=:model => UnfoldMakie.AlgebraOfGraphics.sorter(first.(fits))))

# ╔═╡ 481d74b8-ddfc-4321-9819-007cc04095fb
md"""
## 6. In numbers

- **x₁ error**: root-mean-square difference to the truth over all time points and x₁ values (µV).
- **x₂ spread**: the largest gap between the x₂ lines at any time point (µV); the truth is 0.
- **seconds** and **evaluations** (how often REML evaluated its criterion).

Smaller errors are better.
"""

# ╔═╡ 5d1e2f0a-1b2c-4d3e-8f4a-5b6c7d8e9f01
scores = let
    x1_error(name) = begin
        e = sort(x1_effects[x1_effects.model .== name, :], [:x1, :time])
        t = sort(truth, [:x1, :time])
        sqrt(sum(abs2, e.yhat .- t.yhat) / nrow(t))
    end
    x2_spread(name) = begin
        e = x2_effects[x2_effects.model .== name, :]
        maximum(g -> maximum(g.yhat) - minimum(g.yhat), groupby(e, :time))
    end
    DataFrame(
        model = first.(fits),
        x1_error = [round(x1_error(n); digits=2) for n in first.(fits)],
        x2_spread = [round(x2_spread(n); digits=2) for n in first.(fits)],
        seconds = [round(f.time; digits=1) for (_, f) in fits],
        evaluations = [Unfold.modelfit(f.value).info.fits[1].evaluations for (_, f) in fits],
    )
end

# ╔═╡ 6e2f3a1b-2c3d-4e4f-9a5b-6c7d8e9f0a12
md"""
## 7. Smoothing strengths λ

Large λ means strongly smoothed; `Inf` means the block is switched off (only its fixed part is left).
"""

# ╔═╡ 7f3a4b2c-3d4e-4f5a-8b6c-7d8e9f0a1b23
vcat([insertcols(smoothing_parameters(f.value)[:, [:predictor, :penalty, :lambda]], 1, :model => name)
      for (name, f) in fits]...)

# ╔═╡ 8a4b5c3d-4e5f-4a6b-9c7d-8e9f0a1b2c34
md"""
## Result

| | x₁ error (µV) | x₂ spread (µV) |
| --- | ---: | ---: |
| Without t2 (pink) | $(scores.x1_error[1]) | $(scores.x2_spread[1]) |
| t2, pink | $(scores.x1_error[2]) | $(scores.x2_spread[2]) |
| t2, white | $(scores.x1_error[3]) | $(scores.x2_spread[3]) |

**With pink noise, t2 is worse than without t2.** Its x₂ lines spread far apart, and its x₁ error almost doubles. The λ table shows why: the "x" block (curved in x, steady in time) gets a tiny λ (about 5 for x₁ and 1.5 for x₂), so it bends freely. A steady-in-time pattern can fit the slow drifts of pink noise, and the spline uses it to follow them.

**With white noise, t2 works as intended.** Both errors are the smallest of the three fits, and all three λ of x₂ are huge (≥ 2.9 × 10⁹), so x₂ is correctly flat.

**Caveat:** "Without t2" was fitted on pink noise only. White noise is also easier to fit, so the gap between "Without t2" and "t2, white" mixes two changes: the noise and t2. An earlier run on the same white noise gave an x₂ spread of 1.76 µV without t2 versus 0.15 µV with t2, so t2 does help there.
"""

# ╔═╡ Cell order:
# ╟─1172eaf8-8999-44a6-a915-27553dc52ac7
# ╠═95b253de-25ec-44bf-b2ee-f70f8221534f
# ╠═26d6375c-effd-4eb2-9f09-0173ecca1f7c
# ╟─c7cf62a3-8023-4d6c-9982-ecfaf8d2c45e
# ╠═37e42ecd-3952-47f5-bf9d-502096be1f0a
# ╠═24f0a613-f80a-44ab-b16d-aaa6cb40c594
# ╠═4d6e0cae-005a-4774-9a15-74c853a5754c
# ╟─6580589e-f92f-4030-aca3-cf426ffc37c1
# ╠═e9f0be2f-49a0-46bd-bfac-55e6f61bdb70
# ╟─187c8956-cabc-4a3a-8c34-cac0180fd760
# ╠═6a1d86a2-17fb-4228-9344-7304e3dd46ad
# ╠═cba0daa4-894e-4b14-92f5-2fdf098b4a86
# ╠═e6919cd5-9e75-4fc5-9114-b2389f2279c7
# ╠═0bc87f05-3541-4933-b1f6-374781b7926f
# ╠═3ad82338-47b9-4de5-8fc9-8c45f9d70864
# ╟─c4430965-3613-43d0-9151-6a5dcb2e78c1
# ╠═83a0a212-23a3-488d-892a-211129b534a6
# ╟─e143ea61-1c8e-4ed2-be69-f280225b5a4b
# ╠═47cfbc7f-424f-415e-b114-5b1a6d77afa5
# ╠═a2a123e2-744a-45b4-9b05-bc1bd20e0033
# ╟─1f017d6b-8ad6-4f55-9fea-ab374351395e
# ╠═1de958e8-ad10-44a7-b3c3-dc90859f248a
# ╠═ae0516e2-f7d6-41ea-aaab-0f148b7c1e47
# ╟─481d74b8-ddfc-4321-9819-007cc04095fb
# ╠═5d1e2f0a-1b2c-4d3e-8f4a-5b6c7d8e9f01
# ╟─6e2f3a1b-2c3d-4e4f-9a5b-6c7d8e9f0a12
# ╠═7f3a4b2c-3d4e-4f5a-8b6c-7d8e9f0a1b23
# ╟─8a4b5c3d-4e5f-4a6b-9c7d-8e9f0a1b2c34
