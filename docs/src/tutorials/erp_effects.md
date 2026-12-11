# Penalized non-linear splines

Fit simulated EEG with the same spline basis, with and without a smoothing penalty: first as epoched data, then as continuous data. The penalized fits estimate the smoothing strengths using REML.

## Setup

```@raw html
<details><summary>Install the packages</summary>
```

```julia
using Pkg
Pkg.activate(mktempdir())
Pkg.add([
    Pkg.PackageSpec(name="Unfold"),
    Pkg.PackageSpec(name="UnfoldSim"),
    Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/UnfoldPenalizedSplines.jl"),
    Pkg.PackageSpec(name="CairoMakie"),
    Pkg.PackageSpec(name="UnfoldMakie"),
])
```

```@raw html
</details>
```

```julia
using Unfold, UnfoldSim, UnfoldPenalizedSplines, CairoMakie, UnfoldMakie
```

## Generate EEG with a non-linear effect

Use 40 distinct values of x₁ to support the 20-function spline basis. Repeat each combination of condition and x₁ value 25 times.

```julia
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
```

Define the three ERP components. P1 has a fixed amplitude, N1 depends on the condition, and P3 has the nonlinear amplitude 5 + x₁ + 0.2x₁².

```julia
p1 = (p100(; sfreq=100), @formula(0 ~ 1), [5], Dict(), 0)
n1 = (n170(; sfreq=100), @formula(0 ~ 1 + condition), [5, 3], Dict(), 0)
p3 = (
    p300(; sfreq = 100),
    @formula(0 ~ 1 + continuous + continuous^2),
    [5, 1, 0.2],
    Dict(),
    0,
)
```

Simulate the EEG with all three components using the same event design. Generate x₂ afterward so its true effect is zero.

```julia
data, evts = UnfoldSim.predef_eeg(
    UnfoldSim.MersenneTwister(1), design, UnfoldSim.LinearModelComponent, [p1, n1, p3];
    noiselevel=8,
)
evts.x1 = evts.continuous
evts.x2 = rand(UnfoldSim.MersenneTwister(1), size(evts, 1))
```

### Inspect the events

Each row is one event. `latency` is the sample where it begins in the EEG recording.

```julia
first(evts, 5)
```

| Row | continuous | condition | latency | x1 | x2 |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | -1.1538 | face | 62 | -1.1538 | 0.0991 |
| 2 | -0.8974 | face | 132 | -0.8974 | 0.7020 |
| 3 | -2.4359 | car | 196 | -2.4359 | 0.5033 |
| 4 | -1.6667 | car | 249 | -1.6667 | 0.8758 |
| 5 | -0.3846 | car | 303 | -0.3846 | 0.9535 |

## Define the model

Both data formats use the same formula and plot. Each is fitted twice. The penalized fit uses the default solver, which passes the adapter to REML. The unpenalized fit's solver takes the design matrix `X.X` from the adapter and uses ordinary least squares. Both fits use quantile breakpoints, as in Unfold’s `spl`.

```julia
formula = @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20))
```

The plot has four panels: unpenalized fit on the left, penalized fit on the right, x₁ in the top row and x₂ in the bottom row. Each row predicts the EEG at 21 values of one predictor while holding the other fixed (x₂ at 0.5, x₁ at 0). Each color represents one predictor value.

```julia
function plot_effects(unpenalized, penalized)
    rows = [
        (:x1, "x₁", Dict(:x1 => collect(range(-2, 2; length=21)), :x2 => [0.5])),
        (:x2, "x₂", Dict(:x1 => [0.0], :x2 => collect(range(0.1, 0.9; length=21)))),
    ]
    fig = Figure(size=(900, 700))
    for (row, (predictor, name, grid)) in enumerate(rows)
        panel_order = ["Unpenalized $name", "Penalized $name"]
        effects_combined = vcat(
            effects(grid, unpenalized), effects(grid, penalized);
            source=:method => panel_order,
        )
        plot_erp!(fig[row, 1], effects_combined;
            mapping=(; y=:yhat, color=predictor, group=predictor => nonnumeric,
                      col=:method => UnfoldMakie.AlgebraOfGraphics.sorter(panel_order)),
            colorbar=(; label=name))
    end
    return fig
end
```

## Epoched EEG

Cut the recording into one epoch per event, from −100 to +500 ms. The last event's window runs past the end of the recording, so `drop_missing_epochs` removes it.

```julia
data_epochs, times = Unfold.epoch(data=data, tbl=evts, τ=(-0.1, 0.5), sfreq=100)
evts_epochs, data_epochs = Unfold.drop_missing_epochs(evts, data_epochs)

unpenalized = fit(UnfoldModel, [Any => (formula, times)], evts_epochs, data_epochs; solver=(X, y) -> Unfold.solver_default(X.X, y))
penalized = fit(UnfoldModel, [Any => (formula, times)], evts_epochs, data_epochs)
plot_effects(unpenalized, penalized)
```

![Predicted EEG responses from the epoched data: unpenalized fits on the left, penalized fits on the right; x₁ varied in the top row (x₂ at 0.5), x₂ varied in the bottom row (x₁ at 0)](../assets/erp-effects-epoched.svg)

Each time point is a separate regression, so REML estimates one smoothing strength λ per spline and time point, 61 × 2 values in all. An epoch also contains the responses to neighbouring events where they overlap.

```julia
smoothing_parameters(penalized)
```

Every 0.1 s:

| Time (s) | λ x₁ | λ x₂ |
| ---: | ---: | ---: |
| −0.1 | 7.5 × 10⁶ | 4.4 × 10²⁰ |
| 0.0 | 1.0 × 10¹⁹ | 2.1 × 10⁶ |
| 0.1 | Inf | Inf |
| 0.2 | 1.1 × 10⁵ | Inf |
| 0.3 | 4.7 × 10⁴ | 2.5 × 10⁶ |
| 0.4 | 2.5 × 10⁵ | Inf |
| 0.5 | 8.2 × 10⁵ | 3.8 × 10⁵ |

A smaller λ lets the spline bend more. In this table, x₁ has its smallest λ from 0.2 to 0.4 s, around the P3, where its true effect is. λ = Inf, or a very large value, flattens the spline to a straight line in the predictor: this happens for x₂ at 23 of the 61 time points and for x₁ at 4. λ jumps between neighbouring time points, because each one is estimated alone.

## Continuous EEG

Fit the whole recording at once with a time-expanded basis over the same window. This separates overlapping responses, and REML estimates one smoothing strength per spline.

```julia
basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)

unpenalized = fit(UnfoldModel, formula, evts, data, basis; solver=(X, y) -> Unfold.solver_default(X.X, y))
penalized = fit(UnfoldModel, formula, evts, data, basis)
plot_effects(unpenalized, penalized)
```

![Predicted EEG responses from the continuous data: unpenalized fits on the left, penalized fits on the right; x₁ varied in the top row (x₂ at 0.5), x₂ varied in the bottom row (x₁ at 0)](../assets/erp-effects.svg)

```julia
smoothing_parameters(penalized)
```

| Predictor | λ |
| --- | ---: |
| x1 | 1.58 × 10⁵ |
| x2 | 6.57 × 10⁶ |

One λ per spline holds for the whole window. x₂, which has no true effect, gets a λ about 40 times larger than x₁, so its spline stays much flatter.
