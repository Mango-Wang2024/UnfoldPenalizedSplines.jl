# Penalized non-linear splines

Use the same spline basis to fit the simulated EEG with and without a smoothing penalty. The penalized fit estimates one smoothing strength per predictor using REML.

## Setup

```@raw html
<details><summary>Install the packages</summary>
```

```julia
using Pkg
Pkg.activate(mktempdir())
Pkg.add([
    Pkg.PackageSpec(url="https://github.com/Mango-Wang2024/Unfold.jl.git"),
    Pkg.PackageSpec(url="https://github.com/unfoldtoolbox/UnfoldSim.jl",
                    rev="994f253c2fa0d918357c94180b206732e0b7b2ae"),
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

## Fit unpenalized and penalized splines

Fit both models over the same window, from −100 to +500 ms relative to each event. Both calls use the Unfold fork installed above. For the unpenalized fit, the solver takes the design matrix `X.X` from the adapter and uses ordinary least squares. The penalized fit passes the adapter through to the REML solver. Both fits use quantile breakpoints, as in Unfold’s `spl`.

```julia
formula = @formula(0 ~ 1 + pspl(x1, 20) + pspl(x2, 20))
basis = firbasis(τ=(-0.1, 0.5), sfreq=100; interpolate=false)

unpenalized = Unfold.fit(UnfoldModel, formula, evts, data, basis;
                         solver=(X, y) -> Unfold.solver_default(X.X, y))
penalized = Unfold.fit(UnfoldModel, formula, evts, data, basis)
```

## Plot the marginal effects

Predict the EEG at 21 values of x₁ while holding x₂ at 0.5. Each color represents one x₁ value.

```julia
grid = Dict(:x1 => collect(range(-2, 2; length=21)), :x2 => [0.5])
panel_order = ["Unpenalized", "Penalized"]
effects_combined = vcat(
    effects(grid, unpenalized), effects(grid, penalized);
    source=:method => panel_order,
)
plot_erp!(Figure(size=(900, 400)), effects_combined;
    mapping=(; y=:yhat, color=:x1, group=:x1 => nonnumeric,
              col=:method => UnfoldMakie.AlgebraOfGraphics.sorter(panel_order)))
```

![Predicted EEG responses across x₁ from the unpenalized fit on the left and the penalized fit on the right, with x₂ held at 0.5](../assets/erp-effects.svg)
