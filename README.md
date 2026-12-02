# UnfoldPenalizedSplines.jl

A standalone companion package for additive penalized splines in [Unfold.jl](https://github.com/unfoldtoolbox/Unfold.jl). Use `Unfold.fit(...)` with the pinned Unfold fork to estimate a cubic spline for each predictor, with smoothing strengths chosen by REML. In continuous models the spline is also smoothed across time by default.

## Files

The spline construction is reused from [Penalized-Splines](https://github.com/Mango-Wang2024/Penalized-Splines/tree/4d8d6e2159bd7a571f32de7b0561f8482f6cf5f4). The REML fitter works from cross-products, so it never copies the data rows. The integration code connects these calculations to Unfold's formulas, fitting and prediction.

### 🟦 Numerical code

| File | Purpose |
| --- | --- |
| [BSpline.jl](src/BSpline.jl) | Constructs and centers $B,S$ (reused). |
| [ModelInputs.jl](src/ModelInputs.jl) | Prepares $X_0,Z$ from $B,S$ (reused). |
| [TimeSmoothing.jl](src/TimeSmoothing.jl) | Splits a time-expanded spline into t2 blocks with a second-difference penalty across lags. |
| [REML.jl](src/REML.jl) | Estimates coefficients and one smoothing strength per penalized block through REML, from $X^\top X$, $X^\top y$ and $y^\top y$. |

### 🟩 Unfold integration

| File | Purpose |
| --- | --- |
| [UnfoldPenalizedSplines.jl](src/UnfoldPenalizedSplines.jl) | Loads components and exports public functions. |
| [terms.jl](src/terms.jl) | Defines `pspl` and supplies spline columns. |
| [fit.jl](src/fit.jl) | Wraps Unfold's design matrix in a REML adapter and dispatches to the REML solver. |

### 🟨 Example and data

| File | Purpose |
| --- | --- |
| [two_predictors.jl](examples/two_predictors.jl) | Runs the two-predictor example. |
| [training.csv](examples/data/training.csv) | 200 observations for fitting. |
| [prediction_grid.csv](examples/data/prediction_grid.csv) | 961 points for evaluating predictions. |
| [time_smoothing.csv](examples/data/time_smoothing.csv) | 150 events × 13 lags and mgcv's fitted values, for the t2 test. |

### 🟪 Results and package setup

| File | Purpose |
| --- | --- |
| [RESULTS.md](results/two_predictors/RESULTS.md) | Results and links to numerical outputs. |
| [Change the smoothing strength](docs/src/howto/adjust_spline_smoothing.md) | Shows how changing smoothing affects the predicted EEG. |
| [Project.toml](Project.toml) | Dependencies and compatible versions. |
| [Penalized non-linear splines](docs/src/tutorials/erp_effects.md) | Simulates EEG and compares the spline fits. |

## Workflow

1. **Construct:** `pspl(x, k)` declares a spline term. Its `modelcols` method constructs $B_j,S_j$ and prepares the unpenalized columns $X_{0,j}$ and penalized columns $Z_j$.
2. **Assemble:** Unfold combines these columns with ordinary predictors and, for continuous data, applies its existing time expansion.
3. **Fit:** right before the solver, `fit!` calls `Unfold.prepare_solver_matrix`, which wraps the assembled matrix in a `REMLAdapter` that identifies $X_f,Z_1,\ldots,Z_m$. For time smoothing it also holds a sparse transform $T$ that reparametrizes each spline's lag columns. `Unfold.fit` dispatches to the REML solver for that adapter.
4. **Solve:** the solver computes $X^\top X$ once, from the sparse time-expanded matrix, and shares it across channels and epoched time points. It fits $XT$ from $T^\top X^\top XT$ and $T^\top X^\top y$, so the dense $XT$ is never formed. Each channel only adds $X^\top y$ and $y^\top y$.
5. **Return:** coefficients are stored in Unfold's column order for native `predict` and `coeftable`. `smoothing_parameters` returns each fitted $\lambda_j=\sigma^2/r_j^2$ and its variance estimates.

By default, `pspl` uses the same knot convention as Unfold’s `spl`: quantile breakpoints with repeated endpoints. Training knots, centering and coefficient transformations are retained for new-data prediction. The number of predictors is determined by the formula. Supplied full knot vectors can be used with `pspl(:x, k; knots=...)` in programmatically constructed formulas.

Channels and epoched time points are fitted separately.

### Smoothing across time

In continuous (time-expanded) models, `pspl(x, k)` also smooths the spline across its lags, as mgcv's `t2(x, lag)` tensor product ([Wood, Scheipl & Faraway 2013](https://doi.org/10.1007/s11222-012-9314-z)) with Unfold's FIR lags and a second-difference penalty. Each spline then has three smoothing strengths, reported by `smoothing_parameters` in its `penalty` column:

| `penalty` | What it smooths |
| --- | --- |
| `x` | The curve over predictor values, with a constant or linear time course. |
| `time` | The linear slope, changing smoothly over time. |
| `x × time` | The curve, changing smoothly over time. |

The spline's linear slope with a constant or linear time course stays unpenalized. `pspl(x, k, false)` inside `@formula` (or `pspl(:x, k; time=false)`) keeps the earlier mode: one smoothing strength over predictor values, shared by all lags, each lag otherwise free. The intercept is not smoothed. Epoched models fit each time point separately, so `time` has no effect there.

The t2 blocks were checked against mgcv::gamm with the same marginals ([Penalized-Splines time_smoothing](https://github.com/Mango-Wang2024/Penalized-Splines/tree/main/time_smoothing)): with default knots, smoothing strengths agree within 7.7 × 10⁻⁶ and fitted values within 4.2 × 10⁻⁷.

## Example

From this repository's root, use Julia 1.11 or later:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/two_predictors.jl
```

The example uses the research project's 200 saved observations and 961 prediction points for $f(x_1,x_2)=\sin(1.7x_1)+0.15x_1+0.5\cos(1.2x_2)$. Construction and fitting use one call:

```julia
formula = @formula(0 ~ 1 + pspl(x1, 8) + pspl(x2, 8))
model = Unfold.fit(UnfoldModel, formula, events, data, [0.0])
smoothing_parameters(model)
```

As in ordinary Unfold formulas, `0` on the left is a placeholder; the responses are supplied in `data`.

The bundled example prints its grid RMSE and smoothing estimates. [Archived results and output data](results/two_predictors/RESULTS.md) record an earlier fit with uniformly spaced knots, which gave a grid RMSE of **0.0794** and matched the research project's R reference to within **3.8 × 10⁻⁷** across five saved cases.

## Marginal effects over time

The [Penalized non-linear splines tutorial](https://mango-wang2024.github.io/UnfoldDocs/UnfoldPenalizedSplines.jl/tutorials/erp_effects/) uses UnfoldSim and `plot_erp!` to compare unpenalized and penalized predictions. The [Change the smoothing strength HowTo](https://mango-wang2024.github.io/UnfoldDocs/UnfoldPenalizedSplines.jl/howto/adjust_spline_smoothing/) lets you adjust both smoothing strengths.

## Dependencies and sources

The fitter uses BSplineKit 0.19.3 and NLopt. Its REML criterion, optimizer (NEWUOA) and tolerances are those of MixedModels.jl 5.9 ([Bates et al. 2015](https://doi.org/10.18637/jss.v067.i01)), which the research project uses. Unlike MixedModels, it optimizes the logarithm of each block's relative scale after rescaling each block's columns to unit root mean square, as nlme and mgcv's t2 do; the t2 blocks need θ values orders of magnitude apart, and NEWUOA on θ itself stalls there. The project uses the [Unfold fork’s default branch](https://github.com/Mango-Wang2024/Unfold.jl) for adapter dispatch. R supplies the saved reference comparisons.

Sources: [StatsModels formula extensions](https://juliastats.org/StatsModels.jl/stable/internals/#Extending-@formula-syntax), [Unfold spline terms](https://github.com/unfoldtoolbox/Unfold.jl/blob/ce1c795faf5968dc623e015fb25af03954e61047/ext/UnfoldBSplineKitExt/splinepredictors.jl), [Unfold custom solver interface](https://github.com/unfoldtoolbox/Unfold.jl/blob/ce1c795faf5968dc623e015fb25af03954e61047/src/fit.jl), and [mgcv smooth-to-random preparation](https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/smooth2random.html).
