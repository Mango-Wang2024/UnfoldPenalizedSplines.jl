using DataFrames: DataFrame, nrow
using LinearAlgebra: dot
using Random: MersenneTwister, randn
using StatsModels: @formula
import Unfold

@testset "Adaptive smoothing over lags" begin
    # The lag basis sums to 1 at every lag, so equal weights give one constant scale.
    B = UnfoldPenalizedSplines.lag_basis(range(-0.1, 0.5; step=0.01), 5)
    @test size(B) == (61, 5)
    @test all(≈(1), sum(B; dims=2))
    @test_throws ArgumentError pspl(:x, 6; adaptive=3)

    # With one constant basis function an adaptive block is the plain model again.
    rng = MersenneTwister(2)
    X = hcat(ones(300), randn(rng, 300, 8))
    y = X * randn(rng, 9) .+ randn(rng, 300)
    fixed, random = [1], [2:5, 6:9]
    plain = UnfoldPenalizedSplines.REML.CrossProducts(X' * X, 300, fixed, random)
    constant = UnfoldPenalizedSplines.REML.CrossProducts(X' * X, 300, fixed, random;
                                                         bases=[ones(4, 1), nothing])
    a = UnfoldPenalizedSplines.REML.fit_reml(plain, X' * y, dot(y, y))
    b = UnfoldPenalizedSplines.REML.fit_reml(constant, X' * y, dot(y, y))
    @test b.objective <= a.objective + 1e-8
    @test b.lambda[1] ≈ fill(a.lambda[1], 4) rtol=1e-4
    @test b.lambda[2] ≈ a.lambda[2] rtol=1e-4

    # Continuous data whose x effect appears only at the late lags.
    events = DataFrame(x=range(-2, 2; length=60), latency=5:15:890)
    data = 0.05 .* randn(MersenneTwister(1), 1, last(events.latency) + 15)
    for (x, onset) in zip(events.x, events.latency)
        data[1, onset .+ (6:10)] .+= sin(2x) .* [0.5, 1, 1, 1, 0.5]
    end
    basis = Unfold.firbasis(τ=(0.0, 0.1), sfreq=100; interpolate=false)
    single = Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 8)), events, data, basis)
    adaptive = Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 8, 4)), events, data, basis)
    fit_single = only(Unfold.modelfit(single).info.fits)
    fit_adaptive = only(Unfold.modelfit(adaptive).info.fits)
    # Starting from the single-λ solution, REML can only improve.
    @test fit_adaptive.objective <= fit_single.objective + 1e-8

    # One λ per lag, smaller where x has its effect.
    parameters = smoothing_parameters(adaptive)
    @test parameters.time ≈ 0.0:0.01:0.1
    @test all(>(0), parameters.lambda)
    @test maximum(parameters.lambda[1:3]) > 10 * minimum(parameters.lambda[7:11])

    # A plain spline next to an adaptive one keeps its single λ.
    events.z = randn(MersenneTwister(3), nrow(events))
    mixed = Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 8, 4) + pspl(z, 6)),
                       events, data, basis)
    rows = smoothing_parameters(mixed)
    @test count(==("x"), rows.predictor) == 11
    @test ismissing(only(rows.time[rows.predictor .== "z"]))

    # One λ per lag (K = -1): indicator columns, each lag free, no smoothness between lags.
    @test UnfoldPenalizedSplines.lag_indicators([0.0, 0.1, 0.0]) == [1 0; 0 1; 1 0]
    perlag = Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 8, -1)), events, data, basis)
    fit_perlag = only(Unfold.modelfit(perlag).info.fits)
    @test fit_perlag.objective <= fit_single.objective + 1e-8
    perlag_rows = smoothing_parameters(perlag)
    @test perlag_rows.time ≈ 0.0:0.01:0.1
    @test maximum(perlag_rows.lambda[1:3]) > 10 * minimum(perlag_rows.lambda[7:11])

    # Epoched models fit each time point alone, so they have no lags to adapt over.
    @test_throws ArgumentError Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 8, 4)),
                                          events, reshape(randn(1, 1, nrow(events)), 1, 1, :), [0.0])
end
