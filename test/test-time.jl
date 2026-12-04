using DataFrames: DataFrame
using DelimitedFiles: readdlm
using LinearAlgebra: I
using StatsModels: FormulaTerm, term
import Unfold

@testset "t2 time smoothing matches mgcv" begin
    # Penalized-Splines' time_smoothing case: 150 events × 13 lags. Events follow each
    # other with no gap, so the continuous recording equals mgcv's long table row by row.
    path = joinpath(@__DIR__, "..", "examples", "data", "time_smoothing.csv")
    values, names = readdlm(path, ',', Float64; header=true)
    long = DataFrame(values, Symbol.(vec(names)))
    L = 13
    events = DataFrame(x=long.x[1:L:end], latency=1 .+ L .* (0:size(long, 1) ÷ L - 1))
    basis = Unfold.firbasis(τ=(0.0, (L - 1) / 100), sfreq=100; interpolate=false)
    # Default knots (quantile breakpoints), as mgcv was given.
    formula = FormulaTerm(term(0), term(1) + pspl(:x, 8; time=true))
    model = Unfold.fit(Unfold.UnfoldModel, formula, events, reshape(long.y, 1, :), basis)

    # mgcv::gamm with t2(x, lag) (time_smoothing/outputs/r_reference), its lambdas
    # converted to our block scaling. Parameters use the project's 1e-4 threshold.
    parameters = smoothing_parameters(model)
    @test parameters.penalty == ["x", "time", "x × time"]
    @test parameters.lambda ≈ [14.5539813075578, 0.481048617219703, 363.975935241362] rtol=1e-4
    @test parameters.r2 ≈ [0.0163078567205312, 0.49338930282912, 0.000652087731348372] rtol=1e-4
    @test first(parameters.sigma2) ≈ 0.23734424187694178 rtol=1e-4
    X = Unfold.modelmatrix(model)
    @test size(X, 1) == size(long, 1)
    @test maximum(abs, X * Unfold.coef(model)[1, :] - long.mgcv_fitted) < 1e-6
end

@testset "t2 blocks and the default mode" begin
    events = DataFrame(x=range(-2, 2; length=30), latency=1:4:117)
    data = zeros(1, 125)
    basis = Unfold.firbasis(τ=(0.0, 0.03), sfreq=100; interpolate=false)
    adapter(formula) = let model = Unfold.fit(Unfold.UnfoldModel, formula, events, data, basis; fit=false)
        Unfold.prepare_solver_matrix(Unfold.formulas(model), Unfold.modelmatrix(model))
    end

    # Columns: 4 intercept lags, then 5 spline columns × 4 lags (fixed column first).
    smooth = adapter(@formula(0 ~ 1 + pspl(x, 6, true)))
    @test smooth.penalties == ["x", "time", "x × time"]
    @test smooth.components == ["x", "x", "x"]
    # Unpenalized: the intercept lags and the linear column's constant and linear trend over time.
    @test length(smooth.fixed) == 4 + 2
    @test length.(smooth.random) == [4 * 2, 1 * 2, 4 * 2]
    # The transform acts within each spline column's lags and leaves the intercept alone.
    @test smooth.transform[1:4, :] == Matrix(I, 4, 24)[1:4, :]
    @test smooth.transform[5:8, 9:24] == zeros(4, 16)

    # The default keeps one strength per spline and leaves the columns as they are.
    flat = adapter(@formula(0 ~ 1 + pspl(x, 6)))
    @test flat.penalties == ["x"]
    @test flat.random == [collect(9:24)]
    @test flat.transform == I

    # Three lags are the minimum for a second-difference penalty.
    short = Unfold.firbasis(τ=(0.0, 0.01), sfreq=100; interpolate=false)
    model = Unfold.fit(Unfold.UnfoldModel, @formula(0 ~ 1 + pspl(x, 6, true)), events, data, short; fit=false)
    @test_throws ArgumentError Unfold.prepare_solver_matrix(Unfold.formulas(model), Unfold.modelmatrix(model))
end
