using DataFrames: DataFrame, select
using DelimitedFiles: readdlm
using StatsModels: FormulaTerm, term
import Unfold

@testset "REML matches mgcv" begin
    # The research project's uniform_k8 case: the example's 200 observations with
    # eight uniform B-spline functions per predictor (full knot vectors).
    folder = joinpath(@__DIR__, "..", "examples", "data")
    values, names = readdlm(joinpath(folder, "training.csv"), ',', Float64; header=true)
    training = DataFrame(values, Symbol.(vec(names)))
    knots_x1 = range(-4.408799999999999, 4.408799999999999; length=12)
    knots_x2 = range(-4.381859815762393, 4.3498560428236495; length=12)
    formula = FormulaTerm(term(0), term(1) + pspl(:x1, 8; knots=knots_x1) +
                                   pspl(:x2, 8; knots=knots_x2))
    data = reshape(training.y, 1, 1, :)
    model = Unfold.fit(Unfold.UnfoldModel, formula, select(training, :x1, :x2), data, [0.0])

    # mgcv::gamm estimates from Penalized-Splines (spline_fitting/outputs/shared/r_reference).
    # The 1e-4 relative tolerance is the project's threshold for variance parameters.
    parameters = smoothing_parameters(model)
    @test parameters.predictor == ["x1", "x2"]
    @test parameters.lambda ≈ [0.561764556065113, 5.41943926750379] rtol=1e-4
    @test parameters.r2 ≈ [0.250852536269413, 0.0260027018884008] rtol=1e-4
    @test first(parameters.sigma2) ≈ 0.140920063675194 rtol=1e-4
end
