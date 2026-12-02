module UnfoldPenalizedSplines

using DataFrames, LinearAlgebra, StatsModels
import Unfold

# Spline construction (from the research project) and the REML fitter.
include("BSpline.jl")
include("ModelInputs.jl")
include("REML.jl")
using .BSplineBasis
using .ModelInputs: prepare_inputs

include("terms.jl")
include("fit.jl")

export pspl, smoothing_parameters

end
