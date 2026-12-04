module UnfoldPenalizedSplines

using DataFrames, LinearAlgebra, SparseArrays, StatsModels
import Unfold

# Spline construction (from the research project), time smoothing and the REML fitter.
include("BSpline.jl")
include("ModelInputs.jl")
include("REML.jl")
include("TimeSmoothing.jl")
using .BSplineBasis
using .ModelInputs: prepare_inputs
using .TimeSmoothing: t2_split

include("terms.jl")
include("fit.jl")

export pspl, smoothing_parameters

end
