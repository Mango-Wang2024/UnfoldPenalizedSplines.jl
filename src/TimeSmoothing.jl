module TimeSmoothing

using LinearAlgebra
using ..ModelInputs: prepare_inputs
export t2_split

"""
    t2_split(index)

Split one time-expanded spline into t2 tensor-product blocks (Wood, Scheipl & Faraway
2013, Stat. Comput. 23:341–360), with a second-difference penalty across time.

`index[b, ℓ]` is the column of `X` holding spline column `b` at time-basis column `ℓ`
(the lag, for Unfold's FIR basis). Row 1 is the spline's unpenalized (linear) column
`N_x`; rows 2:end are its penalized columns `R_x`, already scaled to an identity penalty.

The time penalty `D'D` (second differences over `ℓ`) is split the same way as a spline
penalty (`prepare_inputs`): `β_time = C * γ`, where the first `L - 2` entries of `γ`
(`R_t`) have an identity penalty and the last two (`N_t`: constant and linear over time)
have none. Applying `C` to each row of `index` gives four blocks:

- `N_x ⊗ N_t`: unpenalized (2 columns), so not returned;
- `R_x ⊗ N_t`: "x", the curve over predictor values with a constant or linear time course;
- `N_x ⊗ R_t`: "time", the linear slope changing smoothly over time;
- `R_x ⊗ R_t`: "x × time", the curve changing smoothly over time.

Each returned block has an identity penalty and its own smoothing strength.
"""
function t2_split(index::AbstractMatrix{<:Integer})
    nx, L = size(index)
    nx >= 2 || throw(ArgumentError("The spline needs at least one penalized column"))
    L >= 3 || throw(ArgumentError(
        "Time smoothing needs at least three time-basis columns; use pspl(x, k) without it"))
    D = diff(Matrix(1.0I, L, L); dims=1)
    D = diff(D; dims=1)
    time = prepare_inputs(Matrix(1.0I, L, L), D' * D)
    smooth = 1:time.penalty_rank
    flat = time.penalty_rank+1:L
    penalized = 2:nx
    random = [sort(vec(index[penalized, flat])), sort(vec(index[1:1, smooth])),
              sort(vec(index[penalized, smooth]))]
    return (; C=time.C, random, penalties=["x", "time", "x × time"])
end

end
