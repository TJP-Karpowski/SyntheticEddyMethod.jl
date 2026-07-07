"""
    AbstractSEMLoss

Abstract supertype for all LSEM loss terms. Each concrete subtype implements
`eval_loss(l, u_series, inlet_points, positions, amplitudes, scales, box)`.
"""
abstract type AbstractSEMLoss end


# ---------------------------------------------------------------------------
# Reynolds stress loss
# ---------------------------------------------------------------------------

"""
    ReynoldsStressLoss(target, y_eval; weight=1.0, sigma_match=0.0)

Match the second-order velocity statistics (Reynolds stress tensor) of the generated
field to `target` at each `y_eval` position.

`sigma_match` is the half-width used to collect inlet points near each `y_eval` target:
inlet points with `|y_inlet - y_tgt| < sigma_match` contribute to the local RS estimate.

- `sigma_match = 0.0` (default): use `2 × domain_height/10` — appropriate when inlet
  points are uniformly distributed and R11 is nearly constant over that scale.
- `sigma_match > 0`: explicit radius, recommended when `y_eval` equals the inlet grid
  positions and the flow has strong wall-normal gradients (e.g. channel flow in plus
  units). A good value is half the minimum spacing in `y_eval`:
  `sigma_match = minimum(diff(sort(y_eval))) / 2 * 1.1`.
  This isolates each inlet y-level so the variance estimate is not biased by mixing
  points at very different wall distances.
"""
struct ReynoldsStressLoss{RS<:AbstractReynoldsStress, VT<:AbstractVector, TT<:AbstractVector} <: AbstractSEMLoss
    target::RS
    y_eval::VT
    target_tensors::TT   # pre-computed target tensors (one Matrix per y), avoids mutation inside AD tape
    weight::Float64
    sigma_match::Float64  # matching half-width; 0.0 → use 2*domain_height/10
end
function ReynoldsStressLoss(target, y_eval; weight=1.0, sigma_match=0.0)
    ys = collect(Float64, y_eval)
    # copy() because InterpolatedChannelReynoldsStressTensor.reynolds_stress_tensor mutates model.tensor
    tts = [copy(reynolds_stress_tensor(target, 0.0, y, 0.0, 0.0)) for y in ys]
    ReynoldsStressLoss(target, ys, tts, Float64(weight), Float64(sigma_match))
end


function eval_loss(l::ReynoldsStressLoss,
                   u_series,        # Vector{Vector{SVector{3,T}}} : [time][point]
                   inlet_points,    # 3×P matrix
                   positions, amplitudes, scales, box)
    T_sim = length(u_series)
    P     = size(inlet_points, 2)
    Ftype = eltype(positions)

    σ_match = l.sigma_match > 0.0 ? l.sigma_match :
              2.0 * (box.y_lim[2] - box.y_lim[1]) / 10

    loss = zero(Ftype)
    for (ki, y_tgt) in enumerate(l.y_eval)
        idx   = [j for j in 1:P if abs(inlet_points[2,j] - y_tgt) < σ_match]
        isempty(idx) && continue
        M = T_sim * length(idx)

        # Time-averaged mean — functional sum over scalars (Zygote-compatible)
        u1_sum = sum(u_series[t][j][1] for t in 1:T_sim for j in idx)
        u2_sum = sum(u_series[t][j][2] for t in 1:T_sim for j in idx)
        u3_sum = sum(u_series[t][j][3] for t in 1:T_sim for j in idx)
        mu1, mu2, mu3 = u1_sum/M, u2_sum/M, u3_sum/M

        # Reynolds stress — scalar accumulators (Zygote-compatible)
        R11 = sum((u_series[t][j][1]-mu1)^2 for t in 1:T_sim for j in idx) / M
        R22 = sum((u_series[t][j][2]-mu2)^2 for t in 1:T_sim for j in idx) / M
        R33 = sum((u_series[t][j][3]-mu3)^2 for t in 1:T_sim for j in idx) / M
        R12 = sum((u_series[t][j][1]-mu1)*(u_series[t][j][2]-mu2) for t in 1:T_sim for j in idx) / M
        R13 = sum((u_series[t][j][1]-mu1)*(u_series[t][j][3]-mu3) for t in 1:T_sim for j in idx) / M
        R23 = sum((u_series[t][j][2]-mu2)*(u_series[t][j][3]-mu3) for t in 1:T_sim for j in idx) / M

        R_tgt = l.target_tensors[ki]   # pre-computed; no mutation inside AD tape

        loss += (R11 - R_tgt[1,1])^2 +
                (R22 - R_tgt[2,2])^2 +
                (R33 - R_tgt[3,3])^2 +
                2*(R12 - R_tgt[1,2])^2 +
                2*(R13 - R_tgt[1,3])^2 +
                2*(R23 - R_tgt[2,3])^2
    end
    return loss / length(l.y_eval)
end


# ---------------------------------------------------------------------------
# Divergence-free loss
# ---------------------------------------------------------------------------

"""
    DivergenceFreeLoss(sample_points; weight=0.1)

Penalise ∇·u ≠ 0 at a set of evaluation points on (or near) the inlet plane.
Uses the analytical expression from `divergence_lsem`, which is differentiable
w.r.t. all eddy parameters.
"""
struct DivergenceFreeLoss{MT<:AbstractMatrix} <: AbstractSEMLoss
    sample_points::MT    # 3×M
    weight::Float64
end
DivergenceFreeLoss(pts; weight=0.1) = DivergenceFreeLoss(pts, Float64(weight))


function eval_loss(l::DivergenceFreeLoss,
                   u_series, inlet_points, positions, amplitudes, scales, box)
    M     = size(l.sample_points, 2)
    Ftype = eltype(positions)
    # Batched evaluation: one call for all M points, GPU-compatible
    pts   = Ftype.(l.sample_points)           # 3×M, same eltype as positions
    divs  = divergence_lsem_batched(pts, positions, amplitudes, scales)   # M-vector
    return sum(abs2, divs) / M
end


# ---------------------------------------------------------------------------
# Mean velocity loss
# ---------------------------------------------------------------------------

"""
    MeanVelocityLoss(target, y_eval; weight=0.5)

Match the time-averaged streamwise velocity at each `y_eval` position to the
streamwise component returned by `mean_velocity(target, ...)`.
"""
struct MeanVelocityLoss{MV<:AbstractMeanVelocity, VT<:AbstractVector, UT<:AbstractVector} <: AbstractSEMLoss
    target::MV
    y_eval::VT
    target_U::UT     # pre-computed U₁ values per y, avoids callable inside AD tape
    weight::Float64
end
function MeanVelocityLoss(target, y_eval; weight=0.5)
    ys = collect(Float64, y_eval)
    Us = [mean_velocity(target, 0.0, y, 0.0, 0.0)[1] for y in ys]
    MeanVelocityLoss(target, ys, Us, Float64(weight))
end


function eval_loss(l::MeanVelocityLoss,
                   u_series, inlet_points, positions, amplitudes, scales, box)
    T_sim = length(u_series)
    P     = size(inlet_points, 2)
    Ftype = eltype(positions)
    σ_match = 2.0 * (box.y_lim[2] - box.y_lim[1]) / 10
    loss  = zero(Ftype)

    for (ki, y_tgt) in enumerate(l.y_eval)
        idx = [j for j in 1:P if abs(inlet_points[2,j] - y_tgt) < σ_match]
        isempty(idx) && continue
        M = T_sim * length(idx)

        u1_mean = sum(u_series[t][j][1] for t in 1:T_sim for j in idx) / M
        U_tgt   = l.target_U[ki]   # pre-computed; no callable inside AD tape
        diff    = u1_mean - U_tgt
        loss   += diff * diff
    end
    return loss / length(l.y_eval)
end


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------

"""
    total_loss(losses, u_series, inlet_points, positions, amplitudes, scales, box)

Sum all weighted loss contributions.
"""
function total_loss(losses::AbstractVector{<:AbstractSEMLoss},
                    u_series, inlet_points, positions, amplitudes, scales, box)
    T   = eltype(positions)
    val = zero(T)
    for l in losses
        val += T(l.weight) * eval_loss(l, u_series, inlet_points,
                                        positions, amplitudes, scales, box)
    end
    return val
end
