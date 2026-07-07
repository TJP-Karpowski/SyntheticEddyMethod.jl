"""
    LearnedSEMBox

Top-level container for the Learned Synthetic Eddy Method.
Analogous to `VirtualBox` but holds `LearnedEddies` (continuous amplitudes + anisotropic
Gaussian scales) and two Lux networks for advection and re-initialisation.

The `eddies` field stores the *mutable* simulation state used during inference / rollout.
During training the functional helpers in `Training.jl` operate on plain matrices to keep
the computation graph intact for Zygote.
"""
mutable struct LearnedSEMBox{
    T,
    RNG<:AbstractRNG,
    ED<:LearnedEddies,
    MV<:AbstractMeanVelocity,
    RS<:AbstractReynoldsStress,
    AN,  # advection Lux model
    IN,  # init     Lux model
}
    t::T
    x_lim::NTuple{2,T}
    y_lim::NTuple{2,T}
    z_lim::NTuple{2,T}
    σ_lim::NTuple{2,T}  # (σ_min, σ_max) — scale clamp bounds for advance step
    V_b::T
    δ::T          # reference length (half-channel height, BL thickness, …)
    eddies::ED
    mean_velocity::MV
    reynolds_stress::RS
    adv_net::AN
    init_net::IN
    rng::RNG
end


"""
    LearnedSEMBox(Y, Z, δ; N_eddies, mean_velocity, reynolds_stress,
                  hidden=32, n_scales=1, σ_min=nothing, σ_max=nothing,
                  amp_init_scale=0.1, rng=Xoshiro(1234)) -> (box, ps, st)

Construct a `LearnedSEMBox` over the wall-normal grid `Y` and spanwise grid `Z`.
`δ` is the reference length used to normalise eddy positions fed into the networks.

Returns `(box, ps, st)` where `ps` is a `ComponentArray(adv=…, init=…)` of all trainable
parameters and `st` is a `NamedTuple(adv=…, init=…)` of Lux network states.

## Multi-scale initialisation (`n_scales > 1`)
When `n_scales > 1`, eddies are distributed across `n_scales` log-spaced scale levels
between `σ_min` and `σ_max` (both in `δ`-units). Eddy counts per level follow the
Kolmogorov weighting N_m ∝ σ_m^(-4/3) (more small-scale eddies) — the same cascade
used in the standard `VirtualBox` multi-scale constructor.

The advection network's `log(σ/σ_ref)` inputs automatically see distinct scale regimes,
enabling the network to learn scale-dependent corrections from the first epoch.

When `n_scales = 1` (default), all eddies share the domain-derived default scale σ_y × σ_z.

`amp_init_scale` sets the initial amplitude standard deviation (in the velocity unit of
`reynolds_stress`). Use ≈ 0.1 for physical units (m/s) and ≈ 1.5–2.5 for wall (plus) units.
A value of sqrt(mean(R11_target)) is a practical starting point; starting too small causes
near-zero gradients because ∂R11/∂log_std_a ∝ std_a².
"""
function LearnedSEMBox(
    Y::AbstractVector{T},
    Z::AbstractVector{T},
    δ::T;
    N_eddies::Int          = 200,
    mean_velocity          = ConstantMeanVelocity(one(T)),
    reynolds_stress        = ConstantReynoldsStress(Matrix{T}(I, 3, 3)),
    hidden::Int            = 32,
    n_scales::Int          = 1,
    σ_min::Union{T,Nothing} = nothing,
    σ_max::Union{T,Nothing} = nothing,
    amp_init_scale::Real   = 0.1,
    rng::AbstractRNG       = Xoshiro(1234),
) where {T<:Real}

    # Domain boundaries (add one eddy length scale buffer on each side)
    σ_y = (Y[end] - Y[begin]) / 10   # rough initial scale
    σ_z = (Z[end] - Z[begin]) / 10

    x_lim = (-σ_y, σ_y)
    y_lim = (Y[begin] - σ_y, Y[end] + σ_y)
    z_lim = (Z[begin] - σ_z, Z[end] + σ_z)
    V_b   = (x_lim[2]-x_lim[1]) * (y_lim[2]-y_lim[1]) * (z_lim[2]-z_lim[1])

    # Build Lux networks
    adv_net  = build_advection_net(; hidden)
    init_net = build_init_net(; hidden, amp_init_scale)

    # Initialise network parameters in the same precision as the simulation (T)
    rng_net = copy(rng)
    ps_adv,  st_adv  = Lux.setup(rng_net, adv_net)
    ps_init, st_init = Lux.setup(rng_net, init_net)
    # Convert Lux default Float32 parameters to T (typically Float64)
    ps_adv  = Lux.fmap(x -> x isa AbstractArray ? T.(x) : x, ps_adv)
    ps_init = Lux.fmap(x -> x isa AbstractArray ? T.(x) : x, ps_init)

    # Initialise eddy scales — single-scale or multi-scale Kolmogorov cascade
    σ_lo, σ_hi, scale_levels = if n_scales > 1
        lo = something(σ_min, σ_y / 4)
        hi = something(σ_max, σ_y)
        lo, hi, _kolmogorov_scale_levels(N_eddies, n_scales, lo, hi, T)
    else
        σ_y / 4, σ_y, fill((σ_y, σ_y, σ_z), N_eddies)
    end

    # Initialise eddy state (uniform random positions; training will shape the distribution)
    eddies = LearnedEddies(N_eddies, T)
    for k in 1:N_eddies
        eddies.positions[1,k] = rand(rng) * (x_lim[2]-x_lim[1]) + x_lim[1]
        eddies.positions[2,k] = rand(rng) * (y_lim[2]-y_lim[1]) + y_lim[1]
        eddies.positions[3,k] = rand(rng) * (z_lim[2]-z_lim[1]) + z_lim[1]
        for i in 1:3
            eddies.amplitudes[i,k] = (rand(rng) - T(0.5)) * T(2) * T(amp_init_scale)
        end
        sx, sy, sz = scale_levels[k]
        eddies.scales[1,k] = sx
        eddies.scales[2,k] = sy
        eddies.scales[3,k] = sz
    end

    box = LearnedSEMBox{T, typeof(rng), typeof(eddies),
                        typeof(mean_velocity), typeof(reynolds_stress),
                        typeof(adv_net), typeof(init_net)}(
        zero(T), x_lim, y_lim, z_lim, (T(σ_lo), T(σ_hi)), V_b, δ,
        eddies, mean_velocity, reynolds_stress,
        adv_net, init_net, rng,
    )

    ps = ComponentArray(adv=ps_adv, init=ps_init)
    st = (adv=st_adv, init=st_init)

    return box, ps, st
end


"""
    _kolmogorov_scale_levels(N, n_scales, σ_min, σ_max, T) -> Vector{NTuple{3,T}}

Assign N eddies to `n_scales` log-spaced scale levels with Kolmogorov-weighted
counts N_m ∝ σ_m^(-4/3). Returns a vector of (σ_x, σ_y, σ_z) tuples — one per eddy —
where σ_z = σ_m (isotropic in the wall-normal / spanwise plane initially).
"""
function _kolmogorov_scale_levels(N::Int, n_scales::Int, σ_min::T, σ_max::T, ::Type{T}) where {T}
    # Log-spaced scales from σ_min (fine) to σ_max (coarse)
    σ_m = T.(exp.(range(log(σ_min), log(σ_max); length=n_scales)))

    # Kolmogorov weights: N_m ∝ σ_m^(-4/3); normalised so Σ N_m = N
    raw_w = σ_m .^ T(-4/3)
    counts = round.(Int, raw_w ./ sum(raw_w) .* N)
    # Correct rounding error in total count
    diff = N - sum(counts)
    counts[end] += diff

    levels = NTuple{3,T}[]
    for (σ, cnt) in zip(σ_m, counts)
        append!(levels, fill((σ, σ, σ), cnt))
    end
    return levels
end


"""
    compute_u_lsem(x_point, box) -> SVector{3}

Evaluate the LSEM velocity (fluctuation + mean) at `x_point` using the current
mutable eddy state in `box`. Useful for inference after training.
"""
function compute_u_lsem(x_point, box::LearnedSEMBox)
    u_fluc = compute_u_lsem(x_point, box.eddies.positions,
                             box.eddies.amplitudes, box.eddies.scales)
    u_mean = mean_velocity(box.mean_velocity, x_point[1], x_point[2], x_point[3], box.t)
    return u_fluc + u_mean
end


"""
    convect_eddies_lsem!(box, ps, st, dt) -> st_new

Advance the mutable eddy state in `box` by one timestep `dt`.
Uses the trained networks in `ps`/`st` for shape/position corrections and re-initialisation.
This is the *inference* (non-differentiable) version using in-place mutation.
"""
function convect_eddies_lsem!(box::LearnedSEMBox{T}, ps, st, dt::Real) where {T}
    pos  = box.eddies.positions
    amp  = box.eddies.amplitudes
    scl  = box.eddies.scales
    rng  = box.rng

    x_min, x_max = box.x_lim
    y_min, y_max = box.y_lim
    z_min, z_max = box.z_lim
    δ = box.δ
    L_z = z_max - z_min

    σ_ref = (y_max - y_min) / 10

    st_adv  = st.adv
    st_init = st.init

    @inbounds for k in axes(pos, 2)
        y_k, z_k = pos[2,k], pos[3,k]

        # --- advection network input (5 features) ---
        log_σx = log(max(scl[1,k], T(1e-6)) / σ_ref)
        log_σy = log(max(scl[2,k], T(1e-6)) / σ_ref)
        log_σz = log(max(scl[3,k], T(1e-6)) / σ_ref)
        in_adv  = reshape(SVector{5,T}(y_k/δ, z_k/L_z, log_σx, log_σy, log_σz), 5, 1)
        out_adv, st_adv = Lux.apply(box.adv_net, in_adv, ps.adv, st_adv)

        Δy   = T(dt) * out_adv[1,1]
        Δz   = T(dt) * out_adv[2,1]
        Δlσx = T(dt) * out_adv[3,1]
        Δlσy = T(dt) * out_adv[4,1]
        Δlσz = T(dt) * out_adv[5,1]

        # x: physical mean-velocity advection
        U = mean_velocity(box.mean_velocity, pos[1,k], y_k, z_k, box.t)
        pos[1,k] += T(dt) * U[1]
        pos[2,k]  = clamp(y_k + Δy, y_min, y_max)
        pos[3,k]  = clamp(z_k + Δz, z_min, z_max)

        σ_lo, σ_hi = box.σ_lim
        scl[1,k]  = clamp(scl[1,k] * exp(Δlσx), T(σ_lo), T(σ_hi))
        scl[2,k]  = clamp(scl[2,k] * exp(Δlσy), T(σ_lo), T(σ_hi))
        scl[3,k]  = clamp(scl[3,k] * exp(Δlσz), T(σ_lo), T(σ_hi))

        # --- re-initialise eddies that left the box ---
        if pos[1,k] > x_max
            pos[1,k] = x_min
            y_new    = rand(rng) * (y_max - y_min) + y_min
            pos[2,k] = y_new
            pos[3,k] = rand(rng) * (z_max - z_min) + z_min

            noise_a = SVector{3,T}(randn(rng,T), randn(rng,T), randn(rng,T))
            noise_σ = SVector{3,T}(randn(rng,T), randn(rng,T), randn(rng,T))
            a_new, σ_new, st_init = sample_eddy_params(
                box.init_net, ps.init, st_init, y_new, δ, noise_a, noise_σ)

            amp[1,k], amp[2,k], amp[3,k] = a_new[1], a_new[2], a_new[3]
            scl[1,k], scl[2,k], scl[3,k] = σ_new[1], σ_new[2], σ_new[3]
        end
    end

    box.t += T(dt)
    return (adv=st_adv, init=st_init)
end
