"""
    advance_step_lsem(positions, amplitudes, scales, adv_net, ps_adv, st_adv,
                      init_net, ps_init, st_init, mean_vel, box_meta, dt, noise_step)
      -> (positions_new, amplitudes_new, scales_new, st_adv_new, st_init_new)

Functional (non-mutating) single-step advance of all eddy states.
Returns new plain matrices — safe for Zygote to differentiate through.

GPU-compatible: all array operations use broadcast / Lux.apply so that the function
works unchanged when `positions`, `amplitudes`, `scales` are `MtlArray` or `CuArray`.
Mean-velocity advection (CPU-only interpolation) is isolated via `Zygote.ignore` and
re-uploaded to the device via `similar`/`copyto!`. Pre-sampled CPU noise is moved to
the device the same way — no gradient flows through these constant tensors.

`noise_step` is a NamedTuple with pre-sampled noise:
  - `noise_step.y_rand`  : length-N uniform [0,1] for new y position when eddy exits
  - `noise_step.z_rand`  : length-N uniform [0,1] for new z position when eddy exits
  - `noise_step.noise_a` : 3×N standard normal for amplitude reparameterisation
  - `noise_step.noise_σ` : 3×N standard normal for scale reparameterisation
All noise is frozen outside the gradient tape.
"""
function advance_step_lsem(
    positions::AbstractMatrix{T}, amplitudes, scales,
    adv_net, ps_adv, st_adv,
    init_net, ps_init, st_init,
    mean_vel, box_meta, dt::T, noise_step,
) where {T}
    N = size(positions, 2)
    δ   = box_meta.δ
    L_z = box_meta.z_lim[2] - box_meta.z_lim[1]
    y_min, y_max = box_meta.y_lim
    z_min, z_max = box_meta.z_lim
    x_min, x_max = box_meta.x_lim
    σ_min_clamp, σ_max_clamp = box_meta.σ_lim
    σ_ref = (y_max - y_min) / T(10)
    t     = box_meta.t

    # Build advection network input: 5×N  [y/δ, z/Lz, log_σx, log_σy, log_σz]
    log_σx = log.(max.(scales[1:1,:], T(1e-6)) ./ σ_ref)
    log_σy = log.(max.(scales[2:2,:], T(1e-6)) ./ σ_ref)
    log_σz = log.(max.(scales[3:3,:], T(1e-6)) ./ σ_ref)
    in_adv = vcat(
        positions[2:2,:] ./ δ,
        positions[3:3,:] ./ L_z,
        log_σx, log_σy, log_σz,
    )  # 5×N

    out_adv, st_adv_new = Lux.apply(adv_net, in_adv, ps_adv, st_adv)  # 5×N

    # x-advection uses the CPU-only mean-velocity interpolation.
    # Isolate inside Zygote.ignore: Array(positions) copies host if on GPU; result
    # is uploaded back to device via similar+copyto! so the broadcast stays on-device.
    U1_row = ChainRulesCore.ignore_derivatives() do
        pos_h = Array(positions)          # host copy (no-op on CPU)
        u1    = T.([mean_velocity(mean_vel, pos_h[1,k], pos_h[2,k], pos_h[3,k], t)[1]
                    for k in 1:N])
        out = similar(positions, 1, N)
        copyto!(out, reshape(u1, 1, N))
        out
    end

    x_new = positions[1:1,:] .+ dt .* U1_row
    y_new = clamp.(positions[2:2,:] .+ dt .* out_adv[1:1,:], y_min, y_max)
    z_new = clamp.(positions[3:3,:] .+ dt .* out_adv[2:2,:], z_min, z_max)

    # Updated scales: multiplicative in log space, clamped to [σ_min, σ_max]
    scl_x_new = clamp.(scales[1:1,:] .* exp.(dt .* out_adv[3:3,:]), T(σ_min_clamp), T(σ_max_clamp))
    scl_y_new = clamp.(scales[2:2,:] .* exp.(dt .* out_adv[4:4,:]), T(σ_min_clamp), T(σ_max_clamp))
    scl_z_new = clamp.(scales[3:3,:] .* exp.(dt .* out_adv[5:5,:]), T(σ_min_clamp), T(σ_max_clamp))

    # Re-initialisation: move pre-sampled CPU noise to device (inside ignore — zero gradient)
    noise_a_d, noise_σ_d, y_rand_row, z_rand_row = ChainRulesCore.ignore_derivatives() do
        na = similar(positions, 3, N); copyto!(na, T.(noise_step.noise_a))
        ns = similar(positions, 3, N); copyto!(ns, T.(noise_step.noise_σ))
        yr = similar(positions, 1, N); copyto!(yr, reshape(T.(noise_step.y_rand), 1, N))
        zr = similar(positions, 1, N); copyto!(zr, reshape(T.(noise_step.z_rand), 1, N))
        na, ns, yr, zr
    end

    y_cand = y_rand_row .* (y_max - y_min) .+ y_min   # 1×N on device
    z_cand = z_rand_row .* (z_max - z_min) .+ z_min   # 1×N on device

    out_init, st_init_new = Lux.apply(init_net, y_cand ./ δ, ps_init, st_init)  # 12×N

    μ_a       = out_init[1:3,:]
    lstd_a    = out_init[4:6,:]
    μ_logσ    = out_init[7:9,:]
    lstd_logσ = out_init[10:12,:]

    # Reparameterisation trick (gradients flow through μ, log_std)
    amp_cand = μ_a    .+ exp.(lstd_a)    .* noise_a_d
    scl_cand = exp.(μ_logσ .+ exp.(lstd_logσ) .* noise_σ_d)

    # Soft gate: select re-init state for exited eddies, advected state otherwise
    exited = x_new .> x_max   # 1×N Bool on device

    x_min_row = ChainRulesCore.ignore_derivatives() do
        out = similar(positions, 1, N); fill!(out, T(x_min)); out
    end

    x_out   = ifelse.(exited, x_min_row, x_new)
    y_out   = ifelse.(exited, y_cand, y_new)
    z_out   = ifelse.(exited, z_cand, z_new)
    pos_out = [x_out; y_out; z_out]

    amp_out = ifelse.(exited, amp_cand, amplitudes)
    scl_out = ifelse.(exited, scl_cand, [scl_x_new; scl_y_new; scl_z_new])

    return pos_out, amp_out, scl_out, st_adv_new, st_init_new
end


"""
    rollout_lsem(box, ps, st, inlet_points, dt, T_sim, all_noise)
      -> u_series, (positions_final, amplitudes_final, scales_final)

Functional rollout for `T_sim` steps starting from the current state in `box`.
`all_noise` is a vector of `T_sim` noise NamedTuples (pre-sampled outside the tape).
Returns a vector of T_sim velocity sample vectors and the final eddy state.
"""
function rollout_lsem(box::LearnedSEMBox{T}, ps, st, inlet_points, dt::T,
                       T_sim::Int, all_noise) where {T}
    positions  = copy(box.eddies.positions)
    amplitudes = copy(box.eddies.amplitudes)
    scales     = copy(box.eddies.scales)
    P          = size(inlet_points, 2)

    st_adv  = st.adv
    st_init = st.init

    box_meta = (δ=box.δ, x_lim=box.x_lim, y_lim=box.y_lim, z_lim=box.z_lim, σ_lim=box.σ_lim, t=box.t)

    u_buf = Zygote.Buffer(Vector{SVector{3,T}}[], T_sim)

    for step in 1:T_sim
        # Batched velocity: one BLAS matmul instead of P serial kernel evaluations
        u_mat   = compute_u_lsem_batched(inlet_points, positions, amplitudes, scales)  # 3×P
        u_buf[step] = [SVector{3,T}(u_mat[1,j], u_mat[2,j], u_mat[3,j]) for j in 1:P]

        positions, amplitudes, scales, st_adv, st_init =
            advance_step_lsem(positions, amplitudes, scales,
                               box.adv_net, ps.adv, st_adv,
                               box.init_net, ps.init, st_init,
                               box.mean_velocity, box_meta, dt, all_noise[step])
        box_meta = merge(box_meta, (t=box_meta.t + dt,))
    end

    return copy(u_buf), (positions, amplitudes, scales)
end


"""
    presample_noise(rng, N_eddies, T_sim, ::Type{T}=Float64)

Pre-sample all stochastic noise needed for one training epoch outside the gradient tape.
Returns plain `Matrix{T}` arrays (3×N) for amplitude and scale noise so that no
SVector→Matrix conversion is needed inside the differentiable rollout.
"""
function presample_noise(rng::AbstractRNG, N_eddies::Int, T_sim::Int, ::Type{T}=Float64) where T
    return [
        (
            y_rand  = rand(rng, T, N_eddies),
            z_rand  = rand(rng, T, N_eddies),
            noise_a = randn(rng, T, 3, N_eddies),
            noise_σ = randn(rng, T, 3, N_eddies),
        )
        for _ in 1:T_sim
    ]
end


"""
    train_lsem!(box, ps, st, losses, inlet_points;
                dt, T_sim=50, epochs=200, lr=1e-3, truncate_every=0,
                device=identity, callback=nothing) -> ps_trained

A priori training loop. Minimises `total_loss` (a weighted sum of the supplied `losses`)
by differentiating through a `T_sim`-step rollout with Zygote and updating `ps` with Adam.

# Arguments
- `box`           : `LearnedSEMBox` (provides domain, networks, and initial eddy state)
- `ps`            : `ComponentArray(adv=…, init=…)` of trainable parameters
- `st`            : Lux network states `(adv=…, init=…)`
- `losses`        : `Vector{<:AbstractSEMLoss}` — any combination of the provided loss types
- `inlet_points`  : 3×P matrix of points on the inlet plane to evaluate velocities at
- `dt`            : timestep (wall units Δt⁺ when using plus-unit normalization)
- `T_sim`         : rollout length per gradient step
- `epochs`        : number of gradient steps
- `lr`            : Adam learning rate
- `truncate_every`  : if > 0, use truncated BPTT with windows of this length (saves memory)
- `T_warmup`        : steps to advance `box.eddies` via `convect_eddies_lsem!` before each
                      gradient rollout (outside the tape). Set to ≥ `n_transit` so all eddies
                      are network-reinitialised before the gradient window begins. Without
                      warmup, random initial amplitudes dominate the loss and block gradient
                      flow to `ps_init`.
- `clip_grad_norm`  : if finite, clip the global gradient norm to this value before each Adam update (default `Inf` = no clipping). Set to 1.0–5.0 to prevent TBPTT gradient spikes.
- `device`          : device function, e.g. `Lux.gpu_device()` for Metal/CUDA, `identity` (default) for CPU
- `callback`        : optional `(epoch, loss_val::Float64, ps) -> nothing` called each epoch

Returns updated `ps` on CPU (moved back from device if necessary).

# GPU acceleration
When `device ≠ identity`, parameters and eddy state are moved to the device each epoch.
The dominant O(N×P) Gaussian kernel matrix is computed on the device (broadcast + BLAS).
The O(N) advance step (mean-velocity advection, re-init) still runs on the host via
`Zygote.ignore` — this is cheap compared to the kernel matrix.
The velocity output is transferred host-side for the SVector-based loss functions via
`Array(u_mat)`. Gradient flow through this transfer requires Metal/CUDA `Array` adjoints
(provided by GPUArrays.jl for any `AbstractGPUArray` subtype).

# Memory note
Full BPTT (`truncate_every=0`) stores O(T_sim × N × P) intermediate tensors on the Zygote
tape. For T_sim=50, N=100, P=50 this is comfortably under 100 MB. Set truncate_every=10
for larger problems.
"""
function train_lsem!(
    box::LearnedSEMBox{T},
    ps,
    st,
    losses::AbstractVector{<:AbstractSEMLoss},
    inlet_points::AbstractMatrix;
    dt::Real,
    T_sim::Int          = 50,
    epochs::Int         = 200,
    lr::Real            = 1e-3,
    truncate_every::Int = 0,
    T_warmup::Int       = 0,
    clip_grad_norm::Real = Inf,
    device              = identity,
    callback            = nothing,
) where {T}
    dt_T = T(dt)

    # Move parameters and optimizer to device (identity = CPU, no-op)
    ps_d      = device(ps)
    opt_state = Optimisers.setup(Optimisers.Adam(T(lr)), ps_d)

    rng_train = copy(box.rng)
    N      = length(box.eddies)
    P      = size(inlet_points, 2)
    window = truncate_every > 0 ? truncate_every : T_sim

    # Pre-move inlet points to device
    inlet_pts_d = device(T.(inlet_points))

    for epoch in 1:epochs
        # Warm up box state outside the gradient tape.
        # Without this, every epoch re-starts from the same random initial amplitudes,
        # which carry no gradient to ps_init. After T_warmup ≥ n_transit steps all
        # eddies have been network-reinitialised, so the gradient rollout below sees
        # only network-controlled amplitudes and gets a clean, unbiased signal.
        if T_warmup > 0
            let ps_h = Lux.cpu_device()(ps_d)
                for _ in 1:T_warmup
                    convect_eddies_lsem!(box, ps_h, st, dt_T)
                end
            end
        end

        all_noise = presample_noise(rng_train, N, T_sim, T)

        loss_val, grads = Zygote.withgradient(ps_d) do ps_
            total = zero(T)

            # Initial eddy state: CPU box → device for the kernel matmul
            positions  = device(T.(copy(box.eddies.positions)))
            amplitudes = device(T.(copy(box.eddies.amplitudes)))
            scales     = device(T.(copy(box.eddies.scales)))

            st_adv   = st.adv
            st_init  = st.init
            box_meta = (δ=box.δ, x_lim=box.x_lim, y_lim=box.y_lim,
                        z_lim=box.z_lim, σ_lim=box.σ_lim, t=box.t)

            step = 1
            while step <= T_sim
                w_end = min(step + window - 1, T_sim)
                w_len = w_end - step + 1
                u_win_buf = Zygote.Buffer(Vector{SVector{3,T}}[], w_len)

                for s in step:w_end
                    # Batched kernel matmul on device
                    u_mat   = compute_u_lsem_batched(inlet_pts_d, positions, amplitudes, scales)
                    # Transfer to CPU for SVector-based loss functions.
                    # Gradient flows back via the Array adjoint in GPUArrays.jl.
                    u_mat_h = Array(u_mat)
                    u_win_buf[s - step + 1] = [SVector{3,T}(u_mat_h[1,j], u_mat_h[2,j], u_mat_h[3,j])
                                               for j in 1:P]

                    positions, amplitudes, scales, st_adv, st_init =
                        advance_step_lsem(positions, amplitudes, scales,
                                          box.adv_net, ps_.adv, st_adv,
                                          box.init_net, ps_.init, st_init,
                                          box.mean_velocity, box_meta, dt_T, all_noise[s])
                    box_meta = merge(box_meta, (t=box_meta.t + dt_T,))
                end
                u_win = copy(u_win_buf)

                total += total_loss(losses, u_win, inlet_points,
                                    positions, amplitudes, scales, box)
                step = w_end + 1

                if truncate_every > 0 && step <= T_sim
                    positions  = copy(positions)
                    amplitudes = copy(amplitudes)
                    scales     = copy(scales)
                end
            end
            total
        end

        grad = grads[1]
        if isfinite(clip_grad_norm)
            gnorm = sqrt(sum(abs2, grad))
            if gnorm > T(clip_grad_norm)
                grad = grad .* T(clip_grad_norm / gnorm)
            end
        end
        opt_state, ps_d = Optimisers.update!(opt_state, ps_d, grad)

        # Convert 0-dim device scalar to host Float64 for logging
        loss_scalar = isa(loss_val, AbstractArray) ? Float64(Array(loss_val)[]) : Float64(loss_val)
        if epoch % 10 == 0
            @info "  LSEM train" epoch loss=round(loss_scalar; digits=6)
        end
        callback !== nothing && callback(epoch, loss_scalar, ps_d)
    end

    # Return CPU parameters (Lux.cpu_device is a no-op when already on CPU)
    return Lux.cpu_device()(ps_d)
end
