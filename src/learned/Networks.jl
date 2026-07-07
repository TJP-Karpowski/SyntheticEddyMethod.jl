"""
    build_advection_net(; hidden=32, input_dim=5) -> Lux.Chain

Small MLP that predicts per-timestep corrections to each eddy's transverse position and
log-scales from its current normalised state.

Input features (5):
  [y_k/δ, z_k/L_z, log(σ_kx/σ_ref), log(σ_ky/σ_ref), log(σ_kz/σ_ref)]

Output (5):
  [Δy_k, Δz_k, Δlog σ_kx, Δlog σ_ky, Δlog σ_kz]  (multiplied by dt in the advance step)

x-advection is always handled physically: x_k += dt·U(y_k). The output is scaled by 0.1 at
initialisation to encourage small corrections early in training.

Amplitude is intentionally excluded from the input: position/scale dynamics are independent
of amplitude, and including raw amplitudes caused gradient instability when amp_init_scale
was large (∂L/∂ps_init coupled through adv_net amplified gradient updates).
"""
function build_advection_net(; hidden::Int=32, input_dim::Int=5)
    return Lux.Chain(
        Lux.Dense(input_dim => hidden, tanh),
        Lux.Dense(hidden   => hidden, tanh),
        Lux.Dense(hidden   => 5;
                  init_weight = (rng, dims...) -> 0.1f0 .* Lux.glorot_uniform(rng, dims...)),
    )
end


"""
    build_init_net(; hidden=32, amp_init_scale=0.1) -> Lux.Chain

Small MLP that outputs distribution parameters for new eddy amplitudes and log-scales,
conditioned on the wall-normal position y of the new eddy.

Input (1):  y_new / δ
Output (12):
  [μ_a(3), log_std_a(3), μ_logσ(3), log_std_logσ(3)]

Sampling is done via the reparameterisation trick (see `sample_eddy_params`), so gradients
flow back through the parameters with standard Zygote AD.

`amp_init_scale` controls the initial amplitude standard deviation (in velocity units).
Set to ≈ 0.1 for physical units (m/s) and ≈ 1.5–2.5 for wall (plus) units.
A good starting value is sqrt(mean(R11_target)) for the chosen unit system; starting too
small causes near-zero gradients since ∂R11/∂log_std_a ∝ std_a².
"""
function build_init_net(; hidden::Int=32, amp_init_scale::Real=0.1)
    log_std_init = Float32(log(Float32(amp_init_scale)))
    # Bias targets for the 12 outputs:
    #   μ_a[1:3]           ≈  0            → amplitude mean starts near zero
    #   log_std_a[4:6]     = log(amp_scale) → amplitude std ≈ amp_init_scale
    #   μ_logσ[7:9]        ≈ -1.6          → scale mean     ≈ exp(-1.6) ≈ 0.20
    #   log_std_logσ[10:12] ≈ -3.0         → scale std      ≈ exp(-3.0) ≈ 0.05
    function _output_bias(_rng, dims...)
        b = zeros(Float32, dims...)
        b[4:6]   .= log_std_init
        b[7:9]   .= -1.6f0
        b[10:12] .= -3.0f0
        return b
    end
    return Lux.Chain(
        Lux.Dense(1      => hidden, tanh),
        Lux.Dense(hidden => hidden, tanh),
        Lux.Dense(hidden => 12;
                  init_weight = (rng, dims...) -> 0.01f0 .* Lux.glorot_uniform(rng, dims...),
                  init_bias   = _output_bias),
    )
end


"""
    sample_eddy_params(init_net, ps, st, y_new, δ, noise_a, noise_σ)
      -> (amplitudes::SVector{3}, scales::SVector{3}, st_new)

Draw amplitude and scale vectors for a freshly re-entered eddy at wall-normal position
`y_new`, using the reparameterisation trick so that the result is differentiable w.r.t. `ps`.

`noise_a` and `noise_σ` are standard-normal vectors of length 3 that must be pre-sampled
**outside** the gradient tape (frozen noise pattern) so the randomness doesn't block Zygote.
"""
function sample_eddy_params(init_net, ps, st, y_new::T, δ::T,
                             noise_a::AbstractVector, noise_σ::AbstractVector) where {T}
    y_in = reshape(SVector{1,T}(y_new / δ), 1, 1)
    out, st_new = Lux.apply(init_net, y_in, ps, st)

    μ_a        = out[1:3, 1]
    log_std_a  = out[4:6, 1]
    μ_logσ     = out[7:9, 1]
    log_std_logσ = out[10:12, 1]

    amplitudes = μ_a      .+ exp.(log_std_a)   .* noise_a
    scales     = exp.(μ_logσ .+ exp.(log_std_logσ) .* noise_σ)   # always positive

    return SVector{3,T}(amplitudes...), SVector{3,T}(scales...), st_new
end
