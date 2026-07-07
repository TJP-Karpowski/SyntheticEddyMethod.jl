# ==============================================================================
# Learned Synthetic Eddy Method — Re_τ = 2000 channel flow example
# ==============================================================================
#
# Trains a LearnedSEMBox against DNS statistics (Lee & Moser 2015) and
# produces diagnostic plots + a markdown summary in examples/results/.
#
# Unit system: wall (plus) units throughout
#   positions  — δ-units  (δ = channel half-height = 1 m)
#   velocities — u⁺ = u/u_τ
#   time       — t⁺ = t · u_τ / δ
#
# Expected runtime: ~3–5 hr for 300 epochs on a modern CPU (T_sim=60 + T_warmup per epoch).
# Reduce N_EDDIES / T_SIM / EPOCHS for a quick smoke-test.
#
# Metal GPU (Apple Silicon):
#   Uncomment `using Metal` and set DEVICE = Lux.gpu_device() to
#   offload the O(N×P) kernel matrix to Metal.
# ==============================================================================

using SyntheticEddyMethod
using ComponentArrays
using Random
using StaticArrays
using LinearAlgebra
using Statistics
using Printf
using Lux
using CairoMakie     # loads Makie — use Makie.Axis to avoid name clash
# using Metal        # uncomment for Metal GPU training

# ------------------------------------------------------------------------------
# 0.  Hyper-parameters
# ------------------------------------------------------------------------------

const RE_TAU   = 2000
const DELTA    = 1.0         # channel half-height δ [m]

# Friction velocity and viscosity for Re_τ = 2000 (Lee & Moser 2015)
const U_TAU    = ChannelDataMoser[RE_TAU]["u_τ"]   # ≈ 0.04588 m/s
const NU       = ChannelDataMoser[RE_TAU]["nu"]    # ≈ 2.30e-5 m²/s

const N_EDDIES  = 80          # total eddies
const N_SCALES  = 4           # Kolmogorov scale levels  (1 = single-scale)
const SIGMA_MIN = 0.05        # smallest scale [δ-units] ≈ 100 wall units
const SIGMA_MAX = 0.40        # largest  scale [δ-units] ≈ 800 wall units
const HIDDEN    = 32          # MLP hidden width

# Timestep in wall units: Δt⁺ = Δt_phys · u_τ / δ
# Positions are in δ-units, velocities in u⁺ → unit-consistent system
const DT_PHYS = 0.02          # physical reference timestep [s]
const DT      = DT_PHYS * U_TAU / DELTA   # ≈ 9.18e-4  (wall time units)

const T_SIM    = 60           # rollout steps per gradient update  (≥ 3 × n_transit)
const TRUNC    = 20           # truncated-BPTT window — 1 full transit keeps gradients live
const EPOCHS   = 300          # gradient updates
const LR       = 1e-2         # Adam learning rate
const SEED     = 42

out_dir = joinpath(@__DIR__, "results")
mkpath(out_dir)

# Shorthand: mean velocity at a wall-normal position y (y in δ-units, t=0)
_Umean(mv, y) = mean_velocity(mv, 0.0, y, 0.0, 0.0)[1]

# ------------------------------------------------------------------------------
# 1.  Load DNS target statistics  (plus-unit / wall-unit scaling)
# ------------------------------------------------------------------------------

data_dir = joinpath(dirname(@__DIR__), "src")

mean_vel = load_moser_channel_profile(
    re_tau_id        = RE_TAU,
    cache_directory  = data_dir,
    delta            = DELTA,
    velocity_scaling = :plus,    # returns u⁺ = u/u_τ
)

rs_target = load_moser_channel_reynolds_stress_tensor(
    re_tau_id        = RE_TAU,
    cache_directory  = data_dir,
    delta            = DELTA,
    velocity_scaling = :plus,    # returns R_ij / u_τ²
)

println("Loaded DNS data for Re_τ = $RE_TAU  (plus units: u_τ = $U_TAU m/s)")
U_cl  = _Umean(mean_vel, 0.0)
R11_cl = reynolds_stress_tensor(rs_target, 0.0, 0.0, 0.0, 0.0)[1,1]
@printf("  U⁺_cl ≈ %.2f   R⁺₁₁(centerline) ≈ %.3f   R⁺₁₁(y⁺≈12) ≈ %.2f\n",
        U_cl, R11_cl,
        reynolds_stress_tensor(rs_target, 0.0, 1.0 - 12.0/RE_TAU, 0.0, 0.0)[1,1])

# ------------------------------------------------------------------------------
# 2.  Virtual domain  (full channel y ∈ [-δ, δ] for eddy simulation)
# ------------------------------------------------------------------------------

Y = collect(range(-DELTA, DELTA, 40))
Z = collect(range(-π*DELTA, π*DELTA, 40))

box, ps, st = LearnedSEMBox(
    Y, Z, DELTA;
    N_eddies        = N_EDDIES,
    hidden          = HIDDEN,
    n_scales        = N_SCALES,
    σ_min           = SIGMA_MIN,
    σ_max           = SIGMA_MAX,
    amp_init_scale  = 20.0,  # u⁺ scale: start below DNS everywhere; network learns y-dependent profile
    mean_velocity   = mean_vel,
    reynolds_stress = rs_target,
    rng             = Xoshiro(SEED),
)
println("\nLearnedSEMBox: $(length(box.eddies)) eddies × $N_SCALES scale levels, ",
        "$(length(ps)) parameters")

# Box transit time in wall-time steps
x_range   = box.x_lim[2] - box.x_lim[1]   # δ-units
n_transit = ceil(Int, x_range / (U_cl * DT))
println("  Box x-range: $(round(x_range, digits=3)) δ  →  transit ≈ $n_transit steps",
        "  (Δt⁺ = $(round(DT, sigdigits=3)))")

# ------------------------------------------------------------------------------
# 3.  Inlet evaluation grid — non-uniform in y⁺, denser near the wall
#
# Statistics are averaged over all inlet points within ±σ_y of each y_prof
# position. A y⁺-log-spaced grid ensures we resolve both the near-wall
# region (y⁺ ≈ 10–100) and the channel core.
# ------------------------------------------------------------------------------

# 10 non-uniform y positions: log-spaced in y⁺ from 5 to 1900
#   y_lsem = 1 - y⁺/Re_τ  (wall = ±1, centreline = 0)
y_plus_eval = round.(Int, exp.(range(log(5.0), log(float(RE_TAU) - 100); length=10)))
y_eval_pos  = [1.0 - yp / RE_TAU for yp in y_plus_eval]  # positive half only
y_eval      = vcat(-reverse(y_eval_pos), y_eval_pos)      # symmetric

N_Z_EVAL = 41
z_eval   = collect(range(-1.0, 1.0, N_Z_EVAL))  # spacing = 0.05δ = σ_min → resolves smallest eddies

inlet_pts = zeros(Float64, 3, length(y_eval) * N_Z_EVAL)
let idx = 1
    for yi in y_eval, zi in z_eval
        inlet_pts[2, idx] = yi;  inlet_pts[3, idx] = zi
        idx += 1
    end
end
println("Inlet grid: $(size(inlet_pts, 2)) points  ($(length(y_eval))×$(N_Z_EVAL))")

# Divergence sample points (scattered in the near-inlet volume)
rng_div = Xoshiro(SEED + 1)
div_pts = zeros(Float64, 3, 30)
for i in 1:30
    div_pts[1, i] = (rand(rng_div) - 0.5) * 0.4
    div_pts[2, i] = rand(rng_div) * 1.8 - 0.9
    div_pts[3, i] = rand(rng_div) * 5.0 - 2.5
end

# ------------------------------------------------------------------------------
# 4.  Loss functions — evaluated on the POSITIVE half-channel only
#
# The DNS data is stored for y/δ ∈ [0, 1] (half-channel; symmetric).
# The interpolators fold negative-y queries via η = 1 - |y/δ|, so training at
# both y and -y evaluates the same target redundantly. Restricting to y ≥ 0 halves
# the loss evaluation cost and removes the redundant gradient signal.
# ------------------------------------------------------------------------------

# Evaluate RS loss at the exact inlet y-levels with a tight matching radius.
# Using the broad default radius (2*domain_height/10 = 0.48δ) would group points
# spanning y⁺=5 to y⁺=880 into one estimate, giving a heavily biased R11.
# sigma_match = half-spacing in y_eval_pos ensures each level is isolated.
y_loss_pts  = y_eval_pos
sigma_match = minimum(diff(sort(y_eval_pos))) / 2 * 1.1

# Note: MeanVelocityLoss is intentionally omitted here.
# rollout_lsem returns SEM *fluctuations* (zero-mean by construction), while
# MeanVelocityLoss compares the time-average against the DNS mean profile (U⁺≈22).
# The mismatch produces a spurious O(U⁺²) loss that dominates and pollutes gradients.
losses = AbstractSEMLoss[
    ReynoldsStressLoss(rs_target, y_loss_pts; weight = 1.0, sigma_match = sigma_match),
    DivergenceFreeLoss(div_pts;               weight = 0.05),
]

# ------------------------------------------------------------------------------
# 5.  Statistics helper — with warm-up to flush initial eddies
# ------------------------------------------------------------------------------

function compute_stats(box, ps, st, inlet_pts, y_pts, T_warmup, T_stat, dt, rng)
    N = length(box.eddies)
    T = Float64
    P = size(inlet_pts, 2)

    warmup_noise = presample_noise(rng, N, T_warmup, T)
    _, (pos_w, amp_w, scl_w) = rollout_lsem(box, ps, st, inlet_pts, dt, T_warmup, warmup_noise)

    orig_pos = copy(box.eddies.positions)
    orig_amp = copy(box.eddies.amplitudes)
    orig_scl = copy(box.eddies.scales)
    box.eddies.positions  .= pos_w
    box.eddies.amplitudes .= amp_w
    box.eddies.scales     .= scl_w

    stat_noise = presample_noise(rng, N, T_stat, T)
    u_series, _ = rollout_lsem(box, ps, st, inlet_pts, dt, T_stat, stat_noise)

    box.eddies.positions  .= orig_pos
    box.eddies.amplitudes .= orig_amp
    box.eddies.scales     .= orig_scl

    T_len = length(u_series)

    # Matching width: since y_pts == y_eval_pos (inlet grid), half-spacing
    # gives exactly the right radius to capture each y-level without mixing.
    Δy = minimum(diff(sort(y_pts))) / 2 * 1.1

    n_y = length(y_pts)
    R11 = fill(NaN, n_y);  R22 = fill(NaN, n_y)
    R33 = fill(NaN, n_y);  R12 = fill(NaN, n_y)
    U1  = fill(NaN, n_y)

    for (k, y_tgt) in enumerate(y_pts)
        idx = [j for j in 1:P if abs(inlet_pts[2,j] - y_tgt) < Δy]
        isempty(idx) && continue
        M    = T_len * length(idx)
        u1_m = sum(u_series[t][j][1] for t in 1:T_len for j in idx) / M
        u2_m = sum(u_series[t][j][2] for t in 1:T_len for j in idx) / M
        u3_m = sum(u_series[t][j][3] for t in 1:T_len for j in idx) / M
        U1[k]  = u1_m
        R11[k] = sum((u_series[t][j][1]-u1_m)^2 for t in 1:T_len for j in idx) / M
        R22[k] = sum((u_series[t][j][2]-u2_m)^2 for t in 1:T_len for j in idx) / M
        R33[k] = sum((u_series[t][j][3]-u3_m)^2 for t in 1:T_len for j in idx) / M
        R12[k] = sum((u_series[t][j][1]-u1_m)*(u_series[t][j][2]-u2_m)
                      for t in 1:T_len for j in idx) / M
    end
    return (; U1, R11, R22, R33, R12)
end

function compute_div_rms(pos, amp, scl, div_pts)
    divs = divergence_lsem_batched(div_pts, pos, amp, scl)
    return sqrt(mean(abs2, divs))
end

# ------------------------------------------------------------------------------
# 6.  Baseline statistics (before training)
# ------------------------------------------------------------------------------

# Profile points aligned with inlet grid (guarantees compute_stats finds matching points)
y_plus_prof = y_plus_eval
y_prof      = y_eval_pos

R11_tgt = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[1,1] for y in y_prof]
R22_tgt = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[2,2] for y in y_prof]
R33_tgt = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[3,3] for y in y_prof]
R12_tgt = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[1,2] for y in y_prof]
U1_tgt  = [_Umean(mean_vel, y) for y in y_prof]

# For continuous DNS reference curves, use 200 log-spaced y⁺ points
y_plus_dns  = exp.(range(log(1.0), log(float(RE_TAU)); length=200))
y_dns       = [1.0 - yp / RE_TAU for yp in y_plus_dns]
R11_dns_cont = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[1,1] for y in y_dns]
R22_dns_cont = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[2,2] for y in y_dns]
R33_dns_cont = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[3,3] for y in y_dns]
R12_dns_cont = [reynolds_stress_tensor(rs_target, 0.0, y, 0.0, 0.0)[1,2] for y in y_dns]
U1_dns_cont  = [_Umean(mean_vel, y) for y in y_dns]

println("\nComputing baseline statistics (with warm-up) …")
T_WARMUP = 2*n_transit
T_STAT   = 80
stats_before = compute_stats(box, ps, st, inlet_pts, y_prof, T_WARMUP, T_STAT, DT, Xoshiro(SEED+10))

div_rms_before = compute_div_rms(box.eddies.positions, box.eddies.amplitudes, box.eddies.scales, div_pts)

err11_before = mean(abs.(filter(isfinite, stats_before.R11 .- R11_tgt)) ./
                    (filter(isfinite, R11_tgt .+ 0 .*stats_before.R11) .+ 1e-12)) * 100
@printf("Before training — mean relative R⁺₁₁ error: %.1f %%\n", err11_before)
@printf("                 divergence RMS: %.4e\n", div_rms_before)

# ------------------------------------------------------------------------------
# 7.  Training
# ------------------------------------------------------------------------------

# Warm-up budget: 2 × transit time ensures every eddy cycles through the network
# at least twice before the gradient window, so no random initial amplitudes
# pollute the gradient tape.
T_WARMUP_TRAIN = 2 * n_transit

println("\nTraining for $EPOCHS epochs (T_sim=$T_SIM, trunc=$TRUNC, warmup=$T_WARMUP_TRAIN, Δt⁺=$(round(DT,sigdigits=3)), lr=$LR) …")
flush(stdout)

# Metal GPU: uncomment and set DEVICE = Lux.gpu_device()
DEVICE = identity   # CPU

loss_history = Float64[]
t_start      = time()

ps_trained = train_lsem!(
    box, ps, st, losses, inlet_pts;
    dt             = DT,
    T_sim          = T_SIM,
    epochs         = EPOCHS,
    lr             = LR,
    truncate_every = TRUNC,
    T_warmup       = T_WARMUP_TRAIN,
    clip_grad_norm = 1.0,
    device         = DEVICE,
    callback       = (epoch, loss, _) -> begin
        push!(loss_history, loss)
        if epoch % 50 == 0
            t_ep = (time() - t_start) / epoch
            @printf("  epoch %3d / %d   loss = %.5f   (%.1f s/epoch)\n",
                    epoch, EPOCHS, loss, t_ep)
            flush(stdout)
        end
    end,
)

t_elapsed = time() - t_start
@printf("Training complete in %.1f min.  Final loss: %.6f\n",
        t_elapsed/60, loss_history[end])

# ------------------------------------------------------------------------------
# 8.  Post-training statistics
# ------------------------------------------------------------------------------

println("\nComputing post-training statistics (with warm-up) …")
stats_after = compute_stats(box, ps_trained, st, inlet_pts, y_prof, T_WARMUP, T_STAT, DT, Xoshiro(SEED+20))

eval_noise  = presample_noise(Xoshiro(SEED+30), length(box.eddies), T_WARMUP, Float64)
_, (pos_ev, amp_ev, scl_ev) = rollout_lsem(box, ps_trained, st, inlet_pts, DT, T_WARMUP, eval_noise)
div_rms_after = compute_div_rms(pos_ev, amp_ev, scl_ev, div_pts)

err11_after = mean(abs.(filter(isfinite, stats_after.R11 .- R11_tgt)) ./
                   (filter(isfinite, R11_tgt .+ 0 .*stats_after.R11) .+ 1e-12)) * 100
@printf("After training  — mean relative R⁺₁₁ error: %.1f %%\n", err11_after)
@printf("                  divergence RMS: %.4e\n", div_rms_after)
@printf("Improvement: %.1f pp\n", err11_before - err11_after)

# ------------------------------------------------------------------------------
# 9.  Plots  — x-axis is y⁺ (log scale) for all profiles
# ------------------------------------------------------------------------------

println("\nGenerating plots …")

dns_col    = :black
before_col = RGBf(0.27, 0.51, 0.71)   # steelblue
after_col  = RGBf(0.86, 0.08, 0.24)   # crimson

# Helper: y⁺ from LSEM y-coordinate (y in δ-units, wall at ±1)
yplus(y) = (1.0 - abs(y)) * RE_TAU

# y⁺ arrays for plotting
yp_prof    = yplus.(y_prof)    # scatter points (matched to inlet grid)
yp_dns     = yplus.(y_dns)     # continuous DNS curve

# ── 9a. Training loss curve ───────────────────────────────────────────────────
fig_loss = Figure(size=(720, 380))
ax_loss  = Makie.Axis(fig_loss[1,1];
          xlabel = "Epoch",
          ylabel = "Total loss  (plus units)",
          title  = "LSEM training loss  Re_τ=$RE_TAU  ($N_EDDIES eddies, $N_SCALES scale levels)")
lines!(ax_loss, 1:length(loss_history), loss_history; color=:darkgreen, linewidth=1.5)
CairoMakie.save(joinpath(out_dir, "loss_curve.png"), fig_loss; px_per_unit=2)
println("  saved loss_curve.png")

# ── 9b. Reynolds stress profiles  (y⁺ log scale) ─────────────────────────────
fig_rs = Figure(size=(1000, 820))

function rs_panel!(fig, r, c, lbl, dns_cont, tgt, bef, aft)
    ax = Makie.Axis(fig[r,c];
          xlabel = "y⁺  (distance from wall)",
          ylabel = "u⁺²",
          title  = lbl,
          xscale = log10,
          xticks = ([5, 10, 30, 100, 300, 1000, 2000],
                    ["5", "10", "30", "100", "300", "1000", "2000"]),
          xminorticksvisible = true,
          xminorgridvisible  = true)
    # Continuous DNS reference
    lines!(ax, yp_dns, dns_cont; color=(dns_col, 0.4), linewidth=2)
    # Scatter at profile points
    scatter!(ax, yp_prof, tgt;  color=dns_col,    markersize=7, label="DNS target")
    valid_b = .!isnan.(bef)
    valid_a = .!isnan.(aft)
    scatter!(ax, yp_prof[valid_b], bef[valid_b]; color=before_col, marker=:utriangle, markersize=9, label="LSEM before")
    scatter!(ax, yp_prof[valid_a], aft[valid_a]; color=after_col,  marker=:diamond,   markersize=9, label="LSEM after")
    return ax
end

ax11 = rs_panel!(fig_rs, 1, 1, "R⁺₁₁  streamwise variance",
                 R11_dns_cont, R11_tgt, stats_before.R11, stats_after.R11)
axislegend(ax11; position=:lt, labelsize=11)
rs_panel!(fig_rs, 1, 2, "R⁺₂₂  wall-normal variance",
          R22_dns_cont, R22_tgt, stats_before.R22, stats_after.R22)
rs_panel!(fig_rs, 2, 1, "R⁺₃₃  spanwise variance",
          R33_dns_cont, R33_tgt, stats_before.R33, stats_after.R33)
rs_panel!(fig_rs, 2, 2, "R⁺₁₂  shear stress",
          R12_dns_cont, R12_tgt, stats_before.R12, stats_after.R12)

Label(fig_rs[0,:], "Reynolds stress profiles — LSEM vs DNS  Re_τ=$RE_TAU  (plus units, log y⁺ scale)";
      fontsize=14, font=:bold)
CairoMakie.save(joinpath(out_dir, "reynolds_stress_profiles.png"), fig_rs; px_per_unit=2)
println("  saved reynolds_stress_profiles.png")

# ── 9c. Mean streamwise velocity  (law-of-the-wall reference) ─────────────────
fig_mv = Figure(size=(640, 460))
ax_mv  = Makie.Axis(fig_mv[1,1];
              xlabel = "y⁺",
              ylabel = "⟨U₁⁺⟩",
              title  = "Mean streamwise velocity  Re_τ=$RE_TAU  (plus units)",
              xscale = log10,
              xticks = ([1, 5, 30, 100, 300, 1000, 2000],
                        ["1", "5", "30", "100", "300", "1000", "2000"]),
              xminorticksvisible = true,
              xminorgridvisible  = true)

# Law-of-the-wall references
yp_law = exp.(range(log(1.0), log(float(RE_TAU)); length=200))
lines!(ax_mv, yp_law, yp_law;             color=(:gray, 0.5), linewidth=1, linestyle=:dot,  label="U⁺ = y⁺  (viscous sublayer)")
lines!(ax_mv, yp_law, log.(yp_law)./0.41 .+ 5.2; color=(:gray, 0.5), linewidth=1, linestyle=:dash, label="Log law  (κ=0.41, B=5.2)")

# DNS and LSEM
lines!(ax_mv, yp_dns, U1_dns_cont; color=(dns_col, 0.4), linewidth=2)
scatter!(ax_mv, yp_prof, U1_tgt;           color=dns_col,    markersize=7, label="DNS")
valid_b = .!isnan.(stats_before.U1)
valid_a = .!isnan.(stats_after.U1)
scatter!(ax_mv, yp_prof[valid_b], stats_before.U1[valid_b]; color=before_col, marker=:utriangle, markersize=9, label="LSEM before")
scatter!(ax_mv, yp_prof[valid_a], stats_after.U1[valid_a];  color=after_col,  marker=:diamond,   markersize=9, label="LSEM after")
axislegend(ax_mv; position=:lt, labelsize=11)
CairoMakie.save(joinpath(out_dir, "mean_velocity.png"), fig_mv; px_per_unit=2)
println("  saved mean_velocity.png")

# ── 9d. Divergence per sample point ───────────────────────────────────────────
div2_before = divergence_lsem_batched(
    div_pts, box.eddies.positions, box.eddies.amplitudes, box.eddies.scales) .^ 2
div2_after  = divergence_lsem_batched(div_pts, pos_ev, amp_ev, scl_ev) .^ 2

fig_div = Figure(size=(740, 400))
ax_div  = Makie.Axis(fig_div[1,1];
               xlabel = "Sample point index",
               ylabel = "|∇·u⁺|²",
               title  = "Divergence penalty  Re_τ=$RE_TAU  (plus units)")
scatter!(ax_div, 1:length(div2_before), div2_before;
         color=before_col, markersize=9,
         label="Initial  (rms=$(round(sqrt(mean(div2_before)), sigdigits=3)))")
scatter!(ax_div, 1:length(div2_after),  div2_after;
         color=after_col,  markersize=9,
         label="After training  (rms=$(round(sqrt(mean(div2_after)), sigdigits=3)))")
axislegend(ax_div; position=:rt)
CairoMakie.save(joinpath(out_dir, "divergence_penalty.png"), fig_div; px_per_unit=2)
println("  saved divergence_penalty.png")

# ── 9e. Loss curve with log scale ─────────────────────────────────────────────
fig_loss2 = Figure(size=(720, 380))
ax_ll = Makie.Axis(fig_loss2[1,1];
          xlabel="Epoch", ylabel="Total loss  (log scale)",
          title ="LSEM training loss  Re_τ=$RE_TAU",
          yscale=log10)
lines!(ax_ll, 1:length(loss_history), loss_history; color=:darkgreen, linewidth=1.5)
CairoMakie.save(joinpath(out_dir, "loss_curve_log.png"), fig_loss2; px_per_unit=2)
println("  saved loss_curve_log.png")

# ------------------------------------------------------------------------------
# 10.  Markdown summary
# ------------------------------------------------------------------------------

err22_before = mean(abs.(filter(isfinite, stats_before.R22 .- R22_tgt)) ./
                    (filter(isfinite, R22_tgt .+ 0 .*stats_before.R22) .+ 1e-12)) * 100
err22_after  = mean(abs.(filter(isfinite, stats_after.R22  .- R22_tgt)) ./
                    (filter(isfinite, R22_tgt .+ 0 .*stats_after.R22)  .+ 1e-12)) * 100
err33_before = mean(abs.(filter(isfinite, stats_before.R33 .- R33_tgt)) ./
                    (filter(isfinite, R33_tgt .+ 0 .*stats_before.R33) .+ 1e-12)) * 100
err33_after  = mean(abs.(filter(isfinite, stats_after.R33  .- R33_tgt)) ./
                    (filter(isfinite, R33_tgt .+ 0 .*stats_after.R33)  .+ 1e-12)) * 100

loss_init  = loss_history[1]
loss_final = loss_history[end]

md = """
# LSEM Channel Flow — Results Summary

**Configuration:**
| Parameter | Value |
|-----------|-------|
| Re_τ | $RE_TAU |
| u_τ | $U_TAU m/s |
| Unit system | wall (plus) units — u⁺ = u/u_τ,  t⁺ = t·u_τ/δ |
| N_eddies | $N_EDDIES across $N_SCALES Kolmogorov scale levels |
| Scale range | $(SIGMA_MIN)–$(SIGMA_MAX) δ  ($(round(Int, SIGMA_MIN*RE_TAU))–$(round(Int, SIGMA_MAX*RE_TAU)) wall units) |
| Hidden width | $HIDDEN |
| T_sim | $T_SIM (truncated BPTT window: $TRUNC, warmup: $T_WARMUP_TRAIN) |
| Δt⁺ | $(round(DT, sigdigits=3)) wall time units |
| Epochs | $EPOCHS |
| Learning rate | $LR |
| Inlet grid | $(length(y_eval))×$(N_Z_EVAL) = $(size(inlet_pts,2)) points (log-spaced in y⁺) |
| Loss eval | RS at $(length(y_loss_pts)) inlet y-levels (σ_match=$(round(sigma_match,sigdigits=2)) δ) |
| Training time | $(round(t_elapsed/60, digits=1)) min CPU |

Statistics are evaluated with a $(T_WARMUP)-step warm-up rollout
(≈ $(round(T_WARMUP*DT, digits=3)) t⁺ ≈ $(round(T_WARMUP/n_transit, digits=1)) box transits)
followed by $T_STAT velocity sampling steps.

---

## Training loss

Loss decreased from **$(round(loss_init, sigdigits=3))** → **$(round(loss_final, sigdigits=3))**
($(round(loss_init/loss_final, digits=1))× reduction over $EPOCHS epochs).

![Loss curve](loss_curve.png)
![Loss curve (log)](loss_curve_log.png)

---

## Reynolds stress profiles  (log y⁺ scale, plus units)

![Reynolds stress](reynolds_stress_profiles.png)

| Component | Before MAPE | After MAPE | Improvement |
|-----------|:-----------:|:----------:|:-----------:|
| R⁺₁₁ (streamwise) | $(round(err11_before,digits=1)) % | $(round(err11_after,digits=1)) % | $(round(err11_before-err11_after,digits=1)) pp |
| R⁺₂₂ (wall-normal) | $(round(err22_before,digits=1)) % | $(round(err22_after,digits=1)) % | $(round(err22_before-err22_after,digits=1)) pp |
| R⁺₃₃ (spanwise) | $(round(err33_before,digits=1)) % | $(round(err33_after,digits=1)) % | $(round(err33_before-err33_after,digits=1)) pp |

*MAPE = mean absolute percentage error over profile points with valid statistics.*

---

## Mean velocity profile

![Mean velocity](mean_velocity.png)

---

## Divergence

![Divergence](divergence_penalty.png)

|   | Divergence RMS |
|---|:--------------:|
| Before training | $(round(div_rms_before, sigdigits=3)) |
| After training  | $(round(div_rms_after,  sigdigits=3)) |
| Reduction       | $(round(div_rms_before/max(div_rms_after,1e-30), digits=1))× |

---

## Notes

- Plus-unit training gives O(1–100) loss gradients vs O(10⁻⁶) in physical units.
- Multi-scale Kolmogorov init distributes eddies over $N_SCALES log-spaced levels
  (N_m ∝ σ_m^{-4/3}), covering y⁺ ≈ $(round(Int,SIGMA_MIN*RE_TAU))–$(round(Int,SIGMA_MAX*RE_TAU)).
- Half-channel loss evaluation (y ≥ 0) removes symmetric redundancy.
- Metal GPU: uncomment `using Metal` and set `DEVICE = Lux.gpu_device()` in train_lsem! call.
"""

open(joinpath(out_dir, "summary.md"), "w") do io
    write(io, md)
end
println("  saved summary.md")

println("\nAll outputs written to: $out_dir")
println("Done.")
