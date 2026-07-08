"""
Generate a synthetic turbulent inlet condition for the `timeVaryingH5MappedFixedValue`
OpenFOAM boundary condition (https://github.com/STFS-TUDa/timeVaryingH5MappedFixedValue).

Inlet plane:  x = -0.27125 m
y range:      [0.031, 0.2635] m
z range:      [-0.02325, 0.02325] m

Flow:
  - Mean velocity (10, 0, 0) m/s, except in the first 1.5 mm from y_min where
    the mean is zero (near-wall modelling region with no-slip imposed on the mean).
  - Isotropic turbulence with TI = 5.4% throughout the full domain.

GPU path: uses KernelAbstractions — backend is auto-detected at startup.
  - CUDA  (cluster/Linux):  requires CUDA.jl   in the active Julia environment.
  - Metal (Apple Silicon):  requires Metal.jl   in the active Julia environment.
  - CPU fallback:           used when neither GPU package is loadable.
  - Eddy loop runs on the GPU in Float32; convect_eddies! runs on the CPU and
    updated positions are re-uploaded each step.
  - Mean velocities are precomputed once on the CPU (they are time-independent).
"""

using SyntheticEddyMethod
using Printf
using HDF5
using CairoMakie
using FFTW

# ---------------------------------------------------------------------------
# GPU backend — auto-detected: CUDA → Metal → CPU
# CUDABackend / MetalBackend / CPU are from KernelAbstractions (already loaded).
# CuArray / MtlArray come from CUDA.jl / Metal.jl loaded conditionally below.
# ---------------------------------------------------------------------------
const _CUDA_OK  = !isnothing(Base.find_package("CUDA"))
const _METAL_OK = !isnothing(Base.find_package("Metal"))
_CUDA_OK                && @eval using CUDA
(_METAL_OK && !_CUDA_OK) && @eval using Metal

const (gpu_array, backend) = if _CUDA_OK
    println("GPU backend: CUDA")
    (x -> CuArray(x),  CUDABackend())
elseif _METAL_OK
    println("GPU backend: Metal")
    (x -> MtlArray(x), MetalBackend())
else
    println("GPU backend: CPU (no CUDA or Metal found)")
    (identity,          CPU())
end

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
const x_inlet      = -0.27125        # m  – inlet plane location
const y_min        =  0.031          # m
const y_max        =  0.2635         # m
const z_min        = -0.02325        # m
const z_max        =  0.02325        # m
const y_wall_layer = y_min + 0.0015  # 1.5 mm near-wall region (zero mean U)

# ---------------------------------------------------------------------------
# Flow parameters
# ---------------------------------------------------------------------------
const U0    = 10.0                   # mean streamwise velocity (m/s)
const TI    = 0.054                  # turbulence intensity (5.4 %)
const u_rms = U0 * TI                # 0.54 m/s  →  u'^2 = 0.2916 m²/s²

# ---------------------------------------------------------------------------
# SEM parameters – multi-scale cascade
# ---------------------------------------------------------------------------
const σ_min    = 0.003               # m  – smallest eddy length scale
const σ_max    = 0.018               # m  – largest  eddy length scale (~10 % of H)
const n_scales = 6                   # discrete scale levels (log-spaced)

# ---------------------------------------------------------------------------
# Sampling grid on the inlet plane
# ---------------------------------------------------------------------------
const ny, nz = 600, 100
Y = collect(range(y_min, y_max; length = ny))
Z = collect(range(z_min, z_max; length = nz))

n_points = ny * nz
points   = Matrix{Float64}(undef, 3, n_points)
let idx = 1
    for j in 1:ny, k in 1:nz
        points[1, idx] = x_inlet
        points[2, idx] = Y[j]
        points[3, idx] = Z[k]
        idx += 1
    end
end

# ---------------------------------------------------------------------------
# Mean velocity: uniform (10,0,0) except in first 1.5 mm (zero mean)
# ---------------------------------------------------------------------------
mean_vel = StepMeanVelocity(y_wall_layer, U0)

# ---------------------------------------------------------------------------
# Reynolds stress: isotropic, same everywhere including the wall layer
# ---------------------------------------------------------------------------
R_ij = Float64[u_rms^2  0        0;
               0        u_rms^2  0;
               0        0        u_rms^2]
reynolds_stress = ConstantReynoldsStress(R_ij)

# ---------------------------------------------------------------------------
# Multi-scale VirtualBox
# ---------------------------------------------------------------------------
box = VirtualBox(
    [x_inlet], Y, Z, (σ_min, σ_max);
    n_scales        = n_scales,
    energy_spectrum = :kolmogorov,
    mean_velocity   = mean_vel,
    reynolds_stress = reynolds_stress,
)
println("Multi-scale box: $(length(box.eddies)) eddies across $n_scales scales ",
        "($(σ_min*1e3) – $(σ_max*1e3) mm)")

# ---------------------------------------------------------------------------
# Time discretisation
# ---------------------------------------------------------------------------
const dt      = 0.5e-6               # s
const n_steps = 30000

# ---------------------------------------------------------------------------
# GPU setup (Float32)
# ---------------------------------------------------------------------------
# Mean velocity at each sampling point is time-independent for StepMeanVelocity,
# so it is precomputed once on the CPU and uploaded to the GPU.
u_mean_f32 = let m = zeros(Float32, 3, n_points)
    for i in 1:n_points
        mv = mean_velocity(mean_vel, points[1, i], points[2, i], points[3, i], Float64(box.t))
        m[1, i] = Float32(mv[1])
        m[2, i] = Float32(mv[2])
        m[3, i] = Float32(mv[3])
    end
    m
end

N_eddies = length(box.eddies)

# Static GPU arrays — uploaded once; these never change.
# length_scales and pts are fixed for the whole simulation.
ls_d     = gpu_array(Float32.(box.eddies.length_scales))
pts_d    = gpu_array(Float32.(points))
u_mean_d = gpu_array(u_mean_f32)
vel_d    = similar(pts_d, Float32, 3, n_points)

# Dynamic GPU arrays — re-uploaded after each convect_eddies! call.
# Scales never change (convect_eddies! only moves positions), so ls_d stays valid.
pos_d    = gpu_array(Float32.(box.eddies.positions))
eps_d    = gpu_array(box.eddies.intensities)   # Int8, no precision loss

# CPU staging buffers (avoid per-step heap allocation)
pos_f32  = Matrix{Float32}(undef, 3, N_eddies)  # position conversion buffer
vel_f32  = Matrix{Float32}(undef, 3, n_points)  # GPU → CPU transfer buffer
vel_f64  = Matrix{Float64}(undef, 3, n_points)  # Float32 → Float64 for HDF5

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
output_file = joinpath(@__DIR__, "inlet_turbulence.h5")
println("Sampling $(n_steps) snapshots on $(n_points) points (GPU Float32) …")

t_wall = time()

h5open(output_file, "w") do f
    f["coordinates"] = Matrix{Float64}(points)
    f["times"]       = [box.t + (s - 1) * Float64(dt) for s in 1:n_steps]

    # Julia (3, N, T) → HDF5.jl stores as C [T, N, 3]; BC reads as [T, N, 3]
    ds_data = create_dataset(f, "data", datatype(Float64),
                             dataspace(3, n_points, n_steps))

    for step in 1:n_steps
        # GPU kernel: one work item per sampling point
        compute_snapshot_ka!(vel_d, pos_d, eps_d, ls_d, pts_d, u_mean_d, box, backend)

        # GPU Float32 → CPU Float32 → CPU Float64 → HDF5
        copyto!(vel_f32, vel_d)
        vel_f64 .= vel_f32
        ds_data[:, :, step] = vel_f64

        # Advance eddy positions on CPU
        convect_eddies!(box, dt)

        # Re-upload only positions and intensities; scales are unchanged so ls_d stays valid.
        # If eddy scales could change (e.g. a learned update), also call recompute_B!(box)
        # and re-upload ls_d here.
        pos_f32 .= box.eddies.positions          # Float64 → Float32
        copyto!(pos_d, pos_f32)
        copyto!(eps_d, box.eddies.intensities)

        if step % 1000 == 0
            elapsed = time() - t_wall
            @printf("  step %5d / %5d  (%.1f s elapsed, %.2f ms/step)\n",
                    step, n_steps, elapsed, elapsed / step * 1000)
        end
    end
end

println("Done in ", round(time() - t_wall; digits = 1), " s")
println("Written to: ", output_file)

# ---------------------------------------------------------------------------
# Quick sanity check: TI from a GPU time series at the domain centre
#
# convect_eddies! always runs on the CPU: it uses box.rng (a CPU RNG) and
# writes into box.eddies.positions (a CPU Matrix{Float64}).  It is also
# O(N_eddies) ≈ 1850 operations per step — tiny compared to the
# O(N_eddies × N_pts) snapshot — so keeping it on the CPU has no impact.
# ---------------------------------------------------------------------------
using Statistics

box2 = VirtualBox(
    [x_inlet], Y, Z, (σ_min, σ_max);
    n_scales        = n_scales,
    energy_spectrum = :kolmogorov,
    mean_velocity   = mean_vel,
    reynolds_stress = reynolds_stress,
)

n_check = 20000
mid_pt  = Float64[x_inlet, 0.5 * (y_min + y_max), 0.0]

# Single-point GPU arrays for the sanity check
mid_pt_f32 = Float32.(reshape(mid_pt, 3, 1))
u_mean_mid = let mv = mean_velocity(mean_vel, mid_pt[1], mid_pt[2], mid_pt[3], 0.0)
    Float32[mv[1]; mv[2]; mv[3];;]   # 3×1 Float32 matrix
end

ls_d2       = gpu_array(Float32.(box2.eddies.length_scales))
pts_mid_d   = gpu_array(mid_pt_f32)
umean_mid_d = gpu_array(u_mean_mid)
vel_mid_d   = similar(pts_mid_d, Float32, 3, 1)
pos_d2      = gpu_array(Float32.(box2.eddies.positions))
eps_d2      = gpu_array(box2.eddies.intensities)
pos_f32_2  = Matrix{Float32}(undef, 3, length(box2.eddies))
vel_mid_buf = zeros(Float32, 3, 1)

u1_hist = zeros(Float32, n_check)

for t in 1:n_check
    compute_snapshot_ka!(vel_mid_d, pos_d2, eps_d2, ls_d2, pts_mid_d, umean_mid_d, box2, backend)
    copyto!(vel_mid_buf, vel_mid_d)
    u1_hist[t] = vel_mid_buf[1, 1]

    # convect_eddies! runs on CPU (see note above), then updated arrays are re-uploaded
    convect_eddies!(box2, dt)
    pos_f32_2 .= box2.eddies.positions
    copyto!(pos_d2, pos_f32_2)
    copyto!(eps_d2, box2.eddies.intensities)
end

u_mean_check = mean(u1_hist)
u_fluc_check = std(u1_hist)
TI_meas      = u_fluc_check / Float32(U0)

@printf("Measured TI at domain centre: %.2f %%  (target %.2f %%)\n",
        TI_meas * 100, TI * 100)
@printf("Measured Ux mean:             %.3f m/s (target %.3f m/s)\n",
        u_mean_check, U0)

# ---------------------------------------------------------------------------
# Energy spectrum  (dedicated CPU single-point time series, subsampled)
#
# The HDF5 simulation uses dt = 0.5 µs (fs = 2 MHz) for spatial accuracy,
# but the highest physically relevant eddy frequency is only
#   f_hi = U₀ / (2 σ_min) ≈ 1 667 Hz
# so the GPU sanity-check series (u1_hist, 20 000 pts at 2 MHz → 10 ms)
# gives Δf ≈ 488 Hz — wider than the entire inertial subrange.
#
# Fix: collect a dedicated CPU series at an effective fs tuned to the SEM:
#   stride_spec = 200 steps  →  fs_eff = 2 MHz / 200 = 10 kHz  (6× Nyquist)
#   n_spec      = 4 000 samples  →  T_obs = 0.4 s = 111 large-eddy turnovers
#   Welch nperseg = 512  →  Δf ≈ 20 Hz → ~70 resolved bins across inertial range
#
# Taylor's hypothesis: k₁ = 2πf/U₀  →  PSD(f) ∝ f^{-5/3} in inertial range.
# Von Kármán 1D longitudinal PSD:
#   Φ₁₁(f) = A · u_rms² · (L_e/U₀) / [1 + (2π·f·L_e/U₀)²]^{5/6}
#   A = 2π / ∫₀^∞ (1+x²)^{-5/6} dx ≈ 2.723  (so ∫₀^∞ Φ₁₁ df = u_rms²)
# ---------------------------------------------------------------------------
println("\nCollecting spectrum time series (CPU, subsampled) …")

stride_spec = 200                           # steps between samples
n_spec      = 4_000                         # samples to collect
fs_spec     = 1.0 / (Float64(dt) * stride_spec)  # effective sampling rate [Hz]

box_spec    = VirtualBox(
    [x_inlet], [0.5 * (y_min + y_max)], [0.0], (σ_min, σ_max);
    n_scales        = n_scales,
    energy_spectrum = :kolmogorov,
    mean_velocity   = mean_vel,
    reynolds_stress = reynolds_stress,
)
let n_warmup = 2 * ceil(Int, 2σ_max / (U0 * Float64(dt)))
    for _ in 1:n_warmup; convect_eddies!(box_spec, dt); end
end

u1_spec = zeros(Float64, n_spec)
u_tmp2  = zeros(3)
pt_spec = [x_inlet, 0.5 * (y_min + y_max), 0.0]
for i in 1:n_spec
    for _ in 1:stride_spec; convect_eddies!(box_spec, dt); end
    compute_uSEM!(u_tmp2, pt_spec, box_spec)
    u1_spec[i] = u_tmp2[1]
end
println("  done  (fs_eff = $(round(Int, fs_spec)) Hz,  T_obs = $(round(n_spec/fs_spec, digits=2)) s)")

u1_fluc  = u1_spec .- mean(u1_spec)

# Welch PSD: 512-point Hanning windows, 50 % overlap → Δf ≈ 20 Hz
nperseg  = 512
noverlap = nperseg ÷ 2
nstep    = nperseg - noverlap
n_segs   = (length(u1_fluc) - nperseg) ÷ nstep + 1
win      = @. 0.5 * (1.0 - cos(2π * (0:nperseg-1) / (nperseg - 1)))  # Hanning
win_pow  = sum(abs2, win)

psd_acc = zeros(nperseg ÷ 2 + 1)
for s in 1:n_segs
    i0 = (s - 1) * nstep + 1
    psd_acc .+= abs2.(rfft(u1_fluc[i0 : i0 + nperseg - 1] .* win)) ./ (fs_spec * win_pow)
end
psd_acc ./= n_segs
psd_acc[2:end-1] .*= 2   # one-sided: double all interior bins

freqs_all = rfftfreq(nperseg, fs_spec)

# Physical frequency range set by the eddy scale cascade
f_inert_lo = U0 / (2 * σ_max)    # ~ lower edge of inertial range  (≈  278 Hz)
f_inert_hi = U0 / (2 * σ_min)    # ~ upper edge of inertial range  (≈ 1667 Hz)
f_plot_lo  = f_inert_lo / 5
f_plot_hi  = f_inert_hi * 5
mask       = (freqs_all .> f_plot_lo) .& (freqs_all .< f_plot_hi)
freqs      = freqs_all[mask]
psd_plt    = psd_acc[mask]

# Von Kármán reference curve
A_vK = 2π / 2.307                           # ≈ 2.723
L_e  = Float64(σ_max)                       # integral length scale
Φ_vK = @. A_vK * u_rms^2 * (L_e / U0) / (1 + (2π * freqs * L_e / U0)^2)^(5/6)

# −5/3 slope pinned to the measured PSD at the inertial-range midpoint
f_mid  = sqrt(f_inert_lo * f_inert_hi)
c_ref  = psd_plt[argmin(abs.(freqs .- f_mid))] * f_mid^(5/3)
f_ref  = exp.(range(log(f_inert_lo * 0.7), log(f_inert_hi * 1.5); length = 80))
psd_ref = @. c_ref * f_ref^(-5/3)

fig_spec = Figure(size = (720, 480))
ax_spec  = Axis(fig_spec[1, 1];
    xlabel = "Frequency  f  [Hz]",
    ylabel = "PSD  [m²/s²/Hz]",
    title  = "Streamwise velocity spectrum — SEM vs Von Kármán  (TI = $(round(Int, TI*100)) %)",
    xscale = log10, yscale = log10,
    xminorticksvisible = true, xminorgridvisible  = true,
    yminorticksvisible = true, yminorgridvisible  = true)

# Shade the inertial subrange
vspan!(ax_spec, f_inert_lo, f_inert_hi; color = (:orange, 0.12), label = "Inertial subrange")
lines!(ax_spec, freqs, psd_plt;
       color = (:steelblue, 0.9), linewidth = 1.5,
       label = "SEM  (Welch, $n_segs segments)")
lines!(ax_spec, freqs, Φ_vK;
       color = :black, linewidth = 1.8, linestyle = :dash,
       label = "Von Kármán  (L_e = σ_max = $(round(Int, σ_max * 1e3)) mm)")
lines!(ax_spec, f_ref, psd_ref;
       color = :firebrick, linewidth = 2.0, linestyle = :dot,
       label = "−5/3 slope")
axislegend(ax_spec; position = :lb)

CairoMakie.save(joinpath(@__DIR__, "energy_spectrum.png"), fig_spec; px_per_unit = 2)
println("  saved energy_spectrum.png")

# ---------------------------------------------------------------------------
# Fluctuation GIF  (CPU-only rollout — no Metal required)
#
# A fresh VirtualBox on a coarser grid is used so the GIF renders quickly
# without touching the main Metal simulation or the HDF5 file.
# ---------------------------------------------------------------------------
println("Generating fluctuation GIF (CPU) …")

gif_ny, gif_nz = 48, 30
Y_gif = collect(range(y_min, y_max; length = gif_ny))
Z_gif = collect(range(z_min, z_max; length = gif_nz))

box_gif = VirtualBox(
    [x_inlet], Y_gif, Z_gif, (σ_min, σ_max);
    n_scales        = n_scales,
    energy_spectrum = :kolmogorov,
    mean_velocity   = mean_vel,
    reynolds_stress = reynolds_stress,
)

# Warm up: 2 transit times so the initial transient is flushed
n_transit_gif = ceil(Int, 2 * σ_max / (U0 * Float64(dt)))
for _ in 1 : 2 * n_transit_gif
    convect_eddies!(box_gif, dt)
end

function fill_fluc!(grid, box, Y, Z, x0)
    u = zeros(3)
    for j in eachindex(Y), k in eachindex(Z)
        compute_uSEM!(u, [x0, Y[j], Z[k]], box)
        grid[j, k] = u[1] - mean_velocity(box.mean_velocity, x0, Y[j], Z[k], box.t)[1]
    end
end

# Animation parameters: 60 frames × 300 steps × 0.5 µs ≈ 9 ms ≈ 2.5 transit times
n_frames = 60
stride   = 300
clim     = 3.0 * u_rms

u1_grid  = zeros(gif_ny, gif_nz)
fill_fluc!(u1_grid, box_gif, Y_gif, Z_gif, x_inlet)

data_obs = Observable(copy(u1_grid'))   # transposed: nz × ny (z on x-axis, y on y-axis)
time_obs = Observable(box_gif.t)

fig_gif = Figure(size = (500, 700))
ax_gif  = Axis(fig_gif[1, 1];
    xlabel  = "z  [m]",
    ylabel  = "y  [m]",
    title   = @lift(@sprintf("u₁'  [m/s]   t = %.3f ms", $time_obs * 1e3)),
    aspect  = DataAspect(),
    xticks  = LinearTicks(3))
hm = heatmap!(ax_gif, Z_gif, Y_gif, data_obs;
              colormap = Reverse(:RdBu), colorrange = (-clim, clim))
Colorbar(fig_gif[1, 2], hm; label = "u₁'  [m/s]")

record(fig_gif, joinpath(@__DIR__, "fluctuations.gif"), 1:n_frames; framerate = 12) do _
    fill_fluc!(u1_grid, box_gif, Y_gif, Z_gif, x_inlet)
    data_obs[] = copy(u1_grid')
    time_obs[] = box_gif.t
    for _ in 1:stride
        convect_eddies!(box_gif, dt)
    end
end
println("  saved fluctuations.gif")
