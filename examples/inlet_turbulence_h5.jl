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

GPU path: uses KernelAbstractions + Metal (Apple Silicon).
  - Eddy loop runs on the GPU in Float32.
  - convect_eddies! runs on the CPU after each snapshot; updated positions are
    re-uploaded to the GPU.
  - Mean velocities are precomputed once on the CPU (they are time-independent).
"""

using SyntheticEddyMethod
using Metal
using Printf
using HDF5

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
# GPU setup (Metal, Float32)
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

backend  = MetalBackend()
N_eddies = length(box.eddies)

# Static GPU arrays — uploaded once; these never change.
# length_scales and pts are fixed for the whole simulation.
ls_d     = MtlArray(Float32.(box.eddies.length_scales))
pts_d    = MtlArray(Float32.(points))
u_mean_d = MtlArray(u_mean_f32)
vel_d    = MtlArray{Float32}(undef, 3, n_points)

# Dynamic GPU arrays — re-uploaded after each convect_eddies! call.
# Scales never change (convect_eddies! only moves positions), so ls_d stays valid.
pos_d    = MtlArray(Float32.(box.eddies.positions))
eps_d    = MtlArray(box.eddies.intensities)   # Int8, no precision loss

# CPU staging buffers (avoid per-step heap allocation)
pos_f32  = Matrix{Float32}(undef, 3, N_eddies)  # position conversion buffer
vel_f32  = Matrix{Float32}(undef, 3, n_points)  # GPU → CPU transfer buffer
vel_f64  = Matrix{Float64}(undef, 3, n_points)  # Float32 → Float64 for HDF5

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
output_file = joinpath(@__DIR__, "inlet_turbulence.h5")
println("Sampling $(n_steps) snapshots on $(n_points) points (Metal GPU, Float32) …")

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
# convect_eddies! always runs on the CPU: it uses box.rng (a CPU RNG), writes
# into box.eddies.positions (a CPU Matrix{Float64}), and dispatches Julia
# functions that are not compiled for Metal.  It is also O(N_eddies) ≈ 1850
# operations per step — tiny compared to the O(N_eddies × N_pts) snapshot —
# so keeping it on the CPU has no meaningful impact on throughput.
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

ls_d2      = MtlArray(Float32.(box2.eddies.length_scales))
pts_mid_d  = MtlArray(mid_pt_f32)
umean_mid_d = MtlArray(u_mean_mid)
vel_mid_d  = MtlArray{Float32}(undef, 3, 1)
pos_d2     = MtlArray(Float32.(box2.eddies.positions))
eps_d2     = MtlArray(box2.eddies.intensities)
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
