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
"""

using SyntheticEddyMethod
using Printf

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
const x_inlet = -0.27125        # m  – inlet plane location
const y_min   =  0.031          # m
const y_max   =  0.2635         # m
const z_min   = -0.02325        # m
const z_max   =  0.02325        # m
const y_wall_layer = y_min + 0.0015   # 1.5 mm near-wall region (zero mean U)

# ---------------------------------------------------------------------------
# Flow parameters
# ---------------------------------------------------------------------------
const U0  = 10.0                # mean streamwise velocity (m/s)
const TI  = 0.054               # turbulence intensity (5.4 %)
const u_rms = U0 * TI           # 0.54 m/s  →  u'^2 = 0.2916 m²/s²

# ---------------------------------------------------------------------------
# SEM parameters – multi-scale cascade
#   σ_min: smallest eddies (~1 mm, viscous/buffer layer)
#   σ_max: largest eddies (~10 % of domain height)
#   n_scales: number of log-spaced scale levels
#   energy_spectrum: :kolmogorov → N_m ∝ σ_m^{-4/3} so E_m ∝ σ_m^{5/3}
# ---------------------------------------------------------------------------
const σ_min = 0.003             # m  – smallest eddy length scale
const σ_max = 0.018            # m  – largest  eddy length scale (~10 % of H)
const n_scales = 6              # discrete scale levels (log-spaced)

# ---------------------------------------------------------------------------
# Sampling grid on the inlet plane
# ---------------------------------------------------------------------------
const ny, nz = 600, 100           # grid resolution; adjust to match OF mesh density
Y = collect(range(y_min, y_max; length=ny))
Z = collect(range(z_min, z_max; length=nz))

# Build 3×N matrix of (x, y, z) sampling points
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
# Multi-scale VirtualBox: single box, eddies at 6 log-spaced scales,
# Kolmogorov-weighted density so E_m ∝ σ_m^{5/3}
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
const dt      = 2.5e-6            # s  (dt ≈ σ_min / U0 = 2e-4 s is the SEM CFL at smallest scale)
const n_steps = 10000             # total simulation time = n_steps * dt

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
output_file = joinpath(@__DIR__, "inlet_turbulence.h5")

println("Sampling $(n_steps) snapshots on $(n_points) points …")
@time sample_timeVaryingH5!(output_file, box, points, dt, n_steps)
println("Written to: ", output_file)

# ---------------------------------------------------------------------------
# Quick sanity check: print TI from the first snapshot of a central point
# ---------------------------------------------------------------------------
using Statistics

# re-initialise box to reproduce the same sequence
box2 = VirtualBox(
    [x_inlet], Y, Z, (σ_min, σ_max);
    n_scales        = n_scales,
    energy_spectrum = :kolmogorov,
    mean_velocity   = mean_vel,
    reynolds_stress = reynolds_stress,
)

n_check = 500
u_hist  = [zeros(3) for _ in 1:n_check]
mid_pt  = [x_inlet, 0.5*(y_min+y_max), 0.0]

for t in 1:n_check
    compute_uSEM!(u_hist[t], mid_pt, box2)
    convect_eddies!(box2, dt)
end

u_mean  = mean(v[1] for v in u_hist)
u_fluc  = std(v[1] for v in u_hist)
TI_meas = u_fluc / U0

@printf "Measured TI at domain centre: %.2f %%  (target %.2f %%)\n" (TI_meas*100) (TI*100)
@printf "Measured Ux mean:             %.3f m/s (target %.3f m/s)\n" u_mean U0
