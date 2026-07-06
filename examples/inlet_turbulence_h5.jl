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
# SEM parameters
# ---------------------------------------------------------------------------
const σ = 0.025                 # eddy length scale (m), ~10 % of domain height

# ---------------------------------------------------------------------------
# Sampling grid on the inlet plane
# ---------------------------------------------------------------------------
const ny, nz = 50, 20           # grid resolution; adjust to match OF mesh density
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
# VirtualBox centred at the inlet plane
# ---------------------------------------------------------------------------
box = VirtualBox(
    [x_inlet], Y, Z, Float64(σ);
    mean_velocity  = mean_vel,
    reynolds_stress = reynolds_stress,
)

# ---------------------------------------------------------------------------
# Time discretisation
# ---------------------------------------------------------------------------
const dt      = 0.001           # s  (Δt ≈ σ / U0 = 0.0025 s is the SEM CFL criterion)
const n_steps = 1000            # 1 s of data at dt = 0.001 s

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
    [x_inlet], Y, Z, Float64(σ);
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
