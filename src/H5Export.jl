"""
    sample_timeVaryingH5!(filename, box, points, dt, n_steps; kwargs...)

Sample the SEM at `points` (3×N matrix) for `n_steps` timesteps with step `dt`
and write the result to an HDF5 file compatible with the OpenFOAM
`timeVaryingH5MappedFixedValue` boundary condition.

The file contains three datasets:
- `coordinates` [N, 3] – (x, y, z) of each sampling point
- `times`       [T]    – time value of each snapshot
- `data`        [T, N, 3] – (Ux, Uy, Uz) at every point and snapshot

# Arguments
- `filename`  : output HDF5 file path
- `box`       : initialised `VirtualBox`
- `points`    : 3×N `AbstractMatrix` of sampling coordinates
- `dt`        : time step (s)
- `n_steps`   : number of snapshots to write

# Keyword arguments
- `compute_fun!`       : velocity function with signature `f!(u, point, box)`
                         (default: `compute_uSEM!`)
- `coordinates_name`   : HDF5 dataset name for coordinates (default `"coordinates"`)
- `times_name`         : HDF5 dataset name for times (default `"times"`)
- `data_name`          : HDF5 dataset name for velocity data (default `"data"`)
"""
function sample_timeVaryingH5!(
    filename::String,
    box::VirtualBox,
    points::AbstractMatrix,
    dt::Real,
    n_steps::Integer;
    compute_fun! = compute_uSEM!,
    coordinates_name::String = "coordinates",
    times_name::String       = "times",
    data_name::String        = "data",
)
    @assert size(points, 1) == 3 "points must be a 3×N matrix"
    n_points = size(points, 2)

    # Julia (3, N) → HDF5.jl reverses to C dims [N, 3], matching BC expectation
    coords = Matrix{Float64}(points)

    t0 = Float64(box.t)
    times_vec = [t0 + (step - 1) * Float64(dt) for step in 1:n_steps]

    # One scratch buffer per thread; thread-safe for ConstantReynoldsStress.
    # InterpolatedChannelReynoldsStressTensor mutates internal state and is NOT thread-safe.
    # Use maxthreadid() because Julia 1.11+ internal threads may have ids > nthreads().
    u_bufs = [zeros(Float64, 3) for _ in 1:Threads.maxthreadid()]
    vel_snapshot = Matrix{Float64}(undef, 3, n_points)

    h5open(filename, "w") do f
        f[coordinates_name] = coords
        f[times_name]       = times_vec

        # Julia (3, N, T) → HDF5.jl reverses to C dims [T, N, 3], matching BC expectation
        ds_data = create_dataset(f, data_name, datatype(Float64),
                                 dataspace(3, n_points, n_steps))

        for step in 1:n_steps
            Threads.@threads :static for i in 1:n_points
                tid = Threads.threadid()
                pt  = SVector{3, eltype(points)}(points[1, i], points[2, i], points[3, i])
                compute_fun!(u_bufs[tid], pt, box)
                vel_snapshot[1, i] = u_bufs[tid][1]
                vel_snapshot[2, i] = u_bufs[tid][2]
                vel_snapshot[3, i] = u_bufs[tid][3]
            end

            ds_data[:, :, step] = vel_snapshot
            convect_eddies!(box, dt)
        end
    end

    return nothing
end
