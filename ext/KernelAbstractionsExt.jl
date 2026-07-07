module KernelAbstractionsExt

using KernelAbstractions
using SyntheticEddyMethod
using SyntheticEddyMethod: VirtualBox, mean_velocity, reynolds_stress_cholesky_decomp
using StaticArrays

# ---------------------------------------------------------------------------
# GPU/CPU kernel — TentFunction inlined for portability across all backends.
# Supports any AbstractMatrix on any KernelAbstractions backend.
#
# u_mean must be precomputed on the host and transferred to the device before
# calling, so that arbitrary mean velocity models work without GPU-side dispatch.
# ---------------------------------------------------------------------------
@kernel function _sem_kernel_tent!(
    vel_out,
    @Const(pos),
    @Const(eps_arr),
    @Const(ls),
    @Const(pts),
    @Const(u_mean),
    A::SMatrix{3,3,TF,9},
    B::TF,
) where {TF}
    i = @index(Global, Linear)

    x1 = TF(pts[1, i])
    x2 = TF(pts[2, i])
    x3 = TF(pts[3, i])

    u1 = zero(TF)
    u2 = zero(TF)
    u3 = zero(TF)

    # TentFunction: f(ξ) = √1.5·(1-|ξ|) per direction, support |ξ|≤1
    c = TF(1.5) * sqrt(TF(1.5))   # = (√1.5)^3

    @inbounds for k in 1:size(pos, 2)
        ξ1 = (x1 - TF(pos[1, k])) / TF(ls[1, k])
        ξ2 = (x2 - TF(pos[2, k])) / TF(ls[2, k])
        ξ3 = (x3 - TF(pos[3, k])) / TF(ls[3, k])

        if abs(ξ1) ≤ 1 && abs(ξ2) ≤ 1 && abs(ξ3) ≤ 1
            f  = c * (1 - abs(ξ1)) * (1 - abs(ξ2)) * (1 - abs(ξ3))
            q1 = f * TF(eps_arr[1, k])
            q2 = f * TF(eps_arr[2, k])
            q3 = f * TF(eps_arr[3, k])
            u1 += A[1, 1] * q1 + A[1, 2] * q2 + A[1, 3] * q3
            u2 += A[2, 1] * q1 + A[2, 2] * q2 + A[2, 3] * q3
            u3 += A[3, 1] * q1 + A[3, 2] * q2 + A[3, 3] * q3
        end
    end

    @inbounds begin
        vel_out[1, i] = B * u1 + TF(u_mean[1, i])
        vel_out[2, i] = B * u2 + TF(u_mean[2, i])
        vel_out[3, i] = B * u3 + TF(u_mean[3, i])
    end
end


"""
    compute_snapshot_ka!(vel_out, pos_d, eps_d, ls_d, pts_d, u_mean_d, box, backend;
                         workgroupsize=256)

Compute one SEM velocity snapshot using a KernelAbstractions kernel (TentFunction only).
All array arguments must already reside on `backend`.

# Arguments
- `vel_out`  : output `(3, N_pts)`, on device
- `pos_d`    : eddy positions `(3, N_eddies)`, on device
- `eps_d`    : eddy intensities `Int8` `(3, N_eddies)`, on device
- `ls_d`     : eddy length scales `(3, N_eddies)`, on device
- `pts_d`    : sampling points `(3, N_pts)`, on device
- `u_mean_d` : precomputed mean velocities `(3, N_pts)`, on device
- `box`      : `VirtualBox` on the host — provides `B` and Cholesky factor `A`
- `backend`  : KernelAbstractions backend (`CPU()`, `MetalBackend()`, `CUDABackend()`, …)

For Metal: wrap arrays with `MtlArray` before calling.
For CPU testing: plain `Matrix{Float64}` works directly.

If eddy scales change between snapshots, call `recompute_B!(box)` and re-upload `ls_d`
before the next call so the cached `B` stays consistent.
"""
function SyntheticEddyMethod.compute_snapshot_ka!(
    vel_out::AbstractMatrix{TF},
    pos_d,
    eps_d,
    ls_d,
    pts_d,
    u_mean_d,
    box::VirtualBox,
    backend;
    workgroupsize::Int = 256,
) where {TF}
    A_host = reynolds_stress_cholesky_decomp(box.reynolds_stress, 0, 0, 0, box.t)
    A      = SMatrix{3, 3, TF, 9}(A_host)
    B      = TF(box.B)
    n_pts  = size(pts_d, 2)
    kernel! = _sem_kernel_tent!(backend, workgroupsize)
    kernel!(vel_out, pos_d, eps_d, ls_d, pts_d, u_mean_d, A, B; ndrange = n_pts)
    KernelAbstractions.synchronize(backend)
    return vel_out
end

end # module KernelAbstractionsExt
