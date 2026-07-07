"""
    LearnedEddies

Eddy container for the Learned SEM. Each eddy carries:
- `positions`  : 3×N, spatial locations (x, y, z)
- `amplitudes` : 3×N, continuous real amplitudes per velocity component (replaces discrete ±1 × Cholesky)
- `scales`     : 3×N, anisotropic Gaussian half-widths σ > 0 per direction
"""
struct LearnedEddies{T, M<:AbstractMatrix{T}} <: AbstractEddies
    positions::M
    amplitudes::M
    scales::M
end

function LearnedEddies(N::Integer, ::Type{T}=Float64) where {T}
    positions  = Matrix{T}(undef, 3, N)
    amplitudes = Matrix{T}(undef, 3, N)
    scales     = Matrix{T}(undef, 3, N)
    return LearnedEddies{T, Matrix{T}}(positions, amplitudes, scales)
end

Base.length(e::LearnedEddies)    = size(e.positions, 2)
Base.eachindex(e::LearnedEddies) = axes(e.positions, 2)


# ---------------------------------------------------------------------------
# Differentiable (non-mutating) building blocks
# These return plain values — no mutation, so Zygote can differentiate through them.
# ---------------------------------------------------------------------------

"""
    lsem_gaussian_kernel(x_point, x_eddy, σ) -> scalar

Anisotropic Gaussian kernel evaluated at `x_point` for an eddy centred at `x_eddy`
with per-direction length scales `σ`. Returns exp(-½ Σ_d ξ_d²) where ξ_d = (x_d - x_eddy_d)/σ_d.
"""
@inline function lsem_gaussian_kernel(x_point, x_eddy, σ)
    ξ1 = (x_point[1] - x_eddy[1]) / σ[1]
    ξ2 = (x_point[2] - x_eddy[2]) / σ[2]
    ξ3 = (x_point[3] - x_eddy[3]) / σ[3]
    return exp(-oftype(ξ1, 0.5) * (ξ1*ξ1 + ξ2*ξ2 + ξ3*ξ3))
end


"""
    compute_u_lsem(x_point, positions, amplitudes, scales) -> SVector{3}

Differentiable velocity evaluation at `x_point` from all N eddies.

    u_i(x) = (1/√N) Σ_k  a_{ki} · φ(x; x_k, σ_k)

where φ is the anisotropic Gaussian kernel. No mutation — safe to differentiate with Zygote.
"""
function compute_u_lsem(x_point, positions::AbstractMatrix{T}, amplitudes, scales) where {T}
    N  = size(positions, 2)
    u1 = zero(T)
    u2 = zero(T)
    u3 = zero(T)
    @inbounds for k in 1:N
        x_e = SVector{3,T}(positions[1,k], positions[2,k], positions[3,k])
        σ_e = SVector{3,T}(scales[1,k],    scales[2,k],    scales[3,k])
        φ = lsem_gaussian_kernel(x_point, x_e, σ_e)
        u1 += amplitudes[1,k] * φ
        u2 += amplitudes[2,k] * φ
        u3 += amplitudes[3,k] * φ
    end
    B = one(T) / sqrt(T(N))
    return SVector{3,T}(B*u1, B*u2, B*u3)
end


"""
    divergence_lsem(x_point, positions, amplitudes, scales) -> scalar

Analytical divergence of the LSEM velocity field at `x_point`.

    ∇·u = (1/√N) Σ_k Σ_i a_{ki} · [-(x_i - x_{ki})/σ_{ki}²] · φ(x; x_k, σ_k)

This is exact (no finite differences needed) and is differentiable w.r.t. all parameters.
Used in `DivergenceFreeLoss` during training.
"""
function divergence_lsem(x_point, positions::AbstractMatrix{T}, amplitudes, scales) where {T}
    N   = size(positions, 2)
    div = zero(T)
    @inbounds for k in 1:N
        x_e = SVector{3,T}(positions[1,k], positions[2,k], positions[3,k])
        σ_e = SVector{3,T}(scales[1,k],    scales[2,k],    scales[3,k])
        φ   = lsem_gaussian_kernel(x_point, x_e, σ_e)
        for i in 1:3
            # ∂φ/∂x_i = -(x_i - x_{ki})/σ_{ki}² · φ
            dφ_dxi = -(x_point[i] - x_e[i]) / (σ_e[i]*σ_e[i]) * φ
            div += amplitudes[i,k] * dφ_dxi
        end
    end
    return div / sqrt(T(N))
end


# ---------------------------------------------------------------------------
# Batched (vectorised) forms — GPU-compatible, Zygote-differentiable
# ---------------------------------------------------------------------------

"""
    _lsem_kernel_matrix(positions, scales, pts) -> N×P AbstractMatrix

Anisotropic Gaussian kernel matrix K[k,p] for all eddy–point pairs.

    K[k,p] = exp(-½ Σ_d ((pts[d,p] - positions[d,k]) / scales[d,k])²)

Pure broadcast formulation: Zygote-differentiable on any AbstractMatrix, including
`MtlArray` (Metal GPU). No custom adjoints needed.
"""
function _lsem_kernel_matrix(positions::AbstractMatrix{T}, scales, pts) where {T}
    diff  = reshape(pts, 3, 1, :) .- reshape(positions, 3, :, 1)  # 3×N×P
    inv_s = reshape(T(1) ./ scales, 3, :, 1)                       # 3×N×1
    ξ2    = sum((diff .* inv_s) .^ 2, dims=1)                      # 1×N×P
    return exp.(T(-0.5) .* ξ2[1, :, :])                           # N×P
end


"""
    compute_u_lsem_batched(pts, positions, amplitudes, scales) -> 3×P AbstractMatrix

Evaluate the LSEM fluctuation velocity at all P sample points simultaneously.

    vel[i,p] = (1/√N) Σ_k  amp[i,k] · K[k,p]

where K is the anisotropic Gaussian kernel matrix. Replaces the
`[compute_u_lsem(pts[:,j],...) for j in 1:P]` comprehension with a single BLAS
matrix multiply, which is faster on CPU and runs on any GPU via device broadcasting.
"""
function compute_u_lsem_batched(pts::AbstractMatrix, positions::AbstractMatrix{T},
                                  amplitudes, scales) where {T}
    N = size(positions, 2)
    K = _lsem_kernel_matrix(positions, scales, pts)   # N×P
    return amplitudes * K ./ sqrt(T(N))               # 3×P
end


"""
    divergence_lsem_batched(pts, positions, amplitudes, scales) -> P-vector

Analytical ∇·u at all M sample points simultaneously.

    div[p] = (1/√N) Σ_k Σ_d  amp[d,k] · (-(pts[d,p]-pos[d,k])/σ[d,k]²) · K[k,p]

GPU-compatible and Zygote-differentiable. Drop-in for the M-point loop over
`divergence_lsem`. Used in `DivergenceFreeLoss`.
"""
function divergence_lsem_batched(pts::AbstractMatrix, positions::AbstractMatrix{T},
                                   amplitudes, scales) where {T}
    N  = size(positions, 2)
    P  = size(pts, 2)
    K  = _lsem_kernel_matrix(positions, scales, pts)                            # N×P
    diff   = reshape(pts, 3, 1, :) .- reshape(positions, 3, :, 1)               # 3×N×P
    inv_s2 = reshape(T(1) ./ (scales .* scales), 3, :, 1)                       # 3×N×1
    # dφ[d,k,p] = -(pts[d,p] - pos[d,k]) / σ[d,k]² · K[k,p]
    dφ = .-diff .* inv_s2 .* reshape(K, 1, N, P)                                # 3×N×P
    # div[p] = (1/√N) Σ_k Σ_d amp[d,k] * dφ[d,k,p]
    return dropdims(sum(reshape(amplitudes, 3, N, 1) .* dφ, dims=(1, 2)),
                    dims=(1, 2)) ./ sqrt(T(N))                                   # P
end
