using LinearAlgebra


abstract type AbstractShapeFunction end

struct TentFunction <: AbstractShapeFunction end
struct StepFunction <: AbstractShapeFunction end
struct TruncatedGaussianFunction{T} <: AbstractShapeFunction
    Cm::T
end
struct DFSEMFunction <: AbstractShapeFunction end

"""
    tent_fun(x)

Tent-like shape function. The domain of the function is [-1,1]x[-1,1]x[-1,1].\\
It satisfy the normalization condition:\\
``\\int_{-1}^{1} fσ^2(x) dx = 1``
"""
@inline function (shape::TentFunction)(x1, x2, x3)
     if abs(x1) <= 1 && abs(x2) <= 1 && abs(x3) <= 1
        c = sqrt(1.5)
        return c * (1 - abs(x1)) *
               c * (1 - abs(x2)) *
               c * (1 - abs(x3))
    else
        return zero(eltype(x1))
    end
end

"""
    step_fun(x)

Step function. The domain of the function is [-1,1]x[-1,1]x[-1,1].\\
It satisfy the normalization condition:\\
``\\int_{-1}^{1} fσ^2(x) dx = 1``
"""
@inline function (shape::StepFunction)(x1, x2, x3)
    if abs(x1) <= 1 && abs(x2) <= 1 && abs(x3) <= 1
        return inv(sqrt(8))
    else
        return zero(eltype(x1))
    end
end


"""
    trunc_gauss_fun(x)

Truncated Gaussian function. The domain of the function is [-1,1]x[-1,1]x[-1,1].\\
It satisfy the normalization condition:\\
``\\int_{-1}^{1} fσ^2(x) dx = 1``

"""
@inline function (shape::TruncatedGaussianFunction)(x1,x2,x3)
    if abs(x1) <= 1 && abs(x2) <= 1 && abs(x3) <= 1
        return shape.Cm *
               exp(-9 * x1^2 / 2) *
               exp(-9 * x2^2 / 2) *
               exp(-9 * x3^2 / 2)
    else
        return zero(eltype(x1))
    end
end
function TruncatedGaussianFunction()
    return TruncatedGaussianFunction(1.301^3) # normalization constant for 3D truncated Gaussian with σ=1/3 
end


"""
    DFSEM_fun(rs::Float64)

Shape function specifically designed for using DFSEM.\\
"""
@inline function (shape::DFSEMFunction)(r::Real)
    if abs(r) <= 1
        return (sin(pi * r)^2) * r
    else
        return zero(r)
    end
end


const tent_fun = TentFunction()
const step_fun = StepFunction()
const DFSEM_fun = DFSEMFunction()