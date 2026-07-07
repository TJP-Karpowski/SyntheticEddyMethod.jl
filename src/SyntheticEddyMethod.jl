module SyntheticEddyMethod

using DataFrames
using LinearAlgebra
using Statistics
using FFTW #For fast fourier transformation
using Interpolations
using DataFrames
using Random
using StaticArrays
using DelimitedFiles
using Downloads
using HDF5
using Lux
using Optimisers
using Zygote
using ChainRulesCore
using ComponentArrays

export DFSEMFunction, TentFunction, StepFunction, TruncatedGaussianFunction
include("Shapefunctions.jl")

export cholesky_decomposition
include("Decomposition.jl")



export AbstractMeanVelocity, ConstantMeanVelocity, InterpolatedChannelMeanVelocity,
       StepMeanVelocity, mean_velocity
include("meanVelocityProfile.jl")



export ConstantReynoldsStress, AbstractReynoldsStress, reynolds_stress_cholesky_decomp,
 InterpolatedChannelReynoldsStressTensor, reynolds_stress_left_vector, reynolds_stress_tensor
include("ReynoldsStress.jl")


export VirtualBox, convect_eddies!, initialize_eddies!, recompute_B!
include("Eddies.jl")


export compute_uSEM!, compute_uDFSEM!
include("Fluctuations.jl")

export create_vector_points
export compute_Ek
export fft_from_signal
export ChannelDataMoser, moser_channel_mean_profile_filename, load_moser_channel_profile, moser_channel_mean_profile_url
export moser_channel_reynolds_stress_filename, moser_channel_reynolds_stress_url, load_moser_channel_reynolds_stress_tensor
include("Utilities.jl")

include("CustomPrint.jl")

export sample_timeVaryingH5!
include("H5Export.jl")

# KernelAbstractions GPU backend — methods added by ext/KernelAbstractionsExt when loaded
export compute_snapshot_ka!
function compute_snapshot_ka!(args...; kwargs...)
    error("Load KernelAbstractions first: `using KernelAbstractions`")
end

# ---------------------------------------------------------------------------
# Learned Synthetic Eddy Method
# ---------------------------------------------------------------------------
export LearnedEddies
export compute_u_lsem, divergence_lsem
export compute_u_lsem_batched, divergence_lsem_batched
include("learned/LearnedEddies.jl")

export build_advection_net, build_init_net, sample_eddy_params
include("learned/Networks.jl")

export LearnedSEMBox, convect_eddies_lsem!
include("learned/LearnedSEMBox.jl")

export AbstractSEMLoss, ReynoldsStressLoss, DivergenceFreeLoss, MeanVelocityLoss
export eval_loss, total_loss
include("learned/Loss.jl")

export train_lsem!, rollout_lsem, presample_noise
include("learned/Training.jl")

end

