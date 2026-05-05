using SyntheticEddyMethod
using Test



#@testset "VirtualBox" begin include("TestDrivers/driver_virtualbox.jl") end

@testset "Fluctuations" begin include("fluctuations_HIT.jl") 
    fluctuations_test(0.1)
    fluctuations_test(0.01)
    fluctuations_test(0.05)
    fluctuations_test(0.01; s_fun = StepFunction())
    fluctuations_test(0.01; s_fun = TruncatedGaussianFunction())
    fluctuations_test(0.01; s_fun = DFSEMFunction(), DFSEM = true)
    test_div_null(1e-3)
end


include("MoserChannelDataUtils.jl")

# @testset "ReynoldsStress" begin include("TestDrivers/driver_reynoldsstress.jl") 
#     read_re_test()
#     test_anisotropic_reynolds()
# end 


# @testset "Utilities" begin include("TestDrivers/driver_utilities.jl") end