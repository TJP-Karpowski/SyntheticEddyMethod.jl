#Spectral Tools

"""
    fft_from_signal(q::Vector{Float64},dt::Float64)

It performs the Fast Fourier transformation of the signal `q`.

# Examples
```julia-repl
# We create a random signal
julia> q = rand(1000)
1000-element Vector{Float64}:
 0.7478100061738703
 0.16303784021483914
 0.3628099523805166
 0.2608705413573018
 0.22498693840252693
 0.9428769056802648
 0.3579787963511998
 0.7224804012744513
 ⋮
 0.9946122085650284
 0.9183278219776294
 0.19908223170935013
 0.7708756376182156
 0.5007439030983675
 0.8464298265686861
 0.8700496116560734
 0.3670620181980453
julia> psd, freq = fft_from_signal(q,0.1)
([0.11064559574015868, 0.005389219813554343, 0.21634910063286397, 0.12896616563010807, 0.1578838809521174, 0.051975560320304294, 0.10663607461615124, 0.1119872950890813, 0.009687265867758152, 0.1469444321528952  …  0.08051345232908684, 0.1481450312902375, 0.018682727272637666, 0.19356783851443643, 0.006863014095143317, 0.009106381063590546, 0.01426246439106842, 0.25854085870704596, 0.08248723638591579, 0.18281921062421522], [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1  …  4.9, 4.91, 4.92, 4.93, 4.94, 4.95, 4.96, 4.97, 4.98, 4.99])
julia> length(psd)
499
julia> length(freq)
499
```

"""
function fft_from_signal(q::Vector{Float64},dt)

    nt=length(q)
    fhat=fft(q)
    
    PSD = fhat.*conj(fhat)/(nt)
    PSD = real(fftshift(PSD))
    freqs = fftshift(fftfreq(nt,1/dt))
    idx = findall(x -> x>0, freqs)
    
    return PSD[idx], freqs[idx]
end



# VecPoints = Union{Float64, Vector{Float64}}

"""
    create_vector_points(x, y, z)

Create a vector of points. Useful for testing purposes.

# Examples
```julia-repl
julia> create_vector_points([1.0], [2.0, 3.0], [1.5, 3.5, 4.2])
6-element Vector{Vector{Float64}}:
 [1.0, 2.0, 1.5]
 [1.0, 2.0, 3.5]
 [1.0, 2.0, 4.2]
 [1.0, 3.0, 1.5]
 [1.0, 3.0, 3.5]
 [1.0, 3.0, 4.2]
```
"""
function create_vector_points(x, y, z)
    vector_points = Vector{Float64}[]
    for i = 1:1:length(x)
        for j = 1:1:length(y)
            for k = 1:1:length(z)
                push!(vector_points, [x[i], y[j], z[k]])
            end
        end
        
    end
    return vector_points
end


"""
    compute_Ek(U::Vector{Vector{Float64}}, U₀::Float64)

Compute the turbulent kinetic energy. The convective speed ` U₀` is subtracted from the `x` component of the speed.
# Examples
```julia-repl
julia> compute_Ek([1.2, 0.1, 0.3], 1.0)
0.06999999999999999
```
"""
function compute_Ek(U::Vector{Float64}, U₀::Float64)
    U = [U[1] - U₀, U[2], U[3]]
    Ek = 0.5 .* sum(U.^2)
    return Ek
end

#compute_Ek for Vector{Vector{Float64}} of points
function compute_Ek(U::Vector{Vector{Float64}}, U₀::Float64)
    return map(x->compute_Ek(x, U₀), U )
end



u_tau_Channel_Moser = Dict( 
    180 => 6.37309e-02,
    550 =>  5.43496e-02,
    1000 => 5.00256e-2,
    2000 => 4.58794e-02,
    5200 => 4.14872e-02,       
            )

nu_texas_Channel_Moser = Dict(   
            1000 => 5.00000e-05,
            5200 => 8.00000e-06,
            550 =>  1.00000e-04,
            2000 => 2.30000e-05,
            180 => 3.50000e-04
          )

Re_real_Channel_Moser = Dict(   
        1000 => 1000.512,
        5200 => 5185.897,
        550 =>  543.496,
        2000 => 1994.756,
        180 => 182.088
)
ChannelDataMoser = Dict(
    Re => Dict(
        "Re_b" => Re_real_Channel_Moser[Re],
        "u_τ" => u_tau_Channel_Moser[Re],
        "nu" => nu_texas_Channel_Moser[Re]
    )
    for Re in keys(u_tau_Channel_Moser)
)

const MOSER_CHANNEL_BASE_URL =
    "https://turbulence.oden.utexas.edu/channel2015/data"
const MOSER_CHANNEL_RETAU_IDS = (180, 550, 1000, 2000, 5200)

function moser_channel_mean_profile_filename(re_tau_id::Integer)
    if re_tau_id ∉ MOSER_CHANNEL_RETAU_IDS
        error("Unsupported Moser/Lee channel Re_tau id $re_tau_id. " *
              "Available ids are $(MOSER_CHANNEL_RETAU_IDS).")
    end

    return "LM_Channel_$(lpad(re_tau_id, 4, '0'))_mean_prof.dat"
end

function moser_channel_mean_profile_url(re_tau_id::Integer)
    filename = moser_channel_mean_profile_filename(re_tau_id)
    return "$MOSER_CHANNEL_BASE_URL/$filename"
end

function load_moser_channel_profile(;
    re_tau_id = 1000,
    filename = moser_channel_mean_profile_filename(re_tau_id),
    cache_directory = @__DIR__,
    delta = 1.0,
    velocity_scaling = :physical,
)
    filepath = joinpath(cache_directory, filename)

    if !isfile(filepath)
        Downloads.download(moser_channel_mean_profile_url(re_tau_id), filepath)
    end

    data = readdlm(filepath, comments = true, comment_char = '%')

    y_over_delta = data[:, 1]
    u_plus       = data[:, 3]


    u_mean =
        if velocity_scaling == :plus
            u_plus
        elseif velocity_scaling == :physical
             ChannelDataMoser[re_tau_id]["u_τ"] .* u_plus
        else
            error("Unknown velocity_scaling = $velocity_scaling")
        end

    return InterpolatedChannelMeanVelocity(delta, y_over_delta, u_mean)
end

function moser_channel_reynolds_stress_filename(re_tau_id::Integer)
    if re_tau_id ∉ MOSER_CHANNEL_RETAU_IDS
        error("Unsupported Moser/Lee channel Re_tau id $re_tau_id. " *
              "Available ids are $(MOSER_CHANNEL_RETAU_IDS).")
    end

    return "LM_Channel_$(lpad(re_tau_id, 4, '0'))_vel_fluc_prof.dat"
end

function moser_channel_reynolds_stress_url(re_tau_id::Integer)
    filename = moser_channel_reynolds_stress_filename(re_tau_id)
    return "$MOSER_CHANNEL_BASE_URL/$filename"
end

function load_moser_channel_reynolds_stress_tensor(;
    re_tau_id = 1000,
    filename = moser_channel_reynolds_stress_filename(re_tau_id),
    cache_directory = @__DIR__,
    delta = 1.0,
    velocity_scaling = :physical,
)
    filepath = joinpath(cache_directory, filename)

    if !isfile(filepath)
        Downloads.download(moser_channel_reynolds_stress_url(re_tau_id), filepath)
    end

    data = readdlm(filepath, comments = true, comment_char = '%')

    y_over_delta = data[:, 1]
    rst_plus = data[:, 3:8]

    rst =
        if velocity_scaling == :plus
            rst_plus
        elseif velocity_scaling == :physical
            uτ = ChannelDataMoser[re_tau_id]["u_τ"]
            uτ^2 .* rst_plus
        else
            error("Unknown velocity_scaling = $velocity_scaling")
        end

    return InterpolatedChannelReynoldsStressTensor(delta, y_over_delta, rst)
end