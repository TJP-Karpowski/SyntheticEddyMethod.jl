abstract type AbstractMeanVelocity end

struct ConstantMeanVelocity{T} <: AbstractMeanVelocity
    U::T
end
@inline mean_velocity(model::ConstantMeanVelocity, x, t) = model.U
@inline mean_velocity(model::ConstantMeanVelocity, x1, x2, x3, t) = model.U



struct OpenBLProfile{T} <: AbstractMeanVelocity
    Uinf::T
    delta::T
    nu::T
    utau::T
    Redelt::T
    Retau::T
    kappa::T
    B::T
    yplus_switch::T
    yplus_cap::T
end

function solve_Retau_from_Redelt(Redelt; kappa=0.41, B=5.2, tol=1e-10, maxiter=100)
    # Redelt = Retau * Uinf_plus
    # Uinf_plus = (1/kappa) log(Retau) + B
    f(Retau) = Retau * ((1 / kappa) * log(Retau) + B) - Redelt

    lo = one(float(Redelt))
    hi = float(Redelt)

    while f(hi) < 0
        hi *= 2
    end

    for _ in 1:maxiter
        mid = (lo + hi) / 2
        if abs(f(mid)) < tol
            return mid
        elseif f(mid) > 0
            hi = mid
        else
            lo = mid
        end
    end

    return (lo + hi) / 2
end

function OpenBLProfile(Redelt; Uinf=1.0, delta=1.0, kappa=0.41, B=5.2)
    Retau = solve_Retau_from_Redelt(Redelt; kappa, B)
    nu = Uinf * delta / Redelt
    utau = Retau * nu / delta

    # Viscous/log-law intersection, approximately y_plus ≈ 11
    yplus_switch = 11.0

    Ucap_plus = 0.999 * Uinf / utau

    # y_plus where log-law reaches 99.9% Uinf
    yplus_cap = exp(kappa * (Ucap_plus - B))

    return OpenBLProfile(
        Uinf, delta, nu, utau, Redelt, Retau, kappa, B,
        yplus_switch, yplus_cap
    )
end


@inline mean_velocity(model::OpenBLProfile, x1, x2, x3, t) = begin
    y = max(x2, zero(x2))
    yplus = y * model.utau / model.nu

    Uplus =
        if yplus < model.yplus_switch
            yplus
        else
            (1 / model.kappa) * log(yplus) + model.B
        end

    return min(model.utau * Uplus, model.Uinf)
end