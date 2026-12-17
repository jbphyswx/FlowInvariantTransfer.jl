module FlowInvariantTransferNUFSHTExt

using NUFSHT: NUFSHT
using FlowTransformBindings: FlowTransformBindings as FTB
using FlowInvariantTransfer: FlowInvariantTransfer as FIT
using ComputationalBackends: ComputationalBackends
using SpectralBackends: SpectralBackends

# ---------------------------------------------------------------------------
# Spherical spectral energy/enstrophy transfer at scattered points on the sphere, via NUFSHT
# (non-uniform spherical-harmonic transforms): the 2D-barotropic formulation of the FSH regular-grid
# path (core reduction: FlowInvariantTransfer.Spherical) with NUFFT-backed scattered transforms.
#
# NUFSHT's spin-weighted harmonics are ₛYℓm = √((2ℓ+1)/4π) d^ℓ_{m,-s}(θ) e^{imφ}, so the eth ladder is
# ð(ₛYℓm) = √((ℓ-s)(ℓ+s+1)) ₛ₊₁Yℓm. For a spin-0 field the spin-1 synthesis of √(ℓ(ℓ+1))·f̂_lm is
# ðf = -(∂_θ + i/sinθ ∂_φ)f, giving J(ψ,ζ) = (1/a²) Im{conj(ðψ)·ðζ}.
#
# The degree-lmax coefficients of the sampled field come from a least-squares (LSMR) fit, which
# determines them on equidistributed points (spherical Fibonacci); clustered or jittered points recover
# the field and leave the coefficients undetermined. Every later step reads only those coefficients, so
# the quadratic products, of degree ≤ 2·lmax, are formed on a Gauss–Legendre grid and projected onto
# degree ≤ lmax by its quadrature, exact for the degree-3·lmax integrand.
# ---------------------------------------------------------------------------

# A fit's relative residual resolves no finer than the NUFFT accuracy `tol`, and NUFSHT floors it at
# `eps(FT)`, so the default tolerance sits above both.
_default_rtol(rtol::Real, ::Real, ::Type{FT}) where {FT} = FT(rtol)
_default_rtol(::Nothing, tol::Real, ::Type{FT}) where {FT} = max(FT(tol), 100 * eps(FT))

# Colatitudes, longitudes and weights (`Σw = 4π`) of the product rule exact for every spherical
# polynomial of degree ≤ `L`: the `⌊L/2⌋+1` Gauss–Legendre nodes in cos θ by `L+1` equispaced longitudes.
function _gauss_grid(L::Integer, ::Type{FT} = Float64) where {FT}
    nlat = L ÷ 2 + 1
    nlon = L + 1
    w, lat = Vector{FT}(undef, nlat), Vector{FT}(undef, nlat)
    FTB.gauss_legendre!(Float64, nothing, w, lat, nlat)
    θ = FT(π / 2) .- lat
    φ = range(zero(FT); step = FT(2π) / nlon, length = nlon)
    return θ, φ, repeat(FT(2π / nlon) .* w, nlon)
end

# The degree the grid's rule integrates: projecting a degree-2·lmax product onto degree lmax integrates
# degree 3·lmax. Without dealiasing it integrates degree 2·lmax, exact for products of degree ≤ lmax.
_grid_degree(lmax::Integer, dealias::Bool) = dealias ? 3lmax : 2lmax

# The fit determines `(lmax+1)²` coefficients from one value per point, under at most one weight per
# point; a quadrature takes one weight per point and runs no fit.
function _check_analysis(M::Integer, lmax::Integer, ::Nothing, w)
    M ≥ (lmax + 1)^2 || throw(ArgumentError(
        "the fit determines (lmax+1)² = $((lmax + 1)^2) coefficients from M = $M points, fewer than it " *
        "needs; analyse at a lower degree, or use more points (equidistributed, e.g. spherical Fibonacci)."))
    (w === nothing || length(w) == M) || throw(ArgumentError("weights has length $(length(w)) for $M nodes."))
    return nothing
end
function _check_analysis(M::Integer, ::Integer, qw::AbstractVector, w)
    length(qw) == M || throw(ArgumentError("quadrature_weights has length $(length(qw)) for $M nodes."))
    w === nothing || throw(ArgumentError(
        "quadrature_weights replace the fit by a projection, which takes no fit `weights`."))
    return nothing
end

# A fit's point weights `w`, its fit minimizing `Σⱼ wⱼ |(A c − f)ⱼ|²`, in the plan's memory; `nothing` for the
# unweighted fit.
_fit_weights(_, ::Nothing, ::Type) = nothing
_fit_weights(plan, w::AbstractVector, ::Type{FT}) where {FT} =
    copyto!(similar(NUFSHT.allocate_coefficients(plan), FT, length(w)), FT.(w))

function FIT.Spherical.ScatteredSphericalTransferWorkspace(
    ::Type{FT},
    coords::Tuple{<:AbstractVector, <:AbstractVector},
    lmax::Integer;
    radius::Real = 1.0,
    dealias::Bool = true,
    tol::Real = 1e-10,
    rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000,
    quadrature_weights::Union{Nothing, AbstractVector} = nothing,
    weights::Union{Nothing, AbstractVector} = nothing,
    nufft::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
) where {FT<:AbstractFloat}
    θ, φ = coords
    M = length(θ)
    length(φ) == M || throw(ArgumentError("θ and φ must have equal length; got $((length(θ), length(φ)))."))
    lmax ≥ 1 || throw(ArgumentError("lmax must be ≥ 1; got $lmax."))
    _check_analysis(M, lmax, quadrature_weights, weights)
    # `execution` sets where the plans run: one thread under `SerialBackend()`, which
    # leaves the cores to an outer batch axis, every thread under `ThreadedBackend()`, and the device of
    # `GPUBackend(b)`, which holds their nodes. Device-array coordinates give device plans under any of
    # them. The vorticity and the Jacobian are real fields, so their plans are a real field's.
    exec = FIT.Types.resolve_execution(execution, θ)
    plan0 = NUFSHT.make_spin_plan(FT, θ, φ, lmax, 0; tol, execution = exec, nufft)
    return _barotropic_workspace(plan0, FT, M, lmax, exec;
        radius, dealias, tol, rtol, maxiter, quadrature_weights, weights)
end

function _barotropic_workspace(plan0, ::Type{FT}, M, lmax, exec;
                                radius, dealias, tol, rtol, maxiter, quadrature_weights, weights) where {FT}
    CT = Complex{FT}
    θg, φg, wq = _gauss_grid(_grid_degree(lmax, dealias), FT)
    Mg = length(wq)
    gexec = FIT.Spherical._grid_execution(exec)
    grid1 = NUFSHT.make_spin_plan(CT, θg, φg, lmax, 1, NUFSHT.TensorProduct();
                                  ntrans = 2, directions = NUFSHT.SynthesisOnly(), execution = gexec)
    grid0 = NUFSHT.make_spin_plan(FT, θg, φg, lmax, 0, NUFSHT.TensorProduct(); execution = gexec)

    # Every buffer lives in the plans' memory, which `allocate_coefficients` allocates in.
    mem = NUFSHT.allocate_coefficients(plan0)
    _z(S, dims...) = fill!(similar(mem, S, dims...), zero(S))
    ζ_lm = _z(CT, lmax + 1, 2lmax + 1)
    ψ_lm = _z(CT, lmax + 1, 2lmax + 1)
    A_lm = _z(CT, lmax + 1, 2lmax + 1)
    ðc = _z(CT, lmax + 1, 2lmax + 1, 2)
    Gg = _z(CT, Mg, 2)
    fr = similar(mem, FT, M)
    Jg = _z(FT, Mg)
    gw = copyto!(similar(mem, FT, Mg), FT.(wq))
    # Per-degree factors (ℓ at row ℓ+1) for the row-broadcast coefficient-space ops.
    ladl = reshape(similar(mem, FT, lmax + 1), lmax + 1, 1)
    copyto!(ladl, FT[sqrt(ℓ * (ℓ + 1)) for ℓ in 0:lmax])
    invll1 = reshape(similar(mem, FT, lmax + 1), lmax + 1, 1)
    copyto!(invll1, FT[ℓ == 0 ? 0 : 1 / (ℓ * (ℓ + 1)) for ℓ in 0:lmax])
    Pr   = similar(mem, FT, lmax + 1, 2lmax + 1)   # real product scratch (row-sum reduce)
    Tcol = similar(mem, FT, lmax + 1, 1)           # real per-degree column-sum scratch
    result = FIT.Types.SphericalTransferResult(
        collect(FT, 0:lmax), zeros(FT, lmax + 1), zeros(FT, lmax + 1),
        zeros(FT, lmax + 1), zeros(FT, lmax + 1), nothing)

    qw = quadrature_weights === nothing ? nothing : copyto!(similar(mem, FT, M), FT.(quadrature_weights))
    return FIT.Spherical.ScatteredSphericalTransferWorkspace(
        plan0, _fit_weights(plan0, weights, FT), grid1, grid0, _fit_workspace(qw, plan0, exec), ζ_lm, ψ_lm, A_lm, ðc,
        Gg, fr, Jg, gw,
        ladl, invll1, Pr, Tcol, qw, result, FT(radius), Int(lmax), _default_rtol(rtol, tol, FT), Int(maxiter))
end

FIT.Spherical.ScatteredSphericalTransferWorkspace(coords::Tuple, lmax::Integer; kwargs...) =
    FIT.Spherical.ScatteredSphericalTransferWorkspace(float(eltype(first(coords))), coords, lmax; kwargs...)

# On a tensor-product grid the fit or projection runs on NUFSHT's plan over the grid's axes: latitude degree sums
# and longitude FFTs. The products' Gauss–Legendre grid is the scattered workspaces'.
function FIT.Spherical._tensor_transfer_workspace(
    ::Val{S}, ::Type{FT}, θ::AbstractVector, φ::AbstractRange, lmax::Integer;
    radius::Real = 1.0, dealias::Bool = true, tol::Real = 1e-10, rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000, quadrature_weights::Union{Nothing, AbstractVector} = nothing,
    weights::Union{Nothing, AbstractVector} = nothing,
    enstrophy::FIT.Types.AbstractEnstrophyOutput = FIT.Types.EnstrophyTotal(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
) where {S, FT<:AbstractFloat}
    M = length(θ) * length(φ)
    lmax ≥ 1 || throw(ArgumentError("lmax must be ≥ 1; got $lmax."))
    _check_analysis(M, lmax, quadrature_weights, weights)
    exec = FIT.Types.resolve_execution(execution, θ)
    return _tensor_workspace(Val(S), FT, θ, φ, M, Int(lmax), exec, enstrophy;
                             radius, dealias, tol, rtol, maxiter, quadrature_weights, weights)
end

_tensor_workspace(::Val{0}, ::Type{FT}, θ, φ, M, lmax, exec, _enstrophy; kw...) where {FT} =
    _barotropic_workspace(NUFSHT.make_spin_plan(FT, θ, φ, lmax, 0, NUFSHT.TensorProduct(); execution = exec),
                          FT, M, lmax, exec; kw...)
_tensor_workspace(::Val{1}, ::Type{FT}, θ, φ, M, lmax, exec, enstrophy; kw...) where {FT} =
    _divergent_workspace(NUFSHT.make_spin_plan(Complex{FT}, θ, φ, lmax, 1, NUFSHT.TensorProduct(); execution = exec),
                         FT, M, lmax, exec, enstrophy; kw...)

function FIT.close!(ws::FIT.Spherical.ScatteredSphericalTransferWorkspace)
    foreach(NUFSHT.close!, (ws.plan0, ws.grid1, ws.grid0))
    return ws
end

# The LSMR workspace a fit on `plan` runs in under `exec`: the workers of a plan divided among processes hold their
# own, and analysis against quadrature weights runs no fit.
_fit_workspace(::Nothing, plan, ::ComputationalBackends.AbstractExecutionBackend) = FTB.LSMRWorkspace(plan)
_fit_workspace(::Nothing, _, ::ComputationalBackends.AbstractDistributedBackend) = nothing
_fit_workspace(::AbstractVector, _, _) = nothing

# One plan over the active nodes fits the coefficients, one over every node evaluates them; the defaults
# are the scattered workspaces'.
function FIT.Spherical.ActiveSphericalFit(
    ::Type{FE},
    s::Integer,
    coords::Tuple{<:AbstractVector, <:AbstractVector},
    active::AbstractVector{<:Integer},
    lmax::Integer;
    tol::Real = 1e-10,
    rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000,
    nufft::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
) where {FE<:Number}
    θ, φ = coords
    M = length(θ)
    Ma = length(active)
    Ma ≥ (lmax + 1)^2 || throw(ArgumentError(
        "the fit over the active cells determines (lmax+1)² = $((lmax + 1)^2) coefficients from $Ma active " *
        "nodes, fewer than it needs; analyse at a lower degree, or pass `inactive = Types.ZeroFill()`."))
    exec = FIT.Types.resolve_execution(execution, θ)
    pa = NUFSHT.make_spin_plan(FE, θ[active], φ[active], lmax, s; tol, execution = exec, nufft)
    try
        pf = NUFSHT.make_spin_plan(FE, θ, φ, lmax, s; tol, execution = exec, nufft)
        try
            return _active_fit_workspace(pa, pf, FE, active, M, lmax, exec; tol, rtol, maxiter)
        catch
            NUFSHT.close!(pf)
            rethrow()
        end
    catch
        NUFSHT.close!(pa)
        rethrow()
    end
end

function _active_fit_workspace(pa, pf, ::Type{FE}, active, M, lmax, exec; tol, rtol, maxiter) where {FE}
    FT = real(FE)
    CT = Complex{FT}
    mem = NUFSHT.allocate_coefficients(pa)
    C = fill!(similar(mem, CT, lmax + 1, 2lmax + 1), zero(CT))
    f = similar(mem, FE, length(active))
    out = similar(mem, FE, M)
    indices = copyto!(similar(mem, Int, length(active)), active)
    return FIT.Spherical.ActiveSphericalFit(pa, pf, C, f, out, indices, _fit_workspace(nothing, pa, exec),
        _default_rtol(rtol, tol, FT), Int(maxiter))
end

function FIT.Spherical.active_fit!(ws::FIT.Spherical.ActiveSphericalFit, values::AbstractVector)
    copyto!(ws.values, view(values, ws.active))
    fill!(ws.coefficients, zero(eltype(ws.coefficients)))
    r = NUFSHT.nusht_analyze!(ws.coefficients, ws.values, ws.active_plan;
                              ws = ws.lsmr, rtol = ws.rtol, maxiter = ws.maxiter)
    NUFSHT.nusht_type2_spin!(ws.output, ws.coefficients, ws.full_plan)
    return ws.output, _fit_outcome(r, ws.rtol)
end

function FIT.close!(ws::FIT.Spherical.ActiveSphericalFit)
    NUFSHT.close!(ws.active_plan)
    NUFSHT.close!(ws.full_plan)
    return ws
end

function FIT.Spherical.active_fit(values::AbstractVector, s::Integer, coords::Tuple,
                                   active::AbstractVector{<:Integer}, lmax::Integer; kwargs...)
    ws = FIT.Spherical.ActiveSphericalFit(float(eltype(values)), s, coords, active, lmax; kwargs...)
    try
        field, fit = FIT.Spherical.active_fit!(ws, values)
        return Array(field), fit
    finally
        FIT.close!(ws)
    end
end

# The spin-weighted coefficients of `f` at the plan's nodes, into `C`: the quadrature `Σⱼ qⱼ fⱼ conj(ₛYℓm(xⱼ))`
# with the weights `qw`, which fits nothing and returns `nothing`; else the least-squares fit under the point
# weights `w` in the LSMR workspace `lsmr`, returning its outcome with the residual in `rtol`'s float type.
function _analyze!(C, f, plan, _, qw::AbstractVector, _; rtol, maxiter)
    NUFSHT.nusht_analyze!(C, f, plan; weights = qw)
    return nothing
end
_analyze!(C, f, plan, w, ::Nothing, lsmr; rtol, maxiter) =
    _fit_outcome(NUFSHT.nusht_solve_spin!(C, f, plan; ws = lsmr, weights = w, rtol = rtol, maxiter = maxiter), rtol)

_fit_outcome(r, ::T) where {T<:AbstractFloat} = FTB.SolverResult{T}(r.converged, r.iterations, T(r.residual))

function FIT.Spherical.calculate_spherical_transfer!(
    ws::FIT.Spherical.ScatteredSphericalTransferWorkspace,
    vorticity::AbstractVector{<:Real},
)
    M = length(ws.fr)
    length(vorticity) == M || throw(DimensionMismatch(
        "vorticity length $(length(vorticity)) ≠ workspace points $M."))
    a = ws.radius
    CT = eltype(ws.ζ_lm)

    # Fit ζ → spin-0 coefficients (points preset in plan0).
    copyto!(ws.fr, vorticity)
    fill!(ws.ζ_lm, zero(CT))
    fit = _analyze!(ws.ζ_lm, ws.fr, ws.plan0, ws.weights0, ws.qw, ws.lsmr0; rtol = ws.rtol, maxiter = ws.maxiter)

    # ψ = ∇⁻²ζ and the eth ladder → spin-1 gradient coefficients, as row-broadcasts over the
    # (degree = row, m = column) coefficient matrices — device-generic, no scalar indexing. The ℓ=0 row
    # and the |m|>ℓ corners are 0 in ζ_lm, so they stay 0.
    @. ws.ψ_lm = -a^2 * ws.invll1 * ws.ζ_lm
    @views @. ws.ðc[:, :, 1] = ws.ladl * ws.ψ_lm
    @views @. ws.ðc[:, :, 2] = ws.ladl * ws.ζ_lm

    # ðψ, ðζ on the grid; A = J(ψ,ζ) there, projected onto degree ≤ lmax by the grid's quadrature.
    NUFSHT.nusht_type2_spin!(ws.Gg, ws.ðc, ws.grid1)
    @views @. ws.Jg = imag(conj(ws.Gg[:, 1]) * ws.Gg[:, 2]) / a^2
    NUFSHT.nusht_analyze!(ws.A_lm, ws.Jg, ws.grid0; weights = ws.gw)

    # Per-degree transfer = sum over m (matrix columns); the |m|>ℓ corners of ψ and ζ are 0, so the full
    # row-sum equals the sum over valid m. T_E(ℓ) = −Σ_m Re{ψ* A}, T_Z(ℓ) = +Σ_m Re{ζ* A}; then
    # Π(L) = Σ_{l≤L}T(l).
    @. ws.Pr = real(conj(ws.ψ_lm) * ws.A_lm)       # T_E(ℓ) = -Σ_m Re{ψ* A}  (fused, into preallocated Pr)
    sum!(ws.Tcol, ws.Pr)
    copyto!(ws.result.energy_transfer, ws.Tcol);  ws.result.energy_transfer .*= -1
    @. ws.Pr = real(conj(ws.ζ_lm) * ws.A_lm)       # T_Z(ℓ) = +Σ_m Re{ζ* A}
    sum!(ws.Tcol, ws.Pr)
    copyto!(ws.result.enstrophy_transfer, ws.Tcol)
    cumsum!(ws.result.energy_flux,    ws.result.energy_transfer)
    cumsum!(ws.result.enstrophy_flux, ws.result.enstrophy_transfer)
    return FIT.Spherical.with_fit(ws.result, fit)
end

# A field on a tensor-product grid as an array `(length(θ), length(φ))`, FastSphericalHarmonics' layout on its own
# nodes, whose column-major order is the plan's.
FIT.Spherical.calculate_spherical_transfer!(ws::FIT.Spherical.ScatteredSphericalTransferWorkspace,
                                            vorticity::AbstractMatrix{<:Real}) =
    FIT.Spherical.calculate_spherical_transfer!(ws, vec(vorticity))

"""
    calculate_energy_transfer(method::SphericalTransferMethod, vorticity::AbstractVector,
                              coords::Tuple{<:AbstractVector,<:AbstractVector};
                              lmax, dealias=true, tol=1e-10, rtol=max(tol, 100eps(T)), maxiter=4000,
                              transform=nothing, quadrature_weights=nothing, weights=nothing,
                              nufft=AutoSpectralBackend(), execution=AutoBackend())

Spherical spectral energy/enstrophy transfer `T_E(l)`, `T_Z(l)` (and fluxes) for 2D non-divergent
flow on the sphere, from the **vorticity field** `ζ` sampled at `M` **scattered** points
`coords = (θ, φ)` (colatitudes `θ ∈ [0,π]`, longitudes `φ ∈ [0,2π)`, each length `M`). Returns a
[`SphericalTransferResult`](@ref) over degrees `l = 0…lmax`.

The vorticity's degree-`lmax` coefficients come from NUFSHT's least-squares fit, which needs
`M ≥ (lmax+1)²` points and determines them on **equidistributed** points (spherical Fibonacci, a
spherical `t`-design); clustered or jittered points reproduce the field while leaving the coefficients
the transfer reads undetermined. The fit converges in fewer iterations the more points it has per
coefficient. `weights`, one nonnegative value per point such as its area, make it the weighted fit
`min Σⱼ wⱼ |(A c − ζ)ⱼ|²`. Per-node `quadrature_weights` (`Σw = 4π`), for a rule exact at degree
`2·lmax`, replace the fit by a projection.

The Jacobian of the fitted fields, of degree `2·lmax`, is formed on a Gauss–Legendre grid and projected
onto degree `≤ lmax` by its quadrature, exact for that product (dealiased). `dealias=false` takes the
grid exact only for products of degree `≤ lmax` (aliased). `tol` is the NUFFT tolerance and
`nufft` the NUFFT library NUFSHT runs (a FlowTransformBindings tag; `AutoSpectralBackend()` lets NUFSHT
choose); `rtol`/`maxiter` control the fit (`T` the field's element type), and the result's `fit`
reports how it ended (`nothing` under `quadrature_weights`, which fit nothing). `transform`, when given, must be
`SpectralBackends.NUFSHTSpectralBackend()`. Requires `using NUFSHT`.
"""
function FIT.calculate_energy_transfer(
    method::FIT.Types.SphericalTransferMethod,
    vorticity::AbstractVector{<:Real},
    coords::Tuple{<:AbstractVector, <:AbstractVector};
    lmax::Integer,
    dealias::Bool = true,
    tol::Real = 1e-10,
    rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000,
    transform = nothing,
    quadrature_weights::Union{Nothing, AbstractVector} = nothing,
    weights::Union{Nothing, AbstractVector} = nothing,
    nufft::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
)
    exec = FIT.Spherical._spherical_execution(transform, execution, :scattered)
    M = length(vorticity)
    (length(coords[1]) == M && length(coords[2]) == M) || throw(ArgumentError(
        "vorticity and both coordinate vectors must have equal length; got $((M, length(coords[1]), length(coords[2])))."))
    ws = FIT.Spherical.ScatteredSphericalTransferWorkspace(
        float(eltype(vorticity)), coords, lmax; radius = float(method.radius), dealias = dealias,
        tol = tol, rtol = rtol, maxiter = maxiter,
        quadrature_weights = quadrature_weights, weights = weights, nufft = nufft, execution = exec)
    try
        return FIT.Spherical.calculate_spherical_transfer!(ws, vorticity)
    finally
        FIT.close!(ws)
    end
end

# ---------------------------------------------------------------------------
# Divergent horizontal-KE spectral transfer at scattered points (full rotational + divergent flow), in
# the formulation of FlowInvariantTransfer.Spherical (skew-symmetric ½δu conservation term, single 1/a
# radius factor), and the enstrophy transfer of the vorticity's advection ∇·(ζu). Input is the horizontal
# velocity (u_θ, u_φ) at the scattered points; the KE transfer conserves total KE (Σ_l T ≈ 0), and both
# reduce to the barotropic `SphericalTransferMethod` transfers when δ = 0.
# ---------------------------------------------------------------------------

"""
    ScatteredDivergentSphericalTransferWorkspace(T, coords, lmax; radius=1.0, dealias=true,
                                                 tol=1e-10, rtol=max(tol, 100eps(T)), maxiter=4000,
                                                 quadrature_weights=nothing, weights=nothing,
                                                 nufft=AutoSpectralBackend(), enstrophy=EnstrophyTotal(),
                                                 execution=ComputationalBackends.AutoBackend())

Reusable buffers and NUFSHT spin plans (points preset) for the scattered divergent KE and enstrophy
transfer.
`coords = (θ, φ)` are the `M` colatitudes/longitudes. Without `quadrature_weights` the fit needs
`M ≥ (lmax+1)²` **equidistributed** points (e.g. spherical-Fibonacci) for well-conditioned coefficient
recovery, and `weights` make it the weighted fit as in the barotropic workspace; the advection of the
fitted velocity is projected on a Gauss–Legendre grid as there. `nufft` is the NUFFT library NUFSHT
runs; `enstrophy` the enstrophy outputs, as for `DivergentSphericalTransferMethod`. Requires `using NUFSHT`.
"""
function FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace(
    ::Type{FT},
    coords::Tuple{<:AbstractVector, <:AbstractVector},
    lmax::Integer;
    radius::Real = 1.0,
    dealias::Bool = true,
    tol::Real = 1e-10,
    rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000,
    quadrature_weights::Union{Nothing, AbstractVector} = nothing,
    weights::Union{Nothing, AbstractVector} = nothing,
    nufft::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    enstrophy::FIT.Types.AbstractEnstrophyOutput = FIT.Types.EnstrophyTotal(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
) where {FT<:AbstractFloat}
    θ, φ = coords
    M = length(θ)
    length(φ) == M || throw(ArgumentError("θ and φ must have equal length; got $((length(θ), length(φ)))."))
    lmax ≥ 1 || throw(ArgumentError("lmax must be ≥ 1; got $lmax."))
    _check_analysis(M, lmax, quadrature_weights, weights)
    # `execution` sets where the plans run, as in the barotropic workspace above.
    exec = FIT.Types.resolve_execution(execution, θ)
    planp = NUFSHT.make_spin_plan(Complex{FT}, θ, φ, lmax, 1; tol, execution = exec, nufft)
    return _divergent_workspace(planp, FT, M, lmax, exec, enstrophy;
        radius, dealias, tol, rtol, maxiter, quadrature_weights, weights)
end

function _divergent_workspace(planp, ::Type{FT}, M, lmax, exec, enstrophy;
                               radius, dealias, tol, rtol, maxiter, quadrature_weights, weights) where {FT}
    CT = Complex{FT}
    θg, φg, wq = _gauss_grid(_grid_degree(lmax, dealias), FT)
    Mg = length(wq)
    gexec = FIT.Spherical._grid_execution(exec)
    gridp = NUFSHT.make_spin_plan(CT, θg, φg, lmax, 1, NUFSHT.TensorProduct(); execution = gexec)
    grid0 = NUFSHT.make_spin_plan(CT, θg, φg, lmax, 0, NUFSHT.TensorProduct(); execution = gexec)

    # Every buffer lives in the plans' memory, which `allocate_coefficients` allocates in.
    mem = NUFSHT.allocate_coefficients(planp)
    _z(S, dims...) = fill!(similar(mem, S, dims...), zero(S))
    ap = _z(CT, lmax + 1, 2lmax + 1); am = _z(CT, lmax + 1, 2lmax + 1)
    sym = _z(CT, lmax + 1, 2lmax + 1); anti = _z(CT, lmax + 1, 2lmax + 1)
    wc = _z(CT, lmax + 1, 2lmax + 1); Khat = _z(CT, lmax + 1, 2lmax + 1); Ahat = _z(CT, lmax + 1, 2lmax + 1)
    Zhat = _z(CT, lmax + 1, 2lmax + 1)
    Up = _z(CT, M)
    uθ = similar(mem, FT, M); uφ = similar(mem, FT, M)
    Ug = _z(CT, Mg); wg = _z(CT, Mg); Bg = _z(CT, Mg); Kg = _z(FT, Mg)
    gw = copyto!(similar(mem, FT, Mg), FT.(wq))
    # Per-row ladder √(ℓ(ℓ+1)) and per-column sign (−1)^(m+1) for the coefficient-space ops.
    ladl = reshape(similar(mem, FT, lmax + 1), lmax + 1, 1)
    copyto!(ladl, FT[sqrt(ℓ * (ℓ + 1)) for ℓ in 0:lmax])
    msign = reshape(similar(mem, FT, 2lmax + 1), 1, 2lmax + 1)
    copyto!(msign, FT[isodd(m) ? 1 : -1 for m in -lmax:lmax])
    Pr = similar(mem, FT, lmax + 1, 2lmax + 1)
    Tcol = similar(mem, FT, lmax + 1, 1)
    result = FIT.Spherical._divergent_result(FT, lmax, enstrophy)

    qw = quadrature_weights === nothing ? nothing : copyto!(similar(mem, FT, M), FT.(quadrature_weights))
    return FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace(
        planp, _fit_weights(planp, weights, FT), gridp, grid0, _fit_workspace(qw, planp, exec),
        ap, am, sym, anti, wc, Khat, Ahat, Zhat, Up, uθ, uφ, Ug, wg, Bg, Kg, gw, ladl, msign, Pr, Tcol, qw, result,
        FT(radius), Int(lmax), _default_rtol(rtol, tol, FT), Int(maxiter))
end

FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace(coords::Tuple, lmax::Integer; kwargs...) =
    FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace(float(eltype(first(coords))), coords, lmax; kwargs...)

function FIT.close!(ws::FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace)
    foreach(NUFSHT.close!, (ws.planp, ws.gridp, ws.grid0))
    return ws
end

function FIT.calculate_divergent_spherical_transfer!(
    ws::FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace,
    u_θ::AbstractVector{<:Real},
    u_φ::AbstractVector{<:Real},
)
    M = length(ws.Up)
    (length(u_θ) == M && length(u_φ) == M) || throw(DimensionMismatch(
        "velocity component lengths $((length(u_θ), length(u_φ))) ≠ workspace points $M."))
    a = ws.radius
    CT = eltype(ws.ap)

    # Spin+1 coefficients of U₊ = u_θ + i u_φ. U₋ = u_θ − i u_φ = conj(U₊) has the spin−1 coefficients
    # a₋[ℓ,m] = (−1)^(m+1) conj(a₊[ℓ,−m]), from conj(₁Y_ℓm) = (−1)^(m+1) ₋₁Y_ℓ,−m, the least-squares fit
    # included. Rotational/divergent split.
    uθ = copyto!(ws.uθ, u_θ); uφ = copyto!(ws.uφ, u_φ)
    @. ws.Up = uθ + im * uφ
    fill!(ws.ap, zero(CT))
    fit = _analyze!(ws.ap, ws.Up, ws.planp, ws.weightsp, ws.qw, ws.lsmrp; rtol = ws.rtol, maxiter = ws.maxiter)
    @views @. ws.am = ws.msign * conj(ws.ap[:, end:-1:1])
    @. ws.sym  = (ws.ap + ws.am) / 2
    @. ws.anti = (ws.ap - ws.am) / 2

    # Unit-sphere vorticity/divergence via the eth ladder (Goldberg convention, ð ₛY=+√((ℓ−s)(ℓ+s+1))ₛ₊₁Y):
    # ζ_lm = +i√(ℓ(ℓ+1)) sym, δ_lm = -√(ℓ(ℓ+1)) anti, so iζ + ½δ has -√(ℓ(ℓ+1)) (sym + anti/2).
    @. ws.wc = -ws.ladl * (ws.sym + ws.anti / 2)

    # Skew-symmetric energy-conserving advection A = ∇K + (iζ + ½δ) U₊, K = ½|u|², with U₊, iζ + ½δ and
    # K on the grid; both terms projected onto degree ≤ lmax by its quadrature, ∇K's spin+1 coefficients
    # being √(ℓ(ℓ+1)) K̂ (∇K = ð K = +√(ℓ(ℓ+1)) synth_spin+1(K̂)).
    NUFSHT.nusht_type2_spin!(ws.Ug, ws.ap, ws.gridp)
    NUFSHT.nusht_type2_spin!(ws.wg, ws.wc, ws.grid0)
    @. ws.Kg = abs2(ws.Ug) / 2
    @. ws.Bg = ws.wg * ws.Ug
    NUFSHT.nusht_analyze!(ws.Khat, ws.Kg, ws.grid0; weights = ws.gw)
    NUFSHT.nusht_analyze!(ws.Ahat, ws.Bg, ws.gridp; weights = ws.gw)
    @. ws.Ahat += ws.ladl * ws.Khat

    # Per-degree channel reduction T_rot = Σ_m Re{sym* Â}, T_div = Σ_m Re{anti* Â} (single 1/a factor);
    # |m|>ℓ corners are 0.
    @. ws.Pr = real(conj(ws.sym) * ws.Ahat)
    sum!(ws.Tcol, ws.Pr)
    copyto!(ws.result.rotational_transfer, ws.Tcol); ws.result.rotational_transfer ./= a
    @. ws.Pr = real(conj(ws.anti) * ws.Ahat)
    sum!(ws.Tcol, ws.Pr)
    copyto!(ws.result.divergent_transfer, ws.Tcol); ws.result.divergent_transfer ./= a

    # Enstrophy: ζ = Im(iζ + ½δ) on the grid and the vorticity flux ζU₊, projected as the advection is.
    @. ws.Bg = imag(ws.wg) * ws.Ug
    NUFSHT.nusht_analyze!(ws.Zhat, ws.Bg, ws.gridp; weights = ws.gw)
    _divergence_paired!(ws.result.enstrophy_transfer, ws, ws.Zhat)
    _enstrophy_split!(ws, ws.result.rotational_enstrophy_transfer)
    return FIT.Spherical.with_fit(FIT.Spherical.divergent_transfer_finalize!(ws.result), fit)
end

# The velocity on a tensor-product grid as arrays `(length(θ), length(φ))`, as the barotropic field above.
FIT.calculate_divergent_spherical_transfer!(ws::FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace,
                                            u_θ::AbstractMatrix{<:Real}, u_φ::AbstractMatrix{<:Real}) =
    FIT.calculate_divergent_spherical_transfer!(ws, vec(u_θ), vec(u_φ))

# The split: ζU₊^ψ by the rotational velocity, whose spin+1 coefficients are `sym`, projected as ζU₊ is, and
# ½ζδ = Im(iζ + ½δ)·Re(iζ + ½δ) onto spin 0.
_enstrophy_split!(_, ::Nothing) = nothing
function _enstrophy_split!(ws, TZψ::AbstractVector)
    NUFSHT.nusht_type2_spin!(ws.Bg, ws.sym, ws.gridp)
    @. ws.Bg = imag(ws.wg) * ws.Bg
    NUFSHT.nusht_analyze!(ws.Zhat, ws.Bg, ws.gridp; weights = ws.gw)
    _divergence_paired!(TZψ, ws, ws.Zhat)
    @. ws.Kg = imag(ws.wg) * real(ws.wg)
    NUFSHT.nusht_analyze!(ws.Khat, ws.Kg, ws.grid0; weights = ws.gw)
    _vorticity_paired!(ws.result.enstrophy_source, ws, ws.Khat)
    return nothing
end

# `Σ_m Re{ζ*_lm X_lm}/a³` per degree into `out`, with `ζ_lm = i√(ℓ(ℓ+1)) sym_lm`, for the spin-0 coefficients
# `X` of a unit-sphere field; the unit-sphere `ζ` and `X` carry `a` and `a²`.
function _vorticity_paired!(out, ws, X)
    @. ws.Pr = real(conj(im * ws.ladl * ws.sym) * X)
    return _degree_sum!(out, ws)
end

# As `_vorticity_paired!` for `X = ∇·F`, from the spin+1 coefficients `F̂` of a real vector field `F`: the ladder
# `−√(ℓ(ℓ+1))` of the antisymmetric part of `F̂` and its spin−1 partner `(−1)^(m+1) conj(F̂[ℓ,−m])`.
function _divergence_paired!(out, ws, F̂)
    @views @. ws.Pr = real(conj(im * ws.ladl * ws.sym) *
                           (-ws.ladl * (F̂ - ws.msign * conj(F̂[:, end:-1:1])) / 2))
    return _degree_sum!(out, ws)
end

function _degree_sum!(out, ws)
    sum!(ws.Tcol, ws.Pr)
    copyto!(out, ws.Tcol)
    out ./= ws.radius^3
    return out
end

function FIT.calculate_energy_transfer(
    method::FIT.Types.DivergentSphericalTransferMethod,
    velocity::Tuple{<:AbstractVector, <:AbstractVector},
    coords::Tuple{<:AbstractVector, <:AbstractVector};
    lmax::Integer,
    dealias::Bool = true,
    tol::Real = 1e-10,
    rtol::Union{Nothing, Real} = nothing,
    maxiter::Integer = 4000,
    transform = nothing,
    quadrature_weights::Union{Nothing, AbstractVector} = nothing,
    weights::Union{Nothing, AbstractVector} = nothing,
    nufft::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    execution::ComputationalBackends.AbstractExecutionBackend = ComputationalBackends.AutoBackend(),
)
    exec = FIT.Spherical._spherical_execution(transform, execution, :scattered)
    u_θ, u_φ = velocity
    M = length(u_θ)
    (length(u_φ) == M && length(coords[1]) == M && length(coords[2]) == M) || throw(ArgumentError(
        "velocity components and both coordinate vectors must have equal length; got " *
        "$((M, length(u_φ), length(coords[1]), length(coords[2])))."))
    ws = FIT.Spherical.ScatteredDivergentSphericalTransferWorkspace(
        float(eltype(u_θ)), coords, lmax; radius = float(method.radius), dealias = dealias, tol = tol, rtol = rtol,
        maxiter = maxiter, quadrature_weights = quadrature_weights,
        weights = weights, nufft = nufft, enstrophy = method.enstrophy, execution = exec)
    try
        return FIT.calculate_divergent_spherical_transfer!(ws, u_θ, u_φ)
    finally
        FIT.close!(ws)
    end
end

end # module FlowInvariantTransferNUFSHTExt
