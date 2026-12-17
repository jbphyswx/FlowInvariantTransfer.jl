module Spherical

using ..Types: Types
using ComputationalBackends: ComputationalBackends
using SpectralBackends: SpectralBackends
using FlowTransformBindings: FlowTransformBindings as FTB

export calculate_spherical_transfer, calculate_spherical_transfer!,
       SphericalTransferWorkspace, ScatteredSphericalTransferWorkspace,
       calculate_divergent_spherical_transfer, calculate_divergent_spherical_transfer!,
       DivergentSphericalTransferWorkspace, ScatteredDivergentSphericalTransferWorkspace

# ---------------------------------------------------------------------------
# The execution a spherical transfer runs on (shared by the FSH regular-grid and NUFSHT scattered extensions). The
# *input sampling* selects the transform: `FSHTSpectralBackend` for a regular colatitude–longitude grid
# (FastSphericalHarmonics), `NUFSHTSpectralBackend` for scattered points (NUFSHT); an explicit `transform` that
# disagrees throws. Every execution backend runs both. FastSphericalHarmonics runs on the host, a process backend's
# on the calling process's and a device's on its host, the device field copied there.
# ---------------------------------------------------------------------------

# `path` is `:regular` (FSH) or `:scattered` (NUFSHT); returns `execution` resolved.
function _spherical_execution(spectral, execution::ComputationalBackends.AbstractExecutionBackend, path::Symbol)
    expected = path === :regular ? SpectralBackends.FSHTSpectralBackend : SpectralBackends.NUFSHTSpectralBackend
    other    = path === :regular ? "SpectralBackends.NUFSHTSpectralBackend (scattered points)" : "SpectralBackends.FSHTSpectralBackend (regular grid)"
    (spectral === nothing || spectral isa expected) || throw(ArgumentError(
        "spherical transfer on a $(path === :regular ? "regular colatitude–longitude grid" : "scattered point set") " *
        "uses $(nameof(expected)); got transform = $(typeof(spectral)). Use $other for the other sampling."))
    return Types.resolve_execution(execution)
end

# The host backend FastSphericalHarmonics runs on under `execution`: itself on the host, the calling process's own on
# a process backend.
_fsh_execution(e::Union{ComputationalBackends.AbstractSerialBackend, ComputationalBackends.AbstractThreadedBackend}) = e
_fsh_execution(e::Union{ComputationalBackends.AbstractDistributedBackend, ComputationalBackends.AbstractMPIBackend}) =
    _fsh_execution(Types.resolve_execution(ComputationalBackends.local_backend(e)))
_fsh_execution(::ComputationalBackends.AbstractExecutionBackend) = ComputationalBackends.SerialBackend()

# A field as the host `Float64` matrix FastSphericalHarmonics transforms: the field itself when it is one, a copy
# otherwise. The GPUArraysCore extension copies a device field.
_host_matrix(x::AbstractMatrix{Float64}) = x
_host_matrix(x::AbstractMatrix) = Matrix{Float64}(x)

# Where a workspace's product grids run under `execution`: on it, or for a process backend on the calling process's
# own backend, the points plan alone being divided among the processes.
_grid_execution(e::ComputationalBackends.AbstractExecutionBackend) = e
_grid_execution(e::Union{ComputationalBackends.AbstractDistributedBackend, ComputationalBackends.AbstractMPIBackend}) =
    Types.resolve_execution(ComputationalBackends.local_backend(e))

# ---------------------------------------------------------------------------
# Spectral energy/enstrophy transfer for 2D non-divergent (barotropic) flow on the sphere.
#
# Streamfunction ψ, vorticity ζ = ∇²ψ  ⟹  ζ̂_lm = -l(l+1)/a² ψ̂_lm.
# Advection A = J(ψ,ζ) = u·∇ζ,  u = k̂×∇ψ  (nondivergent), computed pseudospectrally from the
# horizontal gradients ∇ψ, ∇ζ (spin-1 "eth" fields) as  A = (1/a²) Im{ conj(∇̂ψ)·∇̂ζ }.
# Degree-spectrum transfers, both conserving (Σ_l T = 0 since ∫ψ J(ψ,ζ) dΩ = 0). With ζ_t = −A,
# E_l = −½Σ_m ψ̂*_lm ζ̂_lm and Z_l = ½Σ_m |ζ̂_lm|², the transfers are −dE_l/dt and −dZ_l/dt:
#
#     T_E(l) = -Σ_m Re{ψ̂*_lm Â_lm},   T_Z(l) = Σ_m Re{ζ̂*_lm Â_lm}.
#
# The transform machinery (analysis/synthesis, eth gradients) lives in the extensions:
# FastSphericalHarmonics for regular colatitude–longitude grids; NUFSHT for scattered points.
# Both share the reduction below by flattening their coefficients to per-mode arrays.
# (Augier–Lindborg 2013; Boer 1983.)
# ---------------------------------------------------------------------------

"""
    calculate_spherical_transfer(...)

Extension entry point for the spherical spectral transfer. Implemented in the
FastSphericalHarmonics (regular grid) and NUFSHT (scattered) extensions; loading one of those
packages provides the method. Prefer the unified `calculate_energy_transfer(SphericalTransferMethod(), …)`.
"""
function calculate_spherical_transfer end

"""
    calculate_spherical_transfer!(ws::SphericalTransferWorkspace, vorticity; kwargs...) -> SphericalTransferResult

In-place spherical spectral transfer reusing `ws`. Implemented in the FastSphericalHarmonics /
NUFSHT extensions. Reuses the workspace's spectral work arrays, per-mode reduction buffers, and the
result vectors, so a repeat call on the same grid allocates only inside the transform library
(FastSphericalHarmonics has no in-place transform API). Build the workspace once with
[`SphericalTransferWorkspace`](@ref).
"""
function calculate_spherical_transfer! end

"""
    SphericalTransferWorkspace(lmax; ...)

Reusable buffers for the regular-grid [`calculate_spherical_transfer!`](@ref). Constructed by the
FastSphericalHarmonics extension; loading it provides the constructor.
"""
struct SphericalTransferWorkspace{CW, JW, GC, IV, RV, PC, RES, R}
    Cζ::CW           # spectral work array — vorticity coefficients (extension layout)
    Cψ::CW           # spectral work array — streamfunction coefficients
    Gψ::GC           # complex spin-1 gradient ðψ on the grid (reused)
    Gζ::GC           # complex spin-1 gradient ðζ on the grid (reused)
    J::JW            # Jacobian A = J(ψ,ζ) on the (dealiased) grid
    degs::IV         # per-mode degree l
    ψv::RV           # per-mode ψ̂ (reduction input)
    ζv::RV           # per-mode ζ̂
    Av::RV           # per-mode Â
    plans::PC        # the transforms' plans (extension type), built with the workspace
    result::RES      # reused Types.SphericalTransferResult (TE/TZ/ΠE/ΠZ)
    radius::R
    lmax::Int
    dealias::Bool
    nthreads::Int    # the transforms' thread count, from the workspace's execution backend
end

function SphericalTransferWorkspace(args...; kwargs...)
    throw(ArgumentError(
        "SphericalTransferWorkspace requires `using FastSphericalHarmonics` (regular grid)."))
end

"""
    ScatteredSphericalTransferWorkspace(coords, lmax; ...)

Reusable buffers for the scattered-point [`calculate_spherical_transfer!`](@ref) (NUFSHT extension).
Holds a spin-0 NUFSHT plan at `lmax` over the scattered points, which fits the vorticity, and two
over a Gauss–Legendre grid, on which the Jacobian of the fitted fields is formed and projected onto
degree `lmax`, plus every coefficient, field and reduction buffer and the result vectors. Build one per
point set and reuse it across snapshots. The plans hold NUFFT resources that
[`close!`](@ref FlowInvariantTransfer.close!) releases; the allocating entries close theirs. Requires
`using NUFSHT`.
"""
struct ScatteredSphericalTransferWorkspace{P0, F0, G1, G0, L0, CM, CB, CG, RF, RG, DC, PB, TC, QW, RES, R}
    plan0::P0        # real spin-0 plan at lmax over the scattered points (the vorticity fit)
    weights0::F0     # the fit's point weights in the plan's memory; `nothing` for the unweighted fit
    grid1::G1        # spin-1 synthesis at lmax over the grid, two columns (ðψ, ðζ)
    grid0::G0        # real spin-0 plan at lmax over the grid (the Jacobian's projection)
    lsmr0::L0        # LSMR workspace of the fit; `nothing` when `qw` makes analysis a projection
    ζ_lm::CM         # (lmax+1, 2lmax+1) vorticity coefficients
    ψ_lm::CM         # streamfunction coefficients
    A_lm::CM         # advection coefficients
    ðc::CB           # (lmax+1, 2lmax+1, 2) spin-1 gradient coefficients of ψ and ζ
    Gg::CG           # (Mg, 2) ðψ and ðζ on the grid
    fr::RF           # (M,) the caller's vorticity, copied into the plans' memory
    Jg::RG           # (Mg,) Jacobian A = J(ψ,ζ) on the grid
    gw::RG           # (Mg,) the grid's quadrature weights, `Σ = 4π`
    ladl::DC         # (lmax+1, 1) eth ladder √(ℓ(ℓ+1)) per degree row
    invll1::DC       # (lmax+1, 1) 1/(ℓ(ℓ+1)), 0 at ℓ = 0
    Pr::PB           # (lmax+1, 2lmax+1) real product scratch for the per-degree row-sum reduce
    Tcol::TC         # (lmax+1, 1) real per-degree column-sum scratch
    # (M,) quadrature weights, `Σw = 4π`, when the points carry a rule exact at degree `2·lmax`.
    # Analysis is then the weighted adjoint `Σⱼ wⱼ fⱼ conj(sYlm(xⱼ))`. `nothing` at points carrying no
    # such rule, where analysis is the least-squares fit.
    qw::QW
    result::RES      # reused Types.SphericalTransferResult
    radius::R
    lmax::Int
    rtol::R
    maxiter::Int
end

function ScatteredSphericalTransferWorkspace(args...; kwargs...)
    throw(ArgumentError("ScatteredSphericalTransferWorkspace requires `using NUFSHT` (scattered points)."))
end

# The barotropic (`Val(0)`) or divergent (`Val(1)`) workspace on a tensor-product grid's axes, colatitudes `θ` by a
# full circle of equally spaced longitudes `φ`, its fields `(length(θ), length(φ))` in column-major order, with the
# scattered workspaces' keywords; a method of the NUFSHT extension.
_tensor_transfer_workspace(args...; kwargs...) = throw(ArgumentError(
    "the transfer over a tensor-product grid's axes, and over FastSphericalHarmonics' nodes on a device, runs " *
    "NUFSHT; run `using NUFSHT`."))

"""
    spherical_transfer_reduce(degree_of_mode, ψ_lm, ζ_lm, A_lm, lmax) -> SphericalTransferResult

Shared degree-spectrum reduction (extension-agnostic). Given, over every `(l,m)` mode `i`,
the mode's degree `degree_of_mode[i]` and the spectral coefficients `ψ_lm`, `ζ_lm`, `A_lm`
(the streamfunction, vorticity, and advection `A = J(ψ,ζ)`), accumulate

    T_E(l) = -Σ_m Re{ψ*_lm A_lm},   T_Z(l) =  Σ_m Re{ζ*_lm A_lm},

the rates `−dE_l/dt` and `−dZ_l/dt` from the advection, and the cumulative fluxes
`Π(L) = Σ_{l≤L} T(l)`, positive for a cascade to higher degree, as the Cartesian flux is. `conj`/`real` make the reduction correct for both the
real-harmonic (regular-grid) and complex spin-0 (scattered) coefficient conventions.
"""
function spherical_transfer_reduce(
    degree_of_mode::AbstractVector{<:Integer},
    ψ_lm::AbstractVector,
    ζ_lm::AbstractVector,
    A_lm::AbstractVector,
    lmax::Integer,
)
    FT = real(eltype(A_lm))
    result = Types.SphericalTransferResult(
        collect(FT, 0:lmax), zeros(FT, lmax + 1), zeros(FT, lmax + 1),
        zeros(FT, lmax + 1), zeros(FT, lmax + 1), nothing)
    return spherical_transfer_reduce!(result, degree_of_mode, ψ_lm, ζ_lm, A_lm)
end

"""
    with_fit(result, fit) -> result′

`result` with its vectors shared and `fit`, the outcome of this call's fits (`nothing` where none ran), in
place of its own.
"""
with_fit(r::Types.SphericalTransferResult, fit) = Types.SphericalTransferResult(
    r.degrees, r.energy_transfer, r.enstrophy_transfer, r.energy_flux, r.enstrophy_flux, fit)

with_fit(r::Types.DivergentSphericalTransferResult, fit) = Types.DivergentSphericalTransferResult(
    r.degrees, r.energy_transfer, r.energy_flux, r.rotational_transfer, r.divergent_transfer,
    r.rotational_flux, r.divergent_flux, r.enstrophy_transfer, r.enstrophy_flux, r.rotational_enstrophy_transfer,
    r.divergent_enstrophy_transfer, r.rotational_enstrophy_flux, r.divergent_enstrophy_flux, r.enstrophy_source, fit)

"""
    with_merged_fit(result, fit) -> result′

`result` with the outcome `fit` merged into its own by `Types.merge_outcomes`; `result` itself when `fit`
is `nothing`.
"""
with_merged_fit(r, ::Nothing) = r
with_merged_fit(r, fit::FTB.SolverResult) = with_fit(r, Types.merge_outcomes(r.fit, fit))

"""
    active_fit(values, s, (θ, φ), active, lmax; tol, rtol, maxiter, nufft, execution) -> (field, fit)

The spin-`s`, degree-`lmax` least-squares fit to `values` at the nodes `active` (linear indices into the
colatitudes `θ` and longitudes `φ`), evaluated at every node. `values` is read at `active` alone; `field`
is real for real `values` at `s = 0` and complex otherwise, `u_θ + i u_φ` for `s = 1`, and `fit` the fit's
outcome, a `FlowTransformBindings.SolverResult`. The keywords are those of the scattered transfer's fits.
The NUFSHT extension provides it.
"""
active_fit(args...; kwargs...) = throw(ArgumentError(
    "the fit over a grid's active cells (`inactive = Types.Exclude()`) runs NUFSHT; " *
    "run `using NUFSHT`, or pass `inactive = Types.ZeroFill()`."))

struct ActiveSphericalFit{PA, PF, C, V, O, A, W, R}
    active_plan::PA
    full_plan::PF
    coefficients::C
    values::V
    output::O
    active::A
    lsmr::W
    rtol::R
    maxiter::Int
end

function ActiveSphericalFit(args...; kwargs...)
    throw(ArgumentError("ActiveSphericalFit requires `using NUFSHT`."))
end

function active_fit! end

"""
    SphericalGridWorkspace

Reusable spherical transfer and masked-field buffers on a FlowGeometries grid. Construct it with
`SphericalTransferWorkspace(field, grid)` or `DivergentSphericalTransferWorkspace(velocity, grid)`.
"""
struct SphericalGridWorkspace{W, F, WF, M, AF, R}
    transfer::W
    fields::F
    work::WF
    mask::M
    active_fit::AF
    route::R
end

Base.show(io::IO, ::SphericalGridWorkspace) = print(io, "SphericalGridWorkspace(…)")
Base.show(io::IO, ::MIME"text/plain", ws::SphericalGridWorkspace) = show(io, ws)

"""
    spherical_transfer_reduce!(result, degree_of_mode, ψ_lm, ζ_lm, A_lm) -> result

In-place degree-spectrum reduction: writes `T_E`/`T_Z` and the cumulative fluxes into the
preallocated `result` vectors (which are zeroed first), reusing them across calls.
"""
function spherical_transfer_reduce!(
    result::Types.SphericalTransferResult,
    degree_of_mode::AbstractVector{<:Integer},
    ψ_lm::AbstractVector,
    ζ_lm::AbstractVector,
    A_lm::AbstractVector,
)
    TE = result.energy_transfer
    TZ = result.enstrophy_transfer
    fill!(TE, zero(eltype(TE)))
    fill!(TZ, zero(eltype(TZ)))
    @inbounds for i in eachindex(degree_of_mode)
        l = degree_of_mode[i]
        a = A_lm[i]
        TE[l + 1] += -real(conj(ψ_lm[i]) * a)
        TZ[l + 1] +=  real(conj(ζ_lm[i]) * a)
    end
    cumsum!(result.energy_flux, TE)
    cumsum!(result.enstrophy_flux, TZ)
    return result
end

Base.show(io::IO, ::SphericalTransferWorkspace) = print(io, "SphericalTransferWorkspace(…)")
Base.show(io::IO, ::MIME"text/plain", w::SphericalTransferWorkspace) = show(io, w)
Base.show(io::IO, ::ScatteredSphericalTransferWorkspace) = print(io, "ScatteredSphericalTransferWorkspace(…)")
Base.show(io::IO, ::MIME"text/plain", w::ScatteredSphericalTransferWorkspace) = show(io, w)

# ===========================================================================================
# Divergent horizontal kinetic-energy spectral transfer — full (rotational + divergent) flow.
#
# Input: the horizontal velocity u = (u_θ, u_φ). Represent it as one complex spin-1 field
# U₊ = u_θ + i u_φ; its spin-1 harmonic coefficients a₊ carry the full horizontal KE
# (Σ|a₊|² = ∫|u|² dΩ, orthonormal). With the spin-(−1) coefficients a₋ of u_θ − i u_φ the field
# splits into rotational (toroidal) sym = (a₊+a₋)/2 and divergent (spheroidal) anti = (a₊−a₋)/2.
#
# Vorticity ζ = k̂·∇×u and divergence δ = ∇·u come from the eth ladder, with signs from the extension's
# spin-harmonic convention; NUFSHT's:
#     ζ_lm = i √(l(l+1)) sym_lm,   δ_lm = −√(l(l+1)) anti_lm.
# The advection is taken in the energy-conserving skew-symmetric form of Augier & Lindborg (2013,
# Appendix A; Eq. 35 of arXiv:1211.0607, with the topography factor β = 1), in Lamb form
#     A = (u·∇)u + ½ u (∇·u) = ∇(½|u|²) + ζ (k̂×u) + ½ δ u = ∇K + (i ζ + ½ δ) U₊,
# with the scalar gradient ∇f = −ð f (eth) and k̂×u ↔ i U₊. The transfer of degree l, −dE_l/dt from
# the advection, is the spin-1 vector-harmonic projection, split into the two channels:
#     T_rot(l) = Σ_m Re{ sym*_lm Â_lm},   T_div(l) = Σ_m Re{ anti*_lm Â_lm},   T = T_rot + T_div,
# and Π(L) = Σ_{l≤L} T(l). The skew-symmetric ½ δ u term makes Σ_l T = 0 for divergent flow; in the
# non-divergent limit (δ = 0) T reduces to the barotropic `SphericalTransferMethod` energy transfer.
#
# The enstrophy transfer takes the curl of the advection itself, k̂·∇×((u·∇)u) = k̂·∇×(ζ k̂×u) = ∇·(ζu):
#     T_Z(l) = Σ_m Re{ ζ*_lm [∇·(ζu)]_lm },   Σ_l T_Z = ∫ζ ∇·(ζu) dΩ = ½∫ζ²δ dΩ,
# the vorticity's advection by the full velocity, which reduces to the barotropic T_Z when δ = 0. Point by
# point ζ ∇·(ζu) = ∇·(½ζ²u_ψ) + ∇·(½ζ²u_χ) + ½ζ²δ (u_ψ = k̂×∇ψ, u_χ = ∇χ), and T_Z splits alike:
#     T_Z^ψ(l) = Σ_m Re{ ζ*_lm [u_ψ·∇ζ]_lm },   T_Z^χ(l) = Σ_m Re{ ζ*_lm [u_χ·∇ζ + ½ζδ]_lm },
#     S_Z(l) = Σ_m Re{ ζ*_lm [½ζδ]_lm },
# the transport by the rotational and by the divergent velocity, Σ_l T_Z^ψ = Σ_l T_Z^χ = 0, and the
# production by the divergence, Σ_l S_Z = ½∫ζ²δ dΩ. The extensions write T_Z, and under `EnstrophySplit()`
# T_Z^ψ and S_Z, T_Z^χ being the remainder. Products are quadratic, of degree up to 2·lmax, so the advection is formed where they are resolved and
# projected onto l ≤ lmax. (Augier–Lindborg 2013; Burgess–Erler–Shepherd 2013.)
#
# The transform machinery lives in the extensions (FastSphericalHarmonics regular grid; NUFSHT
# scattered points); both share the finalisation below.
# ===========================================================================================

"""
    calculate_divergent_spherical_transfer(...)

Extension entry point for the divergent horizontal-KE spherical spectral transfer. Implemented in the
FastSphericalHarmonics (regular grid) and NUFSHT (scattered) extensions; loading one provides the
method. Prefer the unified `calculate_energy_transfer(DivergentSphericalTransferMethod(), …)`.
"""
function calculate_divergent_spherical_transfer end

"""
    calculate_divergent_spherical_transfer!(ws, u_θ, u_φ; kwargs...) -> DivergentSphericalTransferResult

In-place divergent spherical KE transfer reusing `ws`. Implemented in the FastSphericalHarmonics /
NUFSHT extensions. Build the workspace once with [`DivergentSphericalTransferWorkspace`](@ref)
(regular grid) or [`ScatteredDivergentSphericalTransferWorkspace`](@ref) (scattered points).
"""
function calculate_divergent_spherical_transfer! end

"""
    DivergentSphericalTransferWorkspace(lmax; ...)

Reusable buffers for the regular-grid [`calculate_divergent_spherical_transfer!`](@ref)
(FastSphericalHarmonics extension; loading it provides the constructor): the work-grid fields, the
embed targets, the transforms' plans and the reused [`DivergentSphericalTransferResult`](@ref FlowInvariantTransfer.Types.DivergentSphericalTransferResult).
FastSphericalHarmonics has no in-place transform API, so the spin-weighted transforms/eth allocate
their outputs on every call. Requires `using FastSphericalHarmonics`.
"""
struct DivergentSphericalTransferWorkspace{RES, R, RW, CW, RC, PC}
    uθw::RW          # (lwork) velocity components on the work grid
    uφw::RW
    ζw::RW           # (lwork) vorticity / divergence on the work grid
    δw::RW
    K::RW            # (lwork) kinetic energy ½|u|², then ∇·(ζu), u_ψ·∇ζ and ½ζδ in turn
    Adv::CW          # (lwork) complex spin+1 advection A = ∇K + (iζ + ½δ)U₊
    Cw1::CW          # (lwork) spin+1 embed target
    Cw0::RW          # (lwork) spin-0 embed target
    χc::RC           # (lmax) velocity-potential coefficients χ = ∇⁻²δ
    plans::PC        # the transforms' plans (extension type), built with the workspace
    result::RES      # reused Types.DivergentSphericalTransferResult
    radius::R
    lmax::Int
    lwork::Int
    dealias::Bool
    nthreads::Int    # the transforms' thread count, from the workspace's execution backend
end

function DivergentSphericalTransferWorkspace(args...; kwargs...)
    throw(ArgumentError(
        "DivergentSphericalTransferWorkspace requires `using FastSphericalHarmonics` (regular grid)."))
end

"""
    ScatteredDivergentSphericalTransferWorkspace(coords, lmax; ...)

Reusable buffers for the scattered-point [`calculate_divergent_spherical_transfer!`](@ref) (NUFSHT
extension; loading it provides the constructor). Holds a spin+1 NUFSHT plan at `lmax` over the
scattered points, which fits the velocity, and spin+1 and spin-0 plans over a Gauss–Legendre grid, on
which the advection of the fitted velocity is formed and projected onto degree `lmax`, plus every
coefficient, field and reduction buffer and the result. The plans hold NUFFT resources that
[`close!`](@ref FlowInvariantTransfer.close!) releases. Requires `using NUFSHT`.
"""
struct ScatteredDivergentSphericalTransferWorkspace{PP, FP, GP, G0, LP, CM, CV, RF, CG, RG, DC, MS, PB, TC, QW, RES, R}
    planp::PP        # spin+1 plan at lmax over the scattered points (the fit of U₊)
    weightsp::FP     # the fit's point weights in the plan's memory; `nothing` for the unweighted fit
    gridp::GP        # spin+1 plan at lmax over the grid (U₊, the projection of (iζ + ½δ)U₊)
    grid0::G0        # spin-0 plan at lmax over the grid (iζ + ½δ, the projection of ½|u|²)
    lsmrp::LP        # LSMR workspace of the fit; `nothing` when `qw` makes analysis a projection
    ap::CM; am::CM; sym::CM; anti::CM       # (lmax+1, 2lmax+1) spin±1 coefficients and their split
    wc::CM                                  # spin-0 coefficients of iζ + ½δ
    Khat::CM                                # spin-0 coefficients of ½|u|², then of ½ζδ
    Ahat::CM                                # spin+1 advection coefficients
    Zhat::CM                                # spin+1 coefficients of the vorticity flux ζU₊, then of ζU₊^ψ
    Up::CV                                  # (M,) U₊ at the points
    uθ::RF; uφ::RF                          # (M,) the caller's velocity, copied into the plans' memory
    Ug::CG; wg::CG                          # (Mg,) U₊ and iζ + ½δ on the grid
    Bg::CG                                  # (Mg,) (iζ + ½δ)U₊ on the grid, then ζU₊, then ζU₊^ψ
    Kg::RG                                  # (Mg,) ½|u|² on the grid, then ½ζδ
    gw::RG                                  # (Mg,) the grid's quadrature weights, `Σ = 4π`
    ladl::DC                                # (lmax+1, 1) ladder √(l(l+1))
    msign::MS                               # (1, 2lmax+1) (−1)^(m+1) per order column
    Pr::PB                                  # (lmax+1, 2lmax+1) real product scratch (row-sum reduce)
    Tcol::TC                                # (lmax+1, 1) real per-degree column-sum scratch
    # (M,) quadrature weights, `Σw = 4π`, when the points carry a rule exact at degree `2·lmax`;
    # `nothing` at points carrying no such rule. See the barotropic workspace.
    qw::QW
    result::RES
    radius::R
    lmax::Int
    rtol::R
    maxiter::Int
end

function ScatteredDivergentSphericalTransferWorkspace(args...; kwargs...)
    throw(ArgumentError(
        "ScatteredDivergentSphericalTransferWorkspace requires `using NUFSHT` (scattered points)."))
end

"""
    divergent_transfer_finalize!(result) -> result

Shared finalisation (extension-agnostic): given the per-degree rotational and divergent channel
transfers already written into `result.rotational_transfer` / `result.divergent_transfer`, and the
enstrophy transfer, its rotational part and its source in `result.enstrophy_transfer`,
`result.rotational_enstrophy_transfer` and `result.enstrophy_source`, fill the total
`energy_transfer = T_rot + T_div`, the cumulative fluxes `Π(L) = Σ_{l≤L} T(l)`, and under the split the
divergent part `T_Z^χ = T_Z − T_Z^ψ − S_Z` and its and `T_Z^ψ`'s fluxes.
"""
function divergent_transfer_finalize!(result::Types.DivergentSphericalTransferResult)
    Trot = result.rotational_transfer
    Tdiv = result.divergent_transfer
    T = result.energy_transfer
    @inbounds for i in eachindex(T)
        T[i] = Trot[i] + Tdiv[i]
    end
    cumsum!(result.energy_flux, T)
    cumsum!(result.rotational_flux, Trot)
    cumsum!(result.divergent_flux, Tdiv)
    cumsum!(result.enstrophy_flux, result.enstrophy_transfer)
    _split_finalize!(result, result.divergent_enstrophy_transfer)
    return result
end

_split_finalize!(_, ::Nothing) = nothing
function _split_finalize!(result::Types.DivergentSphericalTransferResult, TZχ::AbstractVector)
    @. TZχ = result.enstrophy_transfer - result.rotational_enstrophy_transfer - result.enstrophy_source
    cumsum!(result.rotational_enstrophy_flux, result.rotational_enstrophy_transfer)
    cumsum!(result.divergent_enstrophy_flux, TZχ)
    return nothing
end

"""
    _divergent_result(FT, lmax, enstrophy) -> DivergentSphericalTransferResult

A zeroed result over the degrees `0…lmax` in `FT`, its split fields vectors under `EnstrophySplit()` and
`nothing` under `EnstrophyTotal()`.
"""
function _divergent_result(::Type{FT}, lmax::Integer, enstrophy::Types.AbstractEnstrophyOutput) where {FT}
    z() = zeros(FT, lmax + 1)
    s = _split_vectors(enstrophy, z)
    return Types.DivergentSphericalTransferResult(collect(FT, 0:lmax), z(), z(), z(), z(), z(), z(), z(), z(), s...,
                                                  nothing)
end
_split_vectors(::Types.EnstrophyTotal, _) = (nothing, nothing, nothing, nothing, nothing)
_split_vectors(::Types.EnstrophySplit, z::F) where {F} = (z(), z(), z(), z(), z())

Base.show(io::IO, ::DivergentSphericalTransferWorkspace) = print(io, "DivergentSphericalTransferWorkspace(…)")
Base.show(io::IO, ::MIME"text/plain", w::DivergentSphericalTransferWorkspace) = show(io, w)
Base.show(io::IO, ::ScatteredDivergentSphericalTransferWorkspace) = print(io, "ScatteredDivergentSphericalTransferWorkspace(…)")
Base.show(io::IO, ::MIME"text/plain", w::ScatteredDivergentSphericalTransferWorkspace) = show(io, w)

end # module Spherical
