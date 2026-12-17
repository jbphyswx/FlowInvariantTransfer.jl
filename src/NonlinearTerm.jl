module NonlinearTerm

using ..Types: Types
using FlowTransformBindings: FlowTransformBindings as FTB
using ..Workspaces: Workspaces
using SpectralBackends: SpectralBackends

export compute_nonlinear_term, compute_nonlinear_term!, compute_rotational_term!
export synthesize_advecting!, compute_advection!

# ---------------------------------------------------------------------------
# FFTW extension stubs: the legs of the FFT nonlinear term
# ---------------------------------------------------------------------------

_nlt_synth_advecting_fft!(args...) = throw(ArgumentError(
    "FFT-accelerated nonlinear term requires FFTW. Run `using FFTW` to load the extension."))
_nlt_advect_fft!(args...) = throw(ArgumentError(
    "FFT-accelerated nonlinear term requires FFTW. Run `using FFTW` to load the extension."))
_nlt_forward_fft!(args...) = throw(ArgumentError(
    "FFT-accelerated nonlinear term requires FFTW. Run `using FFTW` to load the extension."))
_nlt_padded_synth_fft!(args...) = throw(ArgumentError(
    "Types.PaddedThreeHalves dealiasing requires FFTW. Run `using FFTW` to load the extension."))
_nlt_padded_advect_fft!(args...) = throw(ArgumentError(
    "Types.PaddedThreeHalves dealiasing requires FFTW. Run `using FFTW` to load the extension."))

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

"""
    compute_nonlinear_term(advected_hat, ks; dealiasing=OrszagTwoThirds(),
                           transform=SpectralBackends.AutoSpectralBackend(), advecting_hat=advected_hat)

Compute the pseudospectral nonlinear term `𝒩̂ᵢ(k) = F̂[(uⱼ ∂fᵢ/∂xⱼ)]` — the advection of an
`M`-component field `f` (`advected_hat`) by a velocity `u` (`advecting_hat`). For the momentum
self-advection term pass the velocity as both (the default), giving `N̂ᵢ = F̂[(u·∇)uᵢ]`.

# Arguments
- `advected_hat`: Array of size `(ms..., M)` — Fourier coefficients of the advected field `f`
  (`M = D` for momentum, `M = 1` for a passive scalar / vector potential).
- `ks`: Tuple of 1D wavenumber vectors (length `nd`), one per spatial dimension.

# Keyword Arguments
- `dealiasing::AbstractDealiasing=OrszagTwoThirds()`: dealiasing strategy (NoDealiasing / OrszagTwoThirds / PaddedThreeHalves).
- `transform::SpectralBackends.AbstractSpectralBackend`: `SpectralBackends.AutoSpectralBackend()`
  (default: FFT when FFTW is loaded, else the direct sum), `SpectralBackends.DirectSumSpectralBackend()`
  (no dependencies) or `SpectralBackends.FFTSpectralBackend()` (requires the FFTW extension).
- `advecting_hat`: the advecting velocity `u` (shape `(ms..., D)`, `D ≥ nd`); defaults to
  `advected_hat` (self-advection). Only the `nd` spatial components participate in `(u·∇)`.

# Returns
Array of size `(ms..., M)` containing `𝒩̂ᵢ(k)`.
"""
function compute_nonlinear_term(
    velocity_hat,
    ks;
    dealiasing::Types.AbstractDealiasing = Types.OrszagTwoThirds(),
    transform::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    advecting_hat = velocity_hat,
)
    ws = Workspaces.NonlinearTermWorkspace(velocity_hat, ks; dealiasing=dealiasing)
    compute_nonlinear_term!(ws, velocity_hat, ks;
        dealiasing=dealiasing, transform=transform, advecting_hat=advecting_hat)
    return ws.N̂
end

"""
    compute_nonlinear_term!(ws, advected_hat, ks; dealiasing=OrszagTwoThirds(),
                            transform=SpectralBackends.AutoSpectralBackend(), advecting_hat=advected_hat) -> ws.N̂

In-place version of [`compute_nonlinear_term`](@ref), writing into `ws.N̂`. `ws` is a
`NonlinearTermWorkspace` sized for `advected_hat`.
"""
function compute_nonlinear_term!(
    ws::Workspaces.NonlinearTermWorkspace,
    velocity_hat,
    ks;
    dealiasing::Types.AbstractDealiasing = Types.OrszagTwoThirds(),
    transform::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
    advecting_hat = velocity_hat,
)
    transform = Types.resolve_transform(transform)
    _synthesize_advecting!(ws, advecting_hat, ks, transform, dealiasing)
    _compute_advection!(ws, velocity_hat, ks, transform, dealiasing)
    return ws.N̂
end

"""
    synthesize_advecting!(ws, advecting_hat, ks; dealiasing=OrszagTwoThirds(),
                          transform=AutoSpectralBackend()) -> ws

The advecting velocity of [`compute_nonlinear_term!`](@ref), synthesized into `ws` (on the padded
grid under `PaddedThreeHalves`). A driver that advects several fields by one velocity calls this once
and [`compute_advection!`](@ref) per field.
"""
function synthesize_advecting!(
    ws::Workspaces.NonlinearTermWorkspace,
    advecting_hat,
    ks;
    dealiasing::Types.AbstractDealiasing = Types.OrszagTwoThirds(),
    transform::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
)
    _synthesize_advecting!(ws, advecting_hat, ks, Types.resolve_transform(transform), dealiasing)
    return ws
end

"""
    compute_advection!(ws, advected_hat, ks; dealiasing=OrszagTwoThirds(),
                       transform=AutoSpectralBackend()) -> ws.N̂

[`compute_nonlinear_term!`](@ref) of `advected_hat` by the velocity [`synthesize_advecting!`](@ref)
left in `ws`, with the same `dealiasing` and `transform`.
"""
function compute_advection!(
    ws::Workspaces.NonlinearTermWorkspace,
    advected_hat,
    ks;
    dealiasing::Types.AbstractDealiasing = Types.OrszagTwoThirds(),
    transform::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
)
    _compute_advection!(ws, advected_hat, ks, Types.resolve_transform(transform), dealiasing)
    return ws.N̂
end

# Dispatch on (transform, dealiasing). The advecting velocity `u` is synthesized into
# `ws.u_phys`, or the padded grid's `u_phys` under `PaddedThreeHalves`; the advected field `f` then
# gives `𝒩_i = u_j ∂_j f_i`.
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.OrszagTwoThirds) =
    _direct_synth_into!(ws.u_phys, a, ks, length(ks), true)
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.NoDealiasing) =
    _direct_synth_into!(ws.u_phys, a, ks, length(ks), false)
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.PaddedThreeHalves) =
    _padded_synth_advecting_direct!(_require_pad(ws.pad), a, length(ks))
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.OrszagTwoThirds) =
    _nlt_synth_advecting_fft!(ws, a, ks, true)
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.NoDealiasing) =
    _nlt_synth_advecting_fft!(ws, a, ks, false)
_synthesize_advecting!(ws, a, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.PaddedThreeHalves) =
    _nlt_padded_synth_fft!(ws, a, ks)

_compute_advection!(ws, f, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.OrszagTwoThirds) =
    _advection_direct!(ws, f, ks, true)
_compute_advection!(ws, f, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.NoDealiasing) =
    _advection_direct!(ws, f, ks, false)
_compute_advection!(ws, f, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.PaddedThreeHalves) =
    _padded_advection_direct!(_require_pad(ws.pad), ws.N̂, f, length(ks))
_compute_advection!(ws, f, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.OrszagTwoThirds) =
    _nlt_advect_fft!(ws, f, ks, true)
_compute_advection!(ws, f, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.NoDealiasing) =
    _nlt_advect_fft!(ws, f, ks, false)
_compute_advection!(ws, f, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.PaddedThreeHalves) =
    _nlt_padded_advect_fft!(ws, f, ks)

# The workspace's padded grid; a workspace built for another dealiasing has none.
_require_pad(pad::Workspaces.PaddedGrid) = pad
_require_pad(::Nothing) = throw(ArgumentError(
    "PaddedThreeHalves needs a workspace built for it — construct with dealiasing = Types.PaddedThreeHalves()."))

# Component `c` of a component-last array as a `(…, 1)` view, the shape
# `FlowTransformBindings.padded_embed!`/`padded_truncate!` read and write.
@inline _component(A::AbstractArray{T, N}, c::Int) where {T, N} =
    view(A, ntuple(_ -> Colon(), Val(N - 1))..., c:c)

# ---------------------------------------------------------------------------
# 2/3 dealiasing
# ---------------------------------------------------------------------------
#
# The 2/3 rule truncates both the inputs and the output of the quadratic product: an untruncated
# pair p, q whose sum wraps past Nyquist aliases onto a low mode (p = q = N/2−1 → k ≈ −2). Dealiased
# input modes are skipped when building u and ∇u, and the output is zeroed above the cutoff.

# ---------------------------------------------------------------------------
# Legs of the nonlinear term
#
# `𝒩 = Σ_j u_j ∂_j f` factors into: synthesise the advecting velocity, accumulate the advection,
# transform forward. A caller whose advected field is one Fourier mode (mode-to-mode's slot field) knows
# `∂_j f` analytically, a plane wave, and needs only the first and third legs.
# ---------------------------------------------------------------------------

# `dest[…, c] = Σ_k src[k, c] e^{ik·x}` for the first `ncomp` components, by direct sums.
function _direct_synth_into!(dest, src_hat, ks, ncomp::Int, truncate::Bool)
    nd = length(ks); axes = _sum_axes(ks); ns = FTB.full_size(ks)
    for c in 1:ncomp
        _direct_synthesis!(selectdim(dest, nd + 1, c), selectdim(src_hat, nd + 1, c), axes, ns, truncate, nothing, 0)
    end
    return dest
end

"""
    nlt_forward!(ws, ks, spectral; truncate=true) -> ws.N̂

`𝒩̂ = DFT(ws.N_phys)/Nᵈ`, zeroed above the dealiasing cutoff — the last leg on its own.
"""
nlt_forward!(ws, ks, ::SpectralBackends.FFTSpectralBackend; truncate::Bool = true) =
    _nlt_forward_fft!(ws, ks, truncate)

function nlt_forward!(ws, ks, ::SpectralBackends.DirectSumSpectralBackend; truncate::Bool = true)
    nd = length(ks); axes = _sum_axes(ks); ns = FTB.full_size(ks)
    FT = real(eltype(ws.N̂))
    scale = one(FT) / FT(prod(ns))
    for comp in 1:size(ws.N̂, nd + 1)
        _direct_analysis!(selectdim(ws.N̂, nd + 1, comp), selectdim(ws.N_phys, nd + 1, comp), axes, ns, scale,
                          truncate)
    end
    return ws.N̂
end

# ---------------------------------------------------------------------------
# Direct sums on the padded grid (`PaddedThreeHalves`): each field is embedded in the grid of the
# workspace's `PaddedGrid`, the product formed there, and its forward transform returned to the
# caller's grid, as on the FFT path.
# ---------------------------------------------------------------------------

# `dest[…, j]` for `j = 1:ncomp`: component `j` of `src_hat` embedded in the padded grid and
# synthesised there.
function _padded_direct_synth!(pg, dest, src_hat, ncomp::Int)
    nd = length(pg.ks); Ms = FTB.full_size(pg.ks)
    for j in 1:ncomp
        FTB.padded_embed!(pg.spec1, _component(src_hat, j), pg.maps)
        _direct_synthesis!(selectdim(dest, nd + 1, j), pg.spec, pg.ks, Ms, false, nothing, 0)
    end
    return dest
end

_padded_synth_advecting_direct!(pg, advecting_hat, nd::Int) =
    _padded_direct_synth!(pg, pg.u_phys, advecting_hat, nd)

# `N̂ = (u·∇)f` with `u` in `pg.u_phys`: each gradient of `f` synthesised on the padded grid with the
# padded derivative wavenumbers, the product accumulated there and transformed back.
function _padded_advection_direct!(pg, N̂, advected_hat, nd::Int)
    FT = real(eltype(advected_hat)); Ms = FTB.full_size(pg.ks)
    for c in 1:size(advected_hat, nd + 1)
        nc = selectdim(pg.n_phys, nd + 1, c)
        fill!(nc, zero(FT))
        FTB.padded_embed!(pg.spec1, _component(advected_hat, c), pg.maps)
        for j in 1:nd
            _direct_synthesis!(pg.g_phys, pg.spec, pg.ks, Ms, false, pg.kd[j], j)
            nc .+= selectdim(pg.u_phys, nd + 1, j) .* pg.g_phys
        end
    end
    return _padded_direct_forward!(pg, N̂, nd)
end

# Every component of `pg.n_phys` analysed on the padded grid, divided by its point count and returned to
# the caller's grid in `N̂` (`FlowTransformBindings.padded_truncate!`).
function _padded_direct_forward!(pg, N̂, nd::Int)
    Ms = FTB.full_size(pg.ks)
    for c in 1:size(N̂, nd + 1)
        _direct_analysis!(pg.spec, selectdim(pg.n_phys, nd + 1, c), pg.ks, Ms, pg.invM, false)
        FTB.padded_truncate!(_component(N̂, c), pg.spec1, pg.maps)
    end
    return N̂
end

# ---------------------------------------------------------------------------
# Direct sums. Each output value is one sum over the input grid, and a broadcast over the output indices
# writes them all, so the sums run on host and device arrays alike. With `û = fft(u)/Nᵈ`, synthesis is
# `u(x) = Σ_k û(k) e^{ik·x}` and analysis `û(k) = (1/Nᵈ) Σ_x u(x) e^{-ik·x}`.
# ---------------------------------------------------------------------------

# The axes of `ks` as wavenumber axes, values a kernel holds; a plain vector is the full axis of its length.
_sum_axes(ks::Tuple) = map(_sum_axis, ks)
_sum_axis(a::FTB.AbstractWavenumberAxis) = a
_sum_axis(a::AbstractVector) = FTB.FFTAxis(length(a), length(a) == 1 ? zero(eltype(a)) : a[2] - a[1])

# `k·x` of mode `k` at point `x` of the grid `ns`, `x_d` in units of `2π/n_d`.
@inline _phase(axes, k, x, ns, ::Type{FT}) where {FT} =
    sum(map((a, kd, xd, n) -> FT(2π) * FTB.mode_frequency(a, kd) * FT(xd - 1) / FT(n), axes, Tuple(k), Tuple(x), ns))

# The factor on mode `k`'s coefficient: one, or `i k_j` with `kj` axis `j`'s derivative wavenumbers laid
# along that axis.
@inline _mode_factor(::Nothing, _, _) = true
@inline _mode_factor(kj::AbstractArray, k, j) = im * kj[k[j]]

# `Re Σ_k w(k) f(k) src[k] e^{ik·x}` over the stored modes, `w` the Hermitian weight (`mode_fold`) and `f`
# the factor of `kj`, skipping the modes past the 2/3 cutoff when `truncate`. On a half layout a stored mode
# stands for its conjugate too, so the real part of the weighted sum is the full-spectrum sum.
@inline function _synthesis_point(x, src, axes, ns, truncate::Bool, kj, j::Int)
    FT = real(eltype(src))
    acc = zero(complex(FT))
    @inbounds for k in CartesianIndices(map(length, axes))
        truncate && FTB.is_dealiased(axes, k) && continue
        acc += FTB.mode_fold(axes, k) * _mode_factor(kj, k, j) * src[k] * cis(_phase(axes, k, x, ns, FT))
    end
    return real(acc)
end

# `scale Σ_x src[x] e^{-ik·x}` at mode `k`, zero past the 2/3 cutoff when `truncate`.
@inline function _analysis_point(k, src, axes, ns, scale::FT, truncate::Bool) where {FT}
    truncate && FTB.is_dealiased(axes, k) && return zero(complex(FT))
    acc = zero(complex(FT))
    @inbounds for x in CartesianIndices(ns)
        acc += src[x] * cis(-_phase(axes, k, x, ns, FT))
    end
    return acc * scale
end

# `dest[x] = _synthesis_point(x, …)` at every point of the grid `ns`.
function _direct_synthesis!(dest, src, axes, ns, truncate::Bool, kj, j::Int)
    dest .= (x -> _synthesis_point(x, src, axes, ns, truncate, kj, j)).(CartesianIndices(ns))
    return dest
end

# `dest[k] = _analysis_point(k, …)` at every mode of `axes`, from the values `src` on the grid `ns`.
function _direct_analysis!(dest, src, axes, ns, scale, truncate::Bool)
    dest .= (k -> _analysis_point(k, src, axes, ns, scale, truncate)).(CartesianIndices(map(length, axes)))
    return dest
end

"""
    _is_dealiased(ks, I) -> Bool

`true` if Fourier mode `I` lies in the 2/3-rule discard zone (`FlowTransformBindings.is_dealiased`). Reads the
wavenumber from `ks`, so it holds for both spectral layouts.
"""
@inline _is_dealiased(ks::Tuple, I::CartesianIndex) = FTB.is_dealiased(ks, I)

# ---------------------------------------------------------------------------
# Rotational form ω × u
# ---------------------------------------------------------------------------

_rotational_term_fft!(args...) = throw(ArgumentError(
    "FFT-accelerated nonlinear term requires FFTW. Run `using FFTW` to load the extension."))
_rotational_term_padded_fft!(args...) = throw(ArgumentError(
    "Types.PaddedThreeHalves dealiasing requires FFTW. Run `using FFTW` to load the extension."))

"""
    compute_rotational_term!(ws, velocity_hat, vortex_hat, ks; dealiasing=OrszagTwoThirds(),
                             transform=AutoSpectralBackend()) -> ws.N̂

`𝒩̂ = FFT[ω × u]`, written into `ws.N̂`: `u` is synthesised from `velocity_hat` and `ω = ∇ × v` from
`vortex_hat`, both `(ms..., D)` coefficient arrays in `D = 2` or `3` dimensions (in 2-D `ω` is the scalar
`∂₁v₂ − ∂₂v₁` and the product `ω ẑ × u`), with the normalization, input truncation and output zeroing of
[`compute_nonlinear_term!`](@ref).

`(u·∇)u = ω × u + ∇(½|u|²)`, and the gradient has no projection on a divergence-free `û`, so
`Re{û*·𝒩̂}` is the kinetic-energy transfer density of `(u·∇)u` when `v = u` is solenoidal.
"""
function compute_rotational_term!(
    ws::Workspaces.NonlinearTermWorkspace,
    velocity_hat,
    vortex_hat,
    ks;
    dealiasing::Types.AbstractDealiasing = Types.OrszagTwoThirds(),
    transform::SpectralBackends.AbstractSpectralBackend = SpectralBackends.AutoSpectralBackend(),
)
    nd = length(ks)
    nd in (2, 3) || throw(ArgumentError("the rotational form ω × u is two- or three-dimensional; got nd=$nd."))
    (size(velocity_hat, nd + 1) == nd && size(vortex_hat, nd + 1) == nd && size(ws.N̂, nd + 1) == nd) ||
        throw(DimensionMismatch("the rotational form takes $nd-component fields and a $nd-component workspace."))
    _compute_rotational_term!(ws, velocity_hat, vortex_hat, ks, Types.resolve_transform(transform), dealiasing)
    return ws.N̂
end

_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.OrszagTwoThirds) =
    _rotational_term_direct!(ws, u, v, ks, true)
_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.NoDealiasing) =
    _rotational_term_direct!(ws, u, v, ks, false)
_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.DirectSumSpectralBackend, ::Types.PaddedThreeHalves) =
    _rotational_term_padded_direct!(ws, u, v, ks)
_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.OrszagTwoThirds) =
    _rotational_term_fft!(ws, u, v, ks, true)
_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.NoDealiasing) =
    _rotational_term_fft!(ws, u, v, ks, false)
_compute_rotational_term!(ws, u, v, ks, ::SpectralBackends.FFTSpectralBackend, ::Types.PaddedThreeHalves) =
    _rotational_term_padded_fft!(ws, u, v, ks)

# `ω̂ = i k × v̂` into `out`, with the per-axis derivative wavenumbers `kg` (zero at an even axis's
# Nyquist slot) laid along their axes.
function _curl_hat!(out, v, kg)
    d = ndims(out)
    v1 = selectdim(v, d, 1); v2 = selectdim(v, d, 2); v3 = selectdim(v, d, 3)
    o1 = selectdim(out, d, 1); o2 = selectdim(out, d, 2); o3 = selectdim(out, d, 3)
    k1 = kg[1]; k2 = kg[2]; k3 = kg[3]
    @. o1 = im * (k2 * v3 - k3 * v2)
    @. o2 = im * (k3 * v1 - k1 * v3)
    @. o3 = im * (k1 * v2 - k2 * v1)
    return out
end

# The 2-D vorticity `ω̂ = i(k₁ v̂₂ − k₂ v̂₁)` into component 1 of `out`, with the derivative wavenumbers `kg`.
function _curl2_hat!(out, v, kg)
    d = ndims(out)
    v1 = selectdim(v, d, 1); v2 = selectdim(v, d, 2); o1 = selectdim(out, d, 1)
    k1 = kg[1]; k2 = kg[2]
    @. o1 = im * (k1 * v2 - k2 * v1)
    return out
end

"""
    _cross2_in_place!(W, U) -> W

`W ← ω ẑ × U = (−ω U₂, ω U₁)` with `ω` held in component 1 of `W`. Elementwise broadcasts, so it runs on
device arrays.
"""
function _cross2_in_place!(W, U)
    d = ndims(W)
    ω = selectdim(W, d, 1); w2 = selectdim(W, d, 2)
    u1 = selectdim(U, d, 1); u2 = selectdim(U, d, 2)
    @. w2 = ω * u1
    @. ω = -ω * u2
    return W
end

"""
    _cross_in_place!(W, U, g) -> W

`W ← W × U` over the trailing component axis of three-component fields, with `g` (one component's
shape) as the only scratch. Elementwise broadcasts, so it runs on device arrays.
"""
function _cross_in_place!(W, U, g)
    d = ndims(W)
    w1 = selectdim(W, d, 1); w2 = selectdim(W, d, 2); w3 = selectdim(W, d, 3)
    u1 = selectdim(U, d, 1); u2 = selectdim(U, d, 2); u3 = selectdim(U, d, 3)
    @. g  = w2 * u3 - w3 * u2      # x component
    @. w2 = w1 * u2 - w2 * u1      # z component, held in slot 2
    @. w1 = w3 * u1 - w1 * u3      # y component, held in slot 1
    w3 .= w2
    w2 .= w1
    w1 .= g
    return W
end

# ω̂ into `ws.N̂`, then ω into `ws.N_phys` and u into `ws.u_phys`; `ws.N̂` is overwritten by the forward
# transform of `ω × u` at the end.
function _rotational_term_direct!(ws, velocity_hat, vortex_hat, ks::NTuple{3,Any}, truncate::Bool)
    _curl_hat!(ws.N̂, vortex_hat, ws.operators.kd)
    _direct_synth_into!(ws.N_phys, ws.N̂, ks, 3, truncate)
    _direct_synth_into!(ws.u_phys, velocity_hat, ks, 3, truncate)
    _cross_in_place!(ws.N_phys, ws.u_phys, ws.g_phys)
    return nlt_forward!(ws, ks, SpectralBackends.DirectSumSpectralBackend(); truncate = truncate)
end

function _rotational_term_direct!(ws, velocity_hat, vortex_hat, ks::NTuple{2,Any}, truncate::Bool)
    _curl2_hat!(ws.N̂, vortex_hat, ws.operators.kd)
    _direct_synth_into!(ws.N_phys, ws.N̂, ks, 1, truncate)
    _direct_synth_into!(ws.u_phys, velocity_hat, ks, 2, truncate)
    _cross2_in_place!(ws.N_phys, ws.u_phys)
    return nlt_forward!(ws, ks, SpectralBackends.DirectSumSpectralBackend(); truncate = truncate)
end

# The same on the padded grid: ω̂ on the caller's grid, both fields embedded and synthesised on the
# padded grid, the product formed there and returned to the caller's grid.
function _rotational_term_padded_direct!(ws, velocity_hat, vortex_hat, ::NTuple{3,Any})
    pg = _require_pad(ws.pad)
    _curl_hat!(ws.N̂, vortex_hat, ws.operators.kd)
    _padded_direct_synth!(pg, pg.n_phys, ws.N̂, 3)
    _padded_direct_synth!(pg, pg.u_phys, velocity_hat, 3)
    _cross_in_place!(pg.n_phys, pg.u_phys, pg.g_phys)
    return _padded_direct_forward!(pg, ws.N̂, 3)
end

function _rotational_term_padded_direct!(ws, velocity_hat, vortex_hat, ::NTuple{2,Any})
    pg = _require_pad(ws.pad)
    _curl2_hat!(ws.N̂, vortex_hat, ws.operators.kd)
    _padded_direct_synth!(pg, pg.n_phys, ws.N̂, 1)
    _padded_direct_synth!(pg, pg.u_phys, velocity_hat, 2)
    _cross2_in_place!(pg.n_phys, pg.u_phys)
    return _padded_direct_forward!(pg, ws.N̂, 2)
end

# ---------------------------------------------------------------------------
# Direct-sum reference implementation
# ---------------------------------------------------------------------------

"""
    _advection_direct!(ws, advected_hat, ks, truncate) -> ws.N̂

Reference `O(N²ᴰ)` direct-sum advection of `advected_hat` by the velocity in `ws.u_phys`:
`∂_j f_i(x) = Σ_k i k_j f̂_i e^{ik·x}`, `𝒩_i = Σ_j u_j ∂_j f_i`, `𝒩̂ = DFT(𝒩)/Nᵈ`, with the inputs and
the output truncated to the 2/3 band when `truncate`.

The package convention is `û = fft(u)/Nᵈ`, so synthesis `u(x) = Σ_k û(k) e^{ik·x}` is the unnormalized
inverse and analysis `û(k) = (1/Nᵈ) Σ_x u(x) e^{-ik·x}`; `T(k) = Re{û*·N̂}` is then the physical transfer.
"""
function _advection_direct!(ws::Workspaces.NonlinearTermWorkspace, advected_hat, ks, truncate::Bool)
    nd = length(ks); axes = _sum_axes(ks); ns = FTB.full_size(ks)
    FT = real(eltype(advected_hat))
    # The derivative wavenumbers of the FFT engine: the grid derivative along an axis vanishes at its
    # Nyquist mode.
    kd = ws.operators.kd
    for comp in 1:size(advected_hat, nd + 1)
        f̂_c = selectdim(advected_hat, nd + 1, comp)
        Nc  = selectdim(ws.N_phys, nd + 1, comp)
        fill!(Nc, zero(FT))
        for grad_d in 1:nd
            _direct_synthesis!(ws.g_phys, f̂_c, axes, ns, truncate, kd[grad_d], grad_d)
            Nc .+= selectdim(ws.u_phys, nd + 1, grad_d) .* ws.g_phys
        end
    end
    return nlt_forward!(ws, ks, SpectralBackends.DirectSumSpectralBackend(); truncate = truncate)
end

end # module NonlinearTerm
