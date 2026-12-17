# ---------------------------------------------------------------------------
# Device paths on a genuine device-array type.
#
# `GPUBackend(KA.CPU())` is a host `Array` behind a backend tag: it exercises the dispatch while
# scalar indexing stays legal, so a path that scalar-indexes still passes there. These tests run on
# JLArrays under `allowscalar(false)`, where such a path raises.
# ---------------------------------------------------------------------------

using Test: Test
using Random: Random
using FFTW: FFTW
using JLArrays: JLArrays
using KernelAbstractions: KernelAbstractions as KA
using FlowInvariantTransfer: FlowInvariantTransfer as FIT
using ComputationalBackends: ComputationalBackends
using SpectralBackends: SpectralBackends

# An FFT for JLArrays, which has none: a plan holds FFTW's plan of a host copy, and an execution moves
# its arrays across in bulk.
struct _HostBounceFFT{P}
    inner::P
end
FFTW.AbstractFFTs.plan_fft(x::JLArrays.JLArray, region; kwargs...) = _HostBounceFFT(FFTW.plan_fft(Array(x), region))
FFTW.AbstractFFTs.plan_bfft(x::JLArrays.JLArray, region; kwargs...) = _HostBounceFFT(FFTW.plan_bfft(Array(x), region))
FFTW.AbstractFFTs.plan_rfft(x::JLArrays.JLArray, region; kwargs...) = _HostBounceFFT(FFTW.plan_rfft(Array(x), region))
FFTW.AbstractFFTs.plan_brfft(x::JLArrays.JLArray, d::Integer, region; kwargs...) =
    _HostBounceFFT(FFTW.plan_brfft(Array(x), d, region))
Base.:*(p::_HostBounceFFT, x::JLArrays.JLArray) = JLArrays.JLArray(p.inner * Array(x))

const _DEV_JL = ComputationalBackends.GPUBackend(JLArrays.JLBackend())
const _DEV_CPU = ComputationalBackends.GPUBackend(KA.CPU())
const _SER_D = ComputationalBackends.SerialBackend()

Test.@testset "device paths (JLArrays, allowscalar(false))" begin
    JLArrays.allowscalar(false)

    Test.@testset "host inputs staged into device memory" begin
        Random.seed!(13)
        x = randn(ComplexF64, 6, 5, 2); y = randn(ComplexF64, 6, 5, 2)
        buf = FIT.Types._staging_buffer(_DEV_JL, x)
        Test.@test buf isa JLArrays.JLArray
        Test.@test Array(buf) == x
        Test.@test Array(FIT.Types._staged!(buf, y)) == y
        Test.@test Array(buf) == y
        d = JLArrays.JLArray(x)
        Test.@test FIT.Types._staged!(buf, d) === d
    end

    Test.@testset "workspace shell index follows the field's array kind" begin
        ns = (8, 8)
        ks = FIT.Utils.wavenumber_grid(ns, (2π, 2π))
        Random.seed!(11)
        û = randn(ComplexF64, ns..., 2)
        ws_host = FIT.Workspaces.ShellToShellWorkspace(û, ks, FIT.Types.LinearBinning(1.0))
        ws_dev = FIT.Workspaces.ShellToShellWorkspace(JLArrays.JLArray(û), ks, FIT.Types.LinearBinning(1.0))
        Test.@test Array(ws_dev.shell_idx) == ws_host.shell_idx
    end

    # The direct-sum transform on device arrays against the same transform on host arrays: the spectral flux
    # in the advective form under each dealiasing and in the rotational form, on a full layout given as plain
    # vectors and on a half layout, and the compressible transfer with its channels.
    Test.@testset "direct sums" begin
        DS = SpectralBackends.DirectSumSpectralBackend()
        matches(d, h) = isapprox(Array(d), h; rtol = 0, atol = 1e-12 * maximum(abs, h))
        Random.seed!(17)
        k2 = map(collect, FIT.Utils.wavenumber_grid((8, 8), (2π, 2π)))
        û2 = randn(ComplexF64, 8, 8, 2)
        k3 = FIT.Utils.wavenumber_grid(Float64, (6, 5, 4), (2π, 2π, 2π))
        û3 = cat((FFTW.rfft(randn(6, 5, 4)) ./ 120 for _ in 1:3)...; dims = 4)
        cases = ((û2, k2, FIT.Types.OrszagTwoThirds(), FIT.Types.Advective()),
                 (û2, k2, FIT.Types.NoDealiasing(), FIT.Types.Advective()),
                 (û2, k2, FIT.Types.PaddedThreeHalves(), FIT.Types.Advective()),
                 (û2, k2, FIT.Types.OrszagTwoThirds(), FIT.Types.Rotational()),
                 (û3, k3, FIT.Types.OrszagTwoThirds(), FIT.Types.Advective()),
                 (û3, k3, FIT.Types.PaddedThreeHalves(), FIT.Types.Rotational()))
        for (û, ks, dealiasing, form) in cases
            kw = (; transform = DS, dealiasing, form)
            h = FIT.calculate_spectral_flux(û, ks; kw...)
            d = FIT.calculate_spectral_flux(JLArrays.JLArray(û), ks; kw...)
            Test.@test matches(d.transfer_spectrum, h.transfer_spectrum)
            Test.@test matches(d.flux, h.flux)
        end
        ρ̂ = randn(ComplexF64, 8, 8)
        for dealiasing in (FIT.Types.OrszagTwoThirds(), FIT.Types.PaddedThreeHalves())
            h = FIT.calculate_compressible_flux(û2, ρ̂, k2; transform = DS, dealiasing)
            d = FIT.calculate_compressible_flux(JLArrays.JLArray(û2), JLArrays.JLArray(ρ̂), k2; transform = DS, dealiasing)
            Test.@test matches(d.flux, h.flux)
            Test.@test all(matches(getfield(d.channels, c), getfield(h.channels, c)) for c in keys(h.channels))
        end
    end
end
