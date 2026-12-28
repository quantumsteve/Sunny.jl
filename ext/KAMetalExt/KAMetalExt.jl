# Metal-specific hooks for KAExt. Metal Performance Shaders lacks a batched
# Hermitian eigensolver, so `Sunny.vendor_bogoliubov!` calls LAPACK on the host,
# as the :host eigensolver does, but on the shared memory of the device
# without copies.
module KAMetalExt

using LinearAlgebra: PosDefException
using Metal: Metal
using Sunny: Sunny

# Metal GPUs lack Float64
Sunny.device_precision(::Metal.MetalBackend) = Float32

# Memory is unified with the host, so this is the remaining working set that
# Metal recommends for the device, not a hard limit
function Sunny.device_free_memory(::Metal.MetalBackend)
    dev = Metal.device()
    return max(Int(dev.recommendedMaxWorkingSetSize) - Int(dev.currentAllocatedSize), 0)
end

# Arrays with shared storage are wrapped without copying. The wrap waits for
# pending GPU operations on x. Slices along the last dimension are contiguous.
function Sunny.host_view(x::Metal.MtlArray{T, N, Metal.SharedStorage}, nb; copy) where {T, N}
    return (unsafe_wrap(Array, x, (size(x)[1:end-1]..., nb)), true)
end

# Status codes of `Sunny.vendor_bogoliubov!`, as documented in KAExt
const STATUS_OK = Int32(0)
const STATUS_NONFINITE = Int32(-1)

# Solves the first `nb` Hamiltonians of `H` by LAPACK on the host, in Float32,
# on the shared storage of the device in place: LAPACK overwrites each H, and
# writes the transformation and energies directly to `T` and `E`. Threads are
# used only with a BLAS that scales under them. A Hamiltonian that is not
# positive definite gets the column of the failed Cholesky factorization as its
# status, and a non-finite one STATUS_NONFINITE, and neither stops the others.
function Sunny.vendor_bogoliubov!(T::Metal.MtlArray{ComplexF32, 3}, E::Metal.MtlArray{Float32, 2},
                                  H::Metal.MtlArray{ComplexF32, 3}, nb, status::Metal.MtlArray{Int32, 1})
    if !all(x -> x isa Metal.MtlArray{<:Any, <:Any, Metal.SharedStorage}, (H, T, E, status))
        @warn "The :vendor eigensolver on Metal copies arrays that lack shared storage to the host, which is slow. Allocate with shared storage, e.g., set the Metal preference `default_storage` to \"shared\"." maxlog=1
    end
    n = size(H, 1)
    L = n ÷ 2
    (H_h, H_aliased) = Sunny.host_view(H, nb; copy=true)
    (T_h, T_aliased) = Sunny.host_view(T, nb; copy=false)
    (E_h, E_aliased) = Sunny.host_view(E, nb; copy=false)
    (s_h, s_aliased) = Sunny.host_view(status, nb; copy=false)
    threaded = Threads.nthreads() > 1 && !Sunny.using_openblas()
    newbuf() = Sunny.BogoliubovWorkspace{Float32}(L; output=false)
    # Matrix and Vector around slice b of a batch, which contains n² or n entries
    slice(A, b, dims) = unsafe_wrap(Array, pointer(A, (b - 1) * prod(dims) + 1), dims)
    GC.@preserve H_h T_h E_h Sunny.foreach_chunked(newbuf, 1:nb; threaded, warn_blas=true) do ws, b
        try
            Sunny.bogoliubov!(ws, slice(T_h, b, (n, n)), slice(E_h, b, (n,)), slice(H_h, b, (n, n)))
            s_h[b] = STATUS_OK
        catch err
            err isa ArgumentError && (s_h[b] = STATUS_NONFINITE; return)
            err isa PosDefException && (s_h[b] = Int32(err.info); return)
            rethrow()
        end
    end
    s_aliased || copyto!(view(status, 1:nb), s_h)
    T_aliased || copyto!(view(T, :, :, 1:nb), T_h)
    E_aliased || copyto!(view(E, :, 1:nb), E_h)
    return
end

function Sunny.vendor_bogoliubov!(T::Metal.MtlArray{ComplexF32, 3}, E::Metal.MtlArray{Float32, 2},
                                  H::Metal.MtlArray{ComplexF32, 3}, nb, status::Metal.MtlArray{Int32, 1})
    n = size(H, 1)
    L = n ÷ 2
    (H_h, H_aliased) = Sunny.host_view(H, nb; copy=true)
    (T_h, T_aliased) = Sunny.host_view(T, nb; copy=false)
    (E_h, E_aliased) = Sunny.host_view(E, nb; copy=false)
    (s_h, s_aliased) = Sunny.host_view(status, nb; copy=false)
    threaded = Threads.nthreads() > 1 && !Sunny.using_openblas()
    newbuf() = Sunny.BogoliubovWorkspace{Float32}(L; output=false)
    # Matrix and Vector around slice b of a batch, which contains n² or n entries
    slice(A, b, dims) = unsafe_wrap(Array, pointer(A, (b - 1) * prod(dims) + 1), dims)
    GC.@preserve H_h T_h E_h Sunny.foreach_chunked(newbuf, 1:nb; threaded, warn_blas=true) do ws, b
        try
            Sunny.bogoliubov!(ws, slice(T_h, b, (n, n)), slice(E_h, b, (n,)), slice(H_h, b, (n, n)))
            s_h[b] = STATUS_OK
        catch err
            err isa ArgumentError && (s_h[b] = STATUS_NONFINITE; return)
            err isa PosDefException && (s_h[b] = Int32(err.info); return)
            rethrow()
        end
    end
    return
end



end
