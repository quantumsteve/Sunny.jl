# Vendor-specific batched linear algebra (cuSOLVER, cuBLAS) for KAExt
module KACUDAExt

using CUDA: CUDA, CuArray, CuMatrix, CUBLAS, CUSOLVER
using Sunny: Sunny

Sunny.device_free_memory(::CUDA.CUDABackend) = CUDA.free_memory()

# Batched Cholesky factorization and triangular solves, per precision
potrf_batched(::Type{Float64}) = CUSOLVER.cusolverDnZpotrfBatched
potrf_batched(::Type{Float32}) = CUSOLVER.cusolverDnCpotrfBatched
trsm_batched(::Type{Float64}) = CUBLAS.cublasZtrsmBatched_64
trsm_batched(::Type{Float32}) = CUBLAS.cublasCtrsmBatched_64

# Batched A = u† T for the first `nb` wavevectors, by cuBLAS
function Sunny.vendor_amplitudes!(A::CuArray{Complex{F}, 3}, u::CuArray{Complex{F}, 3}, T::CuArray{Complex{F}, 3},
                                  nb) where F <: Union{Float32, Float64}
    bs = 1:nb
    CUBLAS.gemm_strided_batched!('C', 'N', one(Complex{F}), view(u, :, :, bs), view(T, :, :, bs), zero(Complex{F}),
                                 view(A, :, :, bs))
    return
end

# Workspace in bytes of `CUSOLVER.XsyevBatched!` per n×n matrix in precision F,
# which is roughly independent of the batch size
function syev_workspace_per_matrix(n, F)
    A = CuArray{Complex{F}}(undef, n, n, 1)
    W = CuMatrix{F}(undef, n, 1)
    (gpu, cpu) = (Ref{Csize_t}(0), Ref{Csize_t}(0))
    CUSOLVER.cusolverDnXsyevBatched_bufferSize(CUSOLVER.dense_handle(), CUSOLVER.CuSolverParameters(), 'V', 'L', n,
                                               Complex{F}, A, n, F, W, Complex{F}, gpu, cpu, 1)
    return Int(gpu[])
end

# cusolverDnXsygvStridedBatched needs CUDA 13.5 and the wrapper of CUDA.jl 6.6
use_sygv() = isdefined(CUSOLVER, :cusolverDnXsygvStridedBatched) && CUDA.runtime_version() >= v"13.5"

# Solves A t = λ B t (itype 1) for the Hermitian pencils (A, B) of the first
# `batch` matrices of the strided batches, with eigenvalues ascending in W, and
# t† B t = 1 in A on exit. Returns the `info` of each as a host vector. B is
# overwritten by its Cholesky factor.
function sygv_strided_batched!(A::CuArray{Complex{F}, 3}, B::CuArray{Complex{F}, 3}, W::CuMatrix{F}, batch) where F
    (n, batch) = (Int64(size(A, 1)), Int64(batch))
    (tA, tW) = (convert(CUSOLVER.cudaDataType, Complex{F}), convert(CUSOLVER.cudaDataType, F))
    # A t = λ B t, with vectors, lower
    (itype, jobz, uplo) = (CUSOLVER.CUSOLVER_EIG_TYPE_1, CUSOLVER.CUSOLVER_EIG_MODE_VECTOR, CUBLAS.CUBLAS_FILL_MODE_LOWER)
    dh = CUSOLVER.dense_handle()
    params = CUSOLVER.CuSolverParameters()
    resize!(dh.info, batch)
    (gpu, cpu) = (Ref{Csize_t}(0), Ref{Csize_t}(0))
    CUSOLVER.cusolverDnXsygvStridedBatched_bufferSize(dh, params, itype, jobz, uplo, n, tA, A, n, n^2, tA, B, n, n^2,
                                                      tW, W, n, tA, batch, gpu, cpu)
    CUSOLVER.with_workspaces(dh.workspace_gpu, dh.workspace_cpu, gpu[], cpu[]) do buf_gpu, buf_cpu
        CUSOLVER.cusolverDnXsygvStridedBatched(dh, params, itype, jobz, uplo, n, tA, A, n, n^2, tA, B, n, n^2, tW, W, n,
                                               tA, batch, buf_gpu, sizeof(buf_gpu), buf_cpu, sizeof(buf_cpu), dh.info)
    end
    return Array(view(dh.info, 1:batch))
end

# Batched variant of `Sunny.bogoliubov!` for the first `nb` Hamiltonians of
# `H`, in Float64 or Float32, by the same generalized eigenproblem Ĩ t = λ H t
# that LAPACK's zhegvd solves. The status codes per wavevector are those of
# KAExt: 0 on success, -1 for non-finite H, -2 for unexpected inertia, -3 for
# failure to converge, and j > 0 if the Cholesky factorization of H fails at
# column j. On exit, H is overwritten.
function Sunny.vendor_bogoliubov!(T::CuArray{Complex{F}, 3}, E::CuArray{F, 2}, H::CuArray{Complex{F}, 3}, nb,
                                  status::CuArray{Int32, 1}) where F <: Union{Float32, Float64}
    finite = vec(all(isfinite, view(H, :, :, 1:nb); dims=(1, 2)))
    if !all(finite)
        status .= ifelse.(finite, Int32(0), Int32(-1))
        return
    end
    if use_sygv()
        bogoliubov_sygv!(T, E, H, nb, status)
    else
        bogoliubov_syev!(T, E, H, nb, status)
    end
    return
end

# Ĩ = diag(1, …, 1, -1, …, -1) in the first nb matrices of T
function fill_metric!(T::CuArray{Complex{F}, 3}, nb) where F
    n = size(T, 1)
    L = n ÷ 2
    Tb = view(T, :, :, 1:nb)
    fill!(Tb, 0)
    view(reshape(Tb, n^2, nb), 1:n+1:n^2, :) .= CuArray(Complex{F}[ones(L); -ones(L)])
    return
end

# By cuSOLVER's sygv with strided batches
function bogoliubov_sygv!(T::CuArray{Complex{F}, 3}, E, H, nb, status) where F
    n = size(H, 1)
    fill_metric!(T, nb)

    # Eigenvalues ascending, and eigenvectors t with t† H t = 1 in T
    λ = CuMatrix{F}(undef, n, nb)
    info = sygv_strided_batched!(T, H, λ, nb)
    # info = n + j for a Cholesky failure at column j, and 1 ≤ info ≤ n for an
    # eigensolver that failed to converge
    copyto!(status, ifelse.(info .> n, info .- n, ifelse.(info .> 0, -3, 0)))
    Sunny.finish_vendor_bogoliubov!(T, E, λ, nb, status)
    return
end

# By batched Cholesky factorization and triangular solves, before CUDA 13.5. The
# Cholesky factor H = K K† reduces the problem to the Hermitian A = K⁻¹ Ĩ K⁻†,
# whose eigenvectors y give t = K⁻† y.
function bogoliubov_syev!(T::CuArray{Complex{F}, 3}, E, H, nb, status) where F
    n = size(H, 1)
    if CUSOLVER.version() < v"11.7.1"
        error("cuSOLVER $(CUSOLVER.version()) lacks XsyevBatched; use `to_device(swt; eigensolver=:jacobi)`")
    end

    # Pointers to the matrices of H and T, shared by the batched calls below,
    # which act on the first nb
    Hp = CUBLAS.unsafe_strided_batch(H)
    Tp = CUBLAS.unsafe_strided_batch(T)
    try
        dh = CUSOLVER.dense_handle()
        resize!(dh.info, nb)
        potrf_batched(F)(dh, 'L', n, Hp, n, dh.info, nb)
        copyto!(status, view(dh.info, 1:nb))
        any(!iszero, status) && return

        # A = K⁻¹ Ĩ K⁻†
        trsm!(side, trans) = trsm_batched(F)(CUBLAS.handle(), side, 'L', trans, 'N', n, n, one(Complex{F}), Hp, n, Tp, n, nb)
        fill_metric!(T, nb)
        trsm!('R', 'C')
        trsm!('L', 'N')

        # Eigenvalues ascending and eigenvectors y in T. The workspace of
        # XsyevBatched, about a megabyte per matrix, bounds the sub-batches.
        λ = CuMatrix{F}(undef, n, nb)
        chunk = clamp(CUDA.free_memory() ÷ 2syev_workspace_per_matrix(n, F), 1, nb)
        for b0 in 0:chunk:nb-1
            bs = b0+1:min(b0+chunk, nb)
            (λs, _) = CUSOLVER.XsyevBatched!('V', 'L', view(T, :, :, bs))
            view(λ, :, bs) .= λs
            CUDA.unsafe_free!(λs)
        end

        # t = K⁻† y, then the inertia check, order, normalization and energies
        # shared with other vendors
        trsm!('L', 'C')
        Sunny.finish_vendor_bogoliubov!(T, E, λ, nb, status)
    finally
        CUDA.unsafe_free!(Hp)
        CUDA.unsafe_free!(Tp)
    end
    return
end

end
