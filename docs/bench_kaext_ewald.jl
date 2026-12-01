# Benchmark the KernelAbstractions Ewald path. Run with:
#
#     julia --threads=auto --project=docs docs/bench_kaext_ewald.jl [cpu|metal] [wavevectors] [batch_size] [samples]
#
# This benchmark intentionally uses the full `intensities` path so it captures
# reciprocal-mode preprocessing, device transfer, Ewald kernels, eigensolving,
# and output construction.

using Sunny, KernelAbstractions, LinearAlgebra, Random

const backend_name = isempty(ARGS) ? "cpu" : lowercase(ARGS[1])
const Nq = length(ARGS) < 2 ? 10_000 : parse(Int, ARGS[2])
const batch_size = length(ARGS) < 3 ? 256 : parse(Int, ARGS[3])
const samples = length(ARGS) < 4 ? 5 : parse(Int, ARGS[4])

backend_name in ("cpu", "metal") || error("Backend must be `cpu` or `metal`")
backend = if backend_name == "metal"
    @eval import Metal
    Metal.functional() || error("Metal is not functional on this machine")
    Metal.MetalBackend()
else
    KernelAbstractions.CPU()
end

function ewald_model()
    latvecs = lattice_vectors(1.1, 0.9, 0.8, 92, 85, 95)
    cryst = Crystal(latvecs, [[0, 0, 0], [0.3, 0.1, 0.2]], 1)
    g = [2 0.1 0; 0.1 1.8 0; 0 0 2.2]
    sys = System(cryst, [1 => Moment(s=3/2, g=2), 2 => Moment(s=3/2; g)], :dipole; dims=(3, 2, 1))
    set_exchange!(sys, 0.3, Bond(1, 2, [0, 0, 0]))
    set_onsite_coupling!(sys, S -> 0.2*S[3]^2, 1)
    set_field!(sys, [0.5, 0.2, 2])
    enable_dipole_dipole!(sys, 0.2; demag=Sunny.Mat3(I/3))
    polarize_spins!(sys, [0, 0, 1])
    minimize_energy!(sys; maxiters=10_000)
    return SpinWaveTheory(sys; measure=ssf_perp(sys))
end

rng = Xoshiro(0)
swt = ewald_model()
swt_d = to_device(swt; backend)
qs = [rand(rng, 3) for _ in 1:Nq]
energies = range(-2, 20, 25)

function run_device()
    intensities(swt_d, qs; energies, η=0.1, batch_size, threaded=true, output=:device)
    KernelAbstractions.synchronize(backend)
end

run_host() = intensities(swt, qs; energies, η=0.1, threaded=true)

run_host()
run_device()
host_timings = Float64[]
host_allocations = Int[]
device_timings = Float64[]
device_allocations = Int[]
for _ in 1:samples
    GC.gc()
    host_result = @timed run_host()
    push!(host_timings, host_result.time)
    push!(host_allocations, host_result.bytes)
    device_result = @timed run_device()
    push!(device_timings, device_result.time)
    push!(device_allocations, device_result.bytes)
end

println("backend=$backend precision=$(Sunny.device_precision(backend)) " *
        "wavevectors=$Nq batch_size=$batch_size samples=$samples")
println("host_time_min_s=$(minimum(host_timings)) host_time_median_s=$(sort(host_timings)[cld(samples, 2)])")
println("host_alloc_min_bytes=$(minimum(host_allocations)) " *
        "host_alloc_median_bytes=$(sort(host_allocations)[cld(samples, 2)])")
println("device_time_min_s=$(minimum(device_timings)) device_time_median_s=$(sort(device_timings)[cld(samples, 2)])")
println("device_alloc_min_bytes=$(minimum(device_allocations)) " *
        "device_alloc_median_bytes=$(sort(device_allocations)[cld(samples, 2)])")
println("speedup_median=$(sort(host_timings)[cld(samples, 2)] / sort(device_timings)[cld(samples, 2)])")
println("host_times_s=", join(host_timings, ','))
println("device_times_s=", join(device_timings, ','))
