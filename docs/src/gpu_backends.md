# GPU Backend Setup Guide

This guide explains how to use GraphNeuralNetworks.jl with different GPU backends.

## Supported Backends

| Backend | Hardware | Status | Version |
|---------|----------|--------|---------|
| CUDA | NVIDIA GPUs | ✅ Stable | v11.0+ |
| AMDGPU | AMD GPUs |  In Progress | - |
| Metal | Apple Silicon | 🚧 In Progress | - |

---

## CUDA Backend (NVIDIA)

### Prerequisites

- NVIDIA GPU (Compute Capability 6.0+)
- CUDA Toolkit 11.0 or later
- Julia 1.9+

### Installation

```julia
using Pkg
Pkg.add("CUDA")
Pkg.add("GraphNeuralNetworks")
```

### Usage

```julia
using GraphNeuralNetworks, CUDA, Flux

# Create graph
g = gnngraph(edge_index, num_nodes=100)

# Move to GPU
g_gpu = g |> gpu

# Use GNN layers
conv = GCNConv(64 => 32) |> gpu
h = conv(g_gpu, features_gpu)
```

### Troubleshooting

**Error: CUDA not functional**
```julia
using CUDA
CUDA.functional()  # Should return true
CUDA.versioninfo()  # Check installation
```

---

## AMDGPU Backend (AMD)

### Prerequisites

- AMD GPU (RDNA2 or later recommended)
- ROCm 5.0 or later
- Julia 1.9+

### Installation

```julia
using Pkg
Pkg.add("AMDGPU")
Pkg.add("GraphNeuralNetworks")
```

### Usage (Coming Soon)

```julia
using GraphNeuralNetworks, AMDGPU, Flux

# Create graph
g = gnngraph(edge_index, num_nodes=100)

# Move to AMD GPU
g_gpu = g |> gpu  # Automatically uses AMDGPU if available

# Use GNN layers
conv = GCNConv(64 => 32) |> gpu
h = conv(g_gpu, features_gpu)
```

### Troubleshooting

**Check AMDGPU status:**
```julia
using AMDGPU
AMDGPU.functional()  # Should return true
```

**Common issues:**
- ROCm driver version mismatch
- GPU not in supported list
- KernelAbstractions backend selection

---

## Metal Backend (Apple Silicon)

### Prerequisites

- Apple Silicon Mac (M1, M2, M3 series)
- macOS 12.0 or later
- Julia 1.9+

### Installation

```julia
using Pkg
Pkg.add("Metal")
Pkg.add("GraphNeuralNetworks")
```

### Usage (Coming Soon)

```julia
using GraphNeuralNetworks, Metal, Flux

# Create graph
g = gnngraph(edge_index, num_nodes=100)

# Move to Metal GPU
g_gpu = g |> gpu  # Automatically uses Metal if available

# Use GNN layers
conv = GCNConv(64 => 32) |> gpu
h = conv(g_gpu, features_gpu)
```

### Troubleshooting

**Check Metal status:**
```julia
using Metal
Metal.functional()  # Should return true
```

**Common issues:**
- macOS version too old
- Unified memory pressure
- Thread group sizing

---

## Backend Selection

GraphNeuralNetworks.jl automatically selects the best available backend:

```julia
using GraphNeuralNetworks

# Automatic selection
g_gpu = g |> gpu

# Manual selection (advanced)
using KernelAbstractions
g_amd = g |> gpu(backend=:AMDGPU)
g_metal = g |> gpu(backend=:Metal)
```

---

## Performance Tips

### General

- Use batched operations when possible
- Minimize CPU-GPU data transfers
- Profile with `@time` or `CUDA.@profile`

### AMDGPU-Specific

- Use wave64 execution for large graphs
- Optimize memory coalescing
- Monitor ROCm occupancy

### Metal-Specific

- Leverage unified memory architecture
- Tune thread group sizes for M-series chips
- Avoid excessive allocations

---

## Benchmarking

```julia
using GraphNeuralNetworks, BenchmarkTools

# Create test graph
g = gnngraph(rand(1:100, 2, 1000), num_nodes=100)

# Benchmark on CPU
@benchmark GCNConv(64 => 32)(g, features)

# Benchmark on GPU
g_gpu = g |> gpu
features_gpu = features |> gpu
@benchmark GCNConv(64 => 32)(g_gpu, features_gpu)
```

---

## Contributing

We welcome contributions to improve AMDGPU and Metal support!

### How to Help

1. **Test on your hardware**: Report results for your specific GPU
2. **Fix bugs**: Submit PRs for issues you encounter
3. **Optimize kernels**: Improve performance for your architecture
4. **Write docs**: Clarify setup steps for your platform

### Reporting Issues

Use the GPU Backend Test Report template:

```markdown
**Backend**: AMDGPU / Metal
**Hardware**: [Your GPU model]
**Issue**: [Description]
**Reproduction**: [Code snippet]
**Expected**: [What should happen]
```

---

## Resources

- [KernelAbstractions.jl Docs](https://juliagpu.github.io/KernelAbstractions.jl/)
- [AMDGPU.jl Docs](https://juliagpu.github.io/AMDGPU.jl/)
- [Metal.jl Docs](https://juliagpu.github.io/Metal.jl/)
- [GraphNeuralNetworks.jl Docs](https://juliagraphs.org/GraphNeuralNetworks.jl/)

---

## Acknowledgments

This work is part of GSoC 2025: GNN AMDGPU/Apple Silicon Support.

**Mentor**: Carlo Lucibello  
**Contributors**: [Your name and contributors]

---

*Last updated: March 2025*
