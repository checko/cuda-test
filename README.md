# CUDA Test Program

## Overview
This program tests NVIDIA CUDA functionality by performing vector addition on the GPU with detailed performance measurements.

## Performance Results (RTX 4070 Laptop GPU)
- **Host to Device Copy**: 7.545 ms at 10.60 GB/s
- **Kernel Execution**: 0.520 ms (19.22 GFLOPS, 230.61 GB/s memory bandwidth)
- **Device to Host Copy**: 12.439 ms at 3.22 GB/s
- **Test Size**: 10 million elements (114.44 MB total GPU memory)

## Files
- `cuda_test.cu` - Source code with timing measurements
- `cuda_test` - Dynamically linked executable
- `cuda_test_static` - Statically linked executable (CUDA runtime included)

## Static Linking
The `cuda_test_static` executable has the CUDA runtime library statically linked, which means:

### What IS included:
- CUDA runtime library (cudart)
- No need for libcudart.so on target system

### What is NOT included (still required on target machine):
- **NVIDIA GPU driver** (must be installed)
- **NVIDIA GPU hardware** (compatible GPU required)
- Basic system libraries (libc, etc.)

### Portability
You can run `cuda_test_static` on any Linux x86_64 system that has:
1. An NVIDIA GPU
2. NVIDIA driver installed (version 575.x or compatible)
3. Standard Linux libraries (glibc)

You do NOT need to install the CUDA toolkit on the target machine.

### Important Limitation: glibc Compatibility
The statically linked CUDA runtime still depends on the system's **glibc** (GNU C Library). The executable requires a glibc version >= the version it was compiled with.

**Compiled on:** glibc 2.39
**Compatible with:** Ubuntu 22.04+, Debian 12+, and similar modern distributions

**Not compatible with:**
- Ubuntu 20.04 (has glibc 2.31) - will show "GLIBC_2.34 not found" error
- Older distributions with glibc < 2.34

**Solution for older systems:**
- Compile on the target OS version directly
- Use Docker/containers with matching OS version for compilation
- Or upgrade the target system's glibc (if possible)

**Why full static linking doesn't work:**
CUDA cannot be fully statically linked (including glibc) because the NVIDIA driver uses dynamic library loading (dlopen) at runtime to communicate with GPU hardware.

## Compilation Commands

### Dynamic linking (default):
```bash
nvcc cuda_test.cu -o cuda_test
```

### Static linking:
```bash
nvcc -cudart static cuda_test.cu -o cuda_test_static
```

## Usage
```bash
./cuda_test_static
```

## Dependencies Check
```bash
# Check what libraries are required:
ldd cuda_test_static

# Should only show:
# - linux-vdso.so.1
# - libc.so.6
# - /lib64/ld-linux-x86-64.so.2
```

## Test Details
The program performs:
1. GPU device detection and property display
2. Allocation of 114.44 MB on GPU
3. Parallel vector addition of 10 million floats
4. Memory transfer performance measurement
5. Kernel execution performance measurement
6. Result verification

All operations are timed using CUDA events for accurate GPU-time measurement.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
