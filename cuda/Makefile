NVCC ?= nvcc
ARCH ?= sm_89
CXXFLAGS ?= -O3 -std=c++17 -arch=$(ARCH) --expt-relaxed-constexpr -Xcompiler -O3,-Wall,-Wextra

all: flife_cuda_v3 flife_cuda_v4

flife_cuda_v3: flife_cuda_v3.cu v3_io.cuh v3_kernels.cuh
	$(NVCC) $(CXXFLAGS) -o $@ flife_cuda_v3.cu

flife_cuda_v4: flife_cuda_v4.cu v4_io.cuh v4_kernels.cuh
	$(NVCC) $(CXXFLAGS) -o $@ flife_cuda_v4.cu

clean:
	rm -f flife_cuda_v3 flife_cuda_v4

.PHONY: all clean
