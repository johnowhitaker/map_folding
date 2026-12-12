CXXFLAGS ?= -O3 -march=native
build/fold: fold.cpp fold.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++20 -pthread -Wall -Wextra $< -o $@

.PHONY: check
check: build/fold
	python3 check.py

build/pilot: pilot.cpp fold.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++20 -pthread -Wall -Wextra $< -o $@

NVCC ?= nvcc
CUDA_ARCH ?= sm_86
build/hybrid: hybrid.cu fold.hpp
	mkdir -p build
	$(NVCC) -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler=-march=native,-pthread -Xptxas=-v $(NVCCFLAGS) $< -o $@

.PHONY: check-gpu
check-gpu: build/hybrid build/fold
	@set -eu; expected=$$(build/fold 7 4 --limit 32 --stride 107); \
	actual=$$(build/hybrid 4 32 107); test "$$actual" = "$$expected"; \
	echo "OK hybrid 7x7 subset = $$actual"

build/sample: sample.cpp fold.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -std=c++20 -pthread -Wall -Wextra $< -o $@

build/hybrid8 build/hybrid9: build/hybrid%: hybrid.cu fold.hpp
	mkdir -p build
	$(NVCC) -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler=-march=native,-pthread -DSIDE=$* $(NVCCFLAGS) $< -o $@
