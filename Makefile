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
