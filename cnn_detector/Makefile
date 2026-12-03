CXX ?= g++
NVCC ?= nvcc
FLAGS := -O2 -std=c++17 -Wall -Wextra -I. -I../mlp_cuda
HEADERS := backend.h model.h data.h training.h
ARCH_FLAG := $(if $(ARCH),-arch=$(ARCH),)

all: detector_cpu

build:
	mkdir -p build

# backend.cu compila como C++ (backend CPU, sem GPU) ou com nvcc (CUDA, opcionalmente cuDNN).
build/backend_cpu.o: backend.cu backend.h | build
	$(CXX) $(FLAGS) -x c++ -c $< -o $@

build/backend_cuda.o: backend.cu backend.h | build
	$(NVCC) -O2 -std=c++17 $(ARCH_FLAG) -c $< -o $@

build/backend_cuda_cudnn.o: backend.cu backend.h | build
	$(NVCC) -O2 -std=c++17 $(ARCH_FLAG) -DPCB_USE_CUDNN -c $< -o $@

build/%.o: %.cpp $(HEADERS) | build
	$(CXX) $(FLAGS) -c $< -o $@

# Reaproveita a unidade que contem a implementacao do stb_image.
build/imagem.o: ../mlp_cuda/dataset/imagem.cpp | build
	$(CXX) $(FLAGS) -c $< -o $@

OBJS := build/model.o build/loss.o build/data.o build/metrics.o build/training.o build/imagem.o
detector_cpu: build/main.o $(OBJS) build/backend_cpu.o
	$(CXX) $^ -o $@

detector_cuda: build/main.o $(OBJS) build/backend_cuda.o
	$(NVCC) $^ -o $@

detector_cudnn: build/main.o $(OBJS) build/backend_cuda_cudnn.o
	$(NVCC) $^ -lcudnn -o $@

test_cpu: build/tests.o $(OBJS) build/backend_cpu.o
	$(CXX) $^ -o $@

test_cuda: build/tests.o $(OBJS) build/backend_cuda.o
	$(NVCC) $^ -o $@

test_cudnn: build/tests.o $(OBJS) build/backend_cuda_cudnn.o
	$(NVCC) $^ -lcudnn -o $@

test: test_cpu detector_cpu
	./test_cpu
	python3 test_cli.py

clean:
	rm -rf build detector_cpu detector_cuda detector_cudnn test_cpu test_cuda test_cudnn

.PHONY: all test clean
