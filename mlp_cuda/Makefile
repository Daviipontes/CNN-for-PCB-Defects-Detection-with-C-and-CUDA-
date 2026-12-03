CXX := g++
NVCC := nvcc
# Opcional: arquitetura da GPU, ex.: make ARCH=sm_86
NVCC_ARCH := $(if $(ARCH),-arch=$(ARCH),)

# Codigo da CPU (g++): programa principal, avaliacao e leitura do dataset.
SRC_CPP := main.cpp avaliacao.cpp $(wildcard dataset/*.cpp)
# Codigo da GPU (nvcc): interface publica e modulos de gpu/.
SRC_CU := processamento.cu $(wildcard gpu/*.cu)

OBJ := $(patsubst %.cpp,obj/%.o,$(SRC_CPP)) $(patsubst %.cu,obj/%.o,$(SRC_CU))
# Qualquer cabecalho alterado recompila tudo: simples e suficiente para um projeto pequeno.
HEADERS := $(wildcard *.h dataset/*.h gpu/*.h gpu/*.cuh third_party/*.h deteccao/*.h)

all: mlp_cuda

mlp_cuda: $(OBJ)
	$(NVCC) $(OBJ) -lz -o mlp_cuda

obj/%.o: %.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) -O3 -std=c++17 -I. -c $< -o $@

obj/%.o: %.cu $(HEADERS)
	@mkdir -p $(dir $@)
	$(NVCC) -O3 -std=c++17 -I. $(NVCC_ARCH) -c $< -o $@

# Detector (deteccao/): gerar_amostras so usa a CPU (roda sem GPU); treinar_detector e detectar
# usam a GPU; detectar tambem usa OpenCV para desenhar as caixas.
DET_COMUM := $(addprefix obj/deteccao/,janela.o arquivos.o posprocessamento.o propostas.o)
GPU_OBJ := $(patsubst %.cu,obj/%.o,$(SRC_CU))

deteccao: gerar_amostras treinar_detector detectar

# obj/dataset/imagem.o entra nos tres: contem a implementacao do stb_image (JPEG/PNG).

gerar_amostras: obj/deteccao/gerar_amostras.o $(DET_COMUM) obj/dataset/zip_reader.o obj/dataset/xml_pcb.o obj/dataset/imagem.o
	$(CXX) $^ -lz -o $@

treinar_detector: obj/deteccao/treinar_detector.o obj/deteccao/aumento.o $(DET_COMUM) obj/dataset/imagem.o $(GPU_OBJ)
	$(NVCC) $^ -o $@

detectar: obj/deteccao/detectar.o obj/deteccao/desenho.o obj/deteccao/propostas_gpu.o $(DET_COMUM) obj/dataset/xml_pcb.o obj/dataset/imagem.o $(GPU_OBJ)
	$(NVCC) $^ $(shell pkg-config --libs opencv4) -o $@

obj/deteccao/desenho.o: deteccao/desenho.cpp $(HEADERS)
	@mkdir -p $(dir $@)
	$(CXX) -O3 -std=c++17 -I. $(shell pkg-config --cflags opencv4) -c $< -o $@

testes:
	python3 testes/executar_testes.py

clean:
	rm -rf obj mlp_cuda saida.csv testes/build gerar_amostras treinar_detector detectar

.PHONY: all clean testes deteccao
