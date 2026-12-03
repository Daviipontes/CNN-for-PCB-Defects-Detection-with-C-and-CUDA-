#line 1 "/tmp/claude-1000/-home-luccadallolio-estudos/4dc9c261-eee7-45ab-88ce-745da8263015/scratchpad/fix/mlp_cuda/gpu/gemm.cu"
#include "gpu/gemm.h"

#include "gpu/ativacoes.cuh"
#include "gpu/cuda_util.h"

// regra dos kernels com __syncthreads(): nenhuma thread sai antes da hora.
// thread fora da matriz segue o laco e so pula leitura/escrita, assim todas chegam nas mesmas barreiras

// cada bloco calcula um pedaco 64x64 de c andando em k de 8 em 8.
// 256 threads (16 x 16), cada uma acumula 4x4 valores em registrador.
// a thread (tx, ty) pega as linhas ty + 16*i e colunas tx + 16*j (i, j = 0..3): assim a memoria compartilhada
// nao tem conflito de banco e threads vizinhas gravam colunas vizinhas de c (escrita coalescida)
constexpr int TILE_M = 64;
constexpr int TILE_N = 64;
constexpr int TILE_K = 8;
constexpr int THREADS_GEMM = 256;
constexpr int PREENCHIMENTO = 4;  // linhas de 68 floats pra escrita nos tiles cair em 32 bancos diferentes

template <bool TRANSP_A, bool TRANSP_B>
__global__ void __launch_bounds__(THREADS_GEMM)
kernelGemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
           int M, int N, int K, Epilogo epilogo,
           const float* __restrict__ vies, const float* __restrict__ aux, Ativacao ativacao) {

    // tiles guardados por k: as[k][m] e bs[k][n]
    __shared__ float As[TILE_K][TILE_M + PREENCHIMENTO];
    __shared__ float Bs[TILE_K][TILE_N + PREENCHIMENTO];

    const int tid = threadIdx.x;
    const int tx = tid % 16;
    const int ty = tid / 16;
    const int linha0 = blockIdx.y * TILE_M;
    const int coluna0 = blockIdx.x * TILE_N;

    float soma[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) soma[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {

        // 1) carga cooperativa do tile de a (64 x 8 = 512 valores, 2 por thread).
        //    threads seguidas leem enderecos seguidos: ao longo de k se a é m x k, ao longo de m se ta transposta
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e = tid + r * THREADS_GEMM;
            const int m = TRANSP_A ? (e % TILE_M) : (e / TILE_K);
            const int k = TRANSP_A ? (e / TILE_M) : (e % TILE_K);
            const int gm = linha0 + m;
            const int gk = k0 + k;
            float v = 0.0f;  // zero fora da matriz nao muda a soma
            if (gm < M && gk < K)
                v = TRANSP_A ? A[(size_t)gk * M + gm] : A[(size_t)gm * K + gk];
            As[k][m] = v;
        }

        // 2) mesma coisa pro tile de b (8 x 64)
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int e = tid + r * THREADS_GEMM;
            const int n = TRANSP_B ? (e / TILE_K) : (e % TILE_N);
            const int k = TRANSP_B ? (e % TILE_K) : (e / TILE_N);
            const int gn = coluna0 + n;
            const int gk = k0 + k;
            float v = 0.0f;
            if (gn < N && gk < K)
                v = TRANSP_B ? B[(size_t)gn * K + gk] : B[(size_t)gk * N + gn];
            Bs[k][n] = v;
        }

        __syncthreads();  // tile tem q estar completo antes de qualquer leitura

        // 3) produto externo: cada valor lido da memoria compartilhada é usado 4 vezes
        #pragma unroll
        for (int k = 0; k < TILE_K; ++k) {
            float a[4], b[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = As[k][ty + 16 * i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = Bs[k][tx + 16 * j];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) soma[i][j] += a[i] * b[j];
        }

        __syncthreads();  // ninguem sobrescreve o tile enquanto outra thread ainda ta lendo
    }

    // 4) epilogo fundido e escrita checando limite
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int linha = linha0 + ty + 16 * i;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int coluna = coluna0 + tx + 16 * j;
            if (linha < M && coluna < N) {
                float v = soma[i][j];
                if (epilogo == Epilogo::ViesAtivacao)
                    v = ativar(v + vies[coluna], ativacao);
                else if (epilogo == Epilogo::GradienteAtivacao)
                    v *= derivadaPelaSaida(aux[(size_t)linha * N + coluna], ativacao);
                C[(size_t)linha * N + coluna] = v;
            }
        }
    }
}

void gemm(const float* A, const float* B, float* C, int M, int N, int K,
          bool transpA, bool transpB, Epilogo epilogo,
          const float* vies, const float* aux, Ativacao ativacao) {
    const dim3 bloco(THREADS_GEMM);
    const dim3 grid((N + TILE_N - 1) / TILE_N, (M + TILE_M - 1) / TILE_M);
    if (!transpA && !transpB)
        emu::launch(dim3(grid), dim3(bloco), [&]{ kernelGemm<false, false>(A, B, C, M, N, K, epilogo, vies, aux, ativacao); });
    else if (transpA && !transpB)
        emu::launch(dim3(grid), dim3(bloco), [&]{ kernelGemm<true, false>(A, B, C, M, N, K, epilogo, vies, aux, ativacao); });
    else if (!transpA && transpB)
        emu::launch(dim3(grid), dim3(bloco), [&]{ kernelGemm<false, true>(A, B, C, M, N, K, epilogo, vies, aux, ativacao); });
    else
        emu::launch(dim3(grid), dim3(bloco), [&]{ kernelGemm<true, true>(A, B, C, M, N, K, epilogo, vies, aux, ativacao); });
    verificarCUDA(cudaGetLastError(), "Lancamento do kernel GEMM");
}
