// DATA 266 HW1 — Shriram Dundigalla (SID4 9015)
// Tiled square matrix multiplication, C = A * B, timed against a CPU baseline.
//
// threads(16,16) = 256 threads per block, each block producing one 16x16 tile of C.
// The grid is ceil(N/16) blocks in each direction. The bounds checks let the kernel
// handle sizes that are not multiples of 16.

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){ \
  std::fprintf(stderr,"CUDA error %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); \
  std::exit(EXIT_FAILURE); } } while(0)

constexpr int TILE=16;

__global__ void matmul_tiled(const float* A,const float* B,float* C,int n){
  __shared__ float As[TILE][TILE], Bs[TILE][TILE];
  int row=blockIdx.y*TILE+threadIdx.y, col=blockIdx.x*TILE+threadIdx.x;
  float sum=0.0f;
  for(int t=0;t<(n+TILE-1)/TILE;++t){
    int ac=t*TILE+threadIdx.x, br=t*TILE+threadIdx.y;
    As[threadIdx.y][threadIdx.x]=(row<n&&ac<n)?A[(size_t)row*n+ac]:0.0f;
    Bs[threadIdx.y][threadIdx.x]=(br<n&&col<n)?B[(size_t)br*n+col]:0.0f;
    __syncthreads();
    #pragma unroll
    for(int k=0;k<TILE;++k) sum+=As[threadIdx.y][k]*Bs[k][threadIdx.x];
    __syncthreads();
  }
  if(row<n&&col<n) C[(size_t)row*n+col]=sum;
}

// CPU baseline. Same O(N^3) algorithm, but blocked and reordered so that the
// comparison is against reasonable CPU code rather than a cache-hostile triple loop.
void matmul_cpu(const float* A,const float* B,float* C,int n){
  std::fill(C,C+(size_t)n*n,0.0f);
  constexpr int BS=64;
  for(int ii=0;ii<n;ii+=BS) for(int kk=0;kk<n;kk+=BS) for(int jj=0;jj<n;jj+=BS)
    for(int i=ii;i<std::min(ii+BS,n);++i)
      for(int k=kk;k<std::min(kk+BS,n);++k){
        float a=A[(size_t)i*n+k];
        for(int j=jj;j<std::min(jj+BS,n);++j) C[(size_t)i*n+j]+=a*B[(size_t)k*n+j];
      }
}

float elapsed_ms(cudaEvent_t a,cudaEvent_t b){
  float ms=0; CUDA_CHECK(cudaEventElapsedTime(&ms,a,b)); return ms;
}

int main(int argc,char** argv){
  std::vector<int> sizes={256,1024,4096};
  if(argc==2) sizes={std::atoi(argv[1])};
  int device_count=0; CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if(!device_count){ std::fprintf(stderr,"No CUDA device found\n"); return EXIT_FAILURE; }
  cudaDeviceProp prop{}; CUDA_CHECK(cudaGetDeviceProperties(&prop,0));
  std::fprintf(stderr,"GPU: %s, tile size %d\n",prop.name,TILE);
  std::printf("matrix_size,blocks_x,blocks_y,threads_x,threads_y,cpu_ms,h2d_ms,kernel_ms,d2h_ms,gpu_total_ms,end_to_end_speedup,max_abs_error,correct\n");

  for(int n:sizes){
    if(n<=0){std::fprintf(stderr,"Invalid size\n"); return EXIT_FAILURE;}
    size_t elems=(size_t)n*n, bytes=elems*sizeof(float);
    std::vector<float>A(elems),B(elems),Ccpu(elems),Cgpu(elems);
    std::mt19937 gen(9015); std::uniform_real_distribution<float>d(-0.25f,0.25f);
    for(size_t i=0;i<elems;++i){A[i]=d(gen);B[i]=d(gen);}

    auto c0=std::chrono::steady_clock::now(); matmul_cpu(A.data(),B.data(),Ccpu.data(),n);
    auto c1=std::chrono::steady_clock::now();
    double cpu_ms=std::chrono::duration<double,std::milli>(c1-c0).count();

    float *da=nullptr,*db=nullptr,*dc=nullptr;
    CUDA_CHECK(cudaMalloc(&da,bytes)); CUDA_CHECK(cudaMalloc(&db,bytes)); CUDA_CHECK(cudaMalloc(&dc,bytes));
    dim3 threads(TILE,TILE), blocks((n+TILE-1)/TILE,(n+TILE-1)/TILE);
    cudaEvent_t e0,e1,e2,e3; CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    // Warmup includes transfers and one launch, excluded from reported timing.
    CUDA_CHECK(cudaMemcpy(da,A.data(),bytes,cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db,B.data(),bytes,cudaMemcpyHostToDevice));
    matmul_tiled<<<blocks,threads>>>(da,db,dc,n); CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr int REPEATS=3;
    float h2d=0,kernel=0,d2h=0;
    for(int r=0;r<REPEATS;++r){
      CUDA_CHECK(cudaEventRecord(e0));
      CUDA_CHECK(cudaMemcpyAsync(da,A.data(),bytes,cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpyAsync(db,B.data(),bytes,cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaEventRecord(e1));
      matmul_tiled<<<blocks,threads>>>(da,db,dc,n); CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaEventRecord(e2));
      CUDA_CHECK(cudaMemcpyAsync(Cgpu.data(),dc,bytes,cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaEventRecord(e3)); CUDA_CHECK(cudaEventSynchronize(e3));
      h2d+=elapsed_ms(e0,e1); kernel+=elapsed_ms(e1,e2); d2h+=elapsed_ms(e2,e3);
    }
    h2d/=REPEATS; kernel/=REPEATS; d2h/=REPEATS;
    float maxerr=0; for(size_t i=0;i<elems;++i) maxerr=std::max(maxerr,std::fabs(Ccpu[i]-Cgpu[i]));
    // Error grows with N due to floating-point summation; tolerance scales mildly.
    float tol=1e-3f*std::max(1,n/256); bool ok=maxerr<=tol;
    float total=h2d+kernel+d2h; double speedup=cpu_ms/total;
    std::printf("%d,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.6g,%s\n",
      n,blocks.x,blocks.y,threads.x,threads.y,cpu_ms,h2d,kernel,d2h,total,speedup,maxerr,ok?"PASS":"FAIL");
    CUDA_CHECK(cudaEventDestroy(e0));CUDA_CHECK(cudaEventDestroy(e1));CUDA_CHECK(cudaEventDestroy(e2));CUDA_CHECK(cudaEventDestroy(e3));
    CUDA_CHECK(cudaFree(da));CUDA_CHECK(cudaFree(db));CUDA_CHECK(cudaFree(dc));
    if(!ok) return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
