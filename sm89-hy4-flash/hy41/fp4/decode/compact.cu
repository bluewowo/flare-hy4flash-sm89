__device__ __forceinline__ uint4 fetch(const uint4 *w, unsigned j,unsigned count, const unsigned *flags){
 const unsigned lane=j&31;
 const unsigned *p=(const unsigned*)w+((j>>5)*128)+lane;
 const unsigned mask=0x78007800u,hi=0x38003800u;
 const unsigned flag=__ldg(flags+(j>>5));
 unsigned a=__ldcs(p),b=__ldcs(p+32),c=__ldcs(p+64);
 if(flag & (1u<<lane))return make_uint4(a,b,c,__ldcs(p+96));
 unsigned d=((a&mask)>>11)|((b&mask)>>7)|((c&0x38003800u)>>3)|((c&0x40004000u)<<1)|hi;
 return make_uint4((a&~mask)|hi,(b&~mask)|hi,(c&~mask)|hi,d);
}
#include <cuda_bf16.h>
// Three input rows share a vector of weights. Preserve the capture's ordered
// 8-element accumulations, butterfly order, and ascending warp summation.
template<int I> __device__ __forceinline__ float unpack(uint4 x) {
 const unsigned w = I<2?x.x:I<4?x.y:I<6?x.z:x.w;
 return __uint_as_float((I&1)?(w&0xffff0000u):(w<<16));
}
template<int N, int K, int B, int C>
__device__ __forceinline__ void matvec3(const uint4* __restrict__ x,const uint4* __restrict__ w, __nv_bfloat16* __restrict__ y,const unsigned* flags){
 constexpr int D=K/8;
 __shared__ float sm[3*C][B/32];
 int t=threadIdx.x, col=C*blockIdx.x;
 float acc[C][3]={};
 #pragma unroll
 for(int base=0;base<D;base+=B){
    int j=base+t;
    if(j<D){
      uint4 wt[C],act[3];
      #pragma unroll
      for(int c=0;c<C;c++)wt[c]=fetch(w,(col+c)*D+j,N*D,flags);
      #pragma unroll
      for(int r=0;r<3;r++)act[r]=__ldg(x+r*D+j);
      #define STEP(i) for(int c=0;c<C;c++)for(int r=0;r<3;r++)acc[c][r]=__fmaf_rn(unpack<i>(wt[c]),unpack<i>(act[r]),acc[c][r]);
      STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7)
    }
 }
 #pragma unroll
 for(int d=1;d<32;d*=2){
   #pragma unroll
   for(int c=0;c<C;c++){
    #pragma unroll
    for(int r=0;r<3;r++)acc[c][r]+=__shfl_xor_sync(0xffffffff,acc[c][r],d);
   }
 }
 if((t&31)==0){
   #pragma unroll
   for(int c=0;c<C;c++)for(int r=0;r<3;r++)sm[3*c+r][t>>5]=acc[c][r];
 }
 __syncthreads();
 if(t<3*C){
  float v=0;
  #pragma unroll
  for(int j=0;j<B/32;j++)v+=sm[t][j];
  y[(t%3)*N+col+t/3]=__float2bfloat16_rn(v);
 }
}
#define DEF(id,n,k,b,c) extern "C" __global__ void __launch_bounds__(b) bf##id(const uint4* x,const uint4* w,const void* unused,__nv_bfloat16* y,int m,long long xs,long long ws,long long ys,long long xc,long long wc,int vec){matvec3<n,k,b,c>(x,w,y,(const unsigned*)unused);}
DEF(4100,8192,3072,128,1)
DEF(4101,8192,1024,256,2)
DEF(4102,3072,8192,256,1)
DEF(4103,4096,3072,64,1)
DEF(4104,4096,1024,128,1)
DEF(4105,3072,4096,256,1)
