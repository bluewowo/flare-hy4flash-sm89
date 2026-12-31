#include <cuda_bf16.h>
using B=__nv_bfloat16;
struct alignas(8) P {B a[4];};
__device__ __forceinline__ float sum(float v){
#pragma unroll
for(int i=1;i<=16;i*=2)v+=__shfl_xor_sync(0xffffffff,v,i);return v;}
extern "C" __global__ __launch_bounds__(256*BT)
void _prefill(const B*__restrict__ s,const B*__restrict__ b,const float*__restrict__ p,const B*__restrict__ g,B*__restrict__ u,const float*__restrict__ f,float*__restrict__ o,void*,void*){
 extern __shared__ __align__(16) char raw[];
 P* all=(P*)raw;
 int t=threadIdx.x, r=t/256, i=t%256, row=blockIdx.x*BT+r;
 P* m=all+r*3072;
 float *tmp=(float*)(all+BT*3072)+r*32;
 float ss=0;
#pragma unroll
 for(int j=0;j<2;j++){
 int k=i*8+2048*j;
 if(k<3072){
  int4 z=((const int4*)(b+row*3072))[k/8]; B* z1=(B*)&z;
#pragma unroll
  for(int l=0;l<8;l+=2){float x=z1[l],y=z1[l+1];ss+=(x*x+y*y);}
 }}
 ss=sum(ss); if(i%32==0)tmp[i/32]=ss; __syncthreads();
 float v=sum(i%32<8?tmp[i%32]:0.f);
 float inv=rsqrtf(__fadd_rn(__fdiv_rn(v,3072.f),1.e-5f));
 float4 ph=((const float4*)p)[row];float*ps=(float*)&ph;
#pragma unroll
 for(int a=0;a<3;a++){
 int j=i+a*256;
 P bv=((const P*)(b+row*3072))[j],gv=((const P*)g)[j];
#pragma unroll
 for(int l=0;l<4;l++)bv.a[l]=B(float(bv.a[l])*inv*float(gv.a[l]));
#pragma unroll
 for(int h=0;h<4;h++){
  int at=j+h*768;
  P z=((const P*)(s+row*12288))[at];
#pragma unroll
  for(int l=0;l<4;l++)z.a[l]=B(float(z.a[l])+float(bv.a[l])*ps[h]);
  m[at]=z; ((P*)(u+row*12288))[at]=z;
 }}
 __syncthreads();
 float vs[2];
#pragma unroll
 for(int a=0;a<2;a++){
 float val[4]={};
#pragma unroll
 for(int j=0;j<6;j++){
  P z=m[i+a*256+j*512];
#pragma unroll
  for(int l=0;l<4;l++){float x=z.a[l];val[l]+=x*x;}
 }
 float e=((val[0]+val[1])+val[2])+val[3];
#pragma unroll
 for(int l=16;l>=1;l/=2)e+=__shfl_xor_sync(0xffffffff,e,l);
 vs[a]=e;}
 if(i%32==0)tmp[i/32]=vs[0]+vs[1];
 __syncthreads();
 if(i==0)o[row*36]=((tmp[0]+tmp[4])+(tmp[2]+tmp[6]))+((tmp[1]+tmp[5])+(tmp[3]+tmp[7]));
 constexpr int G=4/BT; int lane=t%128;
 float acc[G][BT]={};
#pragma unroll 3
 for(int j=0;j<24;j++){
 P z[BT];
#pragma unroll
 for(int a=0;a<BT;a++)z[a]=all[a*3072+j*128+lane];
#pragma unroll
 for(int h=0;h<G;h++){
 float4 w=((const float4*)f)[(t/128+2*BT*h)*3072+j*128+lane];
#pragma unroll
 for(int a=0;a<BT;a++){
#pragma unroll
 for(int l=0;l<4;l++)acc[h][a]=__fmaf_rn(float(z[a].a[l]),((float*)&w)[l],acc[h][a]);}
 }}
#pragma unroll
 for(int h=0;h<G;h++){
#pragma unroll
 for(int a=0;a<BT;a++){float val=sum(acc[h][a]);if(lane%32==0)o[(blockIdx.x*BT+a)*36+(1+t/128+2*BT*h)*4+lane/32]=val;}}
}
