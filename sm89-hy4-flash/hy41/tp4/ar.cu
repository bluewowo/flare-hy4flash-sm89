#include <cuda_bf16.h>
using u=unsigned;using B=__nv_bfloat162;using V=uint4;
__device__ __forceinline__ V readsys(V* a){V v;asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3},[%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(a):"memory");return v;}
__device__ __forceinline__ void wr(V* a,V v){asm volatile("st.relaxed.sys.global.v4.u32 [%0],{%1,%2,%3,%4};"::"l"(a),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");}
__device__ __forceinline__ bool chk(u x){return (x&65535)&&(x>>16);}
__device__ __forceinline__ bool ok(V x){return chk(x.x)&chk(x.y)&chk(x.z)&chk(x.w);}
__device__ __forceinline__ u enc(u x){return x|((u)((x&65535)==0)<<15)|((u)((x>>16)==0)<<31);}
__device__ __forceinline__ V enc(V x){return {enc(x.x),enc(x.y),enc(x.z),enc(x.w)};}
__device__ __forceinline__ u plus2(u x,u y){B z=__hadd2(*reinterpret_cast<B*>(&x),*reinterpret_cast<B*>(&y));return *reinterpret_cast<u*>(&z);}
__device__ __forceinline__ V plus4(V a,V b){return {plus2(a.x,b.x),plus2(a.y,b.y),plus2(a.z,b.z),plus2(a.w,b.w)};}
__device__ __forceinline__ u add4(u a,u b,u c,u d){
 float l=__uint_as_float(a<<16)+__uint_as_float(b<<16)+__uint_as_float(c<<16)+__uint_as_float(d<<16);
 float h=__uint_as_float(a&0xffff0000)+__uint_as_float(b&0xffff0000)+__uint_as_float(c&0xffff0000)+__uint_as_float(d&0xffff0000);
 u v;asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(v):"f"(h),"f"(l));return v;
}
#define ARGS V** peers,u** signals,V* x,V* y,V* out
template<int N,bool ADD>
__device__ __forceinline__ void reduce4(ARGS){
 constexpr int me=RANK,a=(me+1)%4,b=(me+2)%4,c=(me+3)%4,cap=0x18000,off=0xf0000;
 u *epoch=signals[me]+0x90c/4;
 u gen;asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];":"=r"(gen):"l"(epoch):"memory");
 __syncthreads();
 if(!threadIdx.x && atomicInc(epoch+1,gridDim.x-1)==gridDim.x-1)*epoch=gen==0xfffffffdU?0:gen+1;
 V** tab=peers+16*(gen&1);
 int p=blockIdx.x*blockDim.x+threadIdx.x;
 if(p>=N)return;
 constexpr int part=N/4;
 int i=(p+me*part)%N;
 int owner=i/part;
 V self=x[i];
 if(ADD)self=plus4(self,y[i]);
 self=enc(self);
 V* home=tab[me]+off+i;
 if(owner!=me){
  wr(tab[owner]+off+me*cap+i,self);
  V *src=home+owner*cap;
  V v;unsigned count=0;
  do{v=readsys(src);if(++count>4000000)asm volatile("trap;");}while(!ok(v));
  wr(src,{});out[i]=v;
 }else{
  V m,n,o;unsigned count=0;
  do{m=readsys(home+a*cap);n=readsys(home+b*cap);o=readsys(home+c*cap);if(++count>4000000)asm volatile("trap;");}while(!(ok(m)&ok(n)&ok(o)));
  wr(home+a*cap,{});wr(home+b*cap,{});wr(home+c*cap,{});
  #define SUM(z) add4(self.z,m.z,n.z,o.z)
  V v={SUM(x),SUM(y),SUM(z),SUM(w)};
  out[i]=v;v=enc(v);
  wr(tab[a]+off+me*cap+i,v);wr(tab[b]+off+me*cap+i,v);wr(tab[c]+off+me*cap+i,v);
 }
}
#define K(N) extern "C" __global__ void ar##N(ARGS){reduce4<N,false>(peers,signals,x,y,out);} extern "C" __global__ void add##N(ARGS){reduce4<N,true>(peers,signals,x,y,out);}
K(1152) K(2304) K(4608) K(6912) K(9216)
