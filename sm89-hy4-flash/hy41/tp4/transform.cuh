// A block owns a fixed set of disjoint tiles. The rank stream serializes mode changes.
__device__ unsigned active_layout[512]={};
extern "C" __global__ void transform(char *base, unsigned pack) {
 const unsigned b=blockIdx.x,t=threadIdx.x,lane=t&31,warp=t>>5;
 __shared__ unsigned skip;
 if(!t)skip=(active_layout[b]==pack);
 __syncthreads();
 if(skip)return;
 for(unsigned m=0;m<NMAT;m++){
  uint4* start=(uint4*)(base+offsets[m]);
  for(unsigned tile=b;tile<tiles[m];tile+=512){
   uint4* ptr=start+tile*256;
   if(pack){
    unsigned* y=(unsigned*)ptr;
    uint4 v=ptr[t];
    const unsigned mask=0x78007800u,common=0x38003800u;
    bool rare=((v.x^common)|(v.y^common)|(v.z^common)|(v.w^common))&mask;
    unsigned flag=__ballot_sync(0xffffffff,rare);
    __syncthreads();
    if(flag==0xffffffffu)asm volatile("trap;");
    if(lane==0)y[768+warp]=flag;
    if(rare)y[776+warp*31+__popc(flag&((1u<<lane)-1))]=v.w;
    else{
     v.x=(v.x&~mask)|((v.w<<11)&mask);
     v.y=(v.y&~mask)|((v.w<<7)&mask);
     v.z=(v.z&~mask)|((v.w<<3)&common)|((v.w>>1)&0x40004000u);
    }
    y[t]=v.x;y[256+t]=v.y;y[512+t]=v.z;
   }else{
    uint4 v=fetch(ptr,t,0,nullptr);
    __syncthreads();
    ptr[t]=v;
   }
  }
 }
 if(!t)active_layout[b]=pack;
}
