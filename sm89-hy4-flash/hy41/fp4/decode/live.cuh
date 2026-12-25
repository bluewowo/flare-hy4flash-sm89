__device__ __forceinline__ uint4 fetch(const uint4 *w, unsigned j,unsigned count, const unsigned *flags){
 const unsigned lane=j&31,warp=(j>>5)&7;
 const unsigned *tile=(const unsigned*)(w+(j&~255u));
 const unsigned *p=tile+(j&255);
 const unsigned mask=0x78007800u,hi=0x38003800u;
 const unsigned flag=__ldg(tile+768+warp);
 unsigned a=__ldcs(p),b=__ldcs(p+256),c=__ldcs(p+512);
 if(flag & (1u<<lane))return make_uint4(a,b,c,__ldcs(tile+776+warp*31+__popc(flag&((1u<<lane)-1))));
 unsigned d=((a&mask)>>11)|((b&mask)>>7)|((c&0x38003800u)>>3)|((c&0x40004000u)<<1)|hi;
 return make_uint4((a&~mask)|hi,(b&~mask)|hi,(c&~mask)|hi,d);
}
