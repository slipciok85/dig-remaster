#include <stdint.h>
uint32_t keyof_(const uint8_t *m,int n,int c,int w,int h,int x,int y){ uint32_t k=2166136261u^(uint32_t)c; const uint32_t P=16777619u; k=(((k*P^w)*P^h)*P^(uint32_t)(x+999))*P^(uint32_t)(y+999); for(int i=0;i<n;i++) k=(k^m[i])*P; return k; }
