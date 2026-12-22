// Redraws a rough guess with pieces of the room itself, so that the grain and the colours are those of the painting.
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define P 3
typedef struct {int x,y,f;} N;
static int W,H,SW; static float *T; static const float *G,*S; static float lam; static int x0,x1,band;
static unsigned r=1; static unsigned rnd(void){r^=r<<13;r^=r>>17;r^=r<<5;return r;}
static float cost(int tx,int ty,N n,float best){
	float c=0;
	for(int j=-P;j<=P;j++){ int y=ty+j,sy=n.y+j; if(y<0||y>=H) continue; if(sy<0||sy>=H) return 1e30f;
		for(int i=-P;i<=P;i++){ int x=tx+i; if(x<0||x>=W) continue; int sx=n.x+(n.f?-i:i); if(sx<0||sx>=SW) return 1e30f;
			const float *a=T+(y*W+x)*3,*b=S+(sy*SW+sx)*3; float w=(x<x0||x>=x1)?3:1;
			for(int k=0;k<3;k++){float d=a[k]-b[k]; c+=w*d*d;} }
		if(c>best) return c; }
	float dy=(n.y-ty)/(float)band; return c+lam*dy*dy;
}
// target W x H, unknown columns x0..x1-1; source SW x H
void fill(float *t,int w,int h,int a,int b,const float *s,int sw,int iters,float l,int bd,int seed,const int *si,int *oi){
	T=t;W=w;H=h;S=s;SW=sw;x0=a;x1=b;lam=l;band=bd;r=seed*7919+1;
	int A=a-P<0?0:a-P,B=b+P>w?w:b+P; N *f=malloc(sizeof(N)*w*h); float *c=malloc(sizeof(float)*w*h),*o=malloc(sizeof(float)*w*h*4);
	for(int y=0;y<h;y++)for(int x=A;x<B;x++){N n; float q; do{n.x=P+rnd()%(sw-2*P);n.y=y+(int)(rnd()%(2*bd+1))-bd;n.f=0;}while(n.y<0||n.y>=h||(q=cost(x,y,n,1e30f))>=1e30f); f[y*w+x]=n;c[y*w+x]=q;}
	for(int it=0;it<iters;it++){
		for(int y=0;y<h;y++)for(int x=A;x<B;x++) c[y*w+x]=cost(x,y,f[y*w+x],1e30f);
		for(int p=0;p<6;p++){int d=p&1?-1:1; for(int yy=0;yy<h;yy++)for(int xx=A;xx<B;xx++){int y=d>0?yy:h-1-yy,x=d>0?xx:B-1-(xx-A); N *b0=f+y*w+x; float *bc=c+y*w+x;
			#define TRY(m) {N z=m; if(z.y>=0&&z.y<h&&abs(z.y-y)<=bd&&z.x>=0&&z.x<sw){float q=cost(x,y,z,*bc); if(q<*bc){*bc=q;*b0=z;}}}
			if(x-d>=A&&x-d<B){N m=f[y*w+x-d]; m.x+=m.f?-d:d; TRY(m)}
			if(y-d>=0&&y-d<h){N m=f[(y-d)*w+x]; m.y+=d; TRY(m)}
			for(int R=sw;R>0;R/=2){N m=*b0; m.x+=(int)(rnd()%(2*R+1))-R; int ry=R<bd?R:bd; m.y+=(int)(rnd()%(2*ry+1))-ry; TRY(m)}
		}}
		memset(o,0,sizeof(float)*w*h*4); int last=it>=iters-1;
		for(int y=0;y<h;y++)for(int x=A;x<B;x++){N n=f[y*w+x]; float e=expf(-c[y*w+x]/(2*147*250.f))+1e-6f; int Q=last?1:P;
			for(int j=-Q;j<=Q;j++)for(int i=-Q;i<=Q;i++){int ty=y+j,tx=x+i,sy=n.y+j,sx=n.x+(n.f?-i:i); if(ty<0||ty>=h||tx<a||tx>=b||sy<0||sy>=h||sx<0||sx>=sw)continue; float g=e*(last?(i||j?0.12f:1):1); float *q=o+(ty*w+tx)*4; for(int k=0;k<3;k++)q[k]+=g*s[(sy*sw+sx)*3+k]; q[3]+=g;}}
		for(int y=0;y<h;y++)for(int x=a;x<b;x++){float *q=o+(y*w+x)*4; if(q[3]>0)for(int k=0;k<3;k++)t[(y*w+x)*3+k]=q[k]/q[3];}
	}
	if(oi) for(int y=0;y<h;y++)for(int x=a;x<b;x++) oi[y*(b-a)+x-a]=si[f[y*w+x].y*sw+f[y*w+x].x];
	free(f);free(c);free(o);
}
