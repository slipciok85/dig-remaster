// flow model_dir in.raw out.bin : per pair 160x100x5 int16 (flow in 1/64 px towards the first and the second picture, mask 0..32767)
#include "ncnn/net.h"
#include "ncnn/layer.h"
#include <cstdio>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
struct Warp:ncnn::Layer{Warp(){one_blob_only=false;}
int forward(const std::vector<ncnn::Mat>&b,std::vector<ncnn::Mat>&t,const ncnn::Option&o)const{const ncnn::Mat&im=b[0],&f=b[1];int w=im.w,h=im.h,c=im.c;t[0].create(w,h,c,(size_t)4u,o.blob_allocator);const float*fx=f.channel(0),*fy=f.channel(1);
for(int q=0;q<c;q++){const float*s=im.channel(q);float*d=t[0].channel(q);for(int y=0;y<h;y++)for(int x=0;x<w;x++){float X=x+fx[y*w+x],Y=y+fy[y*w+x];int x0=floorf(X),y0=floorf(Y);float a=X-x0,e=Y-y0;int x1=std::min(std::max(x0+1,0),w-1),y1=std::min(std::max(y0+1,0),h-1);x0=std::min(std::max(x0,0),w-1);y0=std::min(std::max(y0,0),h-1);*d++=(s[y0*w+x0]*(1-a)+s[y0*w+x1]*a)*(1-e)+(s[y1*w+x0]*(1-a)+s[y1*w+x1]*a)*e;}}return 0;}};
static ncnn::Layer*mk(void*){return new Warp;}
static const int R=64772;static std::vector<unsigned char>pic(const unsigned char*r){std::vector<unsigned char>v(320*224*3,0);for(int i=0;i<64000;i++)memcpy(&v[i*3],r+4+r[772+i]*3,3);return v;}
int main(int c,char**v){ncnn::Net n;n.opt.num_threads=2;n.opt.use_packing_layout=true;n.register_custom_layer("rife.Warp",mk);char p[500];sprintf(p,"%s/flownet.param",v[1]);if(n.load_param(p))return 1;sprintf(p,"%s/flownet.bin",v[1]);if(n.load_model(p))return 2;
FILE*f=fopen(v[2],"rb"),*o=fopen(v[3],"wb");std::vector<unsigned char>a(R),b(R);fread(a.data(),1,R,f);ncnn::Mat T(320,224,1);T.fill(.5f);
while(fread(b.data(),1,R,f)==(size_t)R){std::vector<short>out(160*100*5,0);auto A=pic(a.data()),B=pic(b.data());if(A!=B){float s[3]={1/255.f,1/255.f,1/255.f};ncnn::Mat m0=ncnn::Mat::from_pixels(A.data(),ncnn::Mat::PIXEL_RGB,320,224),m1=ncnn::Mat::from_pixels(B.data(),ncnn::Mat::PIXEL_RGB,320,224);m0.substract_mean_normalize(0,s);m1.substract_mean_normalize(0,s);
ncnn::Extractor e=n.create_extractor();e.input("in0",m0);e.input("in1",m1);e.input("in2",T);ncnn::Mat F,M;if(e.extract("327",F)||e.extract("332",M))return 3;ncnn::Mat G,K;ncnn::convert_packing(F,G,1);ncnn::convert_packing(M,K,1);
for(int q=0;q<5;q++){const float*s=q<4?(const float*)G.channel(q):(const float*)K.channel(0);for(int y=0;y<100;y++)for(int x=0;x<160;x++){float u=(s[(2*y)*320+2*x]+s[(2*y)*320+2*x+1]+s[(2*y+1)*320+2*x]+s[(2*y+1)*320+2*x+1])/4*(q<4?64.f:32767.f);out[(q*100+y)*160+x]=std::min(std::max(u,-32767.f),32767.f);}}}
fwrite(out.data(),2,out.size(),o);a.swap(b);}return 0;}
