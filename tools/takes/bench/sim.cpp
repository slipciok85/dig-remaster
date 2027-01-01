// films what the walker does: sim data person fine out.rgb  < script   (script: t x y facing goes goX goY runs talks, one line for each change; the last t ends it)
#include "remaster_walker.h"
#include "common/archive.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <thread>
#include <cstring>
SearchMan_ SearchMan; using namespace OpenGL;
struct Key { double t; float x,y,facing; int goes; float gx,gy; int runs,talks; };
int main(int c,char **v){ SearchMan.dir=v[1]; const int who=atoi(v[2]); const float fine=atof(v[3]); FILE *o=fopen(v[4],"wb"); const int W=atoi(v[5]),H=atoi(v[6]); const float ox=atof(v[7]),oy=atof(v[8]); RemasterTakes T; if(!T.open()) return 1; std::vector<Key> K; Key k; while(scanf("%lf %f %f %f %d %f %f %d %d",&k.t,&k.x,&k.y,&k.facing,&k.goes,&k.gx,&k.gy,&k.runs,&k.talks)==9) K.push_back(k);
 RemasterWalker w; RemasterTakes::Picture p; std::vector<uint8_t> img(W*H*3); const float px=fine*8; double used=0; int late=0,n=0; bool have=false;
 for(double t=0;t<K.back().t;t+=1000/60.0,n++){ size_t i=0; while(i+1<K.size()&&K[i+1].t<=t) i++; const Key &a=K[i],&b=K[std::min(i+1,K.size()-1)]; float u=b.t>a.t?(t-a.t)/(b.t-a.t):0; RemasterWalker::Want q; q.now=t+1000; 
  // the clock of the game: smoothed as Glide does
  auto pos=[&](double s,float &x,float &y){ size_t j=0; while(j+1<K.size()&&K[j+1].t<=s) j++; const Key &A=K[j],&B=K[std::min(j+1,K.size()-1)]; float z=B.t>A.t?std::max(0.0,(s-A.t)/(B.t-A.t)):0; x=A.x+(B.x-A.x)*z; y=A.y+(B.y-A.y)*z; };
  static const float S[9]={0.0067f,0.0556f,0.1304f,0.1995f,0.2156f,0.1995f,0.1304f,0.0556f,0.0067f}; q.x=q.y=0; for(int m=0;m<9;m++){ float x,y; pos(t-220*m/8.0,x,y); q.x+=S[m]*x; q.y+=S[m]*y; }
  q.facing=a.facing; q.goes=a.goes; q.goX=a.gx; q.goY=a.gy; q.runs=a.runs; q.talks=a.talks; q.quiet=!a.talks; (void)u;
  w.step(T,who,q); RemasterTakes::View V; V.take=w.take; V.number=w.number; V.mirrored=w.mirrored; for(int m=0;m<2;m++){V.foot[m]=w.shift[m];V.floor[m]=w.floor[m];} V.breath=w.breath; V.sway=w.sway; V.lean=w.lean; V.fine=fine; float X=ox+w.x*px,Y=oy+w.y*px; V.x=X-floorf(X); V.y=Y-floorf(Y);
  auto t0=std::chrono::steady_clock::now(); bool ok=T.draw(V,p,!have); used+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count(); if(!ok) late++; have=true;
  for(int y=0;y<H;y++) for(int x=0;x<W;x++){ uint8_t *q_=&img[(y*W+x)*3]; int gx=(int)floorf((x-ox)/px/8),gy=(int)floorf((y-oy)/px/3); bool odd=(gx+gy)&1; q_[0]=odd?150:138;q_[1]=odd?120:110;q_[2]=odd?100:92; }
  int left=(int)floorf(X-p.x+.5f),top=(int)floorf(Y-p.y+.5f); for(int y=0;y<p.h;y++) for(int x=0;x<p.w;x++){ int a_=left+x,b_=top+y; if(a_<0||b_<0||a_>=W||b_>=H) continue; const uint8_t *s=&p.px[(y*p.w+x)*4]; uint8_t *d=&img[(b_*W+a_)*3]; for(int z=0;z<3;z++) d[z]=s[z]+d[z]*(255-s[3])/255; }
  fwrite(img.data(),1,img.size(),o); printf("%.0f does take %d.%d n %d mir %d view %.0f x %.2f y %.2f feet %.1f %.1f  %.1f %.1f shift %.1f %.1f %.1f %.1f\n",t,w.take?w.take->kind:-1,w.take?w.take->sight:-1,w.number,w.mirrored,w.heading,w.x,w.y,w.feet[0][0]+(w.x*8),w.feet[0][1],w.feet[1][0]+(w.x*8),w.feet[1][1],w.shift[0].x,w.shift[0].y,w.shift[1].x,w.shift[1].y);
  std::this_thread::sleep_for(std::chrono::milliseconds(8)); }
 fclose(o); fprintf(stderr,"%d pictures, %.2f ms each, %d late\n",n,used/n,late); }
