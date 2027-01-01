#include "remaster_takes.h"
#include "common/archive.h"
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
SearchMan_ SearchMan; using namespace OpenGL;
int main(int c,char **v){ SearchMan.dir=v[1]; RemasterTakes T; T.open(); RemasterTakes::Picture p; std::vector<double> t; for(int who=0;who<3;who++) for(int k=0;k<15;k++) for(int s=0;s<5;s++) if(const RemasterTakes::Take *q=T.find(who,k,s)) for(int n=0;n<q->count&&n<48;n+=12){ RemasterTakes::View V; V.take=q; V.number=n; V.fine=.75; auto a=std::chrono::steady_clock::now(); T.draw(V,p,true); t.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-a).count()); }
 std::sort(t.begin(),t.end()); double s=0; for(double x:t) s+=x; printf("%zu blocks: %.1f ms on average, half below %.1f, 95%% below %.1f, worst %.1f\n",t.size(),s/t.size(),t[t.size()/2],t[t.size()*95/100],t.back()); }
