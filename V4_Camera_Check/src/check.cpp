#include "engine.hpp"
#include <chrono>
int main(int argc,char** argv){
    Engine e;e.load(argc>1?argv[1]:"2");
    FILE* f=fopen(argc>2?argv[2]:"sample.bgr","rb");
    if(!f)return 2;
    int w=argc>3?atoi(argv[3]):224,h=argc>4?atoi(argv[4]):200;
    if(w<2||h<2||w>8192||h>8192)return 3;
    std::vector<unsigned char> buf(w*h*3);
    std::vector<double> times;
    int hits=0,calls=0,targets=0;
    double sum=0;
    while(fread(buf.data(),1,buf.size(),f)==buf.size()){
        auto start=std::chrono::steady_clock::now();
        int n=e.frame({buf.data(),w,h,w*3});
        double t=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        times.push_back(t);sum+=t;calls+=e.calls;targets+=n;hits+=n>0;
        if(argc<=2&&(!n||e.model.results[0].cls!=0||e.model.results[0].count!=11))return 4;
        if(argc>5)printf("%zu %d %d %.3f\n",times.size(),n,n?e.model.results[0].cls:-1,t);
    }
    fclose(f);if(times.empty())return 5;
    std::sort(times.begin(),times.end());
    printf("Frames=%zu hits=%d detections=%d calls=%d compute_fps=%.1f p95=%.3f ms\n",times.size(),hits,targets,calls,times.size()*1000/sum,times[size_t(.95*times.size())]);
    return !hits;
}
