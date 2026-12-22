#define NOMINMAX
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#endif
#ifdef WITH_PREVIEW
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#endif
#include "engine.hpp"
using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Frame {
    std::vector<unsigned char> data;
    Clock::time_point received;
    int w=0,h=0,id=0;
};
#ifdef REPLAY
// Exercise the same queue, inference and logging without a camera driver.
struct Camera {
    bool mono=false;
    int wMax=224,hMax=200;
    unsigned char data[224*200*3]{};
    void open(int,bool){
        FILE* f=fopen("sample.bgr","rb");
        if(!f || fread(data,1,sizeof(data),f)!=sizeof(data))fail("Missing sample.bgr");
        fclose(f);
        puts("REPLAY only. Timing is not camera performance.");
    }
    bool read(Frame& frame){
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        frame.received=Clock::now();
        frame.w=wMax;frame.h=hMax;
        memcpy(frame.data.data(),data,sizeof(data));
        return true;
    }
};
#elif defined(WITH_HIK)
#include "hik.hpp"
#else
#include "aravis.hpp"
#endif
struct Latest {
    std::mutex mutex;
    std::condition_variable changed;
    Frame slot;
    int received=0,skipped=0,errors=0;
    bool ready=false,stop=false,failed=false;
    void finish(bool error=false){
        std::lock_guard<std::mutex> lock(mutex);
        failed|=error; stop=true;
        changed.notify_all();
    }
    void produce(Camera& cam,Frame& next){
        try{
            int consecutive=0;
            for(;;){
                {std::lock_guard<std::mutex> lock(mutex);if(stop)return;}
                if(!cam.read(next)){
                    ++errors;
                    if(++consecutive>=10)throw std::runtime_error("Ten consecutive acquisition errors");
                    continue;
                }
                consecutive=0;
                std::lock_guard<std::mutex> lock(mutex);
                if(stop)return;
                next.id=++received;
                if(ready)++skipped;
                std::swap(slot,next);ready=true;
                changed.notify_one();
            }
        }catch(const std::exception& ex){
            fprintf(stderr,"%s\n",ex.what());
            finish(true);
        }
    }
    bool take(Frame& input){
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock,[this]{return ready||stop;});
        if(stop)return false;
        std::swap(input,slot);ready=false;
        return true;
    }
};
static Engine engine;
static double p95(std::vector<double>& v){
    if(v.empty())return 0;
    std::sort(v.begin(),v.end());
    return v[v.size()-1-v.size()/20];
}
static int number(const char* s,int lower,int upper){
    char* tail=nullptr;
    long x=strtol(s,&tail,10);
    if(!*s||*tail||x<lower||x>upper)throw std::runtime_error("Invalid numeric argument");
    return (int)x;
}
static int run(int argc,char** argv){
    bool list=false,capture=false,preview=false;
    int index=0,limit=1200;
    const char* csv=nullptr;
    const char* threads="auto";
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--list"))list=true;
        else if(!strcmp(argv[i],"--capture-only"))capture=true;
        else if(!strcmp(argv[i],"--preview"))preview=true;
        else if(!strcmp(argv[i],"--frames") && i+1<argc)limit=number(argv[++i],1,10000000);
        else if(!strcmp(argv[i],"--index") && i+1<argc)index=number(argv[++i],0,15);
        else if(!strcmp(argv[i],"--threads") && i+1<argc){threads=argv[++i];number(threads,1,512);}
        else if(!strcmp(argv[i],"--csv") && i+1<argc)csv=argv[++i];
        else {
            puts("Options: --list --index N --capture-only --frames N --threads N --preview --csv file.csv");
            return !strcmp(argv[i],"--help")?0:2;
        }
    }
#ifndef WITH_PREVIEW
    if(preview)throw std::runtime_error("Rebuild with -DWITH_PREVIEW=ON");
#endif
    if(!capture && !list)engine.load(threads);
    if(!capture && !list)printf("Contour refinement %s\n",engine.model.refinement.enabled?"ON":"OFF");
    Camera cam;
    cam.open(index,list);
    if(list)return 0;
    if(cam.mono&&!capture)throw std::runtime_error("Classic needs a color sensor. Use --capture-only or supply digit crops.");
    Frame input,next;
    Latest q;
    for(Frame* f:{&input,&next,&q.slot})f->data.resize((size_t)cam.wMax*cam.hMax*3+64);
    std::vector<double> elapsed,compute;
    int processed=0,hit=0,targets=0;
    FILE* out=nullptr;
    if(csv){
#ifdef _WIN32
        int fd=_open(csv,_O_WRONLY|_O_CREAT|_O_EXCL|_O_TEXT,_S_IREAD|_S_IWRITE);
        if(fd>=0){out=_fdopen(fd,"w");if(!out)_close(fd);}
#else
        out=fopen(csv,"wx");
#endif
        if(!out)throw std::runtime_error("Use a new writable CSV path");
        fprintf(out,"frame,w,h,read_to_result_ms,compute_ms,count,target,class,prob,point,x,y\n");
    }
    auto start=Clock::now();
    std::thread worker([&]{q.produce(cam,next);});
    try{
        while(processed<limit && q.take(input)){
            if(!processed)printf("Input %dx%d\n",input.w,input.h);
            auto t=Clock::now();
            int n=capture?0:engine.frame({input.data.data(),input.w,input.h,input.w*3});
            double cost=ms(t),age=ms(input.received);
            elapsed.push_back(age);compute.push_back(cost);
            ++processed;hit+=n>0;targets+=n;
            if(out && !n)fprintf(out,"%d,%d,%d,%.4f,%.4f,0,,,,,,\n",input.id,input.w,input.h,age,cost);
#ifdef WITH_PREVIEW
            cv::Mat view(input.h,input.w,cam.mono?CV_8UC1:CV_8UC3,input.data.data());
#endif
            for(int j=0;j<n;j++){
                const auto& a=engine.model.results[j];
                const char* name=engine.model.spec[a.cls].name;
                for(int k=0;k<a.count;k++){
                    auto p=a.pt[k];
                    if(out)fprintf(out,"%d,%d,%d,%.4f,%.4f,%d,%d,%s,%.6f,%d,%.3f,%.3f\n",
                        input.id,input.w,input.h,age,cost,n,j,name,a.prob,k,p.x,p.y);
#ifdef WITH_PREVIEW
                    if(preview)cv::circle(view,{rnd(p.x),rnd(p.y)},2,{0,255,0},-1);
#endif
                }
#ifdef WITH_PREVIEW
                if(preview)cv::putText(view,name,{rnd(a.box.x),rnd(a.box.y)-10},cv::FONT_HERSHEY_SIMPLEX,.55,{0,255,255},1);
#endif
            }
            if(processed==1 || processed%120==0){
                printf("frame=%d processed/s=%.1f targets=%d first=%s age=%.2f ms\n",input.id,processed*1000/ms(start),n,
                    n?engine.model.spec[engine.model.results[0].cls].name:"-",age);
                fflush(stdout);
            }
#ifdef WITH_PREVIEW
            if(preview){cv::imshow("V3",view);if(cv::waitKey(1)==27)break;}
#endif
        }
    }catch(...){q.finish();worker.join();if(out)fclose(out);throw;}
    q.finish();
    double seconds=ms(start)/1000;
    worker.join();
    bool ioError=out && (ferror(out)!=0);
    if(out && fclose(out)!=0)ioError=true;
    if(!capture)engine.close();
    printf("received=%d processed=%d skipped=%d pending=%d read_errors=%d received/s=%.2f processed/s=%.2f\n",
        q.received,processed,q.skipped,(int)q.ready,q.errors,q.received/seconds,processed/seconds);
    printf("mode=%s frames_with_target=%d targets=%d compute_p95_ms=%.3f read_to_result_p95_ms=%.3f\n",
        capture?"capture":"classic",hit,targets,p95(compute),p95(elapsed));
    if(ioError)fprintf(stderr,"CSV write failed\n");
    if(!capture&&!hit)fprintf(stderr,"No detections. Network throughput unverified.\n");
    return q.failed||ioError||!processed?1:0;
}
int main(int argc,char** argv){
    try{return run(argc,argv);}
    catch(const std::exception& e){fprintf(stderr,"Error: %s\n",e.what());return 1;}
}
