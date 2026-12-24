// OpenVINO C ABI allows MSVC runtime and MinGW/Clang clients to interoperate.
#pragma once
#include <openvino/c/openvino.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
static void fail(const char* s){ printf("Error: %s\n",s?s:"unknown");exit(1); }
static void check(ov_status_e s){if(s!=OK) fail(ov_get_last_err_msg());}
struct Network {
    ov_compiled_model_t* compiled;
    ov_infer_request_t* req;
    ov_tensor_t *in,*out[2];
    float *x,*y[2];
    int nout;
    float* ptr(ov_tensor_t* t,size_t n){
        void* v=nullptr;size_t count=0;
        ov_element_type_e dt;
        check(ov_tensor_get_size(t,&count));check(ov_tensor_get_element_type(t,&dt));
        if(count!=n||dt!=F32)fail("Unexpected model shape or type");
        check(ov_tensor_data(t,&v));return (float*)v;
    }
    void load(ov_core_t* core,const char* file,const char* threads,int size,int n,int second=0){
        if(!strcmp(threads,"auto"))
            check(ov_core_compile_model_from_file(core,file,"CPU",4,&compiled,
              "PERFORMANCE_HINT","LATENCY","INFERENCE_PRECISION_HINT","f32"));
        else
            check(ov_core_compile_model_from_file(core,file,"CPU",6,&compiled,
              "PERFORMANCE_HINT","LATENCY","INFERENCE_PRECISION_HINT","f32","INFERENCE_NUM_THREADS",threads));
        check(ov_compiled_model_create_infer_request(compiled,&req));
        check(ov_infer_request_get_input_tensor(req,&in));
        x=ptr(in,size*size*3);
        nout=second?2:1;
        for(int i=0;i<nout;i++){
            check(ov_infer_request_get_output_tensor_by_index(req,i,&out[i]));
            y[i]=ptr(out[i],i?second:n);
        }
    }
    void run(){check(ov_infer_request_infer(req));}
    void close(){
        for(int i=0;i<nout;i++) ov_tensor_free(out[i]);
        ov_tensor_free(in);ov_infer_request_free(req);ov_compiled_model_free(compiled);
    }
};
struct Point {float x,y;
    Point operator+(Point b)const{return {x+b.x,y+b.y};}
    Point operator-(Point b)const{return {x-b.x,y-b.y};}
    Point operator*(float s)const{return {x*s,y*s};}
};
inline float low(float a,float b){return a<b?a:b;}
inline float high(float a,float b){return a>b?a:b;}
inline float bound(float x,float l,float r){return low(high(l,x),r);}
inline int rnd(float x){float y=x+.5f;int z=int(y);return z-(z>y);}
#ifdef VI_PORTABLE
extern "C" double (*__imp_exp)(double);
#define exp(x) __imp_exp(x)
#endif
struct Image {const unsigned char* bgr;int w,h,stride;};
struct Rect{float x,y,r,b;};
struct Result{
    Rect box;
    float score;
    Point bar[4],pt[11];
    float confidence[11],appearance[11];
    int cls,count;
    float prob;
};
struct Glyph {char name[48];int n;};
static float overlap(Rect a,Rect b){
    float i=high(0,low(a.r,b.r)-high(a.x,b.x))*high(0,low(a.b,b.b)-high(a.y,b.y));
    return i/((a.r-a.x)*(a.b-a.y)+(b.r-b.x)*(b.b-b.y)-i+1e-7f);
}
static int compare_conf(const void* u,const void* v){
    float a=((const Result*)u)->score,b=((const Result*)v)->score;
    return (a<b)-(a>b);
}
#include "contour.hpp"
struct Pipeline{
    contour::Refiner refinement{};
    Point rawPoints[11];
    static constexpr int S=512,N=5376,L=192;
    Network det,net;
    ov_core_t* core;
    Glyph spec[8];
    Result candidates[N],results[100];
    bool pose;
    int count;
    float scale;
    int left,top;
    bool external=false;
    float normalized[3][256];
    void load(bool four,const char* threads,const char* precision="fp32",bool skipDetector=false){
        const float mean[3]={.485f,.456f,.406f},sd[3]={.229f,.224f,.225f};
        for(int c=0;c<3;c++)for(int k=0;k<256;k++)normalized[c][k]=(k/255.f-mean[c])/sd[c];
        const char* mode=getenv("VI_REFINE");
        refinement.enabled=!mode||strcmp(mode,"0")!=0;
        external=skipDetector;
        if(external&&strcmp(precision,"fp32"))fail("classic and crop modes use FP32");
        pose=four;
        bool box8=!strcmp(precision,"int8")||!strcmp(precision,"box_int8");
        bool glyph8=!strcmp(precision,"int8")||!strcmp(precision,"glyph_int8");
        if(!box8&&!glyph8&&strcmp(precision,"fp32"))fail("VI_PRECISION: fp32 | int8 | box_int8 | glyph_int8");
        if(pose&&box8)fail("INT8 detector is only available in box mode");
        FILE* f=fopen("models/classes.txt","r");if(!f)fail("Run from project root");
        for(auto &s:spec)if(fscanf(f,"%47s%d",s.name,&s.n)!=2||s.n<4||s.n>11)fail("Bad class spec");
        fclose(f);check(ov_core_create(&core));
        if(!external)det.load(core,pose?"models/detector.xml":box8?"models/box_int8.xml":"models/box.xml",threads,S,N*(pose?13:5));
        net.load(core,glyph8?"models/glyph_int8.xml":"models/glyph.xml",threads,L,8,11*48*48);
    }
    void close(){if(!external)det.close();net.close();ov_core_free(core);}
    // Reuse the fixed geometry of a video stream. The input tensor is owned
    // by this single synchronous request, so its padding stays unchanged.
    struct Sample {int a,b;float rel;};
    Sample xmap[S],ymap[S];
    int lastW=0,lastH=0,dw=0,dh=0;
    float unit[256];
    static void axis(Sample *map,int src,int dst,int stride){
        for(int i=0;i<dst;i++){
            float x=bound((i+.5f)*src/dst-.5f,0,src-1);
            int a=(int)x;
            map[i]={a*stride,(a+(a+1<src))*stride,x-a};
        }
    }
    void prepare(Image im){
        if(lastW!=im.w||lastH!=im.h){
            lastW=im.w;lastH=im.h;
            scale=S/high(im.w,im.h);
            dw=rnd(im.w*scale);dh=rnd(im.h*scale);
            left=(S-dw)/2;top=(S-dh)/2;
            axis(xmap,im.w,dw,3);axis(ymap,im.h,dh,1);
            for(int i=0;i<256;i++)unit[i]=i/255.f;
            for(int i=0;i<3*S*S;i++)det.x[i]=unit[114];
        }
        for(int v=0;v<dh;v++){
            const auto y=ymap[v];
            const auto p=im.bgr+y.a*im.stride,q=im.bgr+y.b*im.stride;
            float* dst=det.x+(top+v)*S+left;
            for(int u=0;u<dw;u++){
                const auto x=xmap[u];
                for(int c=0;c<3;c++){
                    float a=p[x.a+c]+x.rel*(p[x.b+c]-p[x.a+c]);
                    float b=q[x.a+c]+x.rel*(q[x.b+c]-q[x.a+c]);
                    dst[(2-c)*S*S+u]=unit[int(a+(b-a)*y.rel+.5f)];
                }
            }
        }
    }
    void decode(Image im,float conf){
        const float* d=det.y[0];int n=0;
        auto ux=[&](float x){return bound((x-left)/scale,0,im.w-1);};
        auto uy=[&](float y){return bound((y-top)/scale,0,im.h-1);};
        for(int i=0;i<N;i++){
            if(!(d[i+4*N]>=conf))continue;
            Result& a=candidates[n];
            a.score=d[i+4*N];
            float x=d[i],y=d[i+N],w=d[i+2*N]*.5f,h=d[i+3*N]*.5f;
            a.box={ux(x-w),uy(y-h),ux(x+w),uy(y+h)};
            if(a.box.r-a.box.x<2||a.box.b-a.box.y<2)continue;
            if(pose)for(int j=0;j<4;j++)a.bar[j]={ux(d[i+N*(5+2*j)]),uy(d[i+N*(6+2*j)])};
            else a.bar[0]={a.box.x,a.box.y},a.bar[1]={a.box.x,a.box.b},
                 a.bar[2]={a.box.r,a.box.b},a.bar[3]={a.box.r,a.box.y};
            n++;
        }
        qsort(candidates,n,sizeof(Result),compare_conf);count=0;
        for(int i=0;i<n&&count<100;i++){
            bool keep=true;
            for(int j=0;j<count;j++)if(overlap(candidates[i].box,results[j].box)>.5f){keep=false;break;}
            if(keep)results[count++]=candidates[i];
        }
    }

    float cropHeight=2.6f,cropInset=.15f;
    void classify(Image im,Result& a,bool preCropped=false){
        Point *m=a.bar,v[4];
        for(int j=0;j<4;j++)v[j]=preCropped?m[j]:m[j]*(1.f-cropInset)+m[3-j]*cropInset;
        for(int j=0;!preCropped&&j<4;j+=2){
            Point c=(v[j]+v[j+1])*.5f;
            for(int i=j;i<=j+1;i++)v[i]=c+(v[i]-c)*cropHeight;
        }
        int l=im.w,t=im.h,r=0,b=0;
        for(auto &p:v){
            p.x=rnd(bound(p.x,0,im.w-1));p.y=rnd(bound(p.y,0,im.h-1));
            l=(int)low(l,p.x);r=(int)high(r,p.x);t=(int)low(t,p.y);b=(int)high(b,p.y);
        }
        int w=r-l+1,h=b-t+1;
        // Scanline mask with rasterized edge pixels.
        int *lo=(int*)malloc(2*h*sizeof(int));if(!lo)fail("out of memory");
        int *hi=lo+h;
        for(int j=0;j<h;j++){lo[j]=im.w;hi[j]=-1;}
        for(int j=0;j<4;j++){
            Point u=v[j],z=v[(j+1)%4];
            if(u.x>z.x){Point tmp=u;u=z;z=tmp;}
            int x=u.x,y=u.y,dx=z.x-x,dy=abs(int(z.y-y)),sy=z.y>y?1:-1,e=dx-dy;
            for(;;){
                int i=y-t;if(lo[i]>x)lo[i]=x;if(hi[i]<x)hi[i]=x;
                if(x==z.x&&y==z.y)break;
                int e2=2*e;
                if(e2>-dy){e-=dy;x++;} if(e2<dx){e+=dx;y+=sy;}
            }
        }
        float s=L/high(w,h),tx=(L-1-s*(w-1))*.5f,ty=(L-1-s*(h-1))*.5f;
        auto pixel=[&](int x,int y,int c)->int{
            if(x<0||y<0||x>=w||y>=h)return 114;
            if(x+l<lo[y]||x+l>hi[y])return 0;
            return im.bgr[(t+y)*im.stride+(l+x)*3+c];
        };
        int xmap32[L];
        int bias=rnd(1024*1024.f-tx*1024/s)+16;
        for(int i=0;i<L;i++)xmap32[i]=((rnd(i*1024/s)+bias)>>5)-1024*32;
        for(int j=0;j<L;j++){
            int Y=rnd((j-ty)*32/s+1024.f*32)-1024*32,y=Y>>5,ry=Y&31;
            for(int i=0;i<L;i++){
                int X=xmap32[i];
                int x=X>>5,rx=X&31;
                for(int c=0;c<3;c++){
                    int a0=pixel(x,y,c)*(32-rx)+pixel(x+1,y,c)*rx;
                    int a1=pixel(x,y+1,c)*(32-rx)+pixel(x+1,y+1,c)*rx;
                    int k=(a0*(32-ry)+a1*ry+512)>>10;
                    net.x[c*L*L+j*L+i]=normalized[c][k];
                }
            }
        }
        inferGlyph(a,tx,ty,s,l,t);
        for(int k=0;k<a.count;k++)rawPoints[k]=a.pt[k];
        refinement.run(im,a,v);
        free(lo);
    }
    void classifyCrop(Image im,Result& a){
        a.score=1;a.box={0,0,float(im.w-1),float(im.h-1)};
        a.bar[0]={0,0};a.bar[1]={0,a.box.b};a.bar[2]={a.box.r,a.box.b};a.bar[3]={a.box.r,0};
        classify(im,a,true);
    }
    void inferGlyph(Result& a,float tx,float ty,float s,int l,int t){
        net.run();
        float* logits=net.y[0];int k=0;
        for(int i=1;i<8;i++)if(logits[i]>logits[k])k=i;
        double sum=0;for(int i=0;i<8;i++)sum+=exp(logits[i]-logits[k]);
        a.cls=k;a.prob=1/sum;a.count=spec[k].n;
        for(int i=0;i<a.count;i++){
            float* heat=net.y[1]+48*48*i;int peak=0;
            for(int j=1;j<48*48;j++)if(heat[j]>heat[peak])peak=j;
            double sx=0,sy=0,mass=0;
            for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++){
                int x=peak%48+dx,y=peak/48+dy;
                if(x<0||x>=48||y<0||y>=48)continue;
                double weight=exp(heat[48*y+x]-heat[peak]);
                sx+=weight*x;sy+=weight*y;mass+=weight;
            }
            // Peak separation outside the 5x5 integration window; not a calibrated probability.
            float rival=-1e30f;
            for(int j=0;j<48*48;j++)
                if(abs(j%48-peak%48)>2 || abs(j/48-peak/48)>2)rival=high(rival,heat[j]);
            a.confidence[i]=float((1-exp(rival-heat[peak]))/mass);
            a.appearance[i]=-1;
            a.pt[i]={(float)((4*sx/mass+1.5-tx)/s+l),(float)((4*sy/mass+1.5-ty)/s+t)};
        }
    }
};
