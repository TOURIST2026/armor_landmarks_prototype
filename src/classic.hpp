#pragma once
#include "pipeline.hpp"
#ifdef VI_PORTABLE
extern "C" double (*__imp_sqrt)(double);
static inline double viRoot(double x){return __imp_sqrt(x);}
#else
static inline double viRoot(double x){return sqrt(x);}
#endif

// Offline baseline for legacy, illuminated plates only. No tracking state.
struct Classic {
    struct Bar {Point c,axis;float height,width,color;};
    struct Pair {int l,r;float cost;};
    static constexpr int MAXB=128;
    Bar bars[MAXB];
    Pair pairs[MAXB*MAXB/2];
    unsigned char* mask=nullptr;
    int* queue=nullptr;
    size_t capacity=0;
    int stride=0,nb=0;
    static float mag(Point p){return (float)viRoot((double)p.x*p.x+(double)p.y*p.y);}
    static float ab(float x){return x<0?-x:x;}
    static float dot(Point u,Point v){return u.x*v.x+u.y*v.y;}
    static int order(const void* a,const void* b){
        float x=((const Pair*)a)->cost,y=((const Pair*)b)->cost;
        return (x>y)-(x<y);
    }
    void close(){free(mask);free(queue);mask=nullptr;queue=nullptr;capacity=0;}
    bool highExposure=false;
    int proposed=0;
    void prepare(Image im,int level=0){
        stride=im.w+2;
        size_t n=(size_t)stride*(im.h+2);
        if(n>capacity){
            close();capacity=n;
            mask=(unsigned char*)malloc(n);queue=(int*)malloc(n*sizeof(int));
            if(!queue||!mask)fail("classic allocation");
        }
        memset(mask,0,stride);
        memset(mask+(im.h+1)*stride,0,stride);
        if(level==0){
            int bright=0;
            for(int j=0;j<im.h;j+=8){
                const auto row=im.bgr+j*im.stride;
                for(int i=0;i<im.w;i+=8)bright+=row[3*i+1]>135;
            }
            highExposure=bright>im.h*im.w/6400;
        }
        for(int j=0;j<im.h;j++){
            const unsigned char* p=im.bgr+j*im.stride;
            auto row=mask+stride*(j+1)+1;
            row[-1]=row[im.w]=0;
            if(level==0){
                for(int i=0;i<im.w;i++,p+=3)row[i]=p[1]>159;
            }else{
                for(int i=0;i<im.w;i++,p+=3)row[i]=p[1]>224;
            }
        }
    }
    void extract(Image im){
        const int d[]={-1,1,-stride,stride,-stride-1,-stride+1,stride-1,stride+1};
        for(int j=1;j<=im.h;j++)for(int i=1;i<=im.w;i++){
            int seed=j*stride+i;
            if(!mask[seed])continue;
            int n=1;queue[0]=seed;mask[seed]=0;
            for(int k=0;k<n;k++){
                int here=queue[k];
                for(int off:d){
                    int z=here+off;
                    if(mask[z]){mask[z]=0;queue[n++]=z;}
                }
            }
            if(n<6||n>im.w*im.h/12||nb==MAXB)continue;
            double x=0,y=0,xx=0,yy=0,xy=0;
            for(int k=0;k<n;k++){
                int u=queue[k]%stride-i,v=queue[k]/stride-j;
                x+=u;y+=v;xx+=u*u;yy+=v*v;xy+=u*v;
            }
            x/=n;y/=n;xx=xx/n-x*x;yy=yy/n-y*y;xy=xy/n-x*y;
            double spread=viRoot((xx-yy)*(xx-yy)+4*xy*xy);
            double major=(xx+yy+spread)*.5,minor=(xx+yy-spread)*.5;
            if(major<1.2||major<2.65*(minor+.08))continue;
            Point axis={(float)xy,(float)(major-xx)};
            float norm=mag(axis);if(norm<.001f)continue;
            axis=axis*(1/norm);
            if(axis.y<.58f)continue;
            Point c={(float)(x+i-1),(float)(y+j-1)};
            float lo=0,hi=0;
            for(int k=0;k<n;k++){
                Point p={(float)(queue[k]%stride-1),(float)(queue[k]/stride-1)};
                float along=dot(p-c,axis);
                lo=low(lo,along);hi=high(hi,along);
            }
            float length=hi-lo+1,width=n/length;
            if(length<4||length>.6f*im.h||width/length>.56f||width/length<.045f)continue;
            c=c+axis*((lo+hi)*.5f);
            // Read chroma in the neighborhood, including the unsaturated edges.
            Point normal={axis.y,-axis.x};
            int color=0,taken=0;
            for(int row=-3;row<=3;row++)for(int col=-3;col<=3;col++){
                Point p=c+axis*(length*.12f*row)+normal*(high(width*.38f,.8f)*col);
                int u=rnd(p.x),v=rnd(p.y);
                if(u<0||v<0||u>=im.w||v>=im.h)continue;
                const auto pixel=im.bgr+im.stride*v+3*u;
                color+=pixel[2]-pixel[0];taken++;
            }
            if(!taken||abs(color)<taken*4)continue;
            bool repeated=false;
            for(int prev=0;prev<nb;prev++){
                auto &other=bars[prev];
                if(mag(c-other.c)<.23f*length&&ab(other.height-length)<.30f*length){repeated=true;break;}
            }
            if(repeated)continue;
            bars[nb++]={c,axis,length,width,(float)color/taken};
        }
    }
    void components(Image im){
        nb=0;extract(im);
        if(highExposure){prepare(im,1);extract(im);}
    }
    void classify(Pipeline& pipe,Image im){
        proposed=pipe.count;
        int kept=0;
        for(int i=0;i<proposed;i++){
            auto &r=pipe.results[i];
            pipe.classify(im,r);
            if(r.prob<.85f)continue;
            if(i!=kept)pipe.results[kept]=r;
            kept++;
        }
        pipe.count=kept;
    }
    template<class Output>
    void pair(Output& pipe){
        int n=0;
        for(int a=0;a<nb;a++)for(int b=a+1;b<nb;b++){
            int l=bars[a].c.x<bars[b].c.x?a:b,r=a+b-l;
            const auto &u=bars[l],&v=bars[r];
            if(u.color*v.color<=0||dot(u.axis,v.axis)<.89f||ab(u.color)+ab(v.color)<27)continue;
            float h=(u.height+v.height)*.5f,dh=ab(u.height-v.height)/h;
            if(dh>.47f)continue;
            Point delta=v.c-u.c;
            float dist=mag(delta),ratio=dist/h;
            if(ratio<.72f||ratio>4.65f||delta.x<.64f*dist)continue;
            float skew=ab(dot(delta,(u.axis+v.axis)*.5f))/dist;
            if(skew>.39f)continue;
            bool blocked=false;
            for(int k=0;k<nb;k++){
                if(k==l||k==r||bars[k].height<h*.59f||bars[k].color*u.color<=0)continue;
                Point x=bars[k].c-u.c;
                float t=dot(x,delta)/(dist*dist);
                if(t>.22f&&t<.78f&&mag(x-delta*t)<h*.32f){blocked=true;break;}
            }
            if(blocked)continue;
            float gap=low(ab(ratio-2.40f),ab(ratio-4.10f)+.4f);
            float cost=1.7f*dh+2.1f*skew+3*(1-dot(u.axis,v.axis))+.23f*gap;
            if(cost<1.25f)pairs[n++]={l,r,cost};
        }
        qsort(pairs,n,sizeof(Pair),order);
        bool used[MAXB]={};pipe.count=0;
        for(int j=0;j<n;j++){
            auto q=pairs[j];if(used[q.l]||used[q.r])continue;
            bool duplicate=false;
            for(int i=0;i<pipe.count;i++){
                auto &p=pipe.results[i];float tol=.34f*(bars[q.l].height+bars[q.r].height);
                if(mag((p.bar[0]+p.bar[1])*.5f-bars[q.l].c)<tol||
                   mag((p.bar[2]+p.bar[3])*.5f-bars[q.r].c)<tol){duplicate=true;break;}
            }
            if(duplicate)continue;
            auto &a=pipe.results[pipe.count++];
            const Bar &u=bars[q.l],&v=bars[q.r];
            used[q.l]=used[q.r]=true;
            a.score=1.f/(1.f+q.cost);
            Point dy=u.axis*(u.height*.5f),dz=v.axis*(v.height*.5f);
            a.bar[0]=u.c-dy;a.bar[1]=u.c+dy;a.bar[2]=v.c+dz;a.bar[3]=v.c-dz;
            a.box={u.c.x,u.c.y,u.c.x,u.c.y};
            for(auto p:a.bar){
                a.box.x=low(a.box.x,p.x);a.box.y=low(a.box.y,p.y);
                a.box.r=high(a.box.r,p.x);a.box.b=high(a.box.b,p.y);
            }
        }
    }
};
