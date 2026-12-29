#pragma once
// Included after Image and Result. No OpenCV dependency on the car.
#ifdef VI_PORTABLE
extern "C" double (*__imp_sqrt)(double);
#endif
namespace contour {
struct Patch { Point center; float pixel[121]; };
struct GlyphPatch { const char* name; int n; Patch patch[11]; };
#include "contours.inc"
inline float sq(Point a){return a.x*a.x+a.y*a.y;}
inline float dot2(Point a,Point b){return a.x*b.x+a.y*b.y;}
struct Map {
    Point x,y,b;
    float det;
    Point apply(Point p)const{return b+x*p.x+y*p.y;}
    Point inverse(Point p)const{
        p=p-b;
        return {(p.x*y.y-p.y*y.x)/det,(p.y*x.x-p.x*x.y)/det};
    }
    bool fit(const GlyphPatch& g,const Point* p,int skip){
        Point u{},v{};float n=g.n-(skip>=0);
        for(int i=0;i<g.n;i++)if(i!=skip){u=u+g.patch[i].center;v=v+p[i];}
        u=u*(1/n);v=v*(1/n);
        float xx=0,xy=0,yy=0;Point a{},c{};
        for(int i=0;i<g.n;i++)if(i!=skip){
            Point t=g.patch[i].center-u,r=p[i]-v;
            xx+=t.x*t.x;xy+=t.x*t.y;yy+=t.y*t.y;
            a=a+r*t.x;c=c+r*t.y;
        }
        float d=xx*yy-xy*xy;
        if(!(d>1))return false;
        x=(a*yy-c*xy)*(1/d);y=(c*xx-a*xy)*(1/d);
        b=v-x*u.x-y*u.y;det=x.x*y.y-x.y*y.x;
        return det>.008f && sq(x)+sq(y)<4.25f*det;
    }
};
struct Refiner {
    bool enabled=true;
    // Per pipeline scratch, reused for all patches.
    float roi[81*81];
    static float gray(const unsigned char* p){return .114f*p[0]+.587f*p[1]+.299f*p[2];}
    float score(const Patch& patch,int x,int y)const{
        float sum=0,ss=0,num=0;
        const float* w=patch.pixel;
        for(int j=0;j<11;j++){
            const float* row=roi+(y+3*j)*81+x;
            for(int i=0;i<11;i++){
                float t=row[3*i];sum+=t;ss+=t*t;num+=t*(*w++);
            }
        }
        float var=ss-sum*sum/121;
        if(var<16*121)return -1;
#ifdef VI_PORTABLE
        return num/(float)__imp_sqrt(var);
#else
        return num/(float)sqrt(var);
#endif
    }
    static float delta(float a,float b,float c){
        float d=a-2*b+c;
        return d<-.000001f?bound(.5f*(a-c)/d,-.5f,.5f):0;
    }
    void run(Image im,Result& r,const Point* corners){
        if(!enabled||r.cls<0||r.cls>=8)return;
        const auto& g=shapes[r.cls];
        if(r.count!=g.n)return;
        for(int i=0;i<g.n;i++){
            Point p=r.pt[i];
            if(!(p.x>=0&&p.y>=0&&p.x<im.w&&p.y<im.h))return;
        }
        // Fit only to network predictions. Drop a gross outlier before sampling.
        Map m;
        int skip=(r.cls==2 && dot2(r.pt[3]-r.pt[4],r.pt[2]-r.pt[0])<=0)?3:-1;
        if(!m.fit(g,r.pt,skip))return;
        if(skip<0){
            float worst=18*18;
            for(int i=0;i<g.n;i++){
                float e=sq(m.inverse(r.pt[i])-g.patch[i].center);
                if(e>worst){worst=e;skip=i;}
            }
            if(skip>=0&&!m.fit(g,r.pt,skip))return;
        }
        // Use the digit's side edges, never the bright bars. Allow vertical
        // context beyond the crop to avoid inventing a horizontal edge.
        auto edge=[&](int a,int b,float y){
            float t=bound((y-corners[a].y)/(corners[b].y-corners[a].y),0,1);
            return corners[a].x+t*(corners[b].x-corners[a].x);
        };
        if(corners[1].y-corners[0].y<2||corners[2].y-corners[3].y<2)return;
        // Cache side limits once per source scanline for all bilinear samples.
        int first=im.h,last=0;
        for(int k=0;k<g.n;k++){
            float cy=m.apply(g.patch[k].center).y;
            float margin=66*(fabsf(m.x.y)+fabsf(m.y.y))+3;
            first=int(low(first,bound(cy-margin,0,im.h-1)));
            last=int(high(last,bound(cy+margin,0,im.h-1)));
        }
        if(last<=first)return;
        Point* limits=(Point*)malloc((last-first)*sizeof(Point));
        if(!limits)return;
        for(int y=first;y<last;y++){
            limits[y-first]={high(edge(0,1,y),edge(0,1,y+1)),low(edge(3,2,y),edge(3,2,y+1))};
        }
        float residual=0;
        for(int k=0;k<g.n;k++)residual+=sq(r.pt[k]-m.apply(g.patch[k].center));
        // Coherent subpixel predictions need less correction. Increase local
        // appearance weight when layout residual reaches one image pixel RMS.
        float trust=low(1.f,residual/g.n);
        for(int k=0;k<g.n;k++){
            const Patch& patch=g.patch[k];
            Point uv=m.inverse(r.pt[k]);
            bool rescue=sq(uv-patch.center)>22*22;
            Point center=rescue?patch.center:uv;
            Point start=m.apply(center-Point{40,40});

            for(int j=0;j<81;j++){
                Point p=start+m.y*float(j);
                for(int i=0;i<81;i++,p=p+m.x){
                    float& val=roi[j*81+i];val=0;
                    if(!(p.x>=0&&p.x<im.w-1&&p.y>=first&&p.y<last))continue;
                    int x=int(p.x),y=int(p.y);
                    Point span=limits[y-first];
                    if(x<span.x||x+1>span.y)continue;
                    auto q=im.bgr+y*im.stride+3*x;
                    float dx=p.x-x,dy=p.y-y;
                    val=(gray(q)*(1-dx)+gray(q+3)*dx)*(1-dy);
                    q+=im.stride;
                    val+=(gray(q)*(1-dx)+gray(q+3)*dx)*dy;
                }
            }
            float peak=-1;int bx=25,by=25;
            auto search=[&](int cx,int cy,int rad,int step){
                for(int y=cy-rad;y<=cy+rad;y+=step)for(int x=cx-rad;x<=cx+rad;x+=step){
                    if(x<0||x>50||y<0||y>50)continue;
                    float s=score(patch,x,y);
                    if(s>peak){peak=s;bx=x;by=y;}
                }
            };
            search(25,25,24,4);search(bx,by,3,1);
            r.appearance[k]=peak;
            if(peak<(rescue?.84f:.72f)||bx<=0||bx>=50||by<=0||by>=50)continue;
            float dx=delta(score(patch,bx-1,by),peak,score(patch,bx+1,by));
            float dy=delta(score(patch,bx,by-1),peak,score(patch,bx,by+1));
            Point q=center+Point{bx-25+dx,by-25+dy};
            if(sq(q-patch.center)>36*36)continue;
            Point dst=m.apply(q);
            if(!(dst.y>=0&&dst.y<im.h&&dst.x>=edge(0,1,dst.y)&&dst.x<=edge(3,2,dst.y)))continue;
            if(!rescue&&sq(dst-r.pt[k])>36)continue;
            Point stable=(m.apply(patch.center)+r.pt[k])*.5f;
            Point local=r.pt[k]+(dst-r.pt[k])*.75f;
            Point result=rescue?dst:stable*(1-trust)+local*trust;
            if(result.y>=0&&result.y<im.h&&result.x>=edge(0,1,result.y)&&result.x<=edge(3,2,result.y))
                r.pt[k]=result;
        }
        free(limits);
    }
};
}
