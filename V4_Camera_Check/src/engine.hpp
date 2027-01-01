#pragma once
#include <openvino/c/openvino.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

inline void fail(const char* msg){throw std::runtime_error(msg?msg:"OpenVINO error");}
inline void check(ov_status_e s){if(s!=OK)fail(ov_get_last_err_msg());}
inline int rnd(float v){return int(std::floor(v+.5f));}
struct Image{const unsigned char* bgr; int w,h,stride;};
struct Point{float x,y;};
struct Result{
    struct {float x,y,r,b;} box;
    Point pt[14];
    float confidence[14],appearance[14],prob,score;
    int cls,count;
};
struct Shape{int n;Point p[14];float pattern[418];};
struct Model{
    Result results[8];
    struct {const char *name;} spec[12]={{"B1"},{"B3"},{"B4"},{"B7"},{"B_base"},{"B_outpost"},
        {"R1"},{"R3"},{"R4"},{"R7"},{"R_base"},{"R_outpost"}};
};
struct Engine{
    Model model{};
    Shape shapes[6]{};
    ov_core_t* core=nullptr;
    ov_compiled_model_t* compiled=nullptr;
    ov_infer_request_t* request=nullptr;
    ov_tensor_t* tensors[3]{};
    float *input,*logits,*heat;
    int calls=0;
    Engine()=default;
    Engine(const Engine&)=delete;
    ~Engine(){close();}
    void close(){
        for(auto& t:tensors)if(t){ov_tensor_free(t);t=nullptr;}
        if(request){ov_infer_request_free(request);request=nullptr;}
        if(compiled){ov_compiled_model_free(compiled);compiled=nullptr;}
        if(core){ov_core_free(core);core=nullptr;}
    }
    float* buffer(int i,size_t size){
        auto& t=tensors[i];
        if(i)check(ov_infer_request_get_output_tensor_by_index(request,i-1,&t));
        else check(ov_infer_request_get_input_tensor(request,&t));
        size_t n;void* p;ov_element_type_e type;
        check(ov_tensor_get_size(t,&n));check(ov_tensor_get_element_type(t,&type));
        if(n!=size||type!=F32)fail("Wrong V4.1 tensor");
        check(ov_tensor_data(t,&p));return static_cast<float*>(p);
    }
    void load(const char* threads="4"){
        std::ifstream f("models/geometry.txt");
        for(auto& s:shapes){
            if(!(f>>s.n)||s.n<5||s.n>14)fail("Invalid V4.1 template");
            for(int i=0;i<s.n;i++)f>>s.p[i].x>>s.p[i].y;
            for(auto& v:s.pattern)f>>v;
            if(!f)fail("Truncated V4.1 template");
        }
        check(ov_core_create(&core));
        check(ov_core_compile_model_from_file(core,"models/v41.xml","CPU",6,&compiled,
            "PERFORMANCE_HINT","LATENCY","INFERENCE_PRECISION_HINT","f32","INFERENCE_NUM_THREADS",
            strcmp(threads,"auto")?threads:"4"));
        check(ov_compiled_model_create_infer_request(compiled,&request));
        input=buffer(0,9216);logits=buffer(1,6);heat=buffer(2,64*576);
        std::fill(input,input+9216,0.f);check(ov_infer_request_infer(request));
    }
    // Map a unit square to TL, BL, BR, TR and back.
    struct Warp{
        float a,b,c,d,e,f,g,h;
        bool init(const Point* p){
            c=p[0].x;f=p[0].y;
            float x=p[3].x-p[2].x,y=p[3].y-p[2].y,u=p[1].x-p[2].x,v=p[1].y-p[2].y;
            float sx=c-p[3].x+p[2].x-p[1].x,sy=f-p[3].y+p[2].y-p[1].y;
            float det=x*v-u*y;if(std::abs(det)<1)return false;
            g=(sx*v-u*sy)/det;h=(x*sy-sx*y)/det;
            a=(1+g)*p[3].x-c;b=(1+h)*p[1].x-c;
            d=(1+g)*p[3].y-f;e=(1+h)*p[1].y-f;
            return std::min({1+g,1+h,1+g+h})>.02f;
        }
        Point map(float x,float y)const{
            float z=1+g*x+h*y;return {(a*x+b*y+c)/z,(d*x+e*y+f)/z};
        }
        bool fits(Point p,Point ref)const{
            float A=a-p.x*g,B=b-p.x*h,D=d-p.y*g,E=e-p.y*h;
            float det=A*E-B*D;
            float x=((p.x-c)*E-(p.y-f)*B)/det,y=(A*(p.y-f)-D*(p.x-c))/det;
            float dx=13+102*x-ref.x,dy=19+90*y-ref.y;
            return x>=0&&y>=0&&x<=1&&y<=1&&dx*dx+dy*dy<=144;
        }
    };
    static bool spread(const Point* p,int n,float limit){
        float x=0,y=0,xx=0,yy=0,xy=0;
        for(int i=0;i<n;i++){x+=p[i].x;y+=p[i].y;}
        for(int i=0;i<n;i++){
            float u=p[i].x-x/n,v=p[i].y-y/n;xx+=u*u;yy+=v*v;xy+=u*v;
        }
        float t=xx+yy,z=std::hypot(xx-yy,2*xy);
        return t>0&&t-z>=limit*limit*(t+z);
    }
    float pixels[4][9216]; // intensity, chroma, green, opposite channel
    bool decode(int color,Result& r){
        ++calls;check(ov_infer_request_infer(request));
        int k=int(std::max_element(logits,logits+6)-logits);
        float den=0;for(int i=0;i<6;i++)den+=std::exp(logits[i]-logits[k]);
        r.cls=k+6*color;r.prob=1/den;if(!(r.prob>=.28f))return false;
        auto& s=shapes[k];r.count=s.n;
        for(int i=0;i<s.n;i++){
            auto z=heat+576*(i<4?i:i+10*k);
            int peak=int(std::max_element(z,z+576)-z);
            float sum=0,x=0,y=0;
            for(int v=std::max(0,peak/24-2);v<=std::min(23,peak/24+2);v++)
                for(int u=std::max(0,peak%24-2);u<=std::min(23,peak%24+2);u++){
                    float w=std::exp(z[24*v+u]-z[peak]);sum+=w;x+=u*w;y+=v*w;
                }
            r.pt[i]={4*x/sum+1.5f,4*y/sum+1.5f};r.confidence[i]=1/sum;r.appearance[i]=-1;
        }
        auto p=r.pt;float area=0;
        for(int i=0;i<4;i++){
            auto a=p[i],b=p[(i+1)%4],c=p[(i+2)%4];
            if((b.x-a.x)*(c.y-b.y)>=(b.y-a.y)*(c.x-b.x))return false;
            area+=a.x*b.y-a.y*b.x;
        }
        Warp w;
        if(area>-1100||!spread(p,4,.28f)||!spread(p+4,s.n-4,.095f)||!w.init(p))return false;
        for(int i=4;i<s.n;i++)if(!w.fits(p[i],s.p[i]))return false;
        // Sparse samples of the four luminous edges and their inner neighbours.
        float contrast[4]{};
        for(int side=0;side<4;side++){
            float chroma=0;
            for(int j=0;j<16;j++){
                float t=.15f+j*.7f/15;
                auto at=[&](float off){
                    if(side&1)off=1-off;
                    auto a=side<2?w.map(t,off):w.map(off,t);
                    return 96*std::clamp(rnd(a.y),0,95)+std::clamp(rnd(a.x),0,95);
                };
                float m=0,l=0;
                for(int j=-3;j<=3;j++){
                    int ix=at(.018f*j);m=std::max(m,pixels[0][ix]);l=std::max(l,pixels[1][ix]);
                }
                contrast[side]+=m-pixels[0][at(.14f)];chroma+=l;
            }
            if(chroma<20*16)return false;
        }
        std::sort(contrast,contrast+4);
        if(contrast[1]+contrast[2]<=35*32)return false;
        float x[4]{},xx[4]{},xy[4]{},y=0,yy=0;
        for(int i=0;i<418;i++){
            auto a=w.map((8+(i%22+.5f)*86/22-.5f)/102,(7+(i/22+.5f)*4-.5f)/90);
            int ix=96*std::clamp(rnd(a.y),1,94)+std::clamp(rnd(a.x),1,94);
            float b=s.pattern[i];y+=b;yy+=b*b;
            for(int j=0;j<4;j++){
                auto z=pixels[j]+ix;
                float v=(z[0]*2+z[-1]+z[1]+z[-96]+z[96])/6;
                x[j]+=v;xx[j]+=v*v;xy[j]+=v*b;
            }
        }
        float best=0;
        for(int j=0;j<4;j++){
            float var=(xx[j]-x[j]*x[j]/418)*(yy-y*y/418);
            if(var>1)best=std::max(best,(xy[j]-x[j]*y/418)/std::sqrt(var));
        }
        r.score=best+.1f*r.prob;
        return best>=.33f;
    }
    struct Candidate{float x,y,side,rank;int color;};
    std::vector<unsigned char> mask;
    std::vector<int> queue;
    std::vector<Candidate> boxes;
    // Sparse colour components. Join LED gaps without expanding the measured bounds.
    void locate(Image im){
        int step=std::max(1,im.w/640);
        int w=im.w/step,h=im.h/step;
        mask.assign(w*h,0);boxes.clear();
        for(int y=0;y<h;y++){
            auto p=im.bgr+(y*step+step/2)*im.stride+3*(step/2);
            for(int x=0;x<w;x++,p+=3*step){
                int b=p[0],g=p[1],r=p[2];
                if(b>95&&b-r>48&&b-g>24)mask[y*w+x]=1;
                else if(r>95&&r-b>48&&r-g>24)mask[y*w+x]=2;
            }
        }
        for(int id=0;id<w*h;id++){
            int c=mask[id];if(!c)continue;
            queue.clear();queue.push_back(id);mask[id]=0;
            int l=id%w,r=l,t=id/w,b=t;
            for(size_t j=0;j<queue.size();j++){
                int x=queue[j]%w,y=queue[j]/w;
                l=std::min(l,x);r=std::max(r,x);b=std::max(b,y);
                for(int v=std::max(0,y-2);v<=std::min(h-1,y+2);v++)
                    for(int u=std::max(0,x-2);u<=std::min(w-1,x+2);u++)
                        if(mask[v*w+u]==c){queue.push_back(v*w+u);mask[v*w+u]=0;}
            }
            int dx=r-l+1,dy=b-t+1;
            if(dy<7||dx<5||dx<dy*.28f||dx>1.85f*dy||queue.size()<dx*dy*.07f)continue;
            float side=std::max(dx,dy)*step*1.60f;
            boxes.push_back({(l+r)*step*.5f+step/2,(t+b)*step*.5f+step/2,side,
                             float(queue.size())/std::max(dx,dy),c-1});
        }
        std::sort(boxes.begin(),boxes.end(),[](const Candidate& a,const Candidate& b){return a.rank>b.rank;});
    }
    bool crop(Image im,Candidate a,Result& result){
        int hot=0,dark=0;
        float s=a.side/96;
        for(int y=0;y<96;y++){
            float fy=std::clamp(a.y+(y-47.5f)*s,0.f,im.h-1.001f);
            int iy=int(fy);fy-=iy;
            for(int x=0;x<96;x++){
                float fx=std::clamp(a.x+(x-47.5f)*s,0.f,im.w-1.001f);
                int ix=int(fx);fx-=ix;
                auto p=im.bgr+iy*im.stride+ix*3;
                auto sample=[&](int c){
                    return (1-fy)*((1-fx)*p[c]+fx*p[c+3])+fy*((1-fx)*p[im.stride+c]+fx*p[im.stride+c+3]);
                };
                float u=sample(2*a.color),v=sample(2-2*a.color),g=sample(1);
                int j=y*96+x;
                pixels[0][j]=std::max({u,v,g});pixels[1][j]=std::max(0.f,u-v);
                pixels[2][j]=g;pixels[3][j]=v;
                hot+=u>185&&u-v>55; dark+=pixels[0][j]<105;
                input[j]=pixels[0][j]/255;
            }
        }
        if(hot<45||dark<2500)return false;
        Result best{};
        bool ok=decode(a.color,best);
        if(!ok||best.score<.80f){
            for(int j=0;j<9216;j++)input[j]=std::min(1.f,pixels[1][j]*(1.45f/255));
            Result alt{};
            if(decode(a.color,alt)&&(!ok||alt.score>best.score)){best=alt;ok=true;}
        }
        if(!ok)return false;
        best.box={a.x-a.side/2,a.y-a.side/2,a.x+a.side/2,a.y+a.side/2};
        for(int i=0;i<best.count;i++){
            auto& p=best.pt[i];p={a.x+(p.x-47.5f)*s,a.y+(p.y-47.5f)*s};
            if(p.x<0||p.y<0||p.x>=im.w||p.y>=im.h)return false;
        }
        result=best;return true;
    }
    int frame(Image im){
        calls=0;locate(im);int n=0;
        for(size_t i=0;i<boxes.size()&&i<8;i++)
            if(crop(im,boxes[i],model.results[n]))++n;
        std::sort(model.results,model.results+n,[](const Result& a,const Result& b){return a.score>b.score;});
        return n;
    }
};
