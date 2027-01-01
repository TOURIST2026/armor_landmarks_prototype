#pragma once
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace glyph {
#ifdef DOT_MATRIX_V41
constexpr int maxPoints=14;
#else
constexpr int maxPoints=11;
#endif
using V=cv::Vec3d;
using R=cv::Matx33d;
using XY=std::vector<cv::Point2d>;
using XYZ=std::vector<cv::Point3d>;
struct Pose { R rot{}; V t{}; double fit=0; };
struct Output {
    int track=0,removed=0;
    const char* decision="no_solution";
    bool valid=false;
    Pose pose{};
};
inline double angle(const R& a,const R& b){
    return std::acos(std::clamp((a.dot(b)-1)*.5,-1.,1.))*180/CV_PI;
}
inline double median(std::vector<double> a){
    std::sort(a.begin(),a.end());
    return .5*(a[a.size()/2]+a[(a.size()-1)/2]);
}
template<class P> double area(const P& points,int skip=-1){
    std::vector<cv::Point2f> pts,hull;
    for(int i=0;i<(int)points.size();++i)
        if(i!=skip)pts.emplace_back(points[i].x,points[i].y);
    cv::convexHull(pts,hull);
    return cv::contourArea(hull);
}
struct Template {
    XYZ obj;
    cv::Mat proj;
    std::vector<bool> safe;
    void prepare(){
        int n=obj.size();
        if(n<4 || n>maxPoints || area(obj)<1e-6)throw std::runtime_error("Invalid glyph geometry");
        cv::Mat h(n,3,CV_64F);
        for(int i=0;i<n;i++){
            h.at<double>(i,0)=obj[i].x;h.at<double>(i,1)=obj[i].y;h.at<double>(i,2)=1;
            safe.push_back(area(obj,i)>=.45*area(obj));
        }
        proj=h*h.inv(cv::DECOMP_SVD);
    }
    template<class Detection> int exclude(const Detection& a,const XY& p,double scale)const{
        int n=p.size();
        if(n<6)return -1;
        std::vector<double> heat,err;
        for(int i=0;i<n;i++){
            heat.push_back(a.confidence[i]);
            auto e=p[i];
            for(int j=0;j<n;j++)e-=p[j]*proj.at<double>(i,j);
            err.push_back(cv::norm(e)/std::max(.15,1-proj.at<double>(i,i)));
        }
        double mh=median(heat),me=median(err);
        int idx=-1;
        for(int i=0;i<n;i++){
            bool weak=heat[i]<.065 || heat[i]<.75*mh;
            bool poor=a.appearance[i]>=0 && a.appearance[i]<.86;
            bool large=err[i]>std::max({1.4,.025*scale,1.7*me});
            if((weak&&poor)||(large&&(weak||poor))||err[i]>std::max({4.,.09*scale,3*me}))
                if(idx<0 || err[i]>err[idx])idx=i;
        }
        return idx>=0 && safe[idx]?idx:-1;
    }
};
struct Track {
    int id=0,k=0,f=0,pendingFrame=0,streak=0;
    double seen=0,last=0,size=0;
    cv::Point2d center{},velocity{};
    bool has=false;
    Pose old{},pending{};
    V speed{};
    Output choose(int frame,double now,std::vector<Pose> choices,int removed){
        Output out{id,removed};
        if(choices.empty()){streak=0;return out;}
        double dt=now-last;
        if(dt>.1)speed=V();
        Pose x=choices.front();
        if(has){
            V pred=old.t+speed*std::min(dt,.04);
            auto cost=[&](const Pose& y){
                return y.fit+.024*angle(y.rot,old.rot)+cv::norm(y.t-pred)/std::max(30.,.04*old.t[2]);
            };
            std::stable_sort(choices.begin(),choices.end(),[&](auto& a,auto& b){return cost(a)<cost(b);});
            x=choices.front();
            bool pass=false;
            for(const auto& y:choices){
                bool turn=angle(y.rot,old.rot)>21+750*std::min(dt,.011);
                bool move=cv::norm(y.t-pred)>std::max(40.,.065*old.t[2])+5500*std::min(dt,.025);
                if(!turn&&!move){x=y;pass=true;break;}
                if(&y==&choices.front())out.decision=turn?"rotation_gate":"position_gate";
            }
            if(!pass){
                bool consistent=streak && frame==pendingFrame+1 && angle(x.rot,pending.rot)<16 &&
                                cv::norm(x.t-pending.t)<.05*x.t[2];
                streak=consistent?streak+1:1;
                pendingFrame=frame;pending=x;
                if(streak<3)return out;
                has=false;
            }
        }
        if(has){
            for(int j=0;j<3;j++)
                speed[j]=.75*speed[j]+.25*std::clamp((x.t[j]-old.t[j])/dt,-5000.,5000.);
        }else speed=V();
        out.decision=has?"accepted":(streak>=3?"reinit":"init");
        streak=0;has=true;last=now;old=x;
        out.valid=true;out.pose=x;
        return out;
    }
};
class Tracker {
    int seq=0,w=0,h=0;
    R K{};
    cv::Mat dist;
    double limit=5;
    std::vector<Template> specs;
    std::vector<Track> tracks;
    Track& associate(int f,double now,int k,cv::Point2d c,double size){
        tracks.erase(std::remove_if(tracks.begin(),tracks.end(),[&](auto& t){
            return f<t.f || f-t.f>5 || now<t.seen || now-t.seen>.05;
        }),tracks.end());
        Track* best=nullptr;
        double first=1,second=2;
        for(auto& t:tracks){
            double dt=now-t.seen;
            if(f==t.f || dt<=0 || t.k!=k || size/t.size<=.6 || size/t.size>=1.67)continue;
            double d=cv::norm(c-t.center-t.velocity*dt)/std::max(size,t.size);
            if(d>=.66)continue;
            if(d<first){second=first;first=d;best=&t;}
            else second=std::min(second,d);
        }
        if(best && second-first>.12){
            best->velocity=best->velocity*.5+(c-best->center)*(.5/(now-best->seen));
        }else{
            tracks.emplace_back();best=&tracks.back();best->id=++seq;best->k=k;
        }
        best->center=c;best->size=size;best->f=f;best->seen=now;
        return *best;
    }
    std::vector<Pose> solve(const XYZ& obj,const XY& uv)const{
        std::vector<Pose> out;
        if(area(uv)<1)return out;
        std::vector<cv::Mat> rs,ts;
        cv::solvePnPGeneric(obj,uv,K,dist,rs,ts,false,cv::SOLVEPNP_IPPE);
        for(size_t i=0;i<rs.size();i++){
            auto score=[&](Pose& x){
                if(!cv::checkRange(rs[i])||!cv::checkRange(ts[i]))return false;
                cv::Rodrigues(rs[i],x.rot);
                for(int j=0;j<3;j++)x.t[j]=ts[i].at<double>(j);
                for(auto p:obj)if(x.rot(2,0)*p.x+x.rot(2,1)*p.y+x.t[2]<=0)return false;
                XY proj;
                cv::projectPoints(obj,rs[i],ts[i],K,dist,proj);
                x.fit=cv::norm(proj,uv)/std::sqrt(double(obj.size()));
                return std::isfinite(x.fit);
            };
            Pose x,y;
            if(!score(x))continue;
            try{
                cv::solvePnPRefineLM(obj,uv,K,dist,rs[i],ts[i]);
                if(score(y)&&y.fit<=x.fit)x=y;
            }catch(const cv::Exception&){}
            if(x.fit<=limit)out.push_back(x);
        }
        std::stable_sort(out.begin(),out.end(),[](auto& a,auto& b){return a.fit<b.fit;});
        return out;
    }
public:
    void load(const char* path,bool test=false){
        cv::FileStorage cam(path,cv::FileStorage::READ);
        if(!cam.isOpened() || cam["status"].string()=="demo_only" || (!test && cam["status"].string()=="synthetic_test"))throw std::runtime_error("Provide calibrated camera JSON");
        w=(int)cam["width"];h=(int)cam["height"];
        auto mat=cam["K"];
        if(mat.size()!=3)throw std::runtime_error("Expected 3x3 K");
        for(int i=0;i<3;i++){
            if(mat[i].size()!=3)throw std::runtime_error("Expected 3x3 K");
            for(int j=0;j<3;j++)K(i,j)=(double)mat[i][j];
        }
        std::vector<double> d;
        cam["distortion"]>>d;dist=cv::Mat(d).clone();
        if(!cam["pnp_max_reprojection_rmse_px"].empty())limit=(double)cam["pnp_max_reprojection_rmse_px"];
        int n=d.size();
        if(w<=0||h<=0||!cv::checkRange(K)||K(0,0)<=0||K(1,1)<=0||K(0,1)||K(1,0)||K(2,0)||K(2,1)||K(2,2)!=1||
           !(n==4||n==5||n==8||n==12||n==14)||!cv::checkRange(dist)||!std::isfinite(limit)||limit<=0)
            throw std::runtime_error("Invalid camera calibration");
        cv::FileStorage file("models/classes.json",cv::FileStorage::READ);
        if(!file.isOpened())throw std::runtime_error("Missing models/classes.json. Configure physical dimensions first.");
        for(auto s:file["classes"]){
            if((int)s["id"]!=(int)specs.size())throw std::runtime_error("Template ID mismatch");
            Template t;
            for(auto p:s["points"]){
                if(p.size()!=3 || (double)p[2]!=0)throw std::runtime_error("Expected planar points");
                t.obj.emplace_back((double)p[0],(double)p[1],0.);
            }
            t.prepare();specs.push_back(t);
        }
        if(specs.empty())throw std::runtime_error("No templates");
    }
    void checkSize(int width,int height)const{
        if(width!=w||height!=h)throw std::runtime_error("Calibration resolution mismatch");
    }
    template<class Detection> Output run(int f,double now,const Detection& a,bool screen){
        auto& tpl=specs.at(a.cls);
        if(a.count!=(int)tpl.obj.size())throw std::runtime_error("Template count mismatch");
        XY uv;
        std::vector<double> xs,ys;
        for(int i=0;i<a.count;i++){
            auto p=a.pt[i];
            if(!std::isfinite(p.x)||!std::isfinite(p.y))return {};
            uv.emplace_back(p.x,p.y);xs.push_back(p.x);ys.push_back(p.y);
        }
        auto range=[](auto& v){return *std::max_element(v.begin(),v.end())-*std::min_element(v.begin(),v.end());};
        double scale=std::hypot(range(xs),range(ys));
        auto& t=associate(f,now,a.cls,{median(xs),median(ys)},std::max(5.,scale));
        int skip=screen?tpl.exclude(a,uv,scale):-1;
        auto obj=tpl.obj;
        if(skip>=0){uv.erase(uv.begin()+skip);obj.erase(obj.begin()+skip);}
        std::vector<Pose> poses;
        try{poses=solve(obj,uv);}catch(const cv::Exception&){}
        return t.choose(f,now,poses,skip+1);
    }
};
}
