#include "pose.hpp"
#include <string>
#include <iostream>
struct Detection {
    int cls=2,count=0;
    cv::Point2d pt[glyph::maxPoints];
    double confidence[glyph::maxPoints]{},appearance[glyph::maxPoints]{};
};
int main(){
    using namespace glyph;
    Track track;
    Pose x{R::eye(),V(0,0,1000),.2};
    Pose far=x;far.t[2]=1500;
    Pose turn=x;turn.rot=R(1,0,0,0,-1,0,0,0,-1);
    if(!track.choose(1,.01,{x},0).valid)return 1;
    if(track.choose(2,.02,{turn},0).valid)return 2;
    if(track.choose(3,.03,{far},0).valid)return 3;
    if(!track.choose(4,.04,{turn,x},0).valid)return 4;
    if(track.choose(5,.05,{far},0).valid || track.choose(6,.06,{far},0).valid)return 5;
    if(std::string(track.choose(7,.07,{far},0).decision)!="reinit")return 6;
    Tracker tracker;
    tracker.load("tests/synthetic.json",true);
    tracker.checkSize(1280,720);
    cv::FileStorage file("models/classes.json",cv::FileStorage::READ);
    for(int cls=0;cls<(int)file["classes"].size();cls++){
        Detection check;
        check.cls=cls;
        XYZ corners;
        for(auto p:file["classes"][cls]["points"])
            corners.emplace_back((double)p[0],(double)p[1],0.);
        if(corners.size()>glyph::maxPoints)return 9;
        XY image;
        cv::projectPoints(corners,V(.2,.3,.1),x.t,R(1200,0,640,0,1200,360,0,0,1),cv::noArray(),image);
        for(auto p:image)check.pt[check.count++]=p;
        auto result=tracker.run(1,.01,check,false);
        if(!result.valid||cv::norm(result.pose.t-x.t)>.01)return 10;
    }
    tracker=Tracker{};
    tracker.load("tests/synthetic.json",true);
    Detection a;
    XYZ obj;
    for(auto p:file["classes"][2]["points"])
        obj.emplace_back((double)p[0],(double)p[1],0.);
    XY uv;
    cv::projectPoints(obj,V(.2,.3,.1),x.t,R(1200,0,640,0,1200,360,0,0,1),cv::noArray(),uv);
    for(auto p:uv){
        a.confidence[a.count]=a.appearance[a.count]=1;
        a.pt[a.count++]=p;
    }
    auto first=tracker.run(1,.01,a,false);
    if(!first.valid || cv::norm(first.pose.t-x.t)>.01)return 7;
    bool screened=false;
    for(int i=0;i<a.count;i++){
        auto noisy=a;
        noisy.confidence[i]=noisy.appearance[i]=0;
        noisy.pt[i].x+=3;
        auto result=tracker.run(i+2,.02+.01*i,noisy,true);
        if(result.valid && result.removed==i+1 && cv::norm(result.pose.t-x.t)<.01)screened=true;
    }
    if(!screened)return 8;
    std::cout<<"Pose checks passed\n";
}
