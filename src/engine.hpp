#pragma once
#include "classic.hpp"

// One instance per inference thread. Allocate off the stack.
struct Engine {
    Pipeline model{};
    Classic locator{};
    void load(const char* threads="auto"){
        FILE* f=fopen("models/crop.txt","r");
        if(!f || fscanf(f,"%f%f",&model.cropHeight,&model.cropInset)!=2)
            fail("Run from package root. Check models/crop.txt");
        fclose(f);
        model.load(false,threads,"fp32",true);
    }
    int frame(Image bgr){
        locator.prepare(bgr);
        locator.components(bgr);
        locator.pair(model);
        locator.classify(model,bgr);
        return model.count;
    }
    // For untranslated, unscaled pixels of one pre-cropped digit.
    Result crop(Image bgr,float left=0,float top=0){
        Result r{};
        model.classifyCrop(bgr,r);
        for(int i=0;i<r.count;++i) r.pt[i]=r.pt[i]+Point{left,top};
        r.box={left,top,left+bgr.w-1,top+bgr.h-1};
        return r;
    }
    void close(){locator.close();model.close();}
};
