#include "engine.hpp"

static Engine engine;
static unsigned char pixels[224*200*3];
int main(){
    FILE* f=fopen("sample.bgr","rb");
    if(!f || fread(pixels,1,sizeof(pixels),f)!=sizeof(pixels))
        fail("Missing sample.bgr. Start from package root.");
    fclose(f);
    engine.load();
    Image im{pixels,224,200,224*3};
    engine.model.refinement.enabled=false;
    int n=engine.frame(im);
    printf("Detected %d\n",n);
    if(n!=1)fail("Expected one plate");
    const auto& a=engine.model.results[0];
    printf("Class %s prob %.5f, %d points\n",engine.model.spec[a.cls].name,a.prob,a.count);
    const Point ref[]={{799.141f,434.629f},{800.415f,446.549f},{801.582f,496.721f},
                       {835.160f,497.109f},{833.344f,486.484f},{812.641f,485.061f}};
    if(a.cls!=2 || a.count!=6)fail("Wrong class or point count");
    float worst=0;
    for(int i=0;i<6;++i){
        Point xy=a.pt[i]+Point{696,352};
        printf("p%d %.3f %.3f\n",i,xy.x,xy.y);
        float d=Classic::mag(xy-ref[i]);
        if(!(d>=0))fail("Invalid point");
        worst=high(worst,d);
    }
    printf("Max delta vs V3: %.4f px\n",worst);
    Image roi{pixels+70*im.stride+94*3,48,84,im.stride};
    auto b=engine.crop(roi,790,422);
    printf("ROI %s %.5f\n",engine.model.spec[b.cls].name,b.prob);
    engine.model.refinement.enabled=true;
    if(engine.frame(im)!=1)fail("Refined detection mismatch");
    const auto& refined=engine.model.results[0];
    if(refined.cls!=2||refined.count!=6)fail("Refinement changed class");
    float moved=0;
    for(int i=0;i<6;i++){
        float shift=Classic::mag(refined.pt[i]-engine.model.rawPoints[i]);
        if(!(shift>=0 && shift<=6))fail("Invalid contour correction");
        moved=high(moved,shift);
    }
    if(moved<.001f)fail("No contour correction on sample");
    printf("Contour max shift %.3f px\n",moved);
    engine.close();
    if(worst>.25f || b.cls!=2)fail("Prediction mismatch");
    puts("PASS");
    return 0;
}
