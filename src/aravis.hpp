#pragma once
#include <arv.h>
#include <opencv2/imgproc.hpp>

struct Camera {
    ArvCamera* cam=nullptr;
    ArvStream* stream=nullptr;
    bool mono=false,started=false;
    int wMax=0,hMax=0;
    static void verify(GError* e){
        if(e){std::runtime_error ex(e->message);g_error_free(e);throw ex;}
    }
    ~Camera(){
        if(started)arv_camera_stop_acquisition(cam,nullptr);
        if(stream)g_object_unref(stream);
        if(cam)g_object_unref(cam);
    }
    void open(int index,bool list){
        arv_update_device_list();
        std::vector<unsigned> ids;
        for(unsigned i=0;i<arv_get_n_devices();i++){
            auto proto=arv_get_device_protocol(i);
            if(!proto||!strstr(proto,"USB"))continue;
            printf("[%zu] %s (%s)\n",ids.size(),arv_get_device_id(i),proto);
            ids.push_back(i);
        }
        printf("Aravis USB3 Vision devices: %zu\n",ids.size());
        if(ids.empty())throw std::runtime_error("No USB3 Vision camera. Run bash run.sh usb, close other camera apps, or install MVS.");
        if(list)return;
        if((unsigned)index>=ids.size())throw std::runtime_error("Invalid --index");
        GError* e=nullptr;
        cam=arv_camera_new(arv_get_device_id(ids[index]),&e);verify(e);
        if(!cam)throw std::runtime_error("Cannot open USB3 Vision device");
        arv_camera_clear_triggers(cam,&e);verify(e);
        arv_camera_set_acquisition_mode(cam,ARV_ACQUISITION_MODE_CONTINUOUS,&e);verify(e);
        int x=0,y=0;
        arv_camera_get_region(cam,&x,&y,&wMax,&hMax,&e);verify(e);
        if(wMax<=0||hMax<=0||1LL*wMax*hMax>100000000)throw std::runtime_error("Invalid resolution");
        auto fmt=arv_camera_get_pixel_format(cam,&e);verify(e);
        mono=fmt==ARV_PIXEL_FORMAT_MONO_8;
        printf("ROI %dx%d offset %d,%d pixel format 0x%x\n",wMax,hMax,x,y,(unsigned)fmt);
        unsigned bytes=arv_camera_get_payload(cam,&e);verify(e);
        if(!bytes||bytes>500000000)throw std::runtime_error("Invalid payload size");
        stream=arv_camera_create_stream(cam,nullptr,nullptr,&e);verify(e);
        if(!stream)throw std::runtime_error("Cannot create stream");
        for(int i=0;i<6;i++)arv_stream_push_buffer(stream,arv_buffer_new(bytes,nullptr));
        arv_camera_start_acquisition(cam,&e);verify(e);started=true;
    }
    bool read(Frame& frame){
        auto b=arv_stream_timeout_pop_buffer(stream,300000);
        if(!b){fprintf(stderr,"USB frame timeout\n");return false;}
        frame.received=Clock::now();
        struct Guard {ArvStream* s;ArvBuffer* b;~Guard(){arv_stream_push_buffer(s,b);}} guard{stream,b};
        if(arv_buffer_get_status(b)!=ARV_BUFFER_STATUS_SUCCESS){
            fprintf(stderr,"USB buffer status %d\n",(int)arv_buffer_get_status(b));return false;
        }
        frame.w=arv_buffer_get_image_width(b);frame.h=arv_buffer_get_image_height(b);
        if(frame.w!=wMax||frame.h!=hMax)throw std::runtime_error("Unexpected frame size");
        size_t size=0;
        auto src=(unsigned char*)arv_buffer_get_data(b,&size);
        auto fmt=arv_buffer_get_image_pixel_format(b);
        int code=-1,ch=1;
        switch(fmt){
            case ARV_PIXEL_FORMAT_BAYER_RG_8:code=cv::COLOR_BayerRGGB2BGR;break;
            case ARV_PIXEL_FORMAT_BAYER_BG_8:code=cv::COLOR_BayerBGGR2BGR;break;
            case ARV_PIXEL_FORMAT_BAYER_GR_8:code=cv::COLOR_BayerGRBG2BGR;break;
            case ARV_PIXEL_FORMAT_BAYER_GB_8:code=cv::COLOR_BayerGBRG2BGR;break;
            case ARV_PIXEL_FORMAT_RGB_8_PACKED:ch=3;code=cv::COLOR_RGB2BGR;break;
            case ARV_PIXEL_FORMAT_BGR_8_PACKED:ch=3;break;
            case ARV_PIXEL_FORMAT_MONO_8:break;
            default:throw std::runtime_error("Use BayerRG8 or BGR8 in MVS");
        }
        size_t n=(size_t)frame.w*frame.h*ch;
        if(!src||size!=n)throw std::runtime_error("Unexpected frame payload. Disable padding/chunk data.");
        if(code<0)memcpy(frame.data.data(),src,n);
        else{
            cv::Mat in(frame.h,frame.w,ch==1?CV_8UC1:CV_8UC3,src);
            cv::Mat out(frame.h,frame.w,CV_8UC3,frame.data.data());
            cv::cvtColor(in,out,code);
        }
        return true;
    }
};
