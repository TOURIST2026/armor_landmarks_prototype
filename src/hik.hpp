#pragma once
#include <MvCameraControl.h>
#include <dlfcn.h>

struct Camera {
    int wMax=0,hMax=0;
    bool mono=false,opened=false,grabbing=false,initialized=false;
    void* handle=nullptr;
    using Init=int(*)();
    static void checkMV(int code,const char* step){
        if(code==MV_OK)return;
        fprintf(stderr,"%s: 0x%08x\n",step,(unsigned)code);
        throw std::runtime_error("Hikrobot MVS error. Check USB access and close other camera apps.");
    }
    ~Camera(){
        if(grabbing)MV_CC_StopGrabbing(handle);
        if(opened)MV_CC_CloseDevice(handle);
        if(handle)MV_CC_DestroyHandle(handle);
        if(initialized)if(auto end=(Init)dlsym(RTLD_DEFAULT,"MV_CC_Finalize"))end();
    }
    void open(int index,bool list){
        if(auto init=(Init)dlsym(RTLD_DEFAULT,"MV_CC_Initialize")){
            checkMV(init(),"MV_CC_Initialize");initialized=true;
        }
        MV_CC_DEVICE_INFO_LIST devices{};
        checkMV(MV_CC_EnumDevices(MV_USB_DEVICE,&devices),"MV_CC_EnumDevices");
        printf("Hikrobot MVS USB devices: %u\n",devices.nDeviceNum);
        for(unsigned i=0;i<devices.nDeviceNum;i++)
            printf("[%u] %.64s\n",i,(const char*)devices.pDeviceInfo[i]->SpecialInfo.stUsb3VInfo.chModelName);
        if(!devices.nDeviceNum)throw std::runtime_error("No camera. Try bash run.sh usb and close MVS Viewer.");
        if(list)return;
        if((unsigned)index>=devices.nDeviceNum)throw std::runtime_error("Invalid camera index");
        checkMV(MV_CC_CreateHandle(&handle,devices.pDeviceInfo[index]),"CreateHandle");
        checkMV(MV_CC_OpenDevice(handle),"OpenDevice");opened=true;
        checkMV(MV_CC_SetEnumValue(handle,"TriggerMode",0),"TriggerMode Off");
        MVCC_INTVALUE width{},height{};
        checkMV(MV_CC_GetIntValue(handle,"Width",&width),"Width");
        checkMV(MV_CC_GetIntValue(handle,"Height",&height),"Height");
        wMax=width.nCurValue; hMax=height.nCurValue;
        if(wMax<=0||hMax<=0||1LL*wMax*hMax>100000000)throw std::runtime_error("Invalid frame size");
        MVCC_ENUMVALUE format{};
        checkMV(MV_CC_GetEnumValue(handle,"PixelFormat",&format),"PixelFormat");
        mono=format.nCurValue==PixelType_Gvsp_Mono8;
        printf("Input %dx%d pixel format 0x%x\n",wMax,hMax,format.nCurValue);
        checkMV(MV_CC_StartGrabbing(handle),"StartGrabbing");grabbing=true;
    }
    bool read(Frame& frame){
        MV_FRAME_OUT f{};
        int code=MV_CC_GetImageBuffer(handle,&f,300);
        if(code!=MV_OK){fprintf(stderr,"GetImageBuffer 0x%08x\n",(unsigned)code);return false;}
        frame.received=Clock::now();
        struct ReturnBuffer{void* h;MV_FRAME_OUT* p;~ReturnBuffer(){MV_CC_FreeImageBuffer(h,p);}} release{handle,&f};
        auto& info=f.stFrameInfo;
        frame.w=info.nWidth;frame.h=info.nHeight;
        if(!frame.w||!frame.h||frame.w>wMax||frame.h>hMax)throw std::runtime_error("Unexpected camera resolution");
        MV_CC_PIXEL_CONVERT_PARAM convert{};
        convert.nWidth=info.nWidth;convert.nHeight=info.nHeight;
        convert.pSrcData=f.pBufAddr;convert.nSrcDataLen=info.nFrameLen;
        convert.enSrcPixelType=info.enPixelType;
        convert.enDstPixelType=mono?PixelType_Gvsp_Mono8:PixelType_Gvsp_BGR8_Packed;
        convert.pDstBuffer=frame.data.data();convert.nDstBufferSize=(unsigned)frame.data.size();
        const size_t size=(size_t)frame.w*frame.h*(mono?1:3);
        if(convert.enSrcPixelType==convert.enDstPixelType && info.nFrameLen==size)
            memcpy(frame.data.data(),f.pBufAddr,size);
        else{
            checkMV(MV_CC_ConvertPixelType(handle,&convert),"ConvertPixelType");
            if(convert.nDstLen!=size)throw std::runtime_error("Invalid converted frame size");
        }
        return true;
    }
};
