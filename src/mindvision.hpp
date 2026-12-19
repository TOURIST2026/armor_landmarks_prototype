#pragma once

struct Camera {
    CameraHandle handle{};
    bool opened=false,mono=false;
    int wMax=0,hMax=0;
    static void require(int status,const char* op){
        if(status!=CAMERA_STATUS_SUCCESS){
            fprintf(stderr,"%s failed (%d)\n",op,status);
            throw std::runtime_error("Check SDK, camera permissions and device state");
        }
    }
    ~Camera(){if(opened) CameraUnInit(handle);}
    void open(int index,bool list){
        require(CameraSdkInit(1),"CameraSdkInit");
        tSdkCameraDevInfo devices[16]{};
        int count=16;
        require(CameraEnumerateDevice(devices,&count),"CameraEnumerateDevice");
        printf("MindVision devices: %d\n",count);
        for(int i=0;i<count && i<16;i++) printf("[%d] %s\n",i,devices[i].acFriendlyName);
        if(list)return;
        if(index<0 || index>=count || index>=16)throw std::runtime_error("Device index unavailable");
        require(CameraInit(&devices[index],-1,-1,&handle),"CameraInit");
        opened=true;
        tSdkCameraCapbility cap{};
        require(CameraGetCapability(handle,&cap),"CameraGetCapability");
        wMax=cap.sResolutionRange.iWidthMax;
        hMax=cap.sResolutionRange.iHeightMax;
        mono=cap.sIspCapacity.bMonoSensor!=0;
        printf("Sensor %s, max %dx%d\n",mono?"mono":"color",wMax,hMax);
        if(wMax<=0 || hMax<=0 || (long long)wMax*hMax>200000000)
            throw std::runtime_error("Invalid maximum resolution");
        require(CameraSetIspOutFormat(handle,mono?CAMERA_MEDIA_TYPE_MONO8:CAMERA_MEDIA_TYPE_BGR8),
                "CameraSetIspOutFormat");
        require(CameraSetTriggerMode(handle,0),"CameraSetTriggerMode");
        require(CameraPlay(handle),"CameraPlay");
    }
    bool read(Frame& frame){
        BYTE* raw=nullptr;
        tSdkFrameHead info{};
        int status=CameraGetImageBuffer(handle,&info,&raw,300);
        if(status!=CAMERA_STATUS_SUCCESS){
            fprintf(stderr,"CameraGetImageBuffer status %d\n",status);
            return false;
        }
        frame.received=Clock::now();
        if(info.iWidth<=0 || info.iHeight<=0 || info.iWidth>wMax || info.iHeight>hMax){
            CameraReleaseImageBuffer(handle,raw);
            throw std::runtime_error("Frame exceeds SDK limits");
        }
        status=CameraImageProcess(handle,raw,frame.data.data(),&info);
        require(CameraReleaseImageBuffer(handle,raw),"CameraReleaseImageBuffer");
        require(status,"CameraImageProcess");
        frame.w=info.iWidth;
        frame.h=info.iHeight;
        return true;
    }
};
