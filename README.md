# V3 上车验证包

用途是用 CPU 验证相机取帧、装甲板定位、数字或图案分类、原图像素关键点及延迟。独立进程，不连接电控。沿用 FeaturePointExtractionModel/V3 的 OpenVINO FP32 模型及裁剪参数。无需训练数据、Python、CUDA、YOLO 或旧桌面目录。压缩包包含源码和权重，不含厂商驱动、运行库或已编译的相机程序。

## Ubuntu 22.04 快速上车

在 Ubuntu 解压后，进入含 ubuntu22.sh 的目录。先运行 `bash ubuntu22.sh info` 确认架构和处理器。根据下方“第一次上车”安装对应架构的 OpenVINO 开发运行库和迈德威视 SDK，先用厂商工具验证取图。若已有车队采集程序，请看最后一节，避免两个进程同时打开相机。

```bash
# 缺编译工具时执行
sudo apt update
sudo apt install build-essential cmake

# 使用 OpenVINO 归档包时，按安装目录改路径，当前终端加载环境
source /opt/intel/openvino/setupvars.sh
# 若 cmake 未自动找到 OpenVINO，可指定配置文件所在目录
# export OpenVINO_DIR=/opt/intel/openvino/runtime/cmake

# 无需连接相机。验证模型和模拟取帧，期望两项测试都通过
bash ubuntu22.sh check

# 安装相机 SDK 后执行。若找不到 SDK，按实际路径设置下面两项再试
# export MV_INCLUDE=/path/to/sdk/include
# export MV_LIB=/path/to/sdk/lib/libMVSDK.so
bash ubuntu22.sh camera
./build-camera/v3_camera --list
./build-camera/v3_camera --capture-only --frames 1200
./build-camera/v3_camera --frames 3600
./build-camera/v3_camera --frames 600 --csv run01.csv
```

有本地显示器时，如需可视化，可安装 `sudo apt install libopencv-dev`，执行 `bash ubuntu22.sh preview`，再执行 `./build-preview/v3_camera --preview --frames 3600`。关闭预览时按 Esc。脚本按模式使用不同的构建目录。以下通用手动编译方式与脚本任选其一即可。脚本不替你安装驱动或修改系统设置。

## 第一次上车

1. 用 U 盘或队内文件传输把完整 zip 拷到小电脑，解压到可写目录。所有命令都在有 models 和 sample.bgr 的目录执行。Linux 执行 `sh machine.sh`，Windows 双击 `machine.cmd`，记录系统、架构和 CPU。若架构、系统或 SDK 不受支持，先解决运行库兼容性。
2. 记录迈德威视型号、彩色或黑白、USB 或网口、分辨率和实际帧率。用[迈德威视官方 SDK](https://www.mindvision.com.cn/archives/category/software/sdk-installation-package)自带软件确认可连续出图。保存现有参数，记录曝光、增益、方向、白平衡和触发设置。关闭官方软件及其他占用相机的进程后再运行本程序。若车上已有取图进程，优先直接复用其图像，见下文。
3. 安装 CMake 3.16+、C++17 编译器和含 C API、CPU 插件、IR 前端及 CMake 配置的 OpenVINO 开发运行库。桌面核对使用 2025.4.1。参考 [Linux 安装](https://docs.openvino.ai/2025/get-started/install-openvino/install-openvino-archive-linux.html) 或 [Windows 安装](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-windows.html)。按安装方式初始化运行库环境。需要显示窗口才安装带 highgui 的 OpenCV C++ 开发包。

## 先测试模型

下方的 /path/to 和 C:\path\to 均替换为实际目录。OpenVINO_DIR 指向含 OpenVINOConfig.cmake 的文件夹，若已配置好可省略该参数。编译器、运行库、相机 SDK 都应与目标机架构匹配。

Linux 示例

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOpenVINO_DIR=/path/to/openvino/runtime/cmake
cmake --build build --config Release -j 2
./build/v3_check
./build/v3_replay --frames 200
```

Windows 示例，使用 x64 Visual Studio 开发者命令提示符

```bat
cmake -S . -B build -A x64 -DOpenVINO_DIR="C:\path\to\openvino\runtime\cmake"
cmake --build build --config Release
build\Release\v3_check.exe
build\Release\v3_replay.exe --frames 200
```

v3_check 期望得到 digit_2、6 个点和 PASS。sample.bgr 来自原 mid.avi 第 0 帧，左上角 (696,352)，224×200，紧密排列的 BGR8。整帧模式的回归测试会加回偏移量并与原 V3 结果对比，另测一次独立数字裁剪。0.25 px 是迁移一致性阈值。v3_replay 重复同一输入测试取帧队列和推理，不代表实车速度或识别准确率。

## 接相机

始终从包根目录运行。下列命令沿用首次构建的 build。MV_INCLUDE 填直接包含 CameraApi.h 的目录，MV_LIB 填厂商库文件完整路径，示例文件名按实际安装调整。如果 SDK 安装到标准路径，可以先只指定 -DWITH_MVSDK=ON。确保动态库在系统运行库搜索路径中。

Linux 示例

```sh
cmake -S . -B build -DWITH_MVSDK=ON -DMV_INCLUDE=/path/to/sdk/include -DMV_LIB=/path/to/sdk/lib/libMVSDK.so
cmake --build build --config Release -j 2
./build/v3_camera --list
./build/v3_camera --index 0 --capture-only --frames 1200
./build/v3_camera --index 0 --frames 3600
./build/v3_camera --index 0 --frames 600 --csv run01.csv
```

Windows 示例

```bat
cmake -S . -B build -DWITH_MVSDK=ON -DMV_INCLUDE="C:\path\to\sdk\include" -DMV_LIB="C:\path\to\sdk\lib\MVCAMSDK_X64.lib"
cmake --build build --config Release
build\Release\v3_camera.exe --list
build\Release\v3_camera.exe --index 0 --capture-only --frames 1200
build\Release\v3_camera.exe --index 0 --frames 3600
build\Release\v3_camera.exe --index 0 --frames 600 --csv run01.csv
```

有屏幕时可执行 `cmake -S . -B build -DWITH_PREVIEW=ON` 后重新编译，运行时追加 `--preview` 查看类别和绿色预测点，Esc 结束。无桌面环境时不要加该参数。测性能时关闭预览和 CSV。可通过 `--threads 4` 对照默认自动线程数。CSV 使用新文件名，已有文件不会被覆盖。每行一个点，未检出也保留一行。frame 是程序采集序号，target 是帧内序号，x、y 单位为像素，原点在当前相机输出图左上，向右向下为正。若相机本身使用硬件 ROI，回到完整传感器坐标还需处理其偏移及缩放。

采集程序调用 CameraApi.h 的同步取帧接口，启用连续采集，彩色请求 BGR8，黑白请求 MONO8。程序不主动写入持久化参数，不自动调节曝光、增益或帧率。用完核对是否需要恢复触发方式。首次接机要检查颜色和上下方向。设备枚举失败请先排查驱动、权限、设备占用或网口配置。若 SDK 版本接口不同，适配 src/mindvision.hpp 与 src/live.cpp 中的 SDK 头文件。该入口未经真实设备验证。

## 如何判断是否够快

- 先跑只采图，确认目标分辨率下能持续供帧。再让真实目标持续入镜，分别测试静止、移动、远近和多目标。最后打开预览看图。持续运行几分钟复查温度和降频。
- received/s 是应用拿到并转换的帧率，processed/s 是消费帧率。只采图模式不跑网络。推理模式下没找到灯条时也会计入处理帧，因此必须同时看 frames_with_target 和 targets。两者分别是检出目标的帧数和累计目标数，均不能替代准确率。
- 只保留最新一帧，skipped 记录尚未处理就被替换的帧，pending 是结束时还在队列中的帧，read_errors 记录取图错误。相机内部丢帧或缓存需要用驱动工具另查。
- compute_p95_ms 是定位、裁剪、分类和关键点的总处理时间第 95 百分位。read_to_result_p95_ms 从 SDK 返回原始帧开始，包含像素转换、队列等待与处理，未包含曝光、传输及 SDK 之前的排队。两项都不含本帧画图及写盘，吞吐量会反映这些开销。
- 120 帧/秒对应平均每 8.33 ms 一帧。先看有目标时 processed/s 能否持续达到 120，再看 P95 与跳帧。帧间隔不等同于曝光到结果的延迟。评估分类与点位精度需要保留独立实拍样例和人工核验，prob 仅是分类分数。
- 本包不输出 PnP 位姿。评估真实距离前需要匹配实际分辨率和 ROI 的内参、畸变和各类实物点坐标。灯条回投仅作辅助参考。

## 如果队里已有图像流

整帧入口依赖传统彩色灯条定位，保留分类分数 ≥ 0.85 的结果。黑白相机只能先用 --capture-only 测采集。无灯条点阵屏、单色图像都应接上游数字区域定位。即使有定位，模型在点阵屏或黑白输入上的效果仍要单独验证。

在 C++ 工程中加入 src 头文件和 OpenVINO C 运行库。每个推理线程独用一个 Engine，首次加载，退出前 close。该验证版遇到模型错误会退出进程，集成到已有主程序前请改成可恢复错误处理。

```cpp
#include "engine.hpp"
static Engine e;
// 初始化一次
e.load();
// 每帧调用。data 是 BGR8 的首地址，stride 是每行字节数
Image im{data, width, height, stride};
int count = e.frame(im); // 彩色旧装甲板，读取 e.model.results[0..count-1]
// 若已有单个紧裁的数字图，则只调用下面的 crop，跳过 e.frame
Result r = e.crop(roiImage, left, top); // 未缩放、未旋转的矩形 ROI
// e.model.spec[r.cls].name 为类别，r.pt[0..r.count-1] 为点
// 退出时
e.close();
```

crop 假设输入确有一个数字或图案，不负责排除背景。灰度图先扩展成三通道并核验效果。若上游旋转、缩放或透视矫正过，调用 e.crop(roiImage) 获取局部点后，用上游变换的逆矩阵还原原图坐标。不得仅加左上角偏移。若复用上游的图像指针，推理完成前不能释放或改写其缓冲区。
