# V3 实车相机验证 · Ubuntu 22.04 x86_64

适用 Intel / AMD 64 位 Linux。已带 V3 权重、迈德威视 SDK 头文件和 x64 动态库、OpenVINO 2025.4.1 运行库及编译配置。无需安装 Python 包、CUDA、另找 SDK 或手填路径。首次缺少 Ubuntu 系统包时需联网，已有编译依赖可直接从 check 开始。ARM 电脑需另配运行库。

## 从这里开始

解压后在有 run.sh 的目录打开终端。不要使用 sudo 启动整个脚本。先关闭其他占用相机的程序。

```bash
uname -m                          # 应显示 x86_64
bash run.sh deps                  # 首次装 Ubuntu 基础依赖
bash run.sh check                 # 编译并跑两项回归测试，预期 100% tests passed
bash run.sh list                  # 连接相机，检查设备数和序号
bash run.sh capture               # 只采集 1200 帧
bash run.sh test                  # 采集并推理 3600 帧
bash run.sh preview               # 有显示器时使用，首次按需安装 OpenCV，Esc 退出
```

- USB 设备若无权限，可执行 `bash run.sh usb` 后重新 list。这一步仅向当前用户临时授予已连接的厂商 ID 为 f622 或 080b 的 USB 设备读写权限，重新插拔后可能需要重做。网口相机请先确认网卡与相机 IP 配置，不执行 usb。
- 多台设备可用 `bash run.sh test --index 1 --frames 600 --csv run01.csv`。换一个新文件名保存下一次结果。CSV 每行一个点，x/y 为相机输出图左上角起算的像素坐标。
- 预览模式画绿色特征点和类别。性能测试关闭预览，保持真实目标入镜。当前定位依赖彩色灯条，黑白机可先测 capture。无灯条点阵屏需接入数字 ROI，详见下文。
- 若报找不到 .so，可执行 `LD_LIBRARY_PATH="$PWD/build-runtime/openvino/libs:$PWD/vendor/mindvision/lib/x64" ldd build-kit-OFF/v3_camera` 检查缺库。脚本不覆盖系统 SDK，不改持久触发参数。上车前应核验实际输出方向、色彩、曝光和设备帧率。
- 本地已经核验模型输出和归档完整性。没有在目标 Ubuntu 和真实相机上完成联调。本项目只做视觉验证，不连接电控。

## 第三方文件

- [迈德威视 Linux SDK 2.1.0.49](https://www.mindvision.com.cn/wp-content/uploads/2026/02/linuxSDK_V2.1.0.49202602041120.tar.gz) 中的 include 与 lib/x64/libMVSDK.so。原始压缩包 SHA256 为 246d374dc7f91a8fa7120ceced020680a2b249bbfcf2d974d4e0ed0c04cc6313。未执行厂商系统安装脚本。
- [OpenVINO 2025.4.1](https://pypi.org/project/openvino/2025.4.1/#files) 的 cp310 manylinux2014_x86_64 wheel 原样保存成 zip，仅使用 C/C++ 运行文件。许可文件在包内 dist-info/licenses。vendor/SHA256SUMS 验证随包文件。第三方文件保留各自许可，公开分发前请核查。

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
