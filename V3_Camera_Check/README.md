# V3 上车验证 · 海康机器人 MV-CS016-10UC

Ubuntu 22.04 x86_64，USB ID 2bdf:0001。相机需要独占，请先关闭 MVS Viewer、车队采集进程等占用相机的程序。使用 V8 + Synthetic 第 16 轮 OpenVINO FP32 权重，裁剪参数不变，默认走彩色灯条定位。

## 图案点 PnP 上车验证

灯条只参与现有定位与裁剪。评估、位姿求解和时序选解均不使用灯条投影。模型输入规格保持原样。以下命令在项目根目录运行，首次更新需要安装 OpenCV 开发包。

```bash
bash run.sh deps
bash run.sh check
bash run.sh list
bash run.sh preview
```

最后一行只看二维点，Esc 退出。check 包含模型、队列和 v3_pose 合成测试。合成测试覆盖错误分支、突变拒绝、连续三次确认重置、图案位姿求解和单点剔除。它不验证真实标定和实时性能。

开启 PnP 前请将海康相机当前镜头、分辨率和 ROI 对应的实际标定保存为 camera.json。文件用 UTF-8 无 BOM 的 JSON。width、height 是图像宽高，K 是三行三列嵌套数组，第一行 [fx,0,cx]，第二行 [0,fy,cy]，第三行 [0,0,1]。distortion 为 OpenCV 针孔模型的一维数组，常见顺序为 [k1,k2,p1,p2,k3]。可选 pnp_max_reprojection_rmse_px 默认为 5。tests/synthetic.json 仅示范结构，其参数禁止用于相机。分辨率不匹配会停止，ROI 偏移需自行核对。

```bash
bash run.sh preview --camera camera.json
bash run.sh test --camera camera.json --poses c.csv
bash run.sh test --camera camera.json --screen --poses d.csv
```

- C 默认启用时序 IPPE 选解与异常门控。D 加 --screen，结合热力图、局部轮廓和几何偏差最多剔除一个点。两种模式均使用相机取帧时的主机单调时钟。两次现场采集场景会变化，严格对照要用同一段输入。
- --poses 每次使用新文件名。每个检测一行，无检测的帧无行。valid=0 表示无有效位姿，位姿列留空。excluded_1based 从 1 开始，0 表示未剔除。R 按行排列，平移为相机坐标系下的毫米值，Z 是光轴深度。模板采用 models/classes.json 中的名义图案点，实际物理尺寸需要核实。
- init 是新轨迹首解。rotation_gate、position_gate、no_solution 均不输出位姿。连续三帧相互一致的替代解可触发 reinit。重新捕获和重置时仍可能跳变，需要单独核查。该版本仅显示和记录，不发送电控指令。
- 评估优先看有效率、同轨迹跳变率、恢复跳变和 processed/s。拟合残差不代表绝对精度。实车阈值有待验证。

## 八类局部轮廓精修

默认开启。数字分类、特征点顺序及网络输入不变。网络输出后，在数字左右裁剪边界内取样，允许上下留出图像背景。先检查点位布局，再按局部匹配可信度和布局偏差融合。模板已编入程序，不需要额外的 OpenCV 模块。预览及后续输出使用精修坐标。设置环境变量 VI_REFINE=0 可切回原始坐标。此开关不改变前端定位。

在项目目录执行以下命令即可检查并预览。最后一行用于关闭精修对照，先退出前一个预览窗口。

```bash
bash run.sh check
bash run.sh preview
VI_REFINE=0 bash run.sh preview
```

## 快速运行

在 V3_Camera_Check 目录下逐条执行。无需对整个脚本使用 sudo。

```bash
bash run.sh deps
bash run.sh usb
bash run.sh list
bash run.sh check
bash run.sh capture
bash run.sh preview
bash run.sh test
```

- deps 安装缺少的 Ubuntu 系统包，首次可能需联网。usb 只为当前用户临时授权 2bdf:0001，重新插拔后需再运行。检查 speed，若为 480 Mb/s 请检查 USB 3 线缆和端口。
- list 要列出实际相机。check 仅验证编译、模型与模拟队列。capture 只采集 1200 帧，包含转色。preview 首次可能安装 OpenCV，显示类别与绿色点，Esc 退出。test 默认无窗口处理 3600 帧。
- 多个设备请核对序号，用 bash run.sh test --index 0 --frames 600 --csv run01.csv 记录原图关键点。每次换新文件名。坐标为当前相机输出图左上角起算的像素，硬件 ROI 需要另加偏移。
- 当 /opt/MVS/include/MvCameraControl.h 和 /opt/MVS/lib/64/libMvCameraControl.so 存在时优先使用海康 MVS。也可指定 MVS_ROOT。使用 [海康官方下载中心](https://www.hikrobotics.com/en/machinevision/service/download/?module=0) 的 Linux x86_64 包。厂商 MVS 不在压缩包中。
- 没安装 MVS 时使用随包的 Ubuntu 22.04 [Aravis 0.8.20 USB3 Vision](https://packages.ubuntu.com/jammy/libaravis-0.8-0)，在本地解包，不覆盖系统 SDK。支持 Bayer 8 位、BGR8、RGB8 和 Mono8，黑白模式仅能测试采集。优先选 BayerRG8，关闭额外块数据。相机使用自由运行模式，程序不写入持久配置。若通用驱动不兼容，请安装 MVS 后重试。切换用 HIK_BACKEND=mvs bash run.sh list 或 HIK_BACKEND=aravis bash run.sh list，后续命令使用相同前缀。
- OpenVINO 2025.4.1 x64 的 wheel 以 zip 保存。第三方许可见包内 licenses 和 Aravis 包的 usr/share/doc。Ubuntu 包来自 https://archive.ubuntu.com/ubuntu/pool/universe/a/aravis/ ，vendor/SHA256SUMS 可校验。未经 NUC 实机联调。

## 如何判断是否够快

- 先跑只采图，确认目标分辨率下能持续供帧。再让真实目标持续入镜，分别测试静止、移动、远近和多目标。最后打开预览看图。持续运行几分钟复查温度和降频。
- received/s 是应用拿到并转换的帧率，processed/s 是消费帧率。只采图模式不跑网络。推理模式下没找到灯条时也会计入处理帧，因此必须同时看 frames_with_target 和 targets。两者分别是检出目标的帧数和累计目标数，均不能替代准确率。
- 只保留最新一帧，skipped 记录尚未处理就被替换的帧，pending 是结束时还在队列中的帧，read_errors 记录取图错误。相机内部丢帧或缓存需要用驱动工具另查。
- compute_p95_ms 是定位、裁剪、分类和关键点的总处理时间第 95 百分位。read_to_result_p95_ms 从 SDK 返回原始帧开始，包含像素转换、队列等待与处理，未包含曝光、传输及 SDK 之前的排队。两项都不含本帧画图及写盘，吞吐量会反映这些开销。
- 120 帧/秒对应平均每 8.33 ms 一帧。先看有目标时 processed/s 能否持续达到 120，再看 P95 与跳帧。帧间隔不等同于曝光到结果的延迟。评估分类与点位精度需要保留独立实拍样例和人工核验，prob 仅是分类分数。
- 启用 PnP 时需核对分辨率、ROI、相机标定和实物模板尺寸。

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
