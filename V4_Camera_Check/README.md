# RMUC 2027 点阵装甲板 V4.1

在 Ubuntu 22.04 x86_64 上从仓库根目录运行。请同时保留 V3_Camera_Check，两个版本共用海康相机、单帧队列、位姿跟踪和离线 SDK。无需 Python 推理环境。默认只输出像素点，不连接电控。

```bash
cd V4_Camera_Check
bash run.sh deps
bash run.sh check
bash run.sh usb
bash run.sh list
bash run.sh preview --threads 4
bash run.sh capture --frames 1200
bash run.sh test --threads 4 --frames 3600
```

usb 给当前用户授予相机设备访问权限。脚本优先使用已安装的 MVS，否则使用随仓库提供的 Aravis。指定后端可在命令前加 HIK_BACKEND=mvs 或 HIK_BACKEND=aravis。相机配置方式同 V3。预览按 Esc 退出。check 会测试蓝色 1 号样图、队列回放和合成位姿，合成尺寸只用于自检。

## 帧率

在相同曝光、分辨率、目标数量下分别测 capture 和 test。看最后的 received/s、processed/s、skipped、compute_p95_ms、read_to_result_p95_ms。先关闭预览和 CSV，分别试 --threads 2、4。默认 4 个 CPU 推理线程。队列保留最新帧，processed/s 低于 received/s 会跳帧。读帧到结果的计时不含曝光和相机内部缓存。无目标时无法代表推理负载。

可用 bash run.sh bench 4 /path/to/frames.bgr 1280 720 测纯前端。输入为逐帧紧密排列的 BGR8 原始数据。一次开发机测试使用 i7-14650HX、Windows、OpenVINO 2025.4.1 CPU FP32，38 段视频各取中间 8 帧缩至 1280×720。4 线程 280.1 FPS，P95 4.81 ms，295/304 帧有输出。仅计全图找框、裁剪、网络和筛选，未包含取流、PnP 和显示。该结果不能保证车载帧率。5 米红方仍有漏检和错分。

## 输出和位姿

```bash
bash run.sh test --csv points.csv --frames 1200
```

B/R 分别为蓝/红。1、3、4、7、基地、前哨站分别有 11、10、10、10、12、14 个点。CSV 从 0 编号，前四个黄点依次为左上、左下、右下、右上发光边中心线延长交点，其余绿点为图案点。预览为网络输出经几何筛选后的原始点，没有时序平滑。输出文件须使用新文件名。

启用 PnP 之前需要测量发光边中心线之间的水平和垂直跨度，单位毫米，使用实际相机标定。WIDTH_MM 和 HEIGHT_MM 代表上述实测值。不要使用外壳尺寸或 V3 的 classes.json。

```bash
python3 make_pose.py "$WIDTH_MM" "$HEIGHT_MM"
bash run.sh test --camera /path/to/camera.json --screen --poses poses.csv --csv points2.csv
```

标定格式沿用 V3 的 width、height、K、distortion 和可选 pnp_max_reprojection_rmse_px。make_pose.py 只创建新文件。模型内部点的平面坐标取训练样本相对边框位置中位数，假设各类板的发光边框跨度一致，需用实物核验。坐标原点取边框中心，x 向右，y 向下。位姿沿用 IPPE、多解时序选择与异常门控，--screen 启用单点异常筛除。valid 为 0 的结果不可用。

## 实现差异

使用 V4.1 第 24 轮权重导出的 OpenVINO IR，96×96 单通道，6 类和 64 张热力图。CPU 复用推理请求。热力图峰值附近 5×5 局部 softmax 解码。延用 V4.1 的几何阈值和模板点序。为控制耗时，C++ 用降采样颜色连通域、亮暗像素预筛和稀疏边框采样，每帧最多检查 8 个候选，首次结果弱时尝试色差图。与离线 Python 的逐候选双路推理不完全等价。强反光、暗场、密集目标需复测。
