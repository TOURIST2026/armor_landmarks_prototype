# RMUC 2027 点阵装甲板

[V4.1 海康相机与 OpenVINO 上车版](V4_Camera_Check/README.md)

```bash
cd V4_Camera_Check
bash run.sh deps
bash run.sh check
bash run.sh usb
bash run.sh preview
```

# 装甲板特征点上车验证

[海康相机、Ubuntu 22.04 安装与测试说明](V3_Camera_Check/README.md)

```bash
cd V3_Camera_Check
bash run.sh deps
bash run.sh check
bash run.sh list
bash run.sh preview
```

当前使用 V8 实拍与合成点阵混合训练的第 16 轮模型。保留局部轮廓精修、时序选解与异常门控。默认前端仍依靠彩色灯条定位，无灯条输入需要上游提供图案裁剪。点阵屏的实物尺寸、轮廓精修和 PnP 尚需实测。可用 VI_REFINE=0 查看网络直接预测。

自检样图用于核对推理结果是否可复现，不衡量标注精度。原有的 main 根目录代码已合入 master 的 V3_Camera_Check 子目录。
