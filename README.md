<div align="center">

# 📚 基于 YOLOv7 和 SORT 的图书馆智能占座检测系统
**Library Seat Occupancy Detection System based on YOLOv7 & SORT**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![YOLOv7](https://img.shields.io/badge/Model-YOLOv7-orange.svg)](https://github.com/WongKinYiu/yolov7)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)


## 🌟 项目简介

本项目是一款针对高校图书馆“人走留物”占座现象开发的智能监控系统。

系统不仅实现了基础的目标检测与追踪，更核心的创新在于自主研发的**多维复合逻辑状态机**。通过时序防抖、空间反向建座以及路人干扰过滤等算法，系统能够有效解决传统视觉方案中常见的“状态闪烁”和“路人误报”问题。本项目提供了从算法底层逻辑、审计日志到可视化交互中控台（GUI）的完整工程实现。

---

## ✨ 核心亮点

* **双引擎驱动**：采用 **YOLOv7** 作为视觉感知前锋，配合 **SORT** 算法实现多目标实时追踪，确保 ID 分配稳定。
* **复合逻辑状态机**：
    * **3秒防抖缓冲**：过滤人员低头、短暂遮挡导致的视觉漏检。
    * **物品反向建座**：精准识别书包、水杯等遗留物，自动关联空闲座位并触发违规倒计时。
    * **防劫持过滤**：通过空间边界约束，彻底屏蔽过道行人轨迹对固定座位的干扰。
* **可视化中控台**：基于 **PyQt5** 开发，支持实时视频流渲染、消融实验模块一键开关及参数动态调节。
* **审计日志系统**：自动生成 `sys_audit_xxx.txt` 日志，记录每一条状态跃迁与拦截事件，支持行为溯源。

---

## 🛠️ 环境配置

项目建议运行环境为 **Windows 10/11**，配备 **Python 3.8+**。

```bash
# 1. 克隆本项目
git clone [https://github.com/asumansaree/Library-Seat-Occupancy-Detection.git](https://github.com/asumansaree/Library-Seat-Occupancy-Detection.git)
cd Library-Seat-Occupancy-Detection

# 2. 安装依赖库
pip install -r requirements.txt

## 🤗 使用

​```bash
python detect_and_track.py \
    --weights yolov7.pt \
    --source "test.mp4" \
    --conf-thres 0.4 \
    --classes 0 56 \
    --name "YOLOV7_Library_Seat_Detection" \

  #用这一句就可以看到检测窗口
  #0-人 56-椅子 24-背包 26-手包 63-手提电脑 73-书本 还添加了可能会出现在桌面上的所有学生物品 后续对应COCO数据集
    python detect_and_track.py --weights yolov7.pt --source "test_clip.mp4" --conf-thres 0.10 --img-size 960 --classes 0 56 24 26 39 41 63 64 66 67 73 --name "YOLOV7_Library_Seat_Detection" --view-img

  #启用可视化GUI界面
  python main_gui.py

  #消融实验-最佳稳健组别
  python detect_and_track.py --weights yolov7.pt --source "test_clip.mp4" --name "Run_G5" --view-img --use-spatial-match --use-memory --use-reverse-init --use-anti-interference
```

## 🚀 结果输出

输出的文件将会保存至
```
"/content/Library-Seat-Occupancy-Detection/runs/detect/YOLOV7_Library_Seat_Detection/{video.mp4}"
```
* ### 检测视频/图片
```
"runs/detect/{project_name}/"
```
* ### 系统审计日志
```
"logs/sys_audit_{YYYYMMDD_HHMMSS}.txt"
```

## 🙏 更多
* COCO 2017 dataset: http://cocodataset.org

* 感谢 YOLOv7 提供的强大目标检测基座。

* 感谢 COCO Dataset 提供的公开数据集支持。

* 本项目为本科毕业设计成果，旨在探索机器视觉在智慧校园管理中的落地应用。
