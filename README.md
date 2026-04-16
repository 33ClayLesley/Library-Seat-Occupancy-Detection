<div align="center">
<h2>
    基于YOLOv7和SORT的占座检测系统 📚
</h2>

## 🌟 项目描述

通过使用YOLOv7和SORT的模型算法融合，接入真是监控视频文件，来实时检测识别复杂图书馆或者自习室环境中的占座行为。


## 📜 安装

```bash
git clone https://github.com/asumansaree/Library-Seat-Occupancy-Detection
cd Library-Seat-Occupancy-Detection
pip install -r requirements.txt
```

## 🤗 使用

```bash
python detect_and_track.py \
    --weights yolov7.pt \
    --source "test.mp4" \
    --conf-thres 0.4 \
    --classes 0 56 \
    --name "YOLOV7_Library_Seat_Detection" \

  #用这一句就可以看到检测窗口
  #0-人 56-椅子 24-背包 26-手包 63-手提电脑 73-书本 还添加了可能会出现在桌面上的所有学生物品 后续对应COCO数据集
    python detect_and_track.py --weights yolov7.pt --source "test_clip.mp4" --conf-thres 0.10 --img-size 960 --classes 0 56 24 26 39 41 63 64 66 67 73 --name "YOLOV7_Library_Seat_Detection" --view-img

  #添加PyQt界面之后的命令
  python main_gui.py

  #最稳定消融组别打日志命令
  python detect_and_track.py --weights yolov7.pt --source "test_clip.mp4" --name "Run_G5" --view-img --use-spatial-match --use-memory --use-reverse-init --use-anti-interference
```

## 🚀 结果输出

输出的文件将会保存至
```
"/content/Library-Seat-Occupancy-Detection/runs/detect/YOLOV7_Library_Seat_Detection/{video.mp4}"
```

## 🙏 更多
* COCO 2017 dataset: http://cocodataset.org
