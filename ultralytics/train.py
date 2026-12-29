from ultralytics import YOLO

def main():
    model = YOLO("C:/Users/HP/Desktop/YOLOv8/weight/yolov8n.pt")          # 自动下载或指定本地路径

    model.train(
        data="C:/Users/HP/Desktop/YOLOv8/datasets/yumi_person/data.yaml",   # ← 换成你自己的数据集 data.yaml
        epochs=100,
        patience=10,
        imgsz=640,
        batch=16,                        # CPU 上反而建议加大
        workers=0,                       # Windows 下必须为 0，否则多进程会卡死
        device="cpu",
        project="C:/Users/HP/Desktop/YOLOv8/ultralytics_yolov8-main/runs",   # 训练输出的根目录，换成你自己存放结果的路径
        name="cornfield",
        amp=False,
        # 数据增强（训练时实时计算）
        mosaic=0.8,
        mixup=0.1,
        degrees=5.0,
        fliplr=0.5,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        close_mosaic=10,
        # 实用配置
        cache="ram",                     # 8566 张图缓存在内存，CPU 训练提速明显
        plots=True,
        save_period=10,                  # 每 10 轮存一次权重，防断电丢结果
    )

if __name__ == "__main__":
    main()
