from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO(r"..\runs\detect\runs\pond_waste\exp1-2\weights\best.pt")
    metrics = model.val(data=r"..\dataset.yaml", split="test", workers=0)
    print("Test mAP50:", metrics.box.map50)
    print("Test mAP50-95:", metrics.box.map)