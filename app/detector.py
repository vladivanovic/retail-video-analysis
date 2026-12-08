"""YOLO26 wrapper: tracking inference + annotated rendering."""
import numpy as np
from ultralytics import YOLO


class Detector:
    def __init__(self, model_path: str, conf: float, imgsz: int, device: str,
                 classes: str = ""):
        self.model = YOLO(model_path)
        self.names = self.model.names
        self.conf = conf
        self.imgsz = imgsz if imgsz and imgsz > 0 else 640
        self.device = device
        wanted = {c.strip() for c in classes.split(",") if c.strip()}
        self.class_ids = [i for i, n in self.names.items() if n in wanted] or None

    def infer(self, frame: np.ndarray, imgsz: int = None):
        sz = imgsz if imgsz and imgsz > 0 else self.imgsz
        res = self.model.track(
            frame, persist=True, conf=self.conf, iou=0.5, imgsz=sz,
            device=self.device, tracker="bytetrack.yaml", verbose=False,
            classes=self.class_ids,
        )[0]
        boxes = res.boxes
        n = len(boxes)
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * n
        dets = []
        for i in range(n):
            dets.append({
                "id": ids[i],
                "class": self.names[int(boxes.cls[i])],
                "conf": round(float(boxes.conf[i]), 3),
                "xyxy": [round(float(v), 1) for v in boxes.xyxy[i]],
            })
        return dets, res.plot()
