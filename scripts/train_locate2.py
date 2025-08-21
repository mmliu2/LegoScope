from roboflow import Roboflow
from ultralytics import YOLO
rf = Roboflow(api_key="17jLrqsgdEqy4XItF5kA")
project = rf.workspace("lego-gombf").project("lego-approach-vaeez")
version = project.version(1)
dataset = version.download("yolov8-obb")
model = YOLO("yolov8m-seg.pt")       
results = model.train(data="lego-approach-1/data.yaml", imgsz=480, batch=16, epochs=100, plots=True)      
