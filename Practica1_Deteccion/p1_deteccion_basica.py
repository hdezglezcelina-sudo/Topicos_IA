from ultralytics import YOLO
model = YOLO('yolov8n.pt')
results = model(['calle.jpg', 'oficina.jpg', 'personas.jpg'])
for r in results:
    for box in r.boxes:
        print (f"Clase: {int(box.cls)} | Conf: {float(box.conf):.2f} | BBox: {box.xyxy.tolist()}")