import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
camara = cv2.VideoCapture(0)

#pts = np.array([[100, 200], [350, 150], [400, 400], [80, 380]], np.int32)
pts =np.array([[100,150], [150,170], [225, 250],[350, 150], [385, 185], [280, 300], [225,400], [170, 300], [65, 185]]) # Crear poligono de la zona restringida
while True:
    success, img = camara.read()

    # Detectar solamente personas
    results = model.predict(img, classes=[0], conf=0.5, verbose=False)

    persona_dentro = False
    for r in results: # Revisar las personas detectadas

        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy() #obtener coordenadas

            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            # calcular punto inferior central
            cx = int((x1 + x2) / 2)
            cy = int(y2)
            inside = cv2.pointPolygonTest(pts, (cx, cy), False) >= 0  # verificar si essta dentro
            
            if inside:
                color = (0, 0, 255)
                persona_dentro = True
            else:
                color = (0, 255, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2) # Dibujar caja
            cv2.circle(img, (cx, cy), 5, color, -1) # Dibujar punto de apoyo

    if persona_dentro: # Elegir color del poligono
        color_poligono = (0, 0, 255)
    else:
        color_poligono = (0, 255, 0)

    cv2.polylines(img, [pts], True, color_poligono, 3)
    cv2.imshow("Practica 6 - ROI", img)
    if cv2.waitKey(1) == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()
