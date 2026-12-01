import cv2
from ultralytics import YOLO

modelo = YOLO("yolov8n.pt")

imagen = cv2.imread("personas.jpg")

#resultados = modelo(imagen, conf=0.10)
#resultados = modelo(imagen, conf=0.35)
#resultados = modelo(imagen, conf=0.10)
#resultados = modelo(imagen, conf=0.90)

resultados = modelo(imagen, conf=0.10, iou=0.20)
#resultados = modelo(imagen, conf=0.10, iou=0.50)
#resultados = modelo(imagen, conf=0.10, iou=0.85)


imagen_resultado = resultados[0].plot()

cv2.imshow("Detecciones", imagen_resultado)
cv2.waitKey(0)
cv2.destroyAllWindows()