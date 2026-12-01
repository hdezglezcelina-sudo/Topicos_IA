import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
camara = cv2.VideoCapture(0)

# resolucion de la camara
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    success, img = camara.read()
    results = model.predict(img, conf=0.5, verbose=False) # se usa predict con un 0.5 conf
    imagen = results[0].plot()

    cv2.imshow("Deteccion en tiempo real , Presiona S para guardar, Q para salir", imagen)
    tecla = cv2.waitKey(1)

    if tecla == ord('s'): # guardar recorte
        if len(results[0].boxes) > 0:
            caja = results[0].boxes.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, caja)
            recorte = img[y1:y2, x1:x2]

            cv2.imwrite("objeto_recortado.jpg", recorte)
            print("Recorte guardado como objeto_recortado.jpg") # se guarda la img como jpg
        else:
            print("No se detecto ningun objeto.") # no hay objetos en el recorte
    if tecla == ord("q"): # tecla para salir
        break

camara.release()
cv2.destroyAllWindows()