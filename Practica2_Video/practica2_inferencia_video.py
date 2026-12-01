import cv2
import time
from ultralytics import YOLO

modelo = YOLO("yolov8n.pt")
video = cv2.VideoCapture("video.mp4")

ancho = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)) #ancho del video en pix
alto = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT)) #altura del video
fps_video = video.get(cv2.CAP_PROP_FPS) #cuadros por segundo

formato = cv2.VideoWriter_fourcc(*"mp4v") #formato para guardar el video
salida = cv2.VideoWriter("output_analisis.mp4", formato, fps_video, (ancho, alto))# video de salida con el mismo tamaño y FPS del video original

while video.isOpened():
    leido, cuadro = video.read()
    if not leido:
        break
    
    start = time.time()
    res = modelo(cuadro, stream=True)
    fps = 1.0 / (time.time() - start)

    personas = 0
    for resultado in res:
        for caja in resultado.boxes:
            clase = int(caja.cls[0])
            if clase == 0:
                personas += 1
        cuadro = resultado.plot()

    cv2.putText(cuadro, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(cuadro, f"Personas: {personas}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Analisis de Video", cuadro)
    salida.write(cuadro)

    if cv2.waitKey(1) == 27:
        break

video.release()
salida.release()
cv2.destroyAllWindows()