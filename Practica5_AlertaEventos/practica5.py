import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
camara = cv2.VideoCapture(0)

camara.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    success, img = camara.read()
    results = model.predict(img, classes=[0, 67], conf=0.5, verbose=False) # solamente persona y telefono

    #cajas de personas y telefonos
    personas = []
    telefonos = []

    for r in results:
        for box in r.boxes:
            clase = int(box.cls[0])  # obtener clase

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            if clase == 0:
                personas.append((x1, y1, x2, y2))
            if clase == 67:
                telefonos.append((x1, y1, x2, y2))

            # Dibujar caja
            cv2.rectangle(img,(x1, y1),(x2, y2),(0, 255, 0),2)
            nombre = r.names[clase]

            cv2.putText(img,nombre,(x1, y1 - 10),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0, 255, 0),2)

    alerta = False
    for persona in personas:
        px1, py1, px2, py2 = persona
        for telefono in telefonos:
            tx1, ty1, tx2, ty2 = telefono
            if tx1 < px2 and tx2 > px1 and ty1 < py2 and ty2 > py1: #comprobar interseccion
                alerta = True

    if alerta:
        cv2.rectangle(img,(10, 10),(630, 470),(0, 0, 255),5)
        cv2.putText(img,"ALERTA: Uso de telefono detectado",(30, 50),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0, 0, 255),2)

    cv2.imshow("Practica 5 - Alerta de eventos", img) # mostrar camara

    if cv2.waitKey(1) == ord("q"): #salir
        break

camara.release()
cv2.destroyAllWindows()