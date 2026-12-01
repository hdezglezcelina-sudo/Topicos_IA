import xml.etree.ElementTree as ET
import cv2
import os

#funcion valores del XML a lo de yolo
def voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h):
    xc = (xmin + xmax) / (2.0 * img_w)
    yc = (ymin + ymax) / (2.0 * img_h)
    w = (xmax - xmin) / float(img_w)
    h = (ymax - ymin) / float(img_h)
    return xc, yc, w, h

#funcion inversa de convertir yolo a voc
def yolo_to_voc(xc, yc, w, h, img_w, img_h):
    ancho = w * img_w
    alto = h * img_h
    centro_x = xc * img_w
    centro_y = yc * img_h

    xmin = int(centro_x - ancho / 2)
    ymin = int(centro_y - alto / 2)
    xmax = int(centro_x + ancho / 2)
    ymax = int(centro_y + alto / 2)

    return xmin, ymin, xmax, ymax

def convertir_xml_a_yolo(archivo_xml, archivo_txt):
    arbol = ET.parse(archivo_xml)
    raiz = arbol.getroot()

    tamano = raiz.find("size")
    img_w = int(tamano.find("width").text)
    img_h = int(tamano.find("height").text)

    clases = {"libreta": 0}

    with open(archivo_txt, "w") as archivo:
        for objeto in raiz.findall("object"):
            nombre = objeto.find("name").text

            if nombre not in clases:
                continue

            caja = objeto.find("bndbox")

            xmin = int(caja.find("xmin").text)
            ymin = int(caja.find("ymin").text)
            xmax = int(caja.find("xmax").text)
            ymax = int(caja.find("ymax").text)
            xc, yc, w, h = voc_to_yolo(xmin, ymin, xmax, ymax, img_w, img_h)
            clase = clases[nombre]

            archivo.write(f"{clase} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    print("Conversión terminada.")
    print("Archivo generado:", archivo_txt)

def validar_y_redibujar(imagen, archivo_txt, resultado):
    img = cv2.imread(imagen)

    if img is None:
        print("No se pudo abrir la imagen.")
        return

    img_h, img_w = img.shape[:2]

    with open(archivo_txt, "r") as archivo:
        for linea in archivo:
            datos = linea.strip().split()

            if len(datos) != 5:
                continue

            clase = int(datos[0])
            xc = float(datos[1])
            yc = float(datos[2])
            w = float(datos[3])
            h = float(datos[4])

            xmin, ymin, xmax, ymax = yolo_to_voc(xc, yc, w, h, img_w, img_h)
            cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(img, "libreta", (xmin, ymin - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imwrite(resultado, img)

    print("Validación terminada.")
    print("Imagen guardada:", resultado)


if __name__ == "__main__":
    print(" PRÁCTICA 8 ")
    print()
    archivo_xml = "xml/foto01.xml"
    archivo_txt = "resultados/foto01.txt"

    print("CONVERSIÓN VOC A YOLO ")
    convertir_xml_a_yolo(archivo_xml, archivo_txt)
    print()

    imagen = "imagenes/foto01.jpeg"
    resultado = "resultados/foto01_validada.jpg"

    print("VALIDACIÓN ")
    validar_y_redibujar(imagen, archivo_txt, resultado)