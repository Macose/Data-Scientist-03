from ultralytics import YOLO
import cv2

# Modelo YOLOv8 preentrenado
model = YOLO('yolov8n.pt')  # Usar yolov8s.pt, yolov8m.pt, etc.

# Ejecutar detección sobre la imagen
results = model('Foto_old.jpg')

# Obtener la imagen tratada como array.
img_array = results[0].plot()  # Dibuja las cajas y etiquetas sobre la imagen

# Ampliar para visualización.
img_ampliada = cv2.resize(img_array, (1200, 720))  # Puede ajustarse este tamaño

# Guardar la imagen en la carpeta actual
cv2.imwrite('resultado.jpg', img_ampliada)

# Mostrar la imagen tratada en una ventana
cv2.imshow('Detección YOLOv8', img_ampliada)
cv2.waitKey(0)
cv2.destroyAllWindows()

# para ejecutar el script : python Yolov8_practica.py