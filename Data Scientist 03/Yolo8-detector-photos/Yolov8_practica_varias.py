from ultralytics import YOLO
import cv2

# Cargar modelo
model = YOLO('yolov8n.pt')

# Lista de imágenes a procesar
imagenes = ['Foto_old.jpg', 'Ideal.jpg', 'Chica_rulos.jpg', 'Familia_coche.jpg']

for i, nombre in enumerate(imagenes):
    results = model(nombre)
    img_array = results[0].plot()
    img_ampliada = cv2.resize(img_array, (1200, 720))
    
    # Guardar cada imagen tratada
    cv2.imwrite(f'resultado_{i+1}.jpg', img_ampliada)
    
    # Mostrar en ventana separada
    cv2.imshow(f'Detección {i+1}', img_ampliada)

cv2.waitKey(0)
cv2.destroyAllWindows()
# para ejecutar el script : python Yolov8_practica_varias.py