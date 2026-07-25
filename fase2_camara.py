"""
PROYECTO FINAL - Fase 2

Archivos necesarios:
    - modelo_letras.keras
    - clases.npy
"""

import cv2
import numpy as np
import tensorflow as tf

# CONFIGURACIÓN
MODELO_PATH = r"C:\Users\ferch\OneDrive\Documentos\My Stuff\Developer\Projects\Python\Vision_Robotica\modelo_letras.keras"  # <-- ruta al modelo generado en Google Colab
CLASES_PATH = r"C:\Users\ferch\OneDrive\Documentos\My Stuff\Developer\Projects\Python\Vision_Robotica\clases.npy"

ROI_X, ROI_Y = 50, 100  
ROI_SIZE     = 250      

# CARGAR MODELO Y CLASES
print("Cargando modelo...")
modelo = tf.keras.models.load_model(MODELO_PATH)
clases = np.load(CLASES_PATH, allow_pickle=True)
print(f"Modelo cargado. Clases: {list(clases)}")

# FUNCIONES
def preprocesar(roi_bgr):
    gris    = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    gris    = cv2.GaussianBlur(gris, (5, 5), 0)
    binaria = cv2.adaptiveThreshold(
        gris, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=11, C=5
    )
    kernel  = np.ones((3, 3), np.uint8)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel)
    img_50  = cv2.resize(binaria, (50, 50), interpolation=cv2.INTER_AREA)
    return img_50


def predecir(img_50):
    img_flat = img_50.astype("float32") / 255.0
    img_flat = img_flat.reshape(1, 2500)
    probs    = modelo.predict(img_flat, verbose=0)[0]
    idx      = np.argmax(probs)
    return clases[idx], probs[idx], probs


# BUCLE PRINCIPAL
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: No se pudo abrir la cámara.")
    exit()

print("\n[CÁMARA ACTIVA - predicción continua]")
print("  'q' → salir\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]

    # ---- Extraer ROI ----
    x1 = ROI_X
    y1 = ROI_Y
    x2 = min(ROI_X + ROI_SIZE, w - 1)
    y2 = min(ROI_Y + ROI_SIZE, h - 1)
    roi = frame[y1:y2, x1:x2].copy()

    # ---- Preprocesar y predecir en cada frame ----
    img_prepro              = preprocesar(roi)
    letra_pred, confianza, probs = predecir(img_prepro)

    top_idx = np.argsort(probs)[::-1][:3]
    top3    = [(clases[i], probs[i]) for i in top_idx]

    # ---- Dibujar recuadro ROI ----
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, "Coloca la letra aqui", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # ---- Panel de resultado ----
    panel_x = x2 + 20
    if panel_x + 200 < w:
        cv2.putText(frame, letra_pred, (panel_x, y1 + 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 5.0, (0, 200, 255), 8)
        cv2.putText(frame, f"Confianza: {confianza*100:.1f}%",
                    (panel_x, y1 + 170),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        for k, (lk, pk) in enumerate(top3):
            cv2.putText(frame, f"{k+1}. {lk}  {pk*100:.1f}%",
                        (panel_x, y1 + 205 + k * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    # ---- Imagen preprocesada en miniatura (esquina inferior izquierda) ----
    prev     = cv2.resize(img_prepro, (150, 150), interpolation=cv2.INTER_NEAREST)
    prev_bgr = cv2.cvtColor(prev, cv2.COLOR_GRAY2BGR)
    frame[h - 170:h - 20, 10:160] = prev_bgr
    cv2.rectangle(frame, (10, h - 170), (160, h - 20), (100, 100, 255), 2)
    cv2.putText(frame, "Preprocesada", (10, h - 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 255), 1)

    # ---- Instrucción salir ----
    cv2.putText(frame, "q: salir", (10, h - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    cv2.imshow("Clasificador de Letras Mayusculas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Cámara cerrada.")