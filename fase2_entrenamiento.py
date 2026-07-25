"""
PROYECTO FINAL - Fase 2
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# 1. INTEGRACIÓN DEL DATASET GRUPAL
print("=" * 60)
print("FASE 2 - Clasificación de Letras Mayúsculas")
print("=" * 60)

DATASET_DIR = r"C:\Users\ferch\OneDrive\Documentos\My Stuff\Developer\Projects\Python\Vision_Robotica\proyecto_fase2\datasets"   # <-- carpeta con subcarpetas de cada alumno

X_lista = []
y_lista = []

alumnos_cargados = 0

for alumno in sorted(os.listdir(DATASET_DIR)):
    ruta_alumno = os.path.join(DATASET_DIR, alumno)
    if not os.path.isdir(ruta_alumno):
        continue

    ruta_X = os.path.join(ruta_alumno, "X.npy")
    ruta_y = os.path.join(ruta_alumno, "y.npy")

    if not (os.path.exists(ruta_X) and os.path.exists(ruta_y)):
        print(f"  [AVISO] {alumno}: falta X.npy o y.npy, se omite.")
        continue

    X_i = np.load(ruta_X, allow_pickle=True)
    y_i = np.load(ruta_y, allow_pickle=True)

    # Verificación de forma
    if X_i.ndim == 3 and X_i.shape[1:] == (50, 50):
        X_lista.append(X_i)
        y_lista.append(y_i)
        alumnos_cargados += 1
        print(f"  [OK] {alumno}: {X_i.shape[0]} imágenes cargadas.")
    else:
        print(f"  [ERROR] {alumno}: forma inesperada {X_i.shape}, se omite.")

print(f"\nAlumnos integrados: {alumnos_cargados}")

# Concatenar en un solo dataset grupal
X_grupo = np.concatenate(X_lista, axis=0)   # (N, 50, 50)
y_grupo = np.concatenate(y_lista, axis=0)   # (N,)

print(f"Dataset grupal -> X: {X_grupo.shape} | y: {y_grupo.shape}")

# Guardar dataset grupal (opcional, útil para no repetir la carga)
np.save("X_grupo.npy", X_grupo)
np.save("y_grupo.npy", y_grupo)
print("Dataset grupal guardado: X_grupo.npy  y_grupo.npy")

# 2. PREPARACIÓN DE LOS DATOS
print("\n--- Preparación de datos ---")

# 2a. Normalización: píxeles de [0,255] a [0,1]
X_norm = X_grupo.astype("float32") / 255.0

# 2b. Aplanar cada imagen 50×50 → vector de 2500 valores
#     Esto lo 
# ce la capa Flatten dentro del modelo,
#     pero también lo hacemos aquí para ser explícitos.
N = X_norm.shape[0]
X_flat = X_norm.reshape(N, 50 * 50)   # (N, 2500)

# 2c. Codificación de etiquetas con LabelEncoder  (A→0, B→1, …, Z→25)
le = LabelEncoder()
y_encoded = le.fit_transform(y_grupo)          # enteros 0-25
clases = le.classes_                           # ['A','B','C',...,'Z']
num_clases = len(clases)

print(f"Número de imágenes  : {N}")
print(f"Número de clases    : {num_clases}  → {list(clases)}")
print(f"Forma entrada       : {X_flat.shape}")
print(f"Método normalización: dividir entre 255")
print(f"Codificación labels : LabelEncoder (entero) + to_categorical (one-hot)")

# Verificar distribución de clases
unique, counts = np.unique(y_encoded, return_counts=True)
print("\nMuestras por clase:")
for u, c in zip(unique, counts):
    print(f"  {clases[u]}: {c}")

# One-hot para el modelo
y_onehot = to_categorical(y_encoded, num_classes=num_clases)

# 3. DIVISIÓN DEL DATASET  (80% train / 20% test, estratificado)
print("\n--- División del dataset ---")

X_train, X_test, y_train, y_test, yi_train, yi_test = train_test_split(
    X_flat, y_onehot, y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded      # garantiza representación proporcional
)

# Extraer validación del conjunto de entrenamiento (20% del 80% ≈ 16% total)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.20,
    random_state=42,
    stratify=yi_train
)

print(f"Entrenamiento : {X_train.shape[0]} imágenes")
print(f"Validación    : {X_val.shape[0]} imágenes")
print(f"Prueba        : {X_test.shape[0]} imágenes")

# 4. ARQUITECTURA DE LA RED NEURONAL DENSA (MLP)
print("\n--- Construyendo modelo MLP ---")

learning_rate = 0.001

modelo = Sequential([
    # Capa de entrada: 2500 neuronas (imagen 50×50 aplanada)
    Dense(1024, activation='relu', input_shape=(2500,)),
    BatchNormalization(),
    Dropout(0.4),

    # Primera capa oculta
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    # Segunda capa oculta
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    # Tercera capa oculta
    Dense(128, activation='relu'),
    Dropout(0.2),

    # Capa de salida: 26 neuronas, una por letra
    Dense(num_clases, activation='softmax')
])

optimizador = tf.keras.optimizers.Adam(learning_rate=learning_rate)

modelo.compile(
    optimizer=optimizador,
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

modelo.summary()

# 5. ENTRENAMIENTO
print("\n--- Entrenamiento ---")

# Callbacks: detener si no mejora y reducir lr automáticamente
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

historial = modelo.fit(
    X_train, y_train,
    epochs=60,
    batch_size=64,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Guardar el modelo entrenado
modelo.save("modelo_letras.keras")
np.save("clases.npy", clases)   # guardar el orden de clases para la cámara
print("\nModelo guardado: modelo_letras.keras")
print("Clases guardadas: clases.npy")

# 6. EVALUACIÓN DEL MODELO
print("\n--- Evaluación ---")

test_loss, test_accuracy = modelo.evaluate(X_test, y_test, verbose=0)
print(f"Pérdida en prueba   : {test_loss:.4f}")
print(f"Exactitud en prueba : {test_accuracy*100:.2f}%")

# Predicciones
y_pred_prob = modelo.predict(X_test)
y_pred      = np.argmax(y_pred_prob, axis=1)
y_real      = np.argmax(y_test, axis=1)

# Reporte completo por clase
print("\nReporte de clasificación:")
print(classification_report(y_real, y_pred, target_names=clases))

# 7. GRÁFICAS DE ENTRENAMIENTO

# Exactitud
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(historial.history['accuracy'],     label='Entrenamiento')
plt.plot(historial.history['val_accuracy'], label='Validación')
plt.title('Exactitud por época')
plt.xlabel('Época')
plt.ylabel('Exactitud')
plt.legend()
plt.grid(True)

# Pérdida
plt.subplot(1, 2, 2)
plt.plot(historial.history['loss'],     label='Entrenamiento')
plt.plot(historial.history['val_loss'], label='Validación')
plt.title('Pérdida por época')
plt.xlabel('Época')
plt.ylabel('Pérdida')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("grafica_entrenamiento.png", dpi=150)
plt.show()
print("Gráfica guardada: grafica_entrenamiento.png")

# 8. MATRIZ DE CONFUSIÓN
cm = confusion_matrix(y_real, y_pred)

plt.figure(figsize=(16, 14))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=clases,
    yticklabels=clases
)
plt.title('Matriz de Confusión')
plt.xlabel('Predicción')
plt.ylabel('Etiqueta real')
plt.tight_layout()
plt.savefig("matriz_confusion.png", dpi=150)
plt.show()
print("Matriz de confusión guardada: matriz_confusion.png")

# Letras más confundidas
errores_por_clase = cm.sum(axis=1) - cm.diagonal()
print("\nLetras con más errores:")
orden = np.argsort(errores_por_clase)[::-1]
for i in orden[:5]:
    print(f"  {clases[i]}: {errores_por_clase[i]} errores")

# 9. EJEMPLOS VISUALES DE PREDICCIONES
# Predicciones correctas
indices_correctos  = np.where(y_pred == y_real)[0]
indices_incorrectos = np.where(y_pred != y_real)[0]

plt.figure(figsize=(14, 6))
plt.suptitle("Predicciones correctas", fontsize=13)
for k, idx in enumerate(indices_correctos[:10]):
    plt.subplot(2, 5, k + 1)
    img = X_test[idx].reshape(50, 50)
    plt.imshow(img, cmap='gray')
    plt.title(f"Real:{clases[y_real[idx]]}\nPred:{clases[y_pred[idx]]}", fontsize=8, color='green')
    plt.axis('off')
plt.tight_layout()
plt.savefig("predicciones_correctas.png", dpi=150)
plt.show()

# Errores de clasificación
plt.figure(figsize=(14, 6))
plt.suptitle("Errores de clasificación", fontsize=13)
for k, idx in enumerate(indices_incorrectos[:10]):
    plt.subplot(2, 5, k + 1)
    img = X_test[idx].reshape(50, 50)
    plt.imshow(img, cmap='gray')
    plt.title(f"Real:{clases[y_real[idx]]}\nPred:{clases[y_pred[idx]]}", fontsize=8, color='red')
    plt.axis('off')
plt.tight_layout()
plt.savefig("predicciones_erroneas.png", dpi=150)
plt.show()

print("\n✓ Fase 2 (entrenamiento) completada.")
print("  Archivos generados:")
print("  - modelo_letras.keras")
print("  - clases.npy")
print("  - grafica_entrenamiento.png")
print("  - matriz_confusion.png")
print("  - predicciones_correctas.png")
print("  - predicciones_erroneas.png")
