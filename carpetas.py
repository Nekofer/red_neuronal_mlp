import os

for i in range(1, 41):
    nombre = f"alumno{i:02d}"
    os.makedirs(os.path.join("datasets", nombre), exist_ok=True)
    print(f"Carpeta creada: datasets/{nombre}")

print("\n✓ 40 carpetas creadas dentro de 'datasets/'")