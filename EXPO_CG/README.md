# Control de Objetos 3D por Gestos de Mano

Aplicación de Computación Gráfica en Python que usa la cámara para **crear,
seleccionar, mover, escalar, rotar y eliminar** objetos 3D (cubos y esferas)
mediante gestos de la mano, sin mouse ni teclado para la interacción principal.

**Librerías:** OpenCV · Pillow · PyOpenGL · MediaPipe (detección de manos)

---

## 1. Instalación

### Requisitos previos
- Python 3.9 – 3.12
- Una cámara web funcional
- Conexión a internet (solo la primera vez, para descargar el modelo de IA)

### Pasos

```bash
# 1. Crea un entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate        # En Windows: venv\Scripts\activate

# 2. Instala las dependencias
pip install -r requirements.txt

# 3. Ejecuta el programa
python control_manos_3d.py
```

La **primera vez** que lo ejecutes, el programa descargará automáticamente
el modelo `hand_landmarker.task` (~7 MB) de MediaPipe y lo guardará en
`models/`. Las siguientes ejecuciones serán instantáneas.

Si tu PC no tiene internet en ese momento, descarga manualmente el modelo desde:
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
y colócalo en `models/hand_landmarker.task`.

### Problemas comunes de instalación

| Problema | Solución |
|---|---|
| `ImportError: No module named 'glfw'` | `pip install glfw` |
| Ventana de cámara no abre / cámara ocupada | Cierra otras apps que usen la cámara (Zoom, Teams) |
| GLFW no encuentra OpenGL | Actualiza drivers de tu tarjeta gráfica |
| `mediapipe` falla en Python 3.13+ | Usa Python 3.10–3.12 (mediapipe no soporta 3.13 aún) |

---

## 2. Cómo usarlo — Gestos disponibles

| Gesto | Acción | Cómo hacerlo |
|---|---|---|
| ✋ **Palma abierta** | **Crear** un objeto nuevo | Extiende 3 o más dedos. Aparece donde está el punto entre tu pulgar e índice |
| 🤏 **Pellizco** (pulgar + índice juntos) | **Seleccionar y mover** | Junta la punta del pulgar con la del índice y arrastra la mano |
| 🤏 + separar dedos | **Escalar** (agrandar/achicar) | Mientras seleccionas, abre o cierra la pinza pulgar-índice |
| Distancia pulgar–dedo medio | **Rotar** en el eje Y | Mientras seleccionas, varía la distancia entre el pulgar y el dedo medio |
| ✊ **Puño cerrado** | **Eliminar** el objeto seleccionado | Cierra todos los dedos sobre un objeto ya seleccionado |

### Teclas de apoyo
- **C** — Alterna el tipo de objeto a crear (cubo ↔ esfera)
- **L** — Elimina todos los objetos de la escena
- **Q** o **ESC** — Cierra la aplicación

### Recomendaciones para mejor detección
- Buena iluminación frontal sobre la mano
- Mano dentro del cuadro completo de la cámara
- Movimientos no demasiado rápidos (la detección corre a la velocidad de tu cámara/CPU)
- El programa solo detecta **una mano** a la vez (la más prominente)

---

## 3. Arquitectura del código

```
control_manos_3d.py
 │
 ├── asegurar_modelo()        → descarga el modelo de MediaPipe si falta
 │
 ├── DetectorManos            → MÓDULO 1: OpenCV + MediaPipe
 │     · procesar(frame)      → EstadoMano (landmarks + gesto clasificado)
 │     · _clasificar_gesto()  → reglas geométricas: distancias entre dedos
 │
 ├── Objeto3D (dataclass)     → MÓDULO 2: estado de cada objeto 3D
 ├── GestorObjetos            → lógica de Crear/Seleccionar/Mover/Escalar/
 │                              Rotar/Eliminar según EstadoMano
 │
 ├── Render3D                 → MÓDULO 3: PyOpenGL + GLFW (offscreen FBO)
 │     · renderizar(objetos)  → imagen RGBA con fondo transparente
 │
 ├── CompositorUI             → MÓDULO 4: Pillow
 │     · componer(...)        → fusiona cámara + render 3D + esqueleto de
 │                              mano + panel de ayuda en una sola imagen
 │
 └── main()                   → bucle: captura → detecta → actualiza →
                                 renderiza → compone → muestra (60 FPS aprox.)
```

### Flujo de datos por cada frame

```
1. cap.read()                       → frame BGR (OpenCV)
2. detector.procesar(frame)         → EstadoMano (gesto + landmarks)
3. gestor.actualizar(estado, ...)   → actualiza lista de Objeto3D
4. render3d.renderizar(objetos)     → imagen RGBA (PyOpenGL, fondo alfa=0)
5. compositor.componer(...)         → frame final (Pillow: alpha_composite)
6. cv2.imshow(...)                  → se muestra en pantalla
```

### Detalles técnicos clave

**Clasificación de gestos** (en `DetectorManos._clasificar_gesto`):
se basa en 21 landmarks normalizados [0,1] que entrega MediaPipe.
- *Pellizco*: distancia pulgar–índice < 0.045
- *Puño*: menos de 2 dedos extendidos (comparando Y de la punta vs. el nudillo)
- *Palma*: 3 o más dedos extendidos

**Render 3D offscreen** (en `Render3D`): usa GLFW con `VISIBLE=False` para
crear un contexto OpenGL sin ventana visible, y un Framebuffer Object (FBO)
con textura de color RGBA + renderbuffer de profundidad. Esto permite
obtener una imagen con **canal alfa transparente**, indispensable para
superponer el render 3D sobre el video de la cámara sin tapar el fondo.

**Composición con transparencia** (en `CompositorUI.componer`): Pillow
convierte el frame de cámara a RGBA, y usa `Image.alpha_composite()` dos
veces: primero para fusionar el render 3D, luego para fusionar la capa de
interfaz (esqueleto de mano + texto de estado + panel de ayuda).

---

## 4. Extensiones posibles

- Añadir más formas 3D (pirámide, toroide con `gluTorus` no nativo → usar quadric)
- Soporte de **dos manos** (`num_hands=2`) para escalar con ambas manos como "pinch-to-zoom"
- Exportar la escena 3D final a un archivo `.obj`
- Cambiar el color del objeto seleccionado con un gesto adicional (ej. "OK" con los dedos)
- Grabar la sesión completa a un archivo de video con `cv2.VideoWriter`
