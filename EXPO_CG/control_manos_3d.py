"""
=============================================================================
  CONTROL DE OBJETOS 3D POR GESTOS DE MANO
  Librerías: OpenCV · Pillow · PyOpenGL · MediaPipe
=============================================================================
  Permite, usando solo la cámara y la mano:

    ✋  Mano abierta (palma) ........... CREAR un nuevo objeto 3D
    🤏  Pellizco (pulgar + índice) ..... SELECCIONAR / MOVER el objeto
    ✊  Puño cerrado .................... ELIMINAR el objeto seleccionado
    🤏 + separar dedos ................. ESCALAR (zoom in/out) el objeto
    Distancia pulgar-medio ............. ROTAR el objeto en Y
    Tecla [C] .......................... cambiar tipo (cubo ↔ esfera)
    Tecla [Q] / ESC ..................... salir

  Pipeline:
    Cámara (OpenCV) → Detección de mano (MediaPipe) → Lógica de gestos
        → Estado de objetos 3D → Render offscreen (PyOpenGL)
        → Composición de capas (Pillow) → Frame final (OpenCV imshow)
=============================================================================
"""

import os
import sys
import time
import math
import uuid
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import cv2

from PIL import Image, ImageDraw, ImageFont

from OpenGL.GL import *
from OpenGL.GLU import *

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks import python as mp_python

# ────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")

CAM_W, CAM_H = 960, 540          # resolución de captura/ventana
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def asegurar_modelo():
    """Descarga el modelo HandLandmarker de MediaPipe si no existe."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 1_000_000:
        return
    print(f"[setup] Descargando modelo de detección de manos...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[setup] Modelo guardado en: {MODEL_PATH}")
    except Exception as e:
        print(f"[ERROR] No se pudo descargar el modelo: {e}")
        print(f"        Descárgalo manualmente desde:\n        {MODEL_URL}")
        print(f"        y colócalo en: {MODEL_PATH}")
        sys.exit(1)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MÓDULO 1 · DETECCIÓN DE MANO — MediaPipe + OpenCV                     ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# Índices de landmarks relevantes (21 puntos por mano, estándar MediaPipe)
WRIST           = 0
THUMB_TIP       = 4
INDEX_TIP       = 8
INDEX_MCP       = 5
MIDDLE_TIP      = 12
MIDDLE_MCP      = 9
RING_TIP        = 16
PINKY_TIP       = 20


@dataclass
class EstadoMano:
    """Información derivada de los landmarks de una mano en un frame."""
    detectada: bool = False
    puntos: Optional[np.ndarray] = None      # (21, 2) en píxeles
    gesto: str = "ninguno"                   # palma | pellizco | puno | ninguno
    pos_pellizco: Optional[tuple] = None      # punto medio pulgar-índice (px)
    dist_pellizco: float = 0.0                # distancia pulgar-índice (normalizada)
    dist_pulgar_medio: float = 0.0            # usada para rotación


class DetectorManos:
    """
    Envuelve mediapipe.tasks.vision.HandLandmarker para devolver, por frame,
    un EstadoMano con el gesto clasificado mediante reglas geométricas
    simples sobre las distancias entre dedos.
    """

    def __init__(self):
        base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._t0 = time.time()

    def _clasificar_gesto(self, pts_norm: np.ndarray) -> tuple[str, float, float]:
        """
        pts_norm: (21,2) coordenadas normalizadas [0,1].
        Devuelve (gesto, dist_pellizco, dist_pulgar_medio).
        """
        def d(a, b):
            return float(np.linalg.norm(pts_norm[a] - pts_norm[b]))

        dist_pellizco     = d(THUMB_TIP, INDEX_TIP)
        dist_pulgar_medio = d(THUMB_TIP, MIDDLE_TIP)

        # ¿Dedos extendidos? comparar la punta vs su nudillo (MCP) en Y
        dedos_extendidos = 0
        pares = [(8, 5), (12, 9), (16, 13), (20, 17)]
        for tip, mcp in pares:
            if pts_norm[tip][1] < pts_norm[mcp][1] - 0.02:
                dedos_extendidos += 1

        if dist_pellizco < 0.045:
            gesto = "pellizco"
        elif dedos_extendidos <= 1:
            gesto = "puno"
        elif dedos_extendidos >= 3:
            gesto = "palma"
        else:
            gesto = "ninguno"

        return gesto, dist_pellizco, dist_pulgar_medio

    def procesar(self, frame_bgr: np.ndarray) -> EstadoMano:
        h, w = frame_bgr.shape[:2]
        rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_ms = int((time.time() - self._t0) * 1000)
        resultado = self.landmarker.detect_for_video(mp_img, ts_ms)

        estado = EstadoMano()
        if not resultado.hand_landmarks:
            return estado

        lm = resultado.hand_landmarks[0]
        pts_norm = np.array([[p.x, p.y] for p in lm], dtype=np.float32)
        pts_px   = (pts_norm * np.array([w, h])).astype(np.int32)

        gesto, d_pellizco, d_pm = self._clasificar_gesto(pts_norm)

        estado.detectada   = True
        estado.puntos       = pts_px
        estado.gesto         = gesto
        estado.dist_pellizco = d_pellizco
        estado.dist_pulgar_medio = d_pm
        estado.pos_pellizco  = tuple(
            ((pts_px[THUMB_TIP] + pts_px[INDEX_TIP]) / 2).astype(int)
        )
        return estado

    def cerrar(self):
        self.landmarker.close()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MÓDULO 2 · MODELO DE DATOS DE OBJETOS 3D                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝

@dataclass
class Objeto3D:
    """Un objeto 3D controlable: cubo o esfera, con transformación propia."""
    id: str
    tipo: str = "cubo"            # "cubo" | "esfera"
    x: float = 0.0                # posición en espacio de pantalla normalizado [-1,1]
    y: float = 0.0
    z: float = -4.0
    escala: float = 0.5
    rot_y: float = 0.0
    color: tuple = (0.3, 0.7, 1.0)
    seleccionado: bool = False


class GestorObjetos:
    """
    Mantiene la lista de objetos 3D y aplica las reglas de creación,
    selección, movimiento, escalado, rotación y eliminación según el
    EstadoMano recibido en cada frame.
    """

    MAX_OBJETOS = 6
    COLORES = [
        (0.30, 0.70, 1.00), (1.00, 0.45, 0.45), (0.45, 1.00, 0.55),
        (1.00, 0.85, 0.30), (0.75, 0.45, 1.00), (0.30, 1.00, 0.95),
    ]

    def __init__(self):
        self.objetos: list[Objeto3D] = []
        self.tipo_actual = "cubo"
        self._gesto_previo = "ninguno"
        self._cooldown_crear = 0.0
        self._cooldown_eliminar = 0.0
        self._seleccionado: Optional[Objeto3D] = None

    # ── conversión de coordenadas de pantalla → espacio 3D ───────────────────

    @staticmethod
    def _px_a_mundo(px: tuple, w: int, h: int) -> tuple:
        """Convierte un punto en píxeles a coordenadas normalizadas [-1,1]."""
        nx = (px[0] / w) * 2 - 1
        ny = -((px[1] / h) * 2 - 1)
        return nx, ny

    def _buscar_cercano(self, x: float, y: float, radio=0.35) -> Optional[Objeto3D]:
        mejor, mejor_d = None, radio
        for obj in self.objetos:
            d = math.hypot(obj.x - x, obj.y - y)
            if d < mejor_d:
                mejor, mejor_d = obj, d
        return mejor

    # ── actualización principal (se llama una vez por frame) ─────────────────

    def actualizar(self, estado: EstadoMano, w: int, h: int, dt: float):
        for obj in self.objetos:
            obj.seleccionado = False

        if not estado.detectada:
            self._gesto_previo = "ninguno"
            return

        gesto = estado.gesto
        px, py = estado.pos_pellizco if estado.pos_pellizco else (
            tuple(estado.puntos[INDEX_TIP]))
        mx, my = self._px_a_mundo((px, py), w, h)

        # ── CREAR: transición a "palma" con cooldown ──────────────────────
        self._cooldown_crear = max(0.0, self._cooldown_crear - dt)
        if (gesto == "palma" and self._gesto_previo != "palma"
                and self._cooldown_crear <= 0
                and len(self.objetos) < self.MAX_OBJETOS):
            nuevo = Objeto3D(
                id=str(uuid.uuid4())[:8],
                tipo=self.tipo_actual,
                x=mx, y=my, z=-4.0,
                escala=0.45,
                color=self.COLORES[len(self.objetos) % len(self.COLORES)],
            )
            self.objetos.append(nuevo)
            self._seleccionado = nuevo
            self._cooldown_crear = 0.8

        # ── SELECCIONAR + MOVER: gesto "pellizco" ─────────────────────────
        if gesto == "pellizco":
            if self._seleccionado is None or self._gesto_previo != "pellizco":
                self._seleccionado = self._buscar_cercano(mx, my)
            if self._seleccionado is not None:
                self._seleccionado.x = mx
                self._seleccionado.y = my
                self._seleccionado.seleccionado = True
                # Escalar según apertura pulgar-índice (0.03–0.25 → 0.25–1.2)
                d = np.clip(estado.dist_pellizco, 0.03, 0.25)
                self._seleccionado.escala = float(
                    np.interp(d, [0.03, 0.25], [0.25, 1.2]))
                # Rotar según distancia pulgar-medio
                dpm = np.clip(estado.dist_pulgar_medio, 0.05, 0.35)
                self._seleccionado.rot_y = float(
                    np.interp(dpm, [0.05, 0.35], [0, 360]))
        else:
            if self._seleccionado is not None:
                self._seleccionado.seleccionado = False

        # ── ELIMINAR: transición a "puño" sobre el objeto seleccionado ────
        self._cooldown_eliminar = max(0.0, self._cooldown_eliminar - dt)
        if (gesto == "puno" and self._gesto_previo != "puno"
                and self._cooldown_eliminar <= 0
                and self._seleccionado is not None):
            self.objetos.remove(self._seleccionado)
            self._seleccionado = None
            self._cooldown_eliminar = 0.8

        self._gesto_previo = gesto

    def cambiar_tipo(self):
        self.tipo_actual = "esfera" if self.tipo_actual == "cubo" else "cubo"

    def limpiar_todo(self):
        self.objetos.clear()
        self._seleccionado = None


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MÓDULO 3 · RENDER 3D OFFSCREEN — PyOpenGL                             ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class Render3D:
    """
    Mantiene un framebuffer offscreen (FBO) donde se dibujan todos los
    Objeto3D activos. Devuelve una imagen RGBA donde el fondo es
    transparente, lista para componerse sobre el frame de la cámara.
    """

    def __init__(self, ancho: int, alto: int):
        self.w, self.h = ancho, alto
        self._init_glfw()
        self._init_fbo()
        self._configurar_estado_gl()
        self._esfera_quad = gluNewQuadric()

    # ── inicialización de contexto con GLFW (ventana oculta) ────────────────

    def _init_glfw(self):
        import glfw
        if not glfw.init():
            raise RuntimeError("No se pudo inicializar GLFW")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
        self._window = glfw.create_window(self.w, self.h, "offscreen", None, None)
        if not self._window:
            glfw.terminate()
            raise RuntimeError("No se pudo crear contexto OpenGL offscreen")
        glfw.make_context_current(self._window)
        self._glfw = glfw

    def _init_fbo(self):
        self.fbo = glGenFramebuffers(1)
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)

        self.tex_color = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.tex_color)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, self.w, self.h, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, None)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, self.tex_color, 0)

        self.rbo_depth = glGenRenderbuffers(1)
        glBindRenderbuffer(GL_RENDERBUFFER, self.rbo_depth)
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT,
                              self.w, self.h)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT,
                                  GL_RENDERBUFFER, self.rbo_depth)

        if glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Framebuffer incompleto")
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    def _configurar_estado_gl(self):
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)
        glShadeModel(GL_SMOOTH)
        glLightfv(GL_LIGHT0, GL_POSITION, [1.0, 2.0, 3.0, 0.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT,  [0.25, 0.25, 0.3, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE,  [0.9, 0.9, 0.9, 1.0])
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(50.0, self.w / self.h, 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)

    # ── dibujo de primitivas ──────────────────────────────────────────────

    def _dibujar_cubo(self, escala: float):
        s = escala
        glBegin(GL_QUADS)
        caras = [
            ((0,0,1),  [(-s,-s,s),(s,-s,s),(s,s,s),(-s,s,s)]),
            ((0,0,-1), [(s,-s,-s),(-s,-s,-s),(-s,s,-s),(s,s,-s)]),
            ((-1,0,0), [(-s,-s,-s),(-s,-s,s),(-s,s,s),(-s,s,-s)]),
            ((1,0,0),  [(s,-s,s),(s,-s,-s),(s,s,-s),(s,s,s)]),
            ((0,1,0),  [(-s,s,s),(s,s,s),(s,s,-s),(-s,s,-s)]),
            ((0,-1,0), [(-s,-s,-s),(s,-s,-s),(s,-s,s),(-s,-s,s)]),
        ]
        for normal, verts in caras:
            glNormal3fv(normal)
            for v in verts:
                glVertex3fv(v)
        glEnd()

    def _dibujar_esfera(self, escala: float):
        gluSphere(self._esfera_quad, escala, 24, 24)

    # ── render principal ──────────────────────────────────────────────────

    def renderizar(self, objetos: list[Objeto3D]) -> np.ndarray:
        """Devuelve un array RGBA (h,w,4) con fondo transparente."""
        glBindFramebuffer(GL_FRAMEBUFFER, self.fbo)
        glViewport(0, 0, self.w, self.h)
        glClearColor(0, 0, 0, 0)           # fondo transparente
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glMatrixMode(GL_MODELVIEW)
        for obj in objetos:
            glLoadIdentity()
            gluLookAt(0,0,0,  0,0,-1,  0,1,0)
            glTranslatef(obj.x * 3.0, obj.y * 2.0, obj.z)
            glRotatef(obj.rot_y, 0, 1, 0)

            r, g, b = obj.color
            if obj.seleccionado:
                r, g, b = min(r+0.25,1), min(g+0.25,1), min(b+0.25,1)
            glColor4f(r, g, b, 0.92)

            if obj.tipo == "esfera":
                self._dibujar_esfera(obj.escala)
            else:
                self._dibujar_cubo(obj.escala)

            if obj.seleccionado:
                glDisable(GL_LIGHTING)
                glColor4f(1, 1, 1, 0.9)
                glLineWidth(2)
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
                s = obj.escala * 1.15
                if obj.tipo == "esfera":
                    self._dibujar_esfera(s)
                else:
                    self._dibujar_cubo(s)
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)
                glEnable(GL_LIGHTING)

        glFlush()
        data = glReadPixels(0, 0, self.w, self.h, GL_RGBA, GL_UNSIGNED_BYTE)
        arr = np.frombuffer(data, dtype=np.uint8).reshape(self.h, self.w, 4)
        glBindFramebuffer(GL_FRAMEBUFFER, 0)
        return np.flipud(arr)

    def cerrar(self):
        self._glfw.destroy_window(self._window)
        self._glfw.terminate()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  MÓDULO 4 · COMPOSICIÓN DE CAPAS Y UI — Pillow + OpenCV                ║
# ╚══════════════════════════════════════════════════════════════════════════╝

class CompositorUI:
    """
    Combina (1) el frame de cámara, (2) el render 3D con alfa, y (3) overlays
    de interfaz (texto de estado, esqueleto de mano, panel de ayuda) usando
    Pillow para todo el trabajo de composición con transparencia.
    """

    def __init__(self):
        try:
            self.font_titulo = ImageFont.truetype(FONT_PATH, 22)
            self.font_texto  = ImageFont.truetype(FONT_PATH, 16)
        except OSError:
            self.font_titulo = self.font_texto = ImageFont.load_default()

        self.colores_gesto = {
            "palma":    (80, 220, 120),
            "pellizco": (255, 200, 60),
            "puno":     (255, 80, 80),
            "ninguno":  (140, 140, 160),
        }

    def _dibujar_esqueleto_mano(self, draw: ImageDraw.ImageDraw,
                                pts: np.ndarray, color):
        conexiones = [
            (0,1),(1,2),(2,3),(3,4),               # pulgar
            (0,5),(5,6),(6,7),(7,8),               # índice
            (0,9),(9,10),(10,11),(11,12),          # medio
            (0,13),(13,14),(14,15),(15,16),        # anular
            (0,17),(17,18),(18,19),(19,20),        # meñique
            (5,9),(9,13),(13,17),                  # palma
        ]
        for a, b in conexiones:
            pa, pb = tuple(pts[a]), tuple(pts[b])
            draw.line([pa, pb], fill=color + (220,), width=2)
        for i, p in enumerate(pts):
            r = 5 if i in (THUMB_TIP, INDEX_TIP, MIDDLE_TIP) else 3
            draw.ellipse([p[0]-r, p[1]-r, p[0]+r, p[1]+r],
                        fill=color + (255,))

    def _panel_ayuda(self, draw: ImageDraw.ImageDraw, w: int, h: int):
        lineas = [
            "✋ Palma  → Crear objeto",
            "🤏 Pellizco → Seleccionar / Mover / Escalar / Rotar",
            "✊ Puño    → Eliminar seleccionado",
            "[C] Cambiar forma   [L] Limpiar todo   [Q] Salir",
        ]
        pad = 10
        alto_panel = 18 * len(lineas) + pad * 2
        draw.rectangle([0, h - alto_panel, w, h], fill=(10, 10, 20, 170))
        y = h - alto_panel + pad
        for linea in lineas:
            draw.text((pad, y), linea, font=self.font_texto,
                      fill=(220, 230, 245, 255))
            y += 18

    def componer(self, frame_bgr: np.ndarray, render_rgba: np.ndarray,
                estado: EstadoMano, gestor: "GestorObjetos",
                fps: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]

        base = Image.fromarray(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")

        overlay_3d = Image.fromarray(render_rgba, "RGBA").resize((w, h))
        base = Image.alpha_composite(base, overlay_3d)

        capa_ui = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(capa_ui)

        if estado.detectada and estado.puntos is not None:
            color = self.colores_gesto.get(estado.gesto, (200, 200, 200))
            self._dibujar_esqueleto_mano(draw, estado.puntos, color)

        # Encabezado de estado
        gesto_color = self.colores_gesto.get(estado.gesto, (200, 200, 200))
        draw.rectangle([0, 0, w, 42], fill=(10, 10, 20, 160))
        draw.text((12, 8), f"Gesto: {estado.gesto.upper()}",
                 font=self.font_titulo, fill=gesto_color + (255,))
        draw.text((w - 150, 12), f"FPS: {fps:.0f}",
                 font=self.font_texto, fill=(200, 220, 240, 255))
        draw.text((w - 280, 12), f"Objetos: {len(gestor.objetos)}/{gestor.MAX_OBJETOS}",
                 font=self.font_texto, fill=(200, 220, 240, 255))

        self._panel_ayuda(draw, w, h)

        final = Image.alpha_composite(base, capa_ui).convert("RGB")
        return cv2.cvtColor(np.array(final), cv2.COLOR_RGB2BGR)


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PUNTO DE ENTRADA — bucle principal                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def main():
    asegurar_modelo()

    print("=" * 60)
    print("  CONTROL DE OBJETOS 3D POR GESTOS DE MANO")
    print("=" * 60)
    print("  Iniciando cámara...")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    if not cap.isOpened():
        print("[ERROR] No se pudo abrir la cámara (índice 0).")
        sys.exit(1)

    detector  = DetectorManos()
    gestor    = GestorObjetos()
    render3d  = Render3D(CAM_W, CAM_H)
    compositor = CompositorUI()

    ventana = "Control 3D por Gestos — OpenCV · Pillow · PyOpenGL · MediaPipe"
    cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)

    t_prev = time.time()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] No se pudo leer frame de la cámara.")
                break

            frame = cv2.flip(frame, 1)   # efecto espejo
            frame = cv2.resize(frame, (CAM_W, CAM_H))

            t_now = time.time()
            dt = t_now - t_prev
            fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-6))
            t_prev = t_now

            estado = detector.procesar(frame)
            gestor.actualizar(estado, CAM_W, CAM_H, dt)
            render_rgba = render3d.renderizar(gestor.objetos)
            frame_final = compositor.componer(
                frame, render_rgba, estado, gestor, fps)

            cv2.imshow(ventana, frame_final)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):           # Q o ESC
                break
            elif key == ord('c'):
                gestor.cambiar_tipo()
            elif key == ord('l'):
                gestor.limpiar_todo()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.cerrar()
        render3d.cerrar()
        print("Sesión finalizada.")


if __name__ == "__main__":
    main()