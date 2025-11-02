import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import threading
import queue
import time
from collections import defaultdict, Counter

class EmotionSmoother:
    def __init__(self, ventana_size=8):  # Ventana más larga para suavizar mejor
        self.ventana_size = ventana_size
        self.historial = []
        
    def agregar_prediccion(self, emocion, confianza):
        self.historial.append((emocion, confianza))
        if len(self.historial) > self.ventana_size:
            self.historial.pop(0)
    
    def obtener_emocion_suavizada(self):
        if not self.historial:
            return None, 0
            
        # Ponderar predicciones recientes más que las antiguas
        conteo_ponderado = {}
        total_peso = 0
        
        for i, (emocion, confianza) in enumerate(self.historial):
            peso = (i + 1) / len(self.historial)  # Las más recientes tienen mayor peso
            conteo_ponderado[emocion] = conteo_ponderado.get(emocion, 0) + (confianza * peso)
            total_peso += peso
        
        if not conteo_ponderado:
            return None, 0
            
        emocion_final = max(conteo_ponderado.items(), key=lambda x: x[1])
        return emocion_final[0], emocion_final[1] / total_peso

class EmotionDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Detector de Emociones Naturales - Dashboard")
        self.root.geometry("1200x700")
        self.root.configure(bg='#1e1e1e')
        
        # Variables para emociones en tiempo real
        self.real_time_emotions = defaultdict(list)
        self.real_time_intensity = defaultdict(float)
        self.emotion_history = defaultdict(list)
        self.max_history_length = 15  # Historial más largo para mejor suavizado
        self.current_emotions = []
        
        # Configuración de la interfaz
        self.setup_ui()
        
    def setup_ui(self):
        # Main container
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, 
                              text="DETECTOR DE EMOCIONES NATURALES - DASHBOARD",
                              font=("Arial", 14, "bold"),
                              fg='#00ff00',
                              bg='#1e1e1e')
        title_label.pack(pady=10)
        
        # Content frame
        content_frame = tk.Frame(main_frame, bg='#1e1e1e')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video feed
        video_frame = tk.Frame(content_frame, bg='#000000', relief='sunken', bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        tk.Label(video_frame, text="LIVE FEED - EMOCIONES NATURALES", 
                fg='#ff0000', bg='#000000', font=("Arial", 10, "bold")).pack(pady=5)
        
        self.video_label = tk.Label(video_frame, bg='#000000',
                                   text="INICIANDO CÁMARA...\nExpresa emociones naturales",
                                   fg='#666666', font=("Arial", 11),
                                   compound='center')
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Right panel - Dashboard
        dashboard_frame = tk.Frame(content_frame, bg='#1e1e1e', width=400)
        dashboard_frame.pack(side=tk.RIGHT, fill=tk.BOTH)
        dashboard_frame.pack_propagate(False)
        
        # Dashboard title
        tk.Label(dashboard_frame, text="E M O T   N A T U R A L",
                font=("Arial", 16, "bold"),
                fg='#ff00ff',
                bg='#1e1e1e').pack(pady=10)
        
        # Dashboard display
        self.dashboard_display = tk.Text(dashboard_frame,
                                       height=25,
                                       width=45,
                                       bg='#0a0a0a',
                                       fg='#00ff00',
                                       font=("Courier New", 10),
                                       relief='flat',
                                       state='normal',
                                       wrap=tk.WORD)
        self.dashboard_display.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Control buttons
        control_frame = tk.Frame(dashboard_frame, bg='#1e1e1e')
        control_frame.pack(fill=tk.X, pady=10)
        
        self.status_label = tk.Label(control_frame,
                                   text="Estado: DETECTANDO EMOCIONES NATURALES...",
                                   fg='#00ff00',
                                   bg='#1e1e1e',
                                   font=("Arial", 9, "bold"))
        self.status_label.pack(pady=5)
        
        # Configurar tags para colores
        self.setup_text_tags()
        
        # Actualizar dashboard inicial
        self.update_dashboard()
        
    def setup_text_tags(self):
        # Colores para diferentes emociones
        emotion_colors = {
            "Feliz": "#00ff00",      # Verde
            "Triste": "#0088ff",     # Azul
        }
        
        for emotion, color in emotion_colors.items():
            self.dashboard_display.tag_configure(f"emotion_{emotion.lower()}", 
                                               foreground=color, 
                                               font=("Courier New", 9, "bold"))
        
        self.dashboard_display.tag_configure("status_active", foreground="#00ff00", font=("Courier New", 9, "bold"))
        self.dashboard_display.tag_configure("status_standby", foreground="#ffff00", font=("Courier New", 9, "bold"))
        self.dashboard_display.tag_configure("header", foreground="#00ffff", font=("Courier New", 9))
        self.dashboard_display.tag_configure("label", foreground="#cccccc", font=("Courier New", 9))
        self.dashboard_display.tag_configure("no_faces", foreground="#ff6666", font=("Courier New", 9))
        self.dashboard_display.tag_configure("no_data", foreground="#ff6666", font=("Courier New", 9))
        self.dashboard_display.tag_configure("natural", foreground="#ffff00", font=("Courier New", 9, "bold"))
    
    def update_real_time_emotions(self, emotions_detected):
        """Actualiza las emociones en tiempo real con enfoque en naturalidad"""
        current_time = time.time()
        
        # Agregar emociones actuales al historial
        for emotion in emotions_detected:
            self.real_time_emotions[emotion].append(current_time)
        
        # Limpiar emociones antiguas (últimos 3 segundos para más naturalidad)
        for emotion in list(self.real_time_emotions.keys()):
            self.real_time_emotions[emotion] = [
                timestamp for timestamp in self.real_time_emotions[emotion]
                if current_time - timestamp < 3.0  # Ventana más larga
            ]
        
        # Calcular intensidades en tiempo real con suavizado mejorado
        total_recent = sum(len(timestamps) for timestamps in self.real_time_emotions.values())
        
        if total_recent > 0:
            for emotion in self.real_time_emotions:
                recent_count = len(self.real_time_emotions[emotion])
                current_intensity = recent_count / total_recent
                
                # Suavizado más agresivo para transiciones naturales
                self.emotion_history[emotion].append(current_intensity)
                if len(self.emotion_history[emotion]) > self.max_history_length:
                    self.emotion_history[emotion].pop(0)
                
                # Promedio móvil ponderado (más peso a valores recientes)
                pesos = np.linspace(0.5, 1.5, len(self.emotion_history[emotion]))
                weighted_sum = sum(val * peso for val, peso in zip(self.emotion_history[emotion], pesos))
                smoothed_intensity = weighted_sum / sum(pesos)
                
                self.real_time_intensity[emotion] = smoothed_intensity
        else:
            # Reducción más gradual para transiciones suaves
            for emotion in list(self.real_time_intensity.keys()):
                self.real_time_intensity[emotion] *= 0.9
    
    def get_most_expressed_emotion(self):
        """Obtiene la emoción más expresada con umbral más bajo para naturalidad"""
        if not self.real_time_intensity:
            return None
        
        # Umbral más bajo para detectar emociones sutiles
        emociones_significativas = {k: v for k, v in self.real_time_intensity.items() if v > 0.05}
        
        if not emociones_significativas:
            return "Natural"  # Estado natural/neutral
        
        most_expressed = max(emociones_significativas.items(), key=lambda x: x[1])
        return most_expressed[0]
    
    def update_dashboard(self):
        """Actualiza el dashboard con la información más reciente"""
        self.dashboard_display.config(state='normal')
        self.dashboard_display.delete(1.0, tk.END)
        
        # Header
        self.dashboard_display.insert(tk.END, "═" * 45 + "\n")
        self.dashboard_display.insert(tk.END, "    SISTEMA DE EMOCIONES NATURALES\n")
        self.dashboard_display.insert(tk.END, "═" * 45 + "\n\n")
        
        # Status
        status = "ACTIVO - DETECCIÓN NATURAL"
        self.dashboard_display.insert(tk.END, f"● ESTADO: ", "label")
        self.dashboard_display.insert(tk.END, f"{status}\n", "status_active")
        self.dashboard_display.insert(tk.END, f"● ROSTROS: {len(self.current_emotions)}\n", "label")
        self.dashboard_display.insert(tk.END, f"● MODO: Detección de emociones naturales\n\n", "natural")
        
        # CURRENT DETECTION
        self.dashboard_display.insert(tk.END, "┌─ DETECCIÓN ACTUAL ───────────────────┐\n", "header")
        
        if self.current_emotions:
            most_expressed = self.get_most_expressed_emotion()
            
            if most_expressed:
                intensity = self.real_time_intensity.get(most_expressed, 0)
                
                self.dashboard_display.insert(tk.END, f"│ EMOCIÓN PREDOMINANTE:\n", "label")
                self.dashboard_display.insert(tk.END, f"│ ", "label")
                
                if most_expressed == "Natural":
                    self.dashboard_display.insert(tk.END, f"{most_expressed}\n", "natural")
                else:
                    self.dashboard_display.insert(tk.END, f"{most_expressed}\n", f"emotion_{most_expressed.lower()}")
                
                # Barra de intensidad natural
                bar_length = int(intensity * 20)
                bars = "█" * bar_length + "░" * (20 - bar_length)
                
                if most_expressed == "Natural":
                    self.dashboard_display.insert(tk.END, f"│ [{bars}] {intensity*100:.0f}%\n", "natural")
                else:
                    self.dashboard_display.insert(tk.END, f"│ [{bars}] {intensity*100:.0f}%\n", f"emotion_{most_expressed.lower()}")
                
                # Detalles de emociones actuales
                emotion_counts = Counter(self.current_emotions)
                self.dashboard_display.insert(tk.END, "│\n", "header")
                self.dashboard_display.insert(tk.END, "│ Distribución actual:\n", "label")
                
                for emotion, count in emotion_counts.items():
                    if emotion == "Natural":
                        self.dashboard_display.insert(tk.END, f"│   {emotion}: {count}\n", "natural")
                    else:
                        self.dashboard_display.insert(tk.END, f"│   {emotion}: {count}\n", f"emotion_{emotion.lower()}")
            else:
                self.dashboard_display.insert(tk.END, "│\n", "header")
                self.dashboard_display.insert(tk.END, "│  Estado natural detectado\n", "natural")
                self.dashboard_display.insert(tk.END, "│\n", "header")
        else:
            self.dashboard_display.insert(tk.END, "│\n", "header")
            self.dashboard_display.insert(tk.END, "│  Expresando naturalidad...\n", "natural")
            self.dashboard_display.insert(tk.END, "│\n", "header")
            
        self.dashboard_display.insert(tk.END, "└──────────────────────────────────────┘\n\n", "header")
        
        # OVERALL STATS - Emociones en tiempo real
        self.dashboard_display.insert(tk.END, "┌─ TENDENCIA EMOCIONAL ────────────────┐\n", "header")
        
        if self.real_time_intensity:
            sorted_emotions = sorted(self.real_time_intensity.items(), key=lambda x: x[1], reverse=True)
            
            for emotion, intensity in sorted_emotions:
                if intensity > 0.02:  # Umbral muy bajo para capturar sutilezas
                    # Barra de progreso en tiempo real
                    if emotion == "Natural":
                        self.dashboard_display.insert(tk.END, f"│ NATURAL ", "natural")
                    else:
                        self.dashboard_display.insert(tk.END, f"│ {emotion[:8]:8} ", "label")
                    
                    bar_length = int(intensity * 25)
                    bars = "█" * bar_length + "░" * (25 - bar_length)
                    
                    if emotion == "Natural":
                        self.dashboard_display.insert(tk.END, f"{bars}\n", "natural")
                        self.dashboard_display.insert(tk.END, f"│      {intensity*100:5.1f}% naturalidad\n", "natural")
                    else:
                        self.dashboard_display.insert(tk.END, f"{bars}\n", f"emotion_{emotion.lower()}")
                        self.dashboard_display.insert(tk.END, f"│      {intensity*100:5.1f}% presencia\n", f"emotion_{emotion.lower()}")
            
            self.dashboard_display.insert(tk.END, "│\n", "header")
        else:
            self.dashboard_display.insert(tk.END, "│\n", "header")
            self.dashboard_display.insert(tk.END, "│  Estado natural predominante\n", "natural")
            self.dashboard_display.insert(tk.END, "│\n", "header")
        
        self.dashboard_display.insert(tk.END, "└──────────────────────────────────────┘\n", "header")
        
        self.dashboard_display.config(state='disabled')
        
        # Programar próxima actualización
        self.root.after(150, self.update_dashboard)  # Actualización más lenta para naturalidad
    
    def update_video_frame(self, frame):
        """Actualiza el frame de video en la interfaz"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb_frame)
        
        # Redimensionar manteniendo aspecto
        img_width, img_height = img.size
        ratio = min(600/img_width, 400/img_height)
        new_size = (int(img_width * ratio), int(img_height * ratio))
        img = img.resize(new_size, Image.Resampling.LANCZOS)
        
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.imgtk = imgtk
        self.video_label.configure(image=imgtk, text="")
    
    def process_emotion_data(self, emotions_detected):
        """Procesa los datos de emociones recibidos del detector"""
        self.current_emotions = emotions_detected
        self.update_real_time_emotions(emotions_detected)

class NaturalEmotionDetector:
    def __init__(self, dashboard):
        self.dashboard = dashboard
        self.is_running = False
        self.smoother = EmotionSmoother(ventana_size=10)  # Ventana más larga
        
        # === Cargar modelo CNN entrenado ===
        print("Cargando modelo para emociones naturales...")
        self.modelo = load_model("/home/leonardo/Documentos/proyecto_reconocimiento_emociones/scripts/modelo_emociones_dashboard.h5")
        self.emociones = ['Feliz', 'Triste']
        print(f"Modelo cargado. Clases: {self.emociones}")
        print("MODO: Detección de emociones naturales (no exageradas)")
        
        # === Inicializar Mediapipe ===
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, 
            max_num_faces=1,
            min_detection_confidence=0.4,  # Menor confianza para capturar naturalidad
            min_tracking_confidence=0.4
        )
        
        # === Inicializar cámara ===
        print("Inicializando cámara para detección natural...")
        self.cam = cv2.VideoCapture(2)
        if not self.cam.isOpened():
            print("Intentando con cámara 0...")
            self.cam = cv2.VideoCapture(0)
        
        if not self.cam.isOpened():
            print("Error: No se pudo abrir ninguna cámara")
            return
        
        print("Cámara lista para detección natural")
        
    def predecir_emocion_natural(self, rostro_input):
        """Predicción optimizada para emociones naturales y sutiles"""
        try:
            pred = self.modelo.predict(rostro_input, verbose=0)[0]
            emocion_idx = np.argmax(pred)
            confianza = np.max(pred)
            
            # Obtener confianza para ambas clases
            confianza_feliz = pred[0] if self.emociones[0] == 'Feliz' else pred[1]
            confianza_triste = pred[1] if self.emociones[1] == 'Triste' else pred[0]
            
            # Umbrales más bajos para capturar emociones naturales
            umbral_natural = 0.3  # Solo 30% de confianza requerida
            umbral_fuerte = 0.6   # Para emociones claramente expresadas
            
            print(f"Confianzas - Feliz: {confianza_feliz:.3f}, Triste: {confianza_triste:.3f}")
            
            # Si ambas confianzas son bajas, es un estado natural/neutral
            if confianza_feliz < umbral_natural and confianza_triste < umbral_natural:
                return "Natural", max(confianza_feliz, confianza_triste)
            
            # Si la diferencia es pequeña, considerar estado mixto/natural
            diferencia = abs(confianza_feliz - confianza_triste)
            if diferencia < 0.15:  # Diferencia muy pequeña
                if confianza < umbral_fuerte:
                    return "Natural", confianza
                # Si ambas son altas pero similares, usar la mayor
                elif confianza_feliz > confianza_triste:
                    return 'Feliz', confianza_feliz
                else:
                    return 'Triste', confianza_triste
            
            # Para emociones claramente definidas
            if confianza_feliz > confianza_triste and confianza_feliz > umbral_natural:
                return 'Feliz', confianza_feliz
            elif confianza_triste > confianza_feliz and confianza_triste > umbral_natural:
                return 'Triste', confianza_triste
            else:
                return "Natural", confianza
                
        except Exception as e:
            print(f"Error en predicción: {e}")
            return "Natural", 0.5
    
    def mejorar_preprocesamiento_natural(self, rostro_color):
        """Preprocesamiento suave para preservar características naturales"""
        try:
            # 1. Convertir a RGB
            rostro_rgb = cv2.cvtColor(rostro_color, cv2.COLOR_BGR2RGB)
            
            # 2. Mejora de contraste SUAVE (no exagerar)
            lab = cv2.cvtColor(rostro_rgb, cv2.COLOR_RGB2LAB)
            lab[:,:,0] = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8)).apply(lab[:,:,0])
            rostro_contrast = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
            
            # 3. Redimensionar manteniendo suavidad
            rostro_resized = cv2.resize(rostro_contrast, (150, 150), interpolation=cv2.INTER_AREA)  # Más suave
            
            # 4. Normalización suave
            rostro_normalizado = rostro_resized.astype(np.float32) / 255.0
            
            return rostro_normalizado
            
        except Exception as e:
            print(f"Error en preprocesamiento: {e}")
            rostro_resized = cv2.resize(rostro_color, (150, 150))
            return rostro_resized.astype(np.float32) / 255.0
    
    def start_detection(self):
        """Inicia el proceso de detección natural"""
        self.is_running = True
        detection_thread = threading.Thread(target=self._detection_loop_natural)
        detection_thread.daemon = True
        detection_thread.start()
        print("Detección de emociones naturales iniciada...")
        
    def _detection_loop_natural(self):
        """Loop principal de detección natural"""
        frame_count = 0
        start_time = time.time()
        
        while self.is_running:
            ret, frame = self.cam.read()
            if not ret:
                print("Error al leer frame de la cámara")
                break
            
            frame_count += 1
            
            # Calcular FPS cada 60 frames (menos frecuente)
            if frame_count % 60 == 0:
                fps = frame_count / (time.time() - start_time)
                print(f"FPS: {fps:.2f} - Modo: Natural")
                frame_count = 0
                start_time = time.time()
            
            # Voltear frame horizontalmente
            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            emotions_detected = []
            
            # Procesar con MediaPipe Face Mesh
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape
                    
                    # Obtener coordenadas de landmarks
                    x_coords = [int(lm.x * w) for lm in face_landmarks.landmark]
                    y_coords = [int(lm.y * h) for lm in face_landmarks.landmark]
                    
                    # Bounding box más ajustado para rostros naturales
                    x1 = max(min(x_coords) - 15, 0)
                    x2 = min(max(x_coords) + 15, w)
                    y1 = max(min(y_coords) - 15, 0)
                    y2 = min(max(y_coords) + 15, h)
                    
                    # Extraer región del rostro
                    rostro_color = frame[y1:y2, x1:x2]
                    
                    if rostro_color.size != 0 and rostro_color.shape[0] > 25 and rostro_color.shape[1] > 25:
                        try:
                            # Preprocesamiento natural
                            rostro_mejorado = self.mejorar_preprocesamiento_natural(rostro_color)
                            rostro_input = np.expand_dims(rostro_mejorado, axis=0)
                            
                            # Predicción para emociones naturales
                            emocion, confianza = self.predecir_emocion_natural(rostro_input)
                            
                            # Suavizado temporal mejorado
                            self.smoother.agregar_prediccion(emocion, confianza)
                            emocion_final, confianza_final = self.smoother.obtener_emocion_suavizada()
                            
                            emotions_detected.append(emocion_final)
                            
                            # Mostrar resultado con colores suaves
                            if emocion_final == 'Feliz':
                                color = (0, 200, 0)  # Verde suave
                            elif emocion_final == 'Triste':
                                color = (200, 100, 0)  # Naranja suave
                            else:  # Natural
                                color = (200, 200, 0)  # Amarillo suave
                            
                            # Dibujar bounding box sutil
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
                            cv2.putText(frame, f"{emocion_final} ({confianza_final:.2f})", 
                                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
                            
                        except Exception as e:
                            print(f"Error procesando rostro: {e}")
                    
                    # Dibujar landmarks sutiles
                    self.mp_drawing.draw_landmarks(
                        frame,
                        face_landmarks,
                        self.mp_face_mesh.FACEMESH_TESSELATION,
                        self.mp_drawing.DrawingSpec(color=(100, 200, 100), thickness=1, circle_radius=1),
                        self.mp_drawing.DrawingSpec(color=(100, 200, 100), thickness=1)
                    )
            
            # Actualizar dashboard
            try:
                self.dashboard.root.after(0, self.dashboard.process_emotion_data, emotions_detected)
                self.dashboard.root.after(0, self.dashboard.update_video_frame, frame)
            except Exception as e:
                print(f"Error actualizando dashboard: {e}")
            
            # Pausa más larga para procesamiento más natural
            time.sleep(0.05)
    
    def stop_detection(self):
        """Detiene el proceso de detección"""
        self.is_running = False
        if hasattr(self, 'cam'):
            self.cam.release()
        cv2.destroyAllWindows()
        print("Detección natural finalizada")

def main():
    # Crear ventana principal
    root = tk.Tk()
    
    # Crear dashboard
    dashboard = EmotionDashboard(root)
    
    # Crear detector
    detector = NaturalEmotionDetector(dashboard)
    
    # Configurar cierre limpio
    def on_closing():
        print("Finalizando detección de emociones naturales...")
        detector.stop_detection()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    
    # Iniciar detección después de un breve delay
    root.after(1000, detector.start_detection)
    
    # Iniciar loop principal
    print("=== SISTEMA DE DETECCIÓN DE EMOCIONES NATURALES INICIADO ===")
    print("Instrucciones: Expresa emociones naturales, no exageradas")
    print("El sistema capturará tus expresiones sutiles y espontáneas")
    root.mainloop()

if __name__ == "__main__":
    main()