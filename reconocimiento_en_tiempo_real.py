import tkinter as tk
from tkinter import ttk
import cv2
import pickle
import numpy as np
import mediapipe as mp
from PIL import Image, ImageTk
import os

class EmotionResearchLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Research Lab, Realtime Recording.")
        self.root.geometry("1200x800")
        self.root.configure(bg='#1e1e1e')
        
        # Variables
        self.is_running = False
        self.cap = None
        self.available_cameras = []
        
        # Detectar cámaras disponibles
        self.detect_available_cameras()
        
        # Cargar el modelo entrenado
        self.model_loaded = self.load_model()
        
        # Inicializar MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False, 
            max_num_faces=5,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Estadísticas
        self.emotion_counts = {}
        self.total_faces = 0
        self.current_emotions = []
        
        self.create_widgets()
        
    def detect_available_cameras(self):
        """Detecta todas las cámaras disponibles en el sistema"""
        print("🔍 Detectando cámaras disponibles...")
        self.available_cameras = []
        
        # Probar hasta 10 índices de cámara
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    camera_name = f"Camera {i}"
                    # Intentar obtener el nombre real de la cámara si es posible
                    try:
                        backend = cv2.CAP_ANY
                        cap_backend = cv2.VideoCapture(i, backend)
                        if cap_backend.isOpened():
                            # Algunos backends pueden proporcionar más información
                            pass
                    except:
                        pass
                    
                    self.available_cameras.append({
                        'index': i,
                        'name': camera_name,
                        'resolution': f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
                    })
                    print(f"✅ Cámara detectada: {camera_name} (Índice {i})")
                cap.release()
            else:
                print(f"❌ No se pudo abrir cámara con índice {i}")
        
        # Si no se detectaron cámaras, agregar una por defecto
        if not self.available_cameras:
            print("⚠️ No se detectaron cámaras, agregando cámara por defecto")
            self.available_cameras.append({
                'index': 0,
                'name': "Default Camera",
                'resolution': "640x480"
            })
        
        print(f"📊 Cámaras detectadas: {len(self.available_cameras)}")
        
    def load_model(self):
        try:
            file_path = "/home/leonardo/Documentos/proyecto_reconocimiento_emociones/scripts/modelo_emociones_dashboard.h5"
            with open(file_path, "rb") as f:
                self.clf = pickle.load(f)
            print("✅ Modelo cargado correctamente")
            return True
        except Exception as e:
            print(f"❌ Error cargando el modelo: {e}")
            return False
        
    def create_widgets(self):
        # Main container
        main_frame = tk.Frame(self.root, bg='#1e1e1e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header
        header_frame = tk.Frame(main_frame, bg='#1e1e1e')
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(header_frame, 
                              text="Emotion Research Lab, Realtime Recording.",
                              font=("Arial", 16, "bold"), 
                              fg='#00ff00',
                              bg='#1e1e1e')
        title_label.pack(side=tk.LEFT)
        
        version_label = tk.Label(header_frame,
                               text="1.32/2/7/5/8/9/10",
                               font=("Arial", 10),
                               fg='#cccccc',
                               bg='#1e1e1e')
        version_label.pack(side=tk.RIGHT)
        
        # Step recording section
        step_frame = tk.Frame(main_frame, bg='#1e1e1e')
        step_frame.pack(fill=tk.X, pady=(0, 10))
        
        step_label = tk.Label(step_frame,
                            text="Step recording",
                            font=("Arial", 12, "bold"),
                            fg='#ffffff',
                            bg='#1e1e1e')
        step_label.pack(anchor='w')
        
        # Camera selection frames
        cam_selection_frame = tk.Frame(main_frame, bg='#1e1e1e')
        cam_selection_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Left camera column - Face Camera
        left_cam_frame = tk.Frame(cam_selection_frame, bg='#1e1e1e')
        left_cam_frame.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        tk.Label(left_cam_frame, text="Select Face Camera", 
                fg='#ffffff', bg='#1e1e1e', font=("Arial", 10, "bold")).pack(anchor='w')
        
        # Camera options with radio buttons para Face Camera
        self.face_cam_var = tk.StringVar(value="0")
        
        # Crear radio buttons para cada cámara detectada
        for camera in self.available_cameras:
            cam_btn = tk.Radiobutton(left_cam_frame, 
                                   text=f"{camera['name']} ({camera['resolution']})",
                                   variable=self.face_cam_var, 
                                   value=str(camera['index']),
                                   fg='#ffffff', 
                                   bg='#1e1e1e', 
                                   selectcolor='#2d2d2d',
                                   font=("Arial", 9),
                                   command=self.on_camera_selection_change)
            cam_btn.pack(anchor='w')
        
        # Si no hay cámaras, mostrar mensaje
        if not self.available_cameras:
            tk.Label(left_cam_frame, text="No cameras detected", 
                    fg='#ff6666', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        
        # Right camera column - Device Camera (puede ser diferente)
        right_cam_frame = tk.Frame(cam_selection_frame, bg='#1e1e1e')
        right_cam_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True)
        
        tk.Label(right_cam_frame, text="Select Device Camera", 
                fg='#ffffff', bg='#1e1e1e', font=("Arial", 10, "bold")).pack(anchor='w')
        
        self.device_cam_var = tk.StringVar(value="0")
        
        # Crear radio buttons para Device Camera (mismas cámaras)
        for camera in self.available_cameras:
            cam_btn = tk.Radiobutton(right_cam_frame, 
                                   text=f"{camera['name']} ({camera['resolution']})",
                                   variable=self.device_cam_var, 
                                   value=str(camera['index']),
                                   fg='#ffffff', 
                                   bg='#1e1e1e', 
                                   selectcolor='#2d2d2d',
                                   font=("Arial", 9),
                                   command=self.on_camera_selection_change)
            cam_btn.pack(anchor='w')
        
        # Refresh cameras button
        refresh_frame = tk.Frame(cam_selection_frame, bg='#1e1e1e')
        refresh_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(10, 0))
        
        refresh_btn = tk.Button(refresh_frame,
                              text="🔄 Refresh Cameras",
                              command=self.refresh_cameras,
                              bg='#444444',
                              fg='#ffffff',
                              font=("Arial", 8),
                              relief='flat')
        refresh_btn.pack(anchor='e')
        
        # Sound capture
        sound_frame = tk.Frame(main_frame, bg='#1e1e1e')
        sound_frame.pack(fill=tk.X, pady=(0, 20))
        
        tk.Label(sound_frame, text="Select Sound capture", 
                fg='#ffffff', bg='#1e1e1e', font=("Arial", 10, "bold")).pack(anchor='w')
        
        self.sound_var = tk.StringVar(value="sound1")
        
        sound1_btn = tk.Radiobutton(sound_frame, 
                                   text="Opensix, Self-reflection (HD Pro Webcam C920)",
                                   variable=self.sound_var, 
                                   value="sound1",
                                   fg='#ffffff', bg='#1e1e1e', selectcolor='#2d2d2d',
                                   font=("Arial", 9))
        sound1_btn.pack(anchor='w')
        
        sound2_btn = tk.Radiobutton(sound_frame, 
                                   text="Opensix, Soft on Microflow (Realtek High Definition Audio)",
                                   variable=self.sound_var, 
                                   value="sound2",
                                   fg='#ffffff', bg='#1e1e1e', selectcolor='#2d2d2d',
                                   font=("Arial", 9))
        sound2_btn.pack(anchor='w')
        
        # Product details
        details_frame = tk.Frame(main_frame, bg='#1e1e1e')
        details_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Left details
        left_details = tk.Frame(details_frame, bg='#1e1e1e')
        left_details.pack(side=tk.LEFT, anchor='n')
        
        tk.Label(left_details, text="Product ID: 0x1000", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        tk.Label(left_details, text="Art. Software: 30e-40", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        tk.Label(left_details, text="Camera: Formula", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        
        # Right details - Factory Array
        right_details = tk.Frame(details_frame, bg='#1e1e1e')
        right_details.pack(side=tk.RIGHT, anchor='n')
        
        tk.Label(right_details, text="Factory Array", 
                fg='#ffffff', bg='#1e1e1e', font=("Arial", 10, "bold")).pack(anchor='w')
        
        array_frame = tk.Frame(right_details, bg='#1e1e1e')
        array_frame.pack(anchor='w')
        
        # Array parameters in two columns
        col1 = tk.Frame(array_frame, bg='#1e1e1e')
        col1.pack(side=tk.LEFT, padx=(0, 20))
        
        tk.Label(col1, text="Sedulator: 3.4X", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        tk.Label(col1, text="Videos: 0.04", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        
        col2 = tk.Frame(array_frame, bg='#1e1e1e')
        col2.pack(side=tk.LEFT)
        
        tk.Label(col2, text="Activation: 80K", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        tk.Label(col2, text="Displacement: 16K", 
                fg='#cccccc', bg='#1e1e1e', font=("Arial", 9)).pack(anchor='w')
        
        # Main content area
        content_frame = tk.Frame(main_frame, bg='#1e1e1e')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video
        video_frame = tk.Frame(content_frame, bg='#000000', relief='sunken', bd=2)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        tk.Label(video_frame, text="LIVE FEED", 
                fg='#ff0000', bg='#000000', font=("Arial", 11, "bold")).pack(pady=5)
        
        self.video_label = tk.Label(video_frame, bg='#000000', 
                                   text="CAMERA OFFLINE\n\nPress START RECORDING",
                                   fg='#666666', font=("Arial", 12),
                                   compound='center')
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Right panel - EMOT data
        emot_frame = tk.Frame(content_frame, bg='#1e1e1e', width=300)
        emot_frame.pack(side=tk.RIGHT, fill=tk.Y)
        emot_frame.pack_propagate(False)
        
        tk.Label(emot_frame, text="E M O T", 
                font=("Arial", 20, "bold"),
                fg='#ff00ff',
                bg='#1e1e1e').pack(pady=20)
        
        # EMOT data display
        self.emot_display = tk.Text(emot_frame, 
                                   height=15,
                                   width=25,
                                   bg='#0a0a0a',
                                   fg='#00ff00',
                                   font=("Courier New", 10),
                                   relief='flat',
                                   state='normal')
        self.emot_display.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Control buttons
        control_frame = tk.Frame(emot_frame, bg='#1e1e1e')
        control_frame.pack(fill=tk.X, pady=10)
        
        self.start_btn = tk.Button(control_frame, 
                                  text="START RECORDING",
                                  command=self.start_camera,
                                  bg='#00aa00',
                                  fg='white',
                                  font=("Arial", 10, "bold"),
                                  relief='raised',
                                  bd=3,
                                  cursor='hand2')
        self.start_btn.pack(fill=tk.X, padx=10, pady=5)
        
        self.stop_btn = tk.Button(control_frame, 
                                 text="STOP RECORDING", 
                                 command=self.stop_camera,
                                 bg='#aa0000',
                                 fg='white',
                                 font=("Arial", 10, "bold"),
                                 relief='raised',
                                 bd=3,
                                 state='disabled',
                                 cursor='hand2')
        self.stop_btn.pack(fill=tk.X, padx=10, pady=5)
        
        # Status label
        self.status_label = tk.Label(emot_frame, 
                                    text=f"Status: READY | Cameras: {len(self.available_cameras)} detected",
                                    fg='#00ff00',
                                    bg='#1e1e1e',
                                    font=("Arial", 9, "bold"))
        self.status_label.pack(pady=5)
        
        # Camera info label
        self.camera_info_label = tk.Label(emot_frame,
                                         text="Selected: Face Cam 0, Device Cam 0",
                                         fg='#cccccc',
                                         bg='#1e1e1e',
                                         font=("Arial", 8))
        self.camera_info_label.pack(pady=2)
        
        # Initialize EMOT display
        self.update_emot_display()
        self.update_camera_info()
        
    def refresh_cameras(self):
        """Actualiza la lista de cámaras disponibles"""
        print("🔄 Actualizando lista de cámaras...")
        self.stop_camera()
        self.detect_available_cameras()
        
        # Aquí deberías reconstruir la interfaz o actualizar los radio buttons
        # Por simplicidad, mostramos un mensaje
        self.status_label.config(text=f"Status: READY | Cameras: {len(self.available_cameras)} detected", fg='#00ff00')
        self.update_camera_info()
        
    def on_camera_selection_change(self):
        """Se ejecuta cuando se cambia la selección de cámara"""
        if self.is_running:
            # Si está grabando, reiniciar con la nueva cámara
            self.stop_camera()
            self.start_camera()
        self.update_camera_info()
        
    def update_camera_info(self):
        """Actualiza la información de cámaras seleccionadas"""
        face_cam = self.face_cam_var.get()
        device_cam = self.device_cam_var.get()
        self.camera_info_label.config(text=f"Selected: Face Cam {face_cam}, Device Cam {device_cam}")
        
    def update_emot_display(self):
        self.emot_display.config(state='normal')
        self.emot_display.delete(1.0, tk.END)
        
        # Header
        self.emot_display.insert(tk.END, "EMOTION ANALYSIS\n")
        
        # Current status
        status = "ACTIVE" if self.is_running else "STANDBY"
        status_color = "#00ff00" if self.is_running else "#ffff00"
        
        self.emot_display.insert(tk.END, f"STATUS: {status}\n")
        self.emot_display.insert(tk.END, f"CAMERA: {self.face_cam_var.get()}\n\n")
        
        # Current emotions
        if self.current_emotions:
            self.emot_display.insert(tk.END, "CURRENT:\n")
            self.emot_display.insert(tk.END, "--------\n")
            for emotion in set(self.current_emotions):
                count = self.current_emotions.count(emotion)
                self.emot_display.insert(tk.END, f"{emotion}: {count}\n")
            self.emot_display.insert(tk.END, "\n")
        
        # Emotion distribution
        self.emot_display.insert(tk.END, "DISTRIBUTION:\n")
        self.emot_display.insert(tk.END, "------------\n")
        
        if self.emotion_counts:
            for emotion, count in sorted(self.emotion_counts.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / self.total_faces * 100) if self.total_faces > 0 else 0
                bar = "■" * int(percentage / 10)
                self.emot_display.insert(tk.END, f"{emotion[:8]:8} {percentage:5.1f}%\n")
                self.emot_display.insert(tk.END, f"          {bar}\n")
        else:
            self.emot_display.insert(tk.END, "No data\n")
        
            self.emot_display.config(state='disabled')
        
    def start_camera(self):
        print("🔄 Iniciando cámara...")
        
        if not self.model_loaded:
            self.status_label.config(text="Status: MODEL ERROR", fg='#ff0000')
            return
            
        try:
            camera_index = int(self.face_cam_var.get())
            self.cap = cv2.VideoCapture(camera_index)
            
            if not self.cap.isOpened():
                self.status_label.config(text="Status: CAMERA ERROR", fg='#ff0000')
                print(f"❌ No se pudo abrir la cámara {camera_index}")
                return
                
            self.is_running = True
            self.start_btn.config(state='disabled')
            self.stop_btn.config(state='normal')
            self.status_label.config(text=f"Status: RECORDING (Cam {camera_index})", fg='#00ff00')
            
            # Reiniciar estadísticas
            self.emotion_counts = {}
            self.total_faces = 0
            self.current_emotions = []
            
            print(f"✅ Cámara {camera_index} iniciada correctamente")
            self.update_frame()
            
        except Exception as e:
            print(f"❌ Error al iniciar cámara: {e}")
            self.status_label.config(text="Status: ERROR", fg='#ff0000')
        
    def stop_camera(self):
        print("🛑 Deteniendo cámara...")
        self.is_running = False
        self.start_btn.config(state='normal')
        self.stop_btn.config(state='disabled')
        self.status_label.config(text=f"Status: READY | Cameras: {len(self.available_cameras)} detected", fg='#00ff00')
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.video_label.config(image='', 
                               text="CAMERA OFFLINE\n\nPress START RECORDING",
                               fg='#666666')
        
        self.current_emotions = []
        self.update_emot_display()
        print("✅ Cámara detenida")
        
    def update_frame(self):
        if not self.is_running or self.cap is None:
            return
            
        try:
            ret, frame = self.cap.read()
            if ret:
                # Procesar el frame
                processed_frame, emotions_detected = self.process_frame(frame)
                self.current_emotions = emotions_detected
                
                # Convertir a formato para Tkinter
                rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(rgb_frame)
                
                # Redimensionar manteniendo aspect ratio
                img_width, img_height = img.size
                max_width = 500
                max_height = 400
                
                ratio = min(max_width/img_width, max_height/img_height)
                new_size = (int(img_width * ratio), int(img_height * ratio))
                img = img.resize(new_size, Image.Resampling.LANCZOS)
                
                imgtk = ImageTk.PhotoImage(image=img)
                
                # Actualizar el label
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk, text="", fg='black')
                
                # Actualizar estadísticas
                self.update_stats(emotions_detected)
                
            else:
                print("❌ No se pudo leer el frame de la cámara")
                self.stop_camera()
                return
                
            # Programar próxima actualización
            self.root.after(10, self.update_frame)
            
        except Exception as e:
            print(f"❌ Error en update_frame: {e}")
            self.stop_camera()
        
    def process_frame(self, frame):
        emotions_detected = []
        
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Extraer landmarks
                    landmarks = []
                    for landmark in face_landmarks.landmark:
                        landmarks.extend([landmark.x, landmark.y, landmark.z])
                    
                    landmarks = np.array(landmarks).reshape(1, -1)
                    
                    # Predecir emoción
                    emotion = self.clf.predict(landmarks)[0]
                    emotions_detected.append(emotion)
                    
                    # Obtener coordenadas
                    h, w, _ = frame.shape
                    face_coords = [(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark]
                    
                    # Dibujar recuadro
                    min_x = min(face_coords, key=lambda x: x[0])[0]
                    max_x = max(face_coords, key=lambda x: x[0])[0]
                    min_y = min(face_coords, key=lambda x: x[1])[1]
                    max_y = max(face_coords, key=lambda x: x[1])[1]
                    
                    cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
                    
                    # Mostrar emoción
                    cv2.putText(frame, f"{emotion}", (min_x, min_y - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            return frame, emotions_detected
            
        except Exception as e:
            print(f"❌ Error en process_frame: {e}")
            return frame, []
    
    def update_stats(self, emotions_detected):
        self.total_faces += len(emotions_detected)
        
        for emotion in emotions_detected:
            self.emotion_counts[emotion] = self.emotion_counts.get(emotion, 0) + 1
        
        self.update_emot_display()

def main():
    root = tk.Tk()
    app = EmotionResearchLabApp(root)
    
    # Manejar cierre de ventana
    def on_closing():
        if app.is_running:
            app.stop_camera()
        root.destroy()
    
    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()

if __name__ == "__main__":
    main()