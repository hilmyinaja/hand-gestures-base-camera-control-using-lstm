"""
Sistem Kontrol Parameter Kamera Berbasis Hand Gesture Real-Time
Menggunakan MediaPipe Hands + TFLite Stacked LSTM pada Perangkat Edge
Hilmy Abid Syafi Abiyyu (NRP 5024231029) - Teknik Komputer FTEIC ITS
"""

import cv2
import sys
import time
import os
import json
import queue
import atexit
import threading
import collections
import platform
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tensorflow as tf

try:
    from camera_control import CameraControl
    GPHOTO_AVAILABLE = True
except ImportError:
    CameraControl = None
    GPHOTO_AVAILABLE = False

# --- Konfigurasi Sesuai Bab 3 Metodologi ---
TARGET_FPS = 20
SEQUENCE_LENGTH = 20           # 20 frame temporal sliding window
FRAME_INTERVAL = 1.0 / TARGET_FPS  # 50 ms antar frame

CONFIDENCE_THRESHOLD = 0.75    # Ambang batas keyakinan diperluas ke 0.75 didukung verifikasi multi-frame
CONSECUTIVE_FRAMES = 3         # Wajib konsisten 3 frame berurutan (~150 ms) untuk mencegah spike glitch
EMA_ALPHA = 0.6                # Koefisien Exponential Moving Average untuk meredam jitter probabilitas
DISCRETE_COOLDOWN = 1.0        # Jeda aksi diskrit: foto, ganti mode, lock (detik)
SCROLL_COOLDOWN = 0.25         # Jeda scroll kontinu: putar nilai & zoom (250 ms)
SAFETY_TIMEOUT_SECONDS = 5.0   # Batas waktu buka kunci rekaman sebelum auto re-lock

ENABLE_LOCK_SYSTEM = True      # True = Sistem Safety Lock aktif | False = Mode Bebas (Lock dinonaktifkan)
                               # (Dapat di-toggle kapan saja saat program berjalan dengan menekan tombol 'B')

MODEL_TFLITE_PATH = "model_gesture.tflite"
CLASSES_JSON_PATH = "gesture_classes.json"
MEDIAPIPE_MODEL_PATH = "hand_landmarker.task"

# Topology 21 Landmark Tangan
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

# Tabel Parameter Kamera (Simulasi Terintegrasi)
CAMERA_MODES = ["ISO", "Aperture", "Shutter", "Zoom"]
PARAM_TABLES = {
    "ISO": ["100", "200", "400", "800", "1600", "3200", "6400"],
    "Aperture": ["f/1.8", "f/2.8", "f/4.0", "f/5.6", "f/8.0", "f/11", "f/16"],
    "Shutter": ["1/30s", "1/60s", "1/125s", "1/250s", "1/500s", "1/1000s"],
    "Zoom": ["1.0x", "1.2x", "1.5x", "1.8x", "2.0x", "2.5x", "3.0x"]
}

def load_classes():
    if os.path.exists(CLASSES_JSON_PATH):
        with open(CLASSES_JSON_PATH, "r") as f:
            return json.load(f)
    return [
        "rotate_cw", "rotate_ccw", "next_mode", "lock_unlock",
        "zoom_in", "zoom_out", "snap_photo", "record_video", "idle"
    ]

def extract_normalized_landmarks(hand_landmarks):
    """Mengekstraksi 21 koordinat 3D dinormalisasi relatif terhadap wrist (landmark 0)."""
    wrist = hand_landmarks[0]
    features = []
    for lm in hand_landmarks:
        features.extend([
            lm.x - wrist.x,
            lm.y - wrist.y,
            lm.z - wrist.z
        ])
    return np.array(features, dtype=np.float32)

def open_camera():
    is_windows = (platform.system() == "Windows")
    backend = cv2.CAP_DSHOW if is_windows else cv2.CAP_V4L2
    cap = cv2.VideoCapture(0, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if cap.isOpened():
        if not is_windows:
            # Pada Linux/WSL/Raspberry Pi, gunakan MJPG + buffer 1 agar stream USB tidak timeout
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


class CameraWorker:
    """Thread worker asinkron untuk mengeksekusi perintah libgphoto2 ke kamera Sony tanpa membuat webcam lag."""

    CONFIG_MAP = {
        "ISO": "iso",
        "Aperture": "f-number",
        "Shutter": "shutterspeed",
    }

    def __init__(self, force_sim=False):
        self.force_sim = force_sim
        self.cam = None
        self.connected = False
        self._queue = queue.Queue()
        self._lock = threading.Lock()
        self._pending_params = {}
        self._feedback = None
        self._thread = None

    def connect_and_sync(self, param_tables, param_indices):
        """Mencoba menghubungkan ke kamera Sony via gphoto2 dan menyinkronkan opsi parameter aslinya."""
        if self.force_sim:
            print("[Info] Mode SIMULASI dipaksa aktif (--sim).")
            return False

        if not GPHOTO_AVAILABLE:
            print("[Info] Library gphoto2 tidak tersedia di environment ini. Berjalan dalam Mode SIMULASI HUD.")
            return False

        try:
            cam = CameraControl()
            cam.connect()
            self.cam = cam
            self.connected = True

            # Sinkronkan tabel pilihan & nilai awal langsung dari kamera fisik Sony
            sync_getters = {
                "ISO": cam.get_iso,
                "Aperture": cam.get_aperture,
                "Shutter": cam.get_shutter_speed,
            }
            for mode_name, cfg_key in self.CONFIG_MAP.items():
                choices = cam.get_config_choices(cfg_key)
                if choices:
                    param_tables[mode_name] = choices
                current_val = sync_getters[mode_name]()
                if current_val is not None and str(current_val) in param_tables[mode_name]:
                    param_indices[mode_name] = param_tables[mode_name].index(str(current_val))
                else:
                    param_indices[mode_name] = min(param_indices[mode_name], len(param_tables[mode_name]) - 1)

            self._thread = threading.Thread(target=self._worker_loop, daemon=True)
            self._thread.start()
            print("✔ Kamera Sony ILCE-5000 terhubung & tersinkronisasi penuh (Fase 6 Aktif)!")
            return True
        except Exception as e:
            print(f"[Peringatan] Kamera Sony belum terhubung ({e}). Beralih otomatis ke Mode SIMULASI HUD.")
            self.cam = None
            self.connected = False
            return False

    def enqueue_param(self, mode_name, value):
        """Mengirim perubahan parameter (ISO/Aperture/Shutter) dengan coalescing nilai terbaru."""
        if not self.connected or mode_name not in self.CONFIG_MAP:
            return
        with self._lock:
            already_queued = mode_name in self._pending_params
            self._pending_params[mode_name] = value
        if not already_queued:
            self._queue.put(("param", mode_name))

    def enqueue_action(self, action_name):
        """Mengirim perintah aksi diskrit ('capture', 'start_rec', 'stop_rec') ke kamera."""
        if not self.connected:
            return
        self._queue.put(("action", action_name))

    def consume_feedback(self):
        """Mengambil pesan status terbaru dari thread worker kamera (jika ada)."""
        with self._lock:
            fb = self._feedback
            self._feedback = None
            return fb

    def _set_feedback(self, msg, color):
        with self._lock:
            self._feedback = (msg, color)

    def _worker_loop(self):
        while True:
            kind, payload = self._queue.get()
            if kind == "stop":
                self._queue.task_done()
                break

            try:
                if kind == "param":
                    with self._lock:
                        val = self._pending_params.pop(payload, None)
                    if val is not None:
                        if payload == "ISO":
                            ok = self.cam.set_iso(val)
                        elif payload == "Aperture":
                            ok = self.cam.set_aperture(val)
                        elif payload == "Shutter":
                            ok = self.cam.set_shutter_speed(val)
                        else:
                            ok = False
                        if not ok:
                            self._set_feedback(f"Gagal set {payload} -> {val} (Cek Mode Dial)", (0, 140, 255))

                elif kind == "action":
                    if payload == "capture":
                        ok = self.cam.capture_photo(download=True)
                        if ok:
                            self._set_feedback("Foto tersimpan di hasil_jepretan/", (0, 255, 0))
                        else:
                            self._set_feedback("Capture selesai / cek status kamera", (0, 255, 255))
                    elif payload == "start_rec":
                        ok = self.cam.start_recording()
                        if not ok:
                            self._set_feedback("Gagal mulai rekam video di kamera", (0, 0, 255))
                    elif payload == "stop_rec":
                        ok = self.cam.stop_recording()
                        if not ok:
                            self._set_feedback("Gagal menghentikan rekam video", (0, 0, 255))
            except Exception as e:
                print(f"[CameraWorker Error] {e}")
                self._set_feedback("Error komunikasi kamera USB!", (0, 0, 255))
            finally:
                self._queue.task_done()

    def stop(self):
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(("stop", None))
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.cam is not None:
            self.cam.disconnect()
            self.cam = None
            self.connected = False


def main():
    print("=================================================================")
    print("   SISTEM KONTROL GESTUR KAMERA REAL-TIME (FASE 6: TERINTEGRASI) ")
    print("=================================================================")

    force_sim = ("--sim" in sys.argv)

    # 1. Muat Label Kelas
    classes = load_classes()
    print(f"✔ Kelas Gestur ({len(classes)}): {classes}")

    # 2. Inisialisasi TFLite Interpreter
    if not os.path.exists(MODEL_TFLITE_PATH):
        print(f"[Error] Model '{MODEL_TFLITE_PATH}' belum ada! Jalankan 'py train_lstm.py' terlebih dahulu.")
        return

    interpreter = tf.lite.Interpreter(model_path=MODEL_TFLITE_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✔ Model TFLite berhasil dimuat dan dialokasikan ke memori.")

    # 3. Inisialisasi Detektor MediaPipe Hands
    if not os.path.exists(MEDIAPIPE_MODEL_PATH):
        print(f"[Error] Model '{MEDIAPIPE_MODEL_PATH}' tidak ditemukan!")
        return

    base_options = python.BaseOptions(model_asset_path=MEDIAPIPE_MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
        running_mode=vision.RunningMode.VIDEO
    )
    detector = vision.HandLandmarker.create_from_options(options)

    # --- Parameter State Machine Sistem Kamera ---
    current_mode_idx = 0       # 0: ISO, 1: Aperture, 2: Shutter, 3: Zoom
    param_indices = {
        "ISO": 1,        # 200
        "Aperture": 1,   # f/2.8
        "Shutter": 2,    # 1/125s
        "Zoom": 0        # 1.0x
    }

    # 4. Hubungkan Kamera Fisik Sony ILCE-5000 (atau fallback ke Simulasi HUD)
    cam_worker = CameraWorker(force_sim=force_sim)
    cam_worker.connect_and_sync(PARAM_TABLES, param_indices)
    atexit.register(cam_worker.stop)

    # 5. Buka Kamera Masukan (Webcam)
    cap = open_camera()
    if not cap.isOpened():
        print("[Error] Webcam tidak terdeteksi!")
        cam_worker.stop()
        return
    print("✔ Webcam aktif! Jendela antarmuka visual terbuka.")

    lock_system_active = ENABLE_LOCK_SYSTEM  # Toggle Fitur Lock (Bisa di-toggle via tombol 'B')
    is_locked = False                        # Status Kunci Sistem
    is_recording = False                     # Status Rekam Video
    unlock_for_stop_pending = False          # Kandidat stop video setelah Fist Unlock
    unlock_pending_start_time = 0            # Timer 5 detik fail-safe

    # Sliding Window Buffer & Timers
    sliding_window = collections.deque(maxlen=SEQUENCE_LENGTH)
    last_sample_time = -10.0
    last_trigger_time = -10.0
    last_action_msg = "Sistem Siap (Standby)"
    last_action_color = (0, 255, 128)
    shutter_flash_time = -10.0

    # Variabel Stabilisasi & Konfirmasi Multiframe (Anti-Glitch / Anti-Flicker)
    smoothed_probs = None
    candidate_gesture = None
    consecutive_counter = 0

    mirror_view = True
    start_time = time.monotonic()
    prev_time = time.monotonic()
    last_timestamp_ms = -1
    read_fail_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            read_fail_count += 1
            if read_fail_count == 1 or read_fail_count % 5 == 0:
                print(f"[Peringatan] Gagal membaca frame webcam (percobaan ke-{read_fail_count}). Menunggu stream video...")
            time.sleep(0.05)
            continue
        read_fail_count = 0

        if mirror_view:
            frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        now = time.monotonic()

        # Hitung FPS
        fps = 1.0 / (now - prev_time) if (now - prev_time) > 0 else 0
        prev_time = now

        # Ekstraksi MediaPipe Hands (pastikan timestamp selalu naik monotonik meski < 1 ms atau clock sync WSL)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = int((now - start_time) * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms
        result = detector.detect_for_video(mp_image, timestamp_ms)

        hand_present = bool(result and result.hand_landmarks)

        # Rate-limiter 20 FPS ke sliding window buffer
        if (now - last_sample_time) >= FRAME_INTERVAL:
            if hand_present:
                lm_norm = extract_normalized_landmarks(result.hand_landmarks[0])
                sliding_window.append(lm_norm)
            else:
                # Jika tangan keluar dari frame atau turun, bersihkan buffer seketika!
                # Ini krusial agar frame lama tidak tersambung dengan gerakan tangan baru.
                sliding_window.clear()
                smoothed_probs = None
                candidate_gesture = None
                consecutive_counter = 0
            last_sample_time = now

        # Gambar Landmark Tangan
        if hand_present:
            hand_landmarks = result.hand_landmarks[0]
            coords = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
            for s, e in HAND_CONNECTIONS:
                cv2.line(frame, coords[s], coords[e], (0, 255, 128), 2)
            for idx, pt in enumerate(coords):
                color = (0, 0, 255) if idx == 0 else (255, 100, 0)
                size = 6 if idx == 0 else 4
                cv2.circle(frame, pt, size, color, -1)

        # --- Evaluasi Inferensi TFLite & Temporal Smoothing ---
        detected_class = "idle"
        detected_confidence = 0.0
        all_probs = [0.0] * len(classes)
        is_triggered = False

        if len(sliding_window) == SEQUENCE_LENGTH:
            input_tensor = np.expand_dims(np.array(sliding_window, dtype=np.float32), axis=0)
            interpreter.set_tensor(input_details[0]['index'], input_tensor)
            interpreter.invoke()
            raw_probs = interpreter.get_tensor(output_details[0]['index'])[0]

            # 1. Exponential Moving Average (EMA) untuk meredam jitter output
            if smoothed_probs is None:
                smoothed_probs = raw_probs.copy()
            else:
                smoothed_probs = (EMA_ALPHA * raw_probs) + ((1.0 - EMA_ALPHA) * smoothed_probs)

            all_probs = smoothed_probs
            max_idx = int(np.argmax(smoothed_probs))
            raw_top_class = classes[max_idx]
            raw_top_conf = float(smoothed_probs[max_idx])

            detected_class = raw_top_class
            detected_confidence = raw_top_conf

            # 2. Consecutive Frame Debouncing & Verification
            # Hanya akumulasi konfirmasi jika keyakinan tinggi dan bukan pose idle
            if raw_top_conf >= CONFIDENCE_THRESHOLD and raw_top_class != "idle":
                if raw_top_class == candidate_gesture:
                    consecutive_counter += 1
                else:
                    candidate_gesture = raw_top_class
                    consecutive_counter = 1
            else:
                candidate_gesture = None
                consecutive_counter = 0

            # Gestur dinyatakan terkonfirmasi jika bertahan minimal CONSECUTIVE_FRAMES
            if consecutive_counter >= CONSECUTIVE_FRAMES and candidate_gesture is not None:
                is_triggered = True

        # --- 2-Step Video Safety Guard Fail-Safe Timeout ---
        if is_recording and unlock_for_stop_pending:
            elapsed_unlock = now - unlock_pending_start_time
            if elapsed_unlock > SAFETY_TIMEOUT_SECONDS:
                # Timeout 5 detik habis! Kunci otomatis kembali
                unlock_for_stop_pending = False
                is_locked = True
                last_action_msg = "Timeout 5s! Sistem terkunci kembali"
                last_action_color = (0, 0, 255)

        # Cek feedback asinkron terbaru dari worker kamera Sony
        worker_fb = cam_worker.consume_feedback()
        if worker_fb is not None:
            last_action_msg, last_action_color = worker_fb

        # --- Logika Eksekusi Perintah & State Machine Terverifikasi ---
        if is_triggered and candidate_gesture:
            target_class = candidate_gesture
            active_param_name = CAMERA_MODES[current_mode_idx]
            time_since_last_trigger = now - last_trigger_time

            # 1. GESTUR KUNCI / BUKA KUNCI (Fist ✊) - Aksi Diskrit
            if target_class == "lock_unlock":
                if not lock_system_active:
                    last_action_msg = "Fitur Lock Mati (Bypass Mode Aktif) [B]"
                    last_action_color = (0, 255, 255)
                    last_trigger_time = now
                    sliding_window.clear()
                    consecutive_counter = 0
                    candidate_gesture = None
                elif time_since_last_trigger >= DISCRETE_COOLDOWN:
                    if is_recording:
                        if not unlock_for_stop_pending:
                            unlock_for_stop_pending = True
                            is_locked = False
                            unlock_pending_start_time = now
                            last_action_msg = "KUNCI DIBUKA! Lakukan ✌️ dlm 5s utk Stop Video"
                            last_action_color = (0, 255, 255)
                    else:
                        is_locked = not is_locked
                        status_str = "TERKUNCI 🔒" if is_locked else "TERBUKA 🔓"
                        last_action_msg = f"Sistem {status_str}"
                        last_action_color = (0, 0, 255) if is_locked else (0, 255, 0)
                    last_trigger_time = now
                    # Flush buffer agar tidak memicu gestur lain saat tangan dilepas
                    sliding_window.clear()
                    consecutive_counter = 0
                    candidate_gesture = None

            # 2. GESTUR REKAM VIDEO (Peace ✌️) - Aksi Diskrit
            elif target_class == "record_video":
                if time_since_last_trigger >= DISCRETE_COOLDOWN:
                    if not is_recording:
                        # Mulai Rekam Video
                        if not lock_system_active:
                            is_recording = True
                            is_locked = False
                            cam_worker.enqueue_action("start_rec")
                            last_action_msg = "🔴 REKAM VIDEO DIMULAI (BYPASS LOCK)"
                            last_action_color = (0, 0, 255)
                        elif not is_locked:
                            is_recording = True
                            is_locked = True
                            unlock_for_stop_pending = False
                            cam_worker.enqueue_action("start_rec")
                            last_action_msg = "🔴 REKAM VIDEO DIMULAI (AUTO-LOCKED)"
                            last_action_color = (0, 0, 255)
                        last_trigger_time = now
                        sliding_window.clear()
                        consecutive_counter = 0
                        candidate_gesture = None
                    else:
                        # Hentikan Rekam Video
                        if not lock_system_active:
                            is_recording = False
                            cam_worker.enqueue_action("stop_rec")
                            last_action_msg = "⏹️ REKAM VIDEO SELESAI & TERSIMPAN"
                            last_action_color = (0, 255, 0)
                            last_trigger_time = now
                            sliding_window.clear()
                            consecutive_counter = 0
                            candidate_gesture = None
                        elif not is_locked and unlock_for_stop_pending:
                            is_recording = False
                            unlock_for_stop_pending = False
                            is_locked = False
                            cam_worker.enqueue_action("stop_rec")
                            last_action_msg = "⏹️ REKAM VIDEO SELESAI & TERSIMPAN"
                            last_action_color = (0, 255, 0)
                            last_trigger_time = now
                            sliding_window.clear()
                            consecutive_counter = 0
                            candidate_gesture = None

            # 3. GESTUR LAINNYA (Hanya dieksekusi jika sistem UNLOCKED atau Lock dimatikan)
            elif (not lock_system_active or not is_locked) and not (lock_system_active and is_recording):
                # A. Ganti Parameter Aktif (Swipe Up) - Aksi Diskrit
                if target_class == "next_mode":
                    if time_since_last_trigger >= DISCRETE_COOLDOWN:
                        current_mode_idx = (current_mode_idx + 1) % len(CAMERA_MODES)
                        new_mode = CAMERA_MODES[current_mode_idx]
                        cur_val = PARAM_TABLES[new_mode][param_indices[new_mode]]
                        last_action_msg = f"Mode Aktif: {new_mode} ({cur_val})"
                        last_action_color = (0, 255, 255)
                        last_trigger_time = now
                        sliding_window.clear()
                        consecutive_counter = 0
                        candidate_gesture = None

                # B. Jepret Foto (Snap Photo 🤏) - Aksi Diskrit
                elif target_class == "snap_photo":
                    if time_since_last_trigger >= DISCRETE_COOLDOWN:
                        shutter_flash_time = now
                        cam_worker.enqueue_action("capture")
                        last_action_msg = "📸 JEPRET FOTO! Mengirim perintah ke kamera..."
                        last_action_color = (0, 255, 0)
                        last_trigger_time = now
                        sliding_window.clear()
                        consecutive_counter = 0
                        candidate_gesture = None

                # C. Putar Searah Jarum Jam (Rotate CW - Naikkan Nilai) - Aksi Kontinu
                elif target_class == "rotate_cw":
                    if time_since_last_trigger >= SCROLL_COOLDOWN:
                        table = PARAM_TABLES[active_param_name]
                        if param_indices[active_param_name] < len(table) - 1:
                            param_indices[active_param_name] += 1
                        val = table[param_indices[active_param_name]]
                        if active_param_name in CameraWorker.CONFIG_MAP:
                            cam_worker.enqueue_param(active_param_name, val)
                            last_action_msg = f"{active_param_name} Naik (+1) -> {val}"
                        elif cam_worker.connected:
                            last_action_msg = f"Zoom ({val}) [Bypass di Sony A5000]"
                        else:
                            last_action_msg = f"{active_param_name} Naik (+1) -> {val}"
                        last_action_color = (0, 255, 128)
                        last_trigger_time = now
                        consecutive_counter = 1  # Reset parsial untuk scroll yang halus dan ritmis

                # D. Putar Lawan Jarum Jam (Rotate CCW - Turunkan Nilai) - Aksi Kontinu
                elif target_class == "rotate_ccw":
                    if time_since_last_trigger >= SCROLL_COOLDOWN:
                        table = PARAM_TABLES[active_param_name]
                        if param_indices[active_param_name] > 0:
                            param_indices[active_param_name] -= 1
                        val = table[param_indices[active_param_name]]
                        if active_param_name in CameraWorker.CONFIG_MAP:
                            cam_worker.enqueue_param(active_param_name, val)
                            last_action_msg = f"{active_param_name} Turun (-1) -> {val}"
                        elif cam_worker.connected:
                            last_action_msg = f"Zoom ({val}) [Bypass di Sony A5000]"
                        else:
                            last_action_msg = f"{active_param_name} Turun (-1) -> {val}"
                        last_action_color = (0, 200, 255)
                        last_trigger_time = now
                        consecutive_counter = 1

                # E. Zoom In (Pinch Out) - Aksi Kontinu
                elif target_class == "zoom_in":
                    if time_since_last_trigger >= SCROLL_COOLDOWN:
                        z_table = PARAM_TABLES["Zoom"]
                        if param_indices["Zoom"] < len(z_table) - 1:
                            param_indices["Zoom"] += 1
                        suffix = " [Bypass Sony A5000]" if cam_worker.connected else ""
                        last_action_msg = f"Zoom In (+): {z_table[param_indices['Zoom']]}{suffix}"
                        last_action_color = (255, 128, 0)
                        last_trigger_time = now
                        consecutive_counter = 1

                # F. Zoom Out (Pinch In) - Aksi Kontinu
                elif target_class == "zoom_out":
                    if time_since_last_trigger >= SCROLL_COOLDOWN:
                        z_table = PARAM_TABLES["Zoom"]
                        if param_indices["Zoom"] > 0:
                            param_indices["Zoom"] -= 1
                        suffix = " [Bypass Sony A5000]" if cam_worker.connected else ""
                        last_action_msg = f"Zoom Out (-): {z_table[param_indices['Zoom']]}{suffix}"
                        last_action_color = (255, 128, 0)
                        last_trigger_time = now
                        consecutive_counter = 1

        # --- Efek Visual Shutter Flash Foto ---
        if now - shutter_flash_time < 0.12:
            frame[:, :] = 255  # Layar putih sekejap seperti flash kamera

        # --- TAMPILAN DASHBOARD HUD KAMERA (Overlay) ---
        # 1. Kotak Parameter Kamera di Atas
        hud_bg_y = 65
        cv2.rectangle(frame, (10, 10), (w - 10, hud_bg_y), (25, 25, 25), -1)

        col_w = (w - 20) // 4
        for idx, mode_name in enumerate(CAMERA_MODES):
            bx = 10 + idx * col_w
            is_active = (idx == current_mode_idx)
            val = PARAM_TABLES[mode_name][param_indices[mode_name]]

            # Warna kartu parameter
            card_border = (0, 255, 255) if is_active else (80, 80, 80)
            cv2.rectangle(frame, (bx + 3, 14), (bx + col_w - 3, hud_bg_y - 4), card_border, 1 if not is_active else 2)

            label_txt = f"[{mode_name}]" if is_active else mode_name
            cv2.putText(frame, label_txt, (bx + 8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (0, 255, 255) if is_active else (180, 180, 180), 1)
            cv2.putText(frame, val, (bx + 8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                        (255, 255, 255), 2 if is_active else 1)

        # 2. Status Bar Keamanan (Lock / Video Safety)
        status_box_y = 75
        cv2.rectangle(frame, (10, status_box_y), (w - 10, status_box_y + 40), (20, 20, 20), -1)

        if not lock_system_active:
            lock_text = "MODE BEBAS (LOCK OFF) [Tekan B] 🔓"
            lock_color = (0, 255, 255)
        elif is_recording:
            if unlock_for_stop_pending:
                rem = max(0.0, SAFETY_TIMEOUT_SECONDS - (now - unlock_pending_start_time))
                lock_text = f"SIAP STOP ({rem:.1f}s) - Gestur ✌️"
                lock_color = (0, 255, 255)
            else:
                lock_text = "MEREKAM VIDEO (AUTO-LOCKED) 🔒"
                lock_color = (0, 0, 255)
        else:
            lock_text = "TERKUNCI (LOCKED) 🔒" if is_locked else "TERBUKA (UNLOCKED) 🔓"
            lock_color = (0, 0, 255) if is_locked else (0, 255, 0)

        cv2.putText(frame, lock_text, (20, status_box_y + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, lock_color, 2)

        # Feedback Aksi Terakhir di sebelah kanan status bar
        cv2.putText(frame, last_action_msg, (280, status_box_y + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, last_action_color, 1)

        # Badge Status Koneksi Kamera Fisik & FPS
        hw_label = f"HW: SONY ILCE-5000 | FPS: {fps:.0f}" if cam_worker.connected else f"HW: SIMULASI | FPS: {fps:.0f}"
        hw_color = (0, 255, 128) if cam_worker.connected else (0, 200, 255)
        cv2.putText(frame, hw_label, (20, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.45, hw_color, 1)

        # 3. Bar Probabilitas & Status Konfirmasi di Bawah Layar
        bot_y = h - 45
        cv2.rectangle(frame, (10, bot_y), (w - 10, h - 10), (25, 25, 25), -1)

        buf_len = len(sliding_window)
        is_high_conf = (detected_confidence >= CONFIDENCE_THRESHOLD and detected_class != "idle")

        if is_triggered:
            det_color = (0, 255, 0)      # Hijau: Berhasil terpicu
        elif is_high_conf:
            det_color = (0, 255, 255)    # Kuning: Sedang diakumulasi konfirmasi
        else:
            det_color = (150, 150, 150)  # Abu-abu: Idle / di bawah ambang batas

        conf_blocks = "I" * consecutive_counter + "-" * max(0, CONSECUTIVE_FRAMES - consecutive_counter)
        status_txt = f"AI: {detected_class.upper()} ({detected_confidence*100:.0f}%) [{conf_blocks}] | Buf: {buf_len}/{SEQUENCE_LENGTH}"
        cv2.putText(frame, status_txt, (20, bot_y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, det_color, 2 if is_triggered else 1)

        # Bar Visual Confidence di Kanan Bawah
        bar_x = w - 160
        bar_w = int(detected_confidence * 140)
        cv2.rectangle(frame, (bar_x, bot_y + 12), (bar_x + bar_w, bot_y + 23), det_color, -1)
        cv2.rectangle(frame, (bar_x, bot_y + 12), (bar_x + 140, bot_y + 23), (80, 80, 80), 1)

        # 4. Panel Mini 9 Probabilitas Kelas (di kanan)
        menu_y = 135
        for i, c_name in enumerate(classes):
            p = all_probs[i] if i < len(all_probs) else 0.0
            is_top = (c_name == detected_class and p >= CONFIDENCE_THRESHOLD)
            c_color = (0, 255, 255) if is_top else (150, 150, 150)
            cv2.putText(frame, f"{c_name[:11]:<11}: {p*100:4.1f}%", (w - 175, menu_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, c_color, 1)
            menu_y += 16

        cv2.imshow("Kontrol Gestur Kamera - Tugas Akhir Hilmy", frame)

        # Penanganan Keyboard
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('b') or key == ord('B'):
            lock_system_active = not lock_system_active
            if not lock_system_active:
                is_locked = False
                unlock_for_stop_pending = False
                last_action_msg = "LOCK MATI: Mode Bebas Aktif [B]"
                last_action_color = (0, 255, 255)
            else:
                last_action_msg = "LOCK HIDUP: Safety Guard Standar [B]"
                last_action_color = (0, 255, 0)
        elif key == ord('m') or key == ord('M'):
            mirror_view = not mirror_view
        elif key == ord('l') or key == ord('L'):
            if not lock_system_active:
                last_action_msg = "Fitur Lock sedang MATI (Tekan B utk aktifkan)"
                last_action_color = (0, 255, 255)
            else:
                is_locked = not is_locked
                last_action_msg = f"Manual Toggle: {'TERKUNCI' if is_locked else 'TERBUKA'}"
                last_action_color = (0, 0, 255) if is_locked else (0, 255, 0)
        elif key == ord('r') or key == ord('R'):
            is_recording = not is_recording
            cam_worker.enqueue_action("start_rec" if is_recording else "stop_rec")
            last_action_msg = f"Manual Video: {'REC' if is_recording else 'STOP'}"

    cam_worker.stop()
    cap.release()
    cv2.destroyAllWindows()
    try:
        detector.close()
    except:
        pass
    print("\nSistem kontrol gestur dimatikan.")

if __name__ == "__main__":
    main()

