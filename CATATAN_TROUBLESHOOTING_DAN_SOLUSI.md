# Catatan Permasalahan, Analisis Teknis, dan Solusi (Referensi Laporan Tugas Akhir)

**Judul Tugas Akhir:**  
> **KONTROL PARAMETER KAMERA BERBASIS HAND GESTURE MENGGUNAKAN MEDIAPIPE-LSTM PADA PERANGKAT EDGE**

**Penulis:** Hilmy Abid Syafi Abiyyu (NRP 5024 23 1029) — Teknik Komputer FTEIC ITS

Dokumen ini merangkum seluruh kendala teknis, tantangan integrasi perangkat keras/lunak, serta solusi implementatif yang ditemukan selama proses pengembangan dan pengujian sistem untuk dijadikan bahan dokumentasi pada laporan Tugas Akhir (Bab 3 & Bab 4).

---

## Ringkasan Daftar Permasalahan & Solusi

| No | Kategori | Permasalahan Utama | Solusi Terverifikasi | Modul Terkait |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **AI & Inferensi** | Prediksi real-time terlalu sensitif (*glitch* 1-frame) & tertukar | Temporal smoothing EMA ($\alpha=0.6$), konfirmasi 3 frame berurutan, *buffer flush* | [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py) |
| 2 | **Preprocessing** | Justifikasi normalisasi $p'_i = p_i - p_0$ vs $\text{Frame}_t - \text{Frame}_{t-1}$ | Pertahankan $p_i - p_0$ untuk menjaga pose jari + simpan video `.mp4` mentah untuk *ablation study* | [data_collector.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/data_collector.py), [extract_dataset_from_videos.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/extract_dataset_from_videos.py) |
| 3 | **Model Edge** | Gagal konversi LSTM ke TFLite (`TensorListReserve` op) | Gunakan `unroll=True` pada layer LSTM agar menjadi 100% *Pure TFLite Builtins* | [train_lstm.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/train_lstm.py) |
| 4 | **Interaksi HCI** | Sistem Lock membatasi pengujian cepat seluruh gestur | Tambah toggle Bypass Lock (`ENABLE_LOCK_SYSTEM` / tombol keyboard `B`) | [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py) |
| 5 | **Environment OS** | `pip install gphoto2` gagal di OS Windows | Comment `# gphoto2` di `requirements.txt`; gunakan khusus di Linux/WSL2/Raspberry Pi | [requirements.txt](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/requirements.txt) |
| 6 | **USB Passthrough** | Webcam laptop tidak muncul di `usbipd` & webcam USB gagal attach (`Device busy`) | Gunakan webcam USB eksternal (`1-1`) + `bind --force` + cabut-colok ulang kabel USB | PowerShell `usbipd-win` |
| 7 | **Izin Linux USB** | Error `/dev/video0: Permission denied` di WSL | Beri izin `sudo chmod 666 /dev/video*`, tambah grup `video`, atau aturan `udev` | WSL2 Ubuntu |
| 8 | **Stream Video USB** | OpenCV V4L2 macet (`select() timeout`) saat streaming lewat `usbipd` | Paksa format terkompresi `MJPG`, `BUFFERSIZE = 1`, dan `FPS = 30` pada `open_camera()` | [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py) |
| 9 | **GUI Display WSLg** | OpenCV Qt crash: plugin `xcb` gagal dimuat (`libSM.so.6` tidak ada) | Identifikasi via `QT_DEBUG_PLUGINS=1` & `ldd`, install paket `libsm6`, `libxcb-*`, `libgl1` | WSLg X11/Wayland |
| 10 | **Integrasi Kamera** | Layar Sony A5000 macet di *"Connecting..."* & potensi webcam *freeze* saat capture | Gunakan mode `PC Remote`, sinkronisasi `get_config_choices()`, dan `CameraWorker` thread asinkron | [camera_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/camera_control.py), [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py) |
| 11 | **MediaPipe Timestamp** | Crash mendadak `ValueError: Input timestamp must be monotonically increasing` | Gunakan `time.monotonic()` + penjagaan `timestamp_ms > last_timestamp_ms` pada seluruh skrip webcam | [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py), [data_collector.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/data_collector.py), [test_hand_tracking.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/test_hand_tracking.py) |

---

## Rincian Masalah, Analisis Penyebab, dan Solusi

### 1. Ketidakstabilan Inferensi Real-Time (Sensitif, Flicker, & Tertukar)
* **Gejala:** Pada evaluasi *offline* (`run_001`), akurasi pengujian mencapai 100%, namun saat diuji secara *real-time* di webcam, deteksi terasa terlalu sensitif, sering tertukar antar-gestur, dan beberapa gerakan sulit dikenali.
* **Akar Masalah:**
  1. **Single-Frame Trigger pada Sliding Window:** Antrean 20-frame selalu bergeser setiap 50 ms. Saat tangan berpindah dari pose santai ke gestur aktif, jendela waktu berisi campuran frame *idle* dan frame awal gerak yang memicu lonjakan probabilitas sesaat (*transient spike*) pada 1 frame tunggal.
  2. **Stitched Buffer Bug:** Saat tangan keluar dari frame webcam, kode awal hanya menghapus 1 frame tiap 50 ms (`popleft()`). Saat tangan masuk kembali, frame lama tersambung dengan gerakan baru membentuk sekuens hibrida yang membingungkan LSTM.
  3. **Tanpa Buffer Flush Setelah Aksi Diskrit:** Sisa 19 frame gestur (misal `snap_photo`) tetap berada di buffer sehingga gerakan tangan kembali ke posisi rileks terbaca sebagai gestur palsu.
  4. **Skala Dataset Awal Masih Kecil:** 21 sampel per kelas (`run_001`, 189 total sampel) belum cukup menampung variasi tempo/kecepatan gerakan manusia.
* **Solusi:**
  * Menerapkan **Exponential Moving Average (EMA)** dengan `EMA_ALPHA = 0.6` untuk menghaluskan output probabilitas softmax antar-frame.
  * Menerapkan **Consecutive Frame Confirmation** (`CONSECUTIVE_FRAMES = 3` atau $\sim 150\text{ ms}$ konsisten di atas `CONFIDENCE_THRESHOLD = 0.75`) sebelum mengeksekusi aksi.
  * Menambahkan **Instant Buffer Flush (`sliding_window.clear()`)** saat tangan tidak terdeteksi maupun segera setelah aksi diskrit selesai.
  * Memperluas dataset (pada `run_002` mencapai **441 sampel**, menghasilkan Test Accuracy **95,52%** dan Macro F1 **0,9645**; serta terus ditambah ke 60+ sampel/kelas dengan arsip video mentah di `raw_videos/`).

---

### 2. Diskusi Preprocessing: Normalisasi Wrist ($p'_i = p_i - p_0$) vs Delta Antar-Frame ($\text{Frame}_t - \text{Frame}_{t-1}$)
* **Konteks Permasalahan:** Koordinat asli MediaPipe bergantung pada area piksel layar webcam. Saat bimbingan muncul opsi menormalisasi menggunakan selisih antar-frame ($\text{Frame}_t - \text{Frame}_{t-1}$) agar bebas posisi piksel layar (*translation invariance*).
* **Analisis Perbandingan:**
  * **$\vec{p}'_i = \vec{p}_i - \vec{p}_0$ (Normalisasi Spasial terhadap Wrist):** Menghapus ketergantungan koordinat piksel webcam di setiap frame sekaligus **mempertahankan informasi bentuk jari** meskipun tangan sedang melambat atau diam (krusial untuk `idle`, `record_video` ✌️, `lock_unlock` ✊, dan `snap_photo` 🤏). Pola pergerakan antar-waktu tetap dipelajari oleh lapisan **LSTM** dari urutan 20 frame.
  * **$\text{Frame}_t - \text{Frame}_{t-1}$ (Selisih Temporal murni):** Efektif membaca pergeseran translasi global tangan, namun jika dipakai sendirian tanpa $p_i - p_0$, nilai seluruh fitur menjadi nol $(0,0,0)$ saat pose jari ditahan diam sehingga bentuk jari tidak dapat dibedakan.
* **Solusi:** Mempertahankan rumus $p'_i = p_i - p_0$ agar konsisten dengan Proposal Bab 3, sembari tetap mengarsipkan **video mentah `.mp4` (20 FPS)** melalui [data_collector.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/data_collector.py) dan menyediakan [extract_dataset_from_videos.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/extract_dataset_from_videos.py) sehingga eksperimen ulang (*ablation study*) tidak memerlukan perekaman ulang di kamera.

---

### 3. Error Konversi LSTM ke TensorFlow Lite (`TensorListReserve`)
* **Gejala:** Konversi model Keras Stacked LSTM ke format TFLite FP16 gagal dengan pesan `'tf.TensorListReserve' op requires element_shape to be static` akibat loop dinamis default pada layer LSTM Keras 3.
* **Solusi:** Menambahkan parameter **`unroll=True`** pada `LSTM_Layer_1` dan `LSTM_Layer_2` di fungsi `build_stacked_lstm_model()` pada [train_lstm.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/train_lstm.py#L197-L205). Hasilnya model berhasil terkonversi menjadi **Pure TFLite Builtins FP16** berukuran **269,9 KB** tanpa memerlukan *Flex delegate* (siap dijalankan ringan di Raspberry Pi).
* **Pelacakan Eksperimen:** Dibangun sistem pencatatan otomatis ke folder terisolasi `runs/run_XXX_YYYYMMDD_HHMM/` serta rekapitulasi [runs/experiments_history.md](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/runs/experiments_history.md) dan `runs/experiments_history.csv` agar hasil pelatihan lama (`run_001`, `run_002`, dst.) tidak pernah tertimpa saat model dilatih ulang.

---

### 4. Penambahan Mode Bypass untuk Fitur Safety Lock (HCI)
* **Gejala:** Pada tahap pengujian fungsional cepat, mekanisme *2-Step Safety Guard* dan *Lock* mengharuskan pengguna membuka kunci dengan gestur kepalan (`lock_unlock`) sebelum mengontrol parameter atau menghentikan rekaman video.
* **Solusi:** Menambahkan konfigurasi `ENABLE_LOCK_SYSTEM` serta tombol pintasan keyboard **`B`** pada [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py) untuk menyalakan/mematikan sistem *lock* secara dinamis (*Bypass Mode*) dan menampilkannya secara jelas di HUD.

---

### 5. Ketidakcocokan Instalasi `gphoto2` pada Lingkungan Windows (`requirements.txt`)
* **Gejala:** Instalasi dependensi `pip install gphoto2` selalu gagal di Windows karena pustaka Python tersebut membungkus library C sistem Linux `libgphoto2` yang bergantung pada stack USB POSIX/Linux.
* **Solusi:** Menandai `# gphoto2` sebagai komentar pada [requirements.txt](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/requirements.txt#L15-L16) agar lingkungan pengembangan Windows (MediaPipe, TensorFlow, OpenCV) dapat di-install tanpa error, sedangkan untuk lingkungan Linux/WSL2/Raspberry Pi dipasang melalui `sudo apt install libgphoto2-dev && pip install gphoto2`.

---

### 6. Kendala Passthrough USB ke WSL2 Menggunakan `usbipd-win`
* **Gejala & Penyebab:**
  1. **Webcam Internal Laptop Tidak Terdeteksi di `usbipd list`:** Modul kamera bawaan laptop modern umumnya terhubung melalui jalur internal non-USB (PCIe/MIPI), sehingga tidak dapat diteruskan lewat *USB-over-IP*.
  2. **Error `Attach Request failed - Device busy (exported)` pada Webcam Eksternal:** Saat webcam USB eksternal (`NYK NEMESIS, NYK NEMESIS USB MIC`, BUSID `1-1`) dicoba di-attach, sistem Windows menahan antarmuka audio/kamera-nya. Ketika dijalankan `usbipd bind --busid 1-1 --force`, muncul peringatan `"A reboot may be required"` (`StubInstanceId: null`).
  3. **Koneksi Kamera Sony Putus saat Capture / USB Reset:** Kamera Sony melakukan reset USB sesaat pada kondisi tertentu sehingga koneksi WSL terputus jika tidak dipantau ulang.
* **Solusi:**
  * Menggunakan **Webcam USB Eksternal** (`NYK NEMESIS`) agar terdeteksi sebagai perangkat USB standar di `usbipd list`.
  * Melakukan `usbipd unbind --busid 1-1; usbipd bind --busid 1-1 --force`, kemudian **mencabut dan mencolokkan ulang kabel USB webcam ke port yang sama** agar Windows memuat driver stub `usbipd` tanpa harus me-restart laptop.
  * Menggabungkan perintah attach webcam dan kamera Sony dalam 1 baris PowerShell dengan `--auto-attach` berjaga pada kamera Sony:
    ```powershell
    usbipd attach --wsl --busid 1-1; usbipd attach --wsl --busid 1-5 --auto-attach
    ```
  * *(Catatan Deployment Edge)*: Saat dipindahkan ke **Raspberry Pi OS (Linux native)** nanti, `usbipd` **tidak diperlukan sama sekali** karena kamera dan webcam langsung terpasang ke port USB Linux secara langsung (*plug-and-play*).

---

### 7. Penolakan Izin Akses Webcam di WSL2 (`Permission denied`)
* **Gejala:** Setelah webcam USB masuk ke WSL2, OpenCV gagal membukanya dengan pesan:
  `Cannot open video device /dev/video0: Permission denied` dan `/dev/video1: Permission denied`.
* **Solusi:** Memberikan izin baca/tulis pada node device video Linux dan memasukkan user ke grup `video`:
  ```bash
  sudo chmod 666 /dev/video*
  sudo usermod -aG video $USER
  ```
  Serta opsi aturan `udev` (`/etc/udev/rules.d/99-webcam.rules`) untuk otomasi izin saat *systemd* aktif.

---

### 8. Stream Video Webcam Macet (`select() timeout`) pada V4L2 WSL2
* **Gejala:** Perangkat `/dev/video0` berhasil dibuka OpenCV, namun fungsi `cap.read()` terus menunggu hingga habis waktu setiap 10 detik (`tryIoctl VIDEOIO(V4L2:/dev/video0): select() timeout`) sehingga jendela GUI `cv2.imshow()` tidak pernah terbuka.
* **Akar Masalah:** Secara default, backend V4L2 OpenCV menegosiasikan format video mentah tidak terkompresi (`YUYV`) yang terlalu berat melewati jaringan virtual `usbipd`.
* **Solusi:** Pada fungsi `open_camera()` di [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py#L77-L92), sistem Linux/WSL/Raspberry Pi dikonfigurasi secara eksplisit sebelum mengatur resolusi untuk memakai format terkompresi **`MJPG`** (`CAP_PROP_FOURCC`), `CAP_PROP_BUFFERSIZE = 1`, dan `CAP_PROP_FPS = 30`. Hasilnya aliran video langsung lancar dan MediaPipe memproses frame tanpa timeout.

---

### 9. Kegagalan Plugin GUI Qt `xcb` OpenCV pada WSLg (`libSM.so.6`)
* **Gejala:** Setelah stream video berjalan, program crash saat memanggil `cv2.imshow()` dengan pesan:
  `qt.qpa.plugin: Could not load the Qt platform plugin "xcb" ... Aborted (core dumped)`.
* **Diagnosis:** Dengan menjalankan `QT_DEBUG_PLUGINS=1`, ditemukan error spesifik pada `libqxcb.so`:
  `(libSM.so.6: cannot open shared object file: No such file or directory)`.
* **Solusi:** Menginstal pustaka sistem X11/XCB yang diperlukan OpenCV Qt di Ubuntu WSL:
  ```bash
  sudo apt update && sudo apt install -y libxcb-cursor0 libxcb-xinerama0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-render-util0 libxcb-shape0 libxcb-xfixes0 libgl1 libsm6 libice6 libxrender1 libfontconfig1
  ```
  Setelah itu jendela antarmuka OpenCV tampil normal melalui WSLg (`DISPLAY=:0`).

---

### 10. Integrasi Kamera Fisik Sony ILCE-5000 (Fase 6) & Layar *"Connecting..."*
* **Gejala:**
  1. Saat kamera Sony dicolok ke WSL dalam mode `PC Remote` dan skrip pengenalan gestur dijalankan, layar kamera tetap bertahan di tulisan *"Connecting..."*.
  2. Panggilan USB PTP `libgphoto2` bersifat *blocking* (terutama `capture_photo(download=True)` yang menunggu file selesai ditulis dan diunduh), yang berisiko membekukan *main thread* webcam 20 FPS.
  3. Daftar nilai parameter pada simulasi awal (`"f/2.8"`, `"1/125s"`) berbeda format string-nya dengan nilai resmi yang diterima Sony ILCE-5000 (`"2.8"`, `"1/125"`).
* **Solusi:**
  * Memastikan pengaturan menu kamera Sony ILCE-5000 diset ke **USB Connection: `PC Remote`** (bukan `MTP` atau `Mass Storage`), menggunakan kabel micro-USB yang mendukung jalur data, serta memakai mode dial **`M` (Manual)** agar ISO/Aperture/Shutter tidak terkunci.
  * Menambahkan `get_config_choices()` pada [camera_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/camera_control.py#L48-L55) untuk membaca daftar pilihan parameter asli langsung dari kamera Sony saat startup.
  * Mengimplementasikan kelas **`CameraWorker`** di [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py#L105-L249) menggunakan *background worker thread* asinkron (`queue.Queue`) dengan mekanisme *coalescing* nilai terbaru saat scroll cepat, kontrol Power Zoom ditandai `[Bypass Sony A5000]` sesuai batasan firmware, serta *auto-fallback* ke Mode Simulasi bila kamera fisik tidak terdeteksi (atau via argumen `--sim`).

---

### 11. Crash Mendadak MediaPipe (`Input timestamp must be monotonically increasing`)
* **Gejala:** Saat sistem sudah berjalan dan berhasil mengirim perintah (misal `Set iso to 160`), program tiba-tiba berhenti dengan error `ValueError: Input timestamp must be monotonically increasing` pada `detector.detect_for_video()`, lalu memicu `atexit` memanggil `Camera disconnected.`.
* **Akar Masalah:** Kode sebelumnya memakai `time.time()` yang dapat mengalami penyesuaian jam mundur sesaat (*clock sync* WSL2 dengan Windows), maupun menghasilkan angka milidetik bulat yang sama dua kali berturut-turut jika dua frame webcam terbaca dalam rentang `< 1 ms`. Mode `VIDEO` MediaPipe mewajibkan setiap frame memiliki nilai `timestamp_ms` yang **strictly increasing** (`timestamp_ms > last_timestamp_ms`).
* **Solusi:** Mengganti sumber waktu menjadi **`time.monotonic()`** (tahan terhadap perubahan jam sistem) disertai penjagaan `if timestamp_ms <= last_timestamp_ms: timestamp_ms = last_timestamp_ms + 1` di [main_gesture_control.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/main_gesture_control.py#L350-L361), [data_collector.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/data_collector.py#L245-L249), dan [test_hand_tracking.py](file:///c:/Hilmy's/Git/camera-control-using-hand-gestures/test_hand_tracking.py#L90-L95).

---

## Catatan Tambahan untuk Deployment Perangkat Edge (Raspberry Pi)
Berdasarkan evaluasi pengembangan di atas, hal berikut perlu diperhatikan saat menjalankan sistem pada perangkat target Raspberry Pi:
1. **Nonaktifkan Auto-Mount Desktop (`gvfs`):** Pada Raspberry Pi OS Desktop, File Manager dapat mengunci port USB kamera Sony saat dicolok sehingga `gphoto2` gagal melakukan *claim* USB. Jalankan `gio mount -s gphoto2` sebelum memulai program Python.
2. **Suplai Daya Portabel (Baterai / Power Bank):**
   * Gunakan Power Bank/regulator yang stabil di **5V / 3A** (Raspberry Pi 4) atau **5V / 5A USB-PD** (Raspberry Pi 5) dengan kabel USB-C pendek agar terhindar dari *undervoltage*.
   * Matikan pengaturan **`USB Power Supply` -> `Off`** pada menu kamera Sony ILCE-5000 agar kamera tidak ikut menyedot daya dari port USB Raspberry Pi untuk mengisi baterainya sendiri.
   * Validasi kestabilan tegangan sistem pada beban penuh menggunakan perintah `vcgencmd get_throttled` (`0x0` menandakan suplai daya 100% stabil).

