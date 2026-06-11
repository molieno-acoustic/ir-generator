import sys
import os
import numpy as np
import cv2
import pyqtgraph as pg
import soundfile as sf
from scipy import signal
import sounddevice as sd

from PySide6.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
                               QPushButton, QFileDialog, QSlider, QSplitter, QLabel, 
                               QTableWidget, QTableWidgetItem, QHeaderView, QComboBox)
from PySide6.QtGui import QImage, QPainter, QPixmap, QColor, QPen, QPolygonF
from PySide6.QtCore import Qt, QPointF, QTimer

# =====================================================================
# 1. 音響解析エンジン
# =====================================================================
class AmbisonicsAnalyzer:
    def __init__(self, grid_size=1000):
        self.grid_size = grid_size
        self.grid_azi, self.grid_elev = self._generate_fibonacci_sphere(grid_size)
        self.grid_sh = self._compute_sn3d_sh(self.grid_azi, self.grid_elev)
        self.grid_sh_norm = self.grid_sh / np.linalg.norm(self.grid_sh, axis=1, keepdims=True)

    def _generate_fibonacci_sphere(self, samples):
        indices = np.arange(0, samples, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / samples)
        theta = np.pi * (1 + 5**0.5) * indices
        return (theta % (2 * np.pi)) - np.pi, np.pi / 2 - phi

    def _compute_sn3d_sh(self, azi, elev):
        sin_a, cos_a = np.sin(azi), np.cos(azi)
        sin_e, cos_e = np.sin(elev), np.cos(elev)
        sin_2a, cos_2a = np.sin(2*azi), np.cos(2*azi)
        sin_2e, cos_2e = np.sin(2*elev), np.cos(2*elev)
        sh = np.zeros((len(azi), 9))
        sh[:, 0] = 1.0                                          
        sh[:, 1] = sin_a * cos_e                                
        sh[:, 2] = sin_e                                        
        sh[:, 3] = cos_a * cos_e                                
        sh[:, 4] = (np.sqrt(3)/2) * sin_2a * (cos_e**2)         
        sh[:, 5] = (np.sqrt(3)/2) * sin_a * sin_2e              
        sh[:, 6] = 0.5 * (3 * (sin_e**2) - 1)                   
        sh[:, 7] = (np.sqrt(3)/2) * cos_a * sin_2e              
        sh[:, 8] = (np.sqrt(3)/2) * cos_2a * (cos_e**2)         
        return sh

    def extract_reflections(self, data_9ch, sample_indices):
        if len(sample_indices) == 0: return []
        S = data_9ch[sample_indices, :]
        S_norm = S / np.clip(np.linalg.norm(S, axis=1, keepdims=True), 1e-12, None)
        coherence_matrix = np.dot(S_norm, self.grid_sh_norm.T)
        
        results = []
        for i, s_idx in enumerate(sample_indices):
            best_idx = np.argmax(coherence_matrix[i])
            results.append({
                'index': s_idx,
                'azi': self.grid_azi[best_idx],
                'elev': self.grid_elev[best_idx],
                'coherence': coherence_matrix[i, best_idx]
            })
        return results

# =====================================================================
# 2. 360度パノラマ・可聴化ビューア
# =====================================================================
class ThetaViewerWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.pan, self.tilt, self.zoom = 0.0, 0.0, 1.0     
        self.panorama = None
        self.img_h, self.img_w = 0, 0
        self.r, self.x_r, self.y_r = None, None, None
        self.vx, self.vy, self.vz = None, None, None
        self.qpixmap = None
        
        self.last_mouse_pos = None
        self.mouse_press_pos = None

        self.reflections = []
        self.current_time = 0.0
        self.audio_duration = 1.0
        self.is_manual_mode = False 

        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.load_image(None)

    def load_image(self, path):
        img = None
        if path:
            try:
                img = cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            except Exception as e: print(f"画像エラー: {e}")
        if img is None:
            img = np.zeros((1024, 2048, 3), dtype=np.uint8)
            grid = 128
            for y in range(0, 1024, grid):
                for x in range(0, 2048, grid):
                    img[y:y+grid, x:x+grid] = (200, 200, 200) if (x//grid + y//grid) % 2 == 0 else (50, 50, 50)
            img[508:516, :] = (255, 50, 50)
        self.panorama = img
        self.img_h, self.img_w = self.panorama.shape[:2]
        self.update_cache_grid(self.width(), self.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.update_cache_grid(event.size().width(), event.size().height())

    def update_cache_grid(self, w, h):
        if w == 0 or h == 0: return
        xx, yy = np.meshgrid(np.linspace(-1, 1, w) * (w / h), np.linspace(-1, 1, h))
        self.r = np.clip(np.sqrt(xx**2 + yy**2), 1e-5, None)
        self.x_r, self.y_r = xx / self.r, yy / self.r
        self.update_rays()

    def update_rays(self):
        if self.r is None: return
        k = 1.0 if self.zoom >= 1.0 else max(self.zoom ** 2, 0.0001) 
        theta_proj = (1.0 / k) * np.arctan(k * self.r / self.zoom)
        self.valid_mask = theta_proj <= (np.pi * 0.8)
        self.vx, self.vy, self.vz = np.sin(theta_proj) * self.x_r, np.sin(theta_proj) * self.y_r, np.cos(theta_proj)
        self.render_view()

    def render_view(self):
        if self.vx is None or self.panorama is None: return
        cos_t, sin_t = np.cos(self.tilt), np.sin(self.tilt)
        cos_p, sin_p = np.cos(self.pan), np.sin(self.pan)
        
        vy_1 = self.vy * cos_t - self.vz * sin_t
        vz_1 = self.vy * sin_t + self.vz * cos_t
        vx_1 = self.vx
        
        vx_2 = vx_1 * cos_p + vz_1 * sin_p
        vy_2 = vy_1
        vz_2 = -vx_1 * sin_p + vz_1 * cos_p
        
        lon, lat = np.arctan2(vx_2, vz_2), np.arcsin(np.clip(vy_2, -1.0, 1.0))
        u, v = (lon / (2 * np.pi) + 0.5) * (self.img_w - 1), (0.5 + lat / np.pi) * (self.img_h - 1)
        
        view_img = cv2.remap(self.panorama, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if hasattr(self, 'valid_mask'): view_img[~self.valid_mask] = (0, 0, 0)
        h, w, c = view_img.shape
        self.qpixmap = QPixmap.fromImage(QImage(view_img.data, w, h, w*c, QImage.Format_RGB888))
        self.update()

    # 💡 【完全修正】: 世界空間ベクトルの縦軸(vy_2)の符号を正しく直し、ねじれを解消
    def project_3d_to_2d(self, azi, elev):
        w, h = self.width(), self.height()
        aspect = w / h if h != 0 else 1.0
        zoom, k = self.zoom, 1.0 if self.zoom >= 1.0 else max(self.zoom ** 2, 0.0001)
        
        cos_p, sin_p = np.cos(self.pan), np.sin(self.pan)
        cos_t, sin_t = np.cos(self.tilt), np.sin(self.tilt)

        vx_2 = np.cos(elev) * np.sin(azi)
        vy_2 = np.sin(elev) # ➔ ここを正しく修正しました
        vz_2 = np.cos(elev) * np.cos(azi)

        # 1. pan回転の逆変換
        vx_1 = vx_2 * cos_p - vz_2 * sin_p
        vz_1 = vx_2 * sin_p + vz_2 * cos_p
        vy_1 = vy_2

        # 2. tilt回転の逆変換
        vx_cam = vx_1
        vy_cam = vy_1 * cos_t + vz_1 * sin_t
        vz_cam = -vy_1 * sin_t + vz_1 * cos_t

        if vz_cam <= 0.0: return None 
        r_cam = max(np.sqrt(vx_cam**2 + vy_cam**2), 1e-5)
        theta = np.arctan2(r_cam, vz_cam)
        if theta > (np.pi * 0.8): return None

        r_norm = (zoom * np.tan(k * theta)) / k
        return ((r_norm * (vx_cam / r_cam)) / aspect + 1.0) / 2.0 * w, ((r_norm * (vy_cam / r_cam)) + 1.0) / 2.0 * h

    def paintEvent(self, event):
        if not self.qpixmap: return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.drawPixmap(0, 0, self.qpixmap)

        if not self.reflections: return

        for ref in self.reflections:
            t_ref, db, delay = ref['time'], ref['db'], ref.get('delay_ms', 0.0)
            
            if not self.is_manual_mode:
                if t_ref > self.current_time:
                    continue 
            
            pos_2d = self.project_3d_to_2d(ref['azi'], ref['elev'])
            if pos_2d is None: continue
            px, py = pos_2d

            order = ref.get('order', 1) 
            coh = ref.get('coherence', 1.0) 
            is_direct = (order == 1) and (not self.is_manual_mode)

            # ドットのサイズ
            norm_level = max(0.0, (db + 80) / 80.0)
            base_size = 12.0 + (norm_level ** 3) * 45.0
            opacity_factor = max(0.7, min(1.0, coh)) 

            if is_direct:
                color = QColor(255, 215, 0) 
            else:
                hue = int(min(50.0, delay) / 50.0 * 160.0) 
                color = QColor.fromHsv(hue, 240, 255)

            alpha = int(255 * opacity_factor)
            painter.setBrush(QColor(color.red(), color.green(), color.blue(), alpha))
            
            pen_color = QColor(Qt.black)
            pen_color.setAlpha(int(255 * opacity_factor))
            painter.setPen(QPen(pen_color, 1 if base_size < 15 else 2))
            
            if is_direct:
                poly = QPolygonF([QPointF(px, py - base_size/1.2), QPointF(px + base_size/1.2, py), QPointF(px, py + base_size/1.2), QPointF(px - base_size/1.2, py)])
                painter.drawPolygon(poly)
            else:
                painter.drawEllipse(QPointF(px, py), base_size/2, base_size/2)

            font_size = 14 if is_direct else max(10, int(base_size * 0.4))
            font = painter.font(); font.setPointSize(font_size); font.setBold(True)
            painter.setFont(font)
            
            text_x, text_y = int(px + base_size/2 + 4), int(py + 4)
            shadow_color = QColor(Qt.black); shadow_color.setAlpha(int(255 * opacity_factor))
            text_color = QColor(Qt.white); text_color.setAlpha(int(255 * opacity_factor))
            
            lbl = f"#{order}" if not self.is_manual_mode else "MANUAL"
            painter.setPen(QPen(shadow_color, 2))
            painter.drawText(text_x + 1, text_y + 1, lbl)
            painter.setPen(QPen(text_color))
            painter.drawText(text_x, text_y, lbl)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_mouse_pos = event.position().toPoint()
            self.mouse_press_pos = event.position().toPoint()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            release_pos = event.position().toPoint()
            if self.mouse_press_pos and (release_pos - self.mouse_press_pos).manhattanLength() < 5:
                closest_ref, min_dist = None, float('inf')
                for ref in self.reflections:
                    pos_2d = self.project_3d_to_2d(ref['azi'], ref['elev'])
                    if pos_2d is None: continue
                    dist = np.hypot(pos_2d[0] - release_pos.x(), pos_2d[1] - release_pos.y())
                    if dist < 20 and dist < min_dist:
                        min_dist, closest_ref = dist, ref
                
                if closest_ref and hasattr(self, 'main_window'):
                    self.main_window.sync_to_reflection(closest_ref.get('order', 1))
            self.last_mouse_pos = None

    def mouseMoveEvent(self, event):
        if self.last_mouse_pos is not None:
            current_pos = event.position().toPoint()
            dx, dy = current_pos.x() - self.last_mouse_pos.x(), current_pos.y() - self.last_mouse_pos.y()
            sens = (1.0 / self.zoom) / self.width() * 2.0
            self.pan, self.tilt = (self.pan - dx * sens + np.pi) % (2 * np.pi) - np.pi, np.clip(self.tilt + dy * sens, -np.pi/2 + 0.01, np.pi/2 - 0.01)
            self.last_mouse_pos = current_pos
            self.render_view()

    def wheelEvent(self, event):
        self.zoom = np.clip(self.zoom * (1.15 if event.angleDelta().y() > 0 else (1/1.15)), 0.1, 5.0) 
        self.update_rays()

# =====================================================================
# 3. メインウィンドウ（波形・UI統合）
# =====================================================================
class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phase 3: High-Res Wave-SDM Analyzer")
        self.resize(1300, 850)
        
        self.fs = None
        self.duration = 0.0
        self.reflections = [] 
        self.raw_data = None 
        self.analyzer = AmbisonicsAnalyzer(grid_size=1000)
        self.is_playing = False
        self.env_db_cache = None  
        
        main_layout = QVBoxLayout(self)
        
        self.info_label = QLabel("画像: 未読み込み  |  音声: 未読み込み")
        self.info_label.setStyleSheet("font-weight: bold; font-size: 14px; padding: 5px;")
        main_layout.addWidget(self.info_label)
        
        v_splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(v_splitter, stretch=1)
        
        self.viewer = ThetaViewerWidget()
        self.viewer.main_window = self 
        v_splitter.addWidget(self.viewer)
        
        h_splitter = QSplitter(Qt.Horizontal)
        v_splitter.addWidget(h_splitter)
        v_splitter.setSizes([600, 300])
        
        # 波形グラフパネル
        wave_panel = QWidget()
        wave_layout = QVBoxLayout(wave_panel)
        wave_layout.setContentsMargins(0,0,0,0)
        
        self.plot_widget = pg.PlotWidget()
        self.plot_widget.setLabel('left', 'Level', units='dB')
        self.plot_widget.setLabel('bottom', 'Time', units='s')
        self.plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self.plot_widget.setYRange(-80, 0)
        
        self.plot_curve = self.plot_widget.plot(pen=pg.mkPen('c', width=1))
        self.peak_scatter = pg.ScatterPlotItem(size=8, pen=pg.mkPen(None), brush=pg.mkBrush(255, 50, 50, 200))
        self.plot_widget.addItem(self.peak_scatter)
        
        self.cursor_line = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen('y', width=3))
        self.cursor_line.sigDragged.connect(self.on_cursor_dragged)
        self.plot_widget.addItem(self.cursor_line)
        self.plot_widget.scene().sigMouseClicked.connect(self.on_plot_clicked)

        wave_layout.addWidget(self.plot_widget)
        
        ctrl_layout = QHBoxLayout()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 10000)
        self.slider.valueChanged.connect(self.on_slider_moved)
        ctrl_layout.addWidget(self.slider)
        
        self.btn_play = QPushButton("▶ 再生")
        self.btn_play.clicked.connect(self.toggle_playback)
        ctrl_layout.addWidget(self.btn_play)
        
        self.btn_manual = QPushButton("📌 カーソル位置で手動マッピング")
        self.btn_manual.setStyleSheet("background-color: #E91E63; color: white; font-weight: bold;")
        self.btn_manual.clicked.connect(self.manual_mapping)
        ctrl_layout.addWidget(self.btn_manual)
        
        self.btn_reset_cam = QPushButton("📷 正面リセット (0,0)")
        self.btn_reset_cam.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        self.btn_reset_cam.clicked.connect(self.reset_camera)
        ctrl_layout.addWidget(self.btn_reset_cam)
        
        wave_layout.addLayout(ctrl_layout)

        psycho_layout = QHBoxLayout()
        
        psycho_layout.addWidget(QLabel("方向解析バンド:"))
        self.band_combo = QComboBox()
        self.band_combo.addItems(["ALL (Full)", "Low (<500Hz)", "Mid (500-2kHz)", "High-Limit (2-4kHz)", "Aliasing-Zone (>4kHz)"])
        self.band_combo.setCurrentText("Mid (500-2kHz)") 
        self.band_combo.currentTextChanged.connect(self.analyze_audio)
        psycho_layout.addWidget(self.band_combo)
        
        psycho_layout.addSpacing(20)
        
        psycho_layout.addWidget(QLabel("ジャンプ:"))
        btn_1ms = QPushButton("1ms"); btn_1ms.clicked.connect(lambda: self.seek_relative(0.001))
        btn_20ms = QPushButton("20ms"); btn_20ms.clicked.connect(lambda: self.seek_relative(0.020))
        btn_50ms = QPushButton("50ms"); btn_50ms.clicked.connect(lambda: self.seek_relative(0.050))
        psycho_layout.addWidget(btn_1ms); psycho_layout.addWidget(btn_20ms); psycho_layout.addWidget(btn_50ms)
        psycho_layout.addStretch()
        wave_layout.addLayout(psycho_layout)
        
        h_splitter.addWidget(wave_panel)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["#", "遅延(ms)", "レベル(dB)", "方位角(°)", "純度"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemSelectionChanged.connect(self.on_table_selection)
        h_splitter.addWidget(self.table)
        h_splitter.setSizes([700, 300])

        btn_layout = QHBoxLayout()
        btn_img = QPushButton("1. パノラマ画像読込"); btn_img.clicked.connect(self.load_image_dialog)
        btn_wav = QPushButton("2. HOA音声読込"); btn_wav.clicked.connect(self.load_wav_dialog)
        btn_bin = QPushButton("▶ 擬似バイノーラルで聴く"); btn_bin.clicked.connect(self.play_binaural)
        btn_bin.setStyleSheet("background-color: #4CAF50; color: white;")
        for b in [btn_img, btn_wav, btn_bin]: 
            b.setFixedHeight(40); btn_layout.addWidget(b)
        main_layout.addLayout(btn_layout)

        self.play_timer = QTimer(self)
        self.play_timer.setInterval(33) 
        self.play_timer.timeout.connect(self.advance_playback)

    def load_image_dialog(self):
        fname, _ = QFileDialog.getOpenFileName(self, "画像を選択", "", "Images (*.jpg *.png)")
        if fname: self.viewer.load_image(fname); self.img_path = fname; self.update_info()

    def load_wav_dialog(self):
        fname, _ = QFileDialog.getOpenFileName(self, "音声を選択", "", "Audio (*.wav)")
        if not fname: return
        self.wav_path = fname; self.update_info()
        
        self.raw_data, self.fs = sf.read(fname)
        self.duration = len(self.raw_data[:, 0]) / self.fs
        
        self.analyze_audio()

    def update_info(self):
        img = os.path.basename(self.img_path) if hasattr(self, 'img_path') else "未"
        wav = os.path.basename(self.wav_path) if hasattr(self, 'wav_path') else "未"
        self.info_label.setText(f"画像: {img}  |  音声: {wav}")

    def _filter_data(self, data, band_type, fs):
        if band_type == "ALL (Full)":
            return data
        
        nyq = fs / 2.0
        if "Low" in band_type:
            b, a = signal.butter(4, 500.0 / nyq, btype='low')
        elif "Mid" in band_type:
            b, a = signal.butter(4, [500.0 / nyq, 2000.0 / nyq], btype='band')
        elif "High-Limit" in band_type:
            b, a = signal.butter(4, [2000.0 / nyq, 4000.0 / nyq], btype='band')
        elif "Aliasing-Zone" in band_type:
            cutoff = min(4000.0, nyq - 100.0)
            b, a = signal.butter(4, cutoff / nyq, btype='high')
        else:
            return data
            
        out = np.zeros_like(data)
        for ch in range(data.shape[1]):
            out[:, ch] = signal.filtfilt(b, a, data[:, ch])
        return out

    def analyze_audio(self, _=None):
        if self.raw_data is None: return
        self.viewer.is_manual_mode = False 
        
        w_ch = self.raw_data[:, 0]
        nyq = self.fs / 2.0
        
        cutoff_4k = min(4000.0, nyq - 100.0)
        b_4k, a_4k = signal.butter(4, cutoff_4k / nyq, btype='low')
        w_clean = signal.filtfilt(b_4k, a_4k, w_ch)
        
        w_energy = w_clean ** 2
        b_env, a_env = signal.butter(2, 160.0 / nyq, btype='low')
        env = signal.filtfilt(b_env, a_env, w_energy)
        
        env_db = 10 * np.log10(np.clip(env, 1e-12, None))
        self.env_db_cache = env_db
        
        time_axis = np.linspace(0, self.duration, len(env_db))
        self.plot_curve.setData(time_axis, env_db)
        self.plot_widget.setXRange(0, self.duration)
        
        peaks, _ = signal.find_peaks(env_db, prominence=2.0, distance=int(self.fs * 0.001))
        if len(peaks) == 0: return
        
        band_type = self.band_combo.currentText()
        filtered_data = self._filter_data(self.raw_data, band_type, self.fs)
        
        filtered_w_energy = filtered_data[:, 0] ** 2
        win_size = int(self.fs * 0.0015) 
        
        valid_refs_prep = []
        temp_true_indices = set()
        
        for p in peaks:
            start_idx = max(0, p - win_size)
            end_idx = min(len(filtered_w_energy), p + win_size)
            if start_idx < end_idx:
                local_max_idx = np.argmax(filtered_w_energy[start_idx:end_idx])
                true_idx = start_idx + local_max_idx
                
                if true_idx not in temp_true_indices:
                    temp_true_indices.add(true_idx)
                    valid_refs_prep.append({'env_index': p, 'true_index': true_idx})
                    
        valid_refs_prep = sorted(valid_refs_prep, key=lambda x: x['true_index'])
        if not valid_refs_prep: return
        
        true_indices = [r['true_index'] for r in valid_refs_prep]
        extracted = self.analyzer.extract_reflections(filtered_data, true_indices)
        
        valid_refs = []
        for i, res in enumerate(extracted):
            valid_refs.append({
                'env_index': valid_refs_prep[i]['env_index'],
                'true_index': valid_refs_prep[i]['true_index'],
                'azi': res['azi'],
                'elev': res['elev'],
                'coherence': res['coherence']
            })

        max_db = max([env_db[r['env_index']] for r in valid_refs])
        threshold_db = max_db - 15.0 
        
        direct_idx = 0
        for i, r in enumerate(valid_refs):
            if env_db[r['env_index']] >= threshold_db:
                direct_idx = i
                break
                
        self.reflections = valid_refs[direct_idx:]
        if not self.reflections: return

        self.direct_time = self.reflections[0]['true_index'] / self.fs
        
        scatter_t = [r['env_index'] / self.fs for r in self.reflections]
        scatter_db = [env_db[r['env_index']] for r in self.reflections]
        self.peak_scatter.setData(scatter_t, scatter_db)

        self.update_table_and_viewer()
        self.set_time(self.direct_time - 0.0005)

    def manual_mapping(self):
        if self.raw_data is None or self.env_db_cache is None: return
        self.viewer.is_manual_mode = True 
        
        t = self.cursor_line.value()
        idx = int(t * self.fs)
        idx = np.clip(idx, 0, len(self.raw_data) - 1)
        
        band_type = self.band_combo.currentText()
        filtered_data = self._filter_data(self.raw_data, band_type, self.fs)
        
        filtered_w_energy = filtered_data[:, 0] ** 2
        win_size = int(self.fs * 0.0015)
        start_idx = max(0, idx - win_size)
        end_idx = min(len(filtered_w_energy), idx + win_size)
        
        if start_idx < end_idx:
            true_idx = start_idx + np.argmax(filtered_w_energy[start_idx:end_idx])
        else:
            true_idx = idx
        
        res = self.analyzer.extract_reflections(filtered_data, [true_idx])
        if not res: return
        
        r = res[0]
        r['env_index'] = true_idx
        r['true_index'] = true_idx
        r['delay_ms'] = 0.0 
        
        self.direct_time = true_idx / self.fs
        self.reflections = [r]
        
        self.peak_scatter.setData([true_idx / self.fs], [self.env_db_cache[true_idx]])

        self.update_table_and_viewer()
        
        self.viewer.pan = r['azi']
        self.viewer.tilt = r['elev']
        self.viewer.render_view()

    def reset_camera(self):
        self.viewer.pan = 0.0
        self.viewer.tilt = 0.0
        self.viewer.render_view()
        
    def update_table_and_viewer(self):
        self.table.setRowCount(0)
        self.table.setRowCount(len(self.reflections))
        
        for i, r in enumerate(self.reflections):
            env_t = r['env_index'] / self.fs
            true_t = r['true_index'] / self.fs
            db = self.env_db_cache[r['env_index']]
            
            r['time'] = true_t 
            r['db'] = db
            r['order'] = i + 1
            if not self.viewer.is_manual_mode:
                r['delay_ms'] = (true_t - self.direct_time) * 1000.0
            
            self.table.setItem(i, 0, QTableWidgetItem(f"#{r['order']}"))
            self.table.setItem(i, 1, QTableWidgetItem(f"{r['delay_ms']:.2f}"))
            self.table.setItem(i, 2, QTableWidgetItem(f"{r['db']:.1f}"))
            self.table.setItem(i, 3, QTableWidgetItem(f"{np.degrees(r['azi']):.0f}°"))
            self.table.setItem(i, 4, QTableWidgetItem(f"{r.get('coherence', 1.0):.2f}"))

        self.viewer.audio_duration = self.duration
        self.viewer.reflections = self.reflections
        self.viewer.update()

    def on_plot_clicked(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not event.double():
            pos = event.scenePos()
            plot_item = self.plot_widget.plotItem
            if plot_item.sceneBoundingRect().contains(pos):
                vb = plot_item.vb
                mouse_point = vb.mapSceneToView(pos)
                t = mouse_point.x()
                if 0 <= t <= self.duration:
                    self.set_time(t, center_on_cursor=False)

    def on_cursor_dragged(self):
        t = self.cursor_line.value()
        if self.duration > 0:
            self.set_time(t, update_cursor=False, center_on_cursor=False) 

    def on_slider_moved(self, val):
        if self.duration > 0: self.set_time((val / 10000.0) * self.duration, update_slider=False)

    def set_time(self, t, update_slider=True, update_cursor=True, center_on_cursor=True):
        t = np.clip(t, 0, self.duration)
        if update_slider:
            self.slider.blockSignals(True)
            self.slider.setValue(int((t / self.duration) * 10000))
            self.slider.blockSignals(False)
            
        if update_cursor:
            self.cursor_line.setValue(t)
            
        if center_on_cursor:
            view_box = self.plot_widget.plotItem.vb
            x_min, x_max = view_box.viewRange()[0]
            current_range = x_max - x_min
            if current_range < self.duration * 0.95: 
                view_box.setXRange(t - current_range / 2.0, t + current_range / 2.0, padding=0)

        self.viewer.current_time = t
        self.viewer.update()

    def sync_to_reflection(self, order):
        row = order - 1
        if 0 <= row < len(self.reflections):
            self.table.blockSignals(True)
            self.table.selectRow(row)
            self.table.scrollToItem(self.table.item(row, 0))
            self.table.blockSignals(False)
            
            target_t = self.reflections[row]['time']
            self.set_time(target_t, center_on_cursor=True) 
            
            self.viewer.pan = self.reflections[row]['azi']
            self.viewer.tilt = self.reflections[row]['elev']
            self.viewer.render_view()

    def on_table_selection(self):
        sel = self.table.selectedItems()
        if sel and self.reflections:
            row = sel[0].row()
            target_t = self.reflections[row]['time']
            self.set_time(target_t, center_on_cursor=True)
            
            self.viewer.pan = self.reflections[row]['azi']
            self.viewer.tilt = self.reflections[row]['elev']
            self.viewer.render_view()

    def seek_next_reflection(self):
        curr_t = self.viewer.current_time
        for r in self.reflections:
            if r['time'] > curr_t + 0.001: 
                self.sync_to_reflection(r['order'])
                break

    def seek_relative(self, offset_sec):
        if hasattr(self, 'direct_time'): self.set_time(self.direct_time + offset_sec, center_on_cursor=True)

    def toggle_playback(self):
        self.is_playing = not self.is_playing
        if self.is_playing:
            self.btn_play.setText("⏸ 停止")
            self.btn_play.setStyleSheet("background-color: #f44336; color: white;")
            self.play_timer.start()
        else:
            self.btn_play.setText("▶ 再生")
            self.btn_play.setStyleSheet("")
            self.play_timer.stop()

    def advance_playback(self):
        new_t = self.viewer.current_time + (0.033 * 0.25) 
        if new_t >= self.duration:
            self.toggle_playback()
            new_t = 0.0
        self.set_time(new_t, center_on_cursor=False)

    def play_binaural(self):
        if self.raw_data is None: return
        W, Y = self.raw_data[:, 0], self.raw_data[:, 1]
        stereo = np.vstack((W + (Y * 0.707), W - (Y * 0.707))).T
        m = np.max(np.abs(stereo))
        if m > 0: sd.play(stereo / m * 0.9, self.fs)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())