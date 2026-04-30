import os
import sys
import numpy as np
from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt, QTimer
import cv2
from scipy.io import wavfile
from scipy.fft import fft, ifft
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# Chargement dynamique de l'interface Qt
# ─────────────────────────────────────────────
qtcreator_file = os.path.join(os.path.dirname(__file__), "design.ui")
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


# ─────────────────────────────────────────────
# Classe principale
# ─────────────────────────────────────────────
class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):

    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)

        # Variables d'état internes
        self.audio_signal = None
        self.audio_fe     = None
        self.audio_canal  = None
        self.video_path   = None
        self.video_cap    = None

        # Cache pixmaps pour redimensionnement
        self._pixmap_temporel  = None
        self._pixmap_resampled = None
        self._pixmap_spectre   = None
        self._pixmap_frame     = None

        # ── Connexions des boutons ──────────────────
        self.pushButton_charger_wav.clicked.connect(self.handle_load_audio)
        self.pushButton_valider.clicked.connect(self.handle_resampling)
        self.pushButton_compresser_audio.clicked.connect(self.handle_audio_compression)
        self.pushButton_charger_avi.clicked.connect(self.handle_load_video)
        self.pushButton_compresser_video.clicked.connect(self.handle_video_compression)

    # ══════════════════════════════════════════════
    # RESIZE — redessiner tous les pixmaps en cache
    # ══════════════════════════════════════════════
    def resizeEvent(self, event):
        super().resizeEvent(event)
        pairs = [
            (self._pixmap_temporel,  self.label_2),
            (self._pixmap_resampled, self.label_3),
            (self._pixmap_spectre,   self.label_4),
            (self._pixmap_frame,     self.label_7),
        ]
        for px, lbl in pairs:
            if px is not None:
                self._show_pixmap_in_label(lbl, px)

    # ══════════════════════════════════════════════
    # UTILITAIRE
    # ══════════════════════════════════════════════
    def _show_pixmap_in_label(self, label, pixmap):
        w, h = label.width(), label.height()
        if w > 10 and h > 10:
            scaled = pixmap.scaled(w, h, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label.setPixmap(scaled)
        else:
            label.setPixmap(pixmap)
        label.setAlignment(Qt.AlignCenter)

    def _show_after_layout(self, label, pixmap, cache_attr):
        """Store pixmap in cache then display it after Qt has finished laying out."""
        setattr(self, cache_attr, pixmap)
        QTimer.singleShot(30, lambda: self._show_pixmap_in_label(label, pixmap))

    def _save_figure(self, filename):
        """Save the current matplotlib figure at high resolution and return a QPixmap."""
        plt.tight_layout()
        plt.savefig(filename, dpi=120, bbox_inches='tight')
        plt.close()
        return QPixmap(filename)

    # ══════════════════════════════════════════════
    # SECTION I : AUDIO
    # ══════════════════════════════════════════════

    def get_audio_info(self, filepath):
        fe, signal = wavfile.read(filepath)
        if signal.ndim == 1:
            n, c = len(signal), 1
            audio_type = "Mono"
        else:
            n, c = signal.shape
            audio_type = "Stéréo"
        duree = n / fe
        return {
            "type": audio_type, "frequence": fe,
            "echantillons": n, "duree": duree,
            "signal": signal, "canaux": c
        }

    # ── Chargement audio ──
    def handle_load_audio(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Charger un fichier audio", "",
            "Fichiers audio (*.wav *.aiff *.mp3)"
        )
        if not filepath:
            return
        try:
            info = self.get_audio_info(filepath)
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Impossible de lire le fichier :\n{e}")
            return

        self.audio_fe     = info["frequence"]
        self.audio_signal = info["signal"]
        self.audio_canal  = (
            self.audio_signal[:, 0].astype(np.float64)
            if info["canaux"] > 1
            else self.audio_signal.astype(np.float64)
        )

        # Caractéristiques → label_6
        self.label_6.setText(
            f"Type: {info['type']}\n"
            f"Fréquence: {info['frequence']} Hz\n"
            f"Échantillons: {info['echantillons']}\n"
            f"Durée: {info['duree']:.2f} s"
        )
        self.label_6.setAlignment(Qt.AlignLeft | Qt.AlignTop)

        # Signal temporel → label_2
        t = np.arange(len(self.audio_canal)) / self.audio_fe
        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(t, self.audio_canal, color='steelblue', linewidth=0.4)
        ax.set_xlabel("Temps (s)", fontsize=9)
        ax.set_ylabel("Amplitude", fontsize=9)
        ax.tick_params(labelsize=8)
        px = self._save_figure("temp_signal_temporel.png")
        self._show_after_layout(self.label_2, px, '_pixmap_temporel')

    # ── Sous-échantillonnage ──
    def handle_resampling(self):
        if self.audio_canal is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger un fichier audio.")
            return
        if self.radioButton_fe2.isChecked():
            factor = 2
        elif self.radioButton_fe4.isChecked():
            factor = 4
        elif self.radioButton_fe8.isChecked():
            factor = 8
        else:
            QMessageBox.warning(self, "Attention", "Sélectionnez Fe/2, Fe/4 ou Fe/8.")
            return

        original  = self.audio_canal
        resampled = original[::factor]
        n_show    = min(10000, len(original))
        n_show_r  = min(n_show // factor, len(resampled))
        indices   = np.arange(n_show_r) * factor

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(original[:n_show], color='blue', linewidth=0.5, label="Signal")
        ax.plot(indices, resampled[:n_show_r], color='red', linewidth=0.5, label=f"Fe/{factor}")
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
        px = self._save_figure("temp_resample.png")
        self._show_after_layout(self.label_3, px, '_pixmap_resampled')

    # ── Compression FFT ──
    def handle_audio_compression(self):
        if self.audio_canal is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger un fichier audio.")
            return

        z             = fft(self.audio_canal)
        N             = len(z)
        modules_tries = np.sort(np.abs(z))
        seuil         = modules_tries[int(N * (1 - 1 / 128))]
        z_compresse   = z.copy()
        z_compresse[np.abs(z) < seuil] = 0

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.plot(np.arange(N), np.abs(z_compresse), color='steelblue', linewidth=0.4)
        ax.set_xlabel("Fréquence", fontsize=9)
        ax.set_ylabel("Ampl.", fontsize=9)
        ax.tick_params(labelsize=8)
        px = self._save_figure("temp_spectre.png")
        self._show_after_layout(self.label_4, px, '_pixmap_spectre')

    # ══════════════════════════════════════════════
    # SECTION II : VIDÉO
    # ══════════════════════════════════════════════

    def handle_load_video(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Charger une vidéo", "",
            "Fichiers vidéo (*.avi *.mp4 *.mov)"
        )
        if not filepath:
            return

        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            QMessageBox.critical(self, "Erreur", "Impossible d'ouvrir le fichier vidéo.")
            return

        fps       = cap.get(cv2.CAP_PROP_FPS)
        width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        nb_trames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        nom       = os.path.basename(filepath)

        self.video_path = filepath
        if self.video_cap is not None:
            self.video_cap.release()
        self.video_cap = cap

        self.label_5.setText(
            f"Fichier: {nom}\n"
            f"Résolution: {width}x{height}\n"
            f"FPS: {fps:.2f}\n"
            f"Nombre de trames: {nb_trames:.2f}"
        )
        self.label_5.setAlignment(Qt.AlignLeft | Qt.AlignTop)

        ret, frame = cap.read()
        if ret:
            frame_rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch       = frame_rgb.shape
            qt_image       = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            px = QPixmap.fromImage(qt_image)
            self._show_after_layout(self.label_7, px, '_pixmap_frame')

    def handle_video_compression(self):
        if self.video_path is None:
            QMessageBox.warning(self, "Attention", "Veuillez d'abord charger une vidéo.")
            return

        selected_items = self.listWidget_codec.selectedItems()
        if not selected_items:
            QMessageBox.warning(self, "Attention", "Veuillez sélectionner un codec.")
            return
        codec_str = selected_items[0].text().strip()

        try:
            new_fps    = float(self.textEdit_fps.toPlainText().strip())
            new_width  = int(self.textEdit_width.toPlainText().strip())
            new_height = int(self.textEdit_height.toPlainText().strip())
        except ValueError:
            QMessageBox.warning(self, "Attention",
                                "Valeurs numériques invalides pour FPS / Width / Height.")
            return

        if new_fps <= 0 or new_width <= 0 or new_height <= 0:
            QMessageBox.warning(self, "Attention", "FPS, Width et Height doivent être > 0.")
            return

        base, _     = os.path.splitext(self.video_path)
        output_path = f"{base}_compressed_{codec_str}.avi"
        fourcc      = cv2.VideoWriter_fourcc(*codec_str)
        out         = cv2.VideoWriter(output_path, fourcc, new_fps, (new_width, new_height))

        cap       = cv2.VideoCapture(self.video_path)
        nb_trames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            out.write(cv2.resize(frame, (new_width, new_height)))
        cap.release()
        out.release()

        ancienne_mb = os.path.getsize(self.video_path) / (1024 * 1024)
        nouvelle_mb = (os.path.getsize(output_path) / (1024 * 1024)
                       if os.path.exists(output_path) else 0.0)

        self.label_8.setText(
            f"Ancienne taille: {ancienne_mb:.2f} MB\n"
            f"Nouvelle taille: {nouvelle_mb:.2f} MB\n"
            f"Résolution: {new_width}x{new_height}\n"
            f"FPS: {new_fps:.2f}\n"
            f"Nombre de trames: {nb_trames:.2f}"
        )
        self.label_8.setAlignment(Qt.AlignLeft | Qt.AlignTop)


# ─────────────────────────────────────────────
# Fonction principale
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())