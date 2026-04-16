"""
TP2 : Amélioration d'images
Manipulation d'histogrammes, seuillage, filtrage et transformations géométriques
Matière : Computer Vision 1 — GI 1 — ENIS Sfax
"""

from PyQt5 import QtWidgets, uic
from PyQt5.QtWidgets import QFileDialog
from PyQt5.QtGui import QPixmap
import cv2
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)

# ─────────────────────────────────────────────────────────────────────────────
# CORRESPONDANCE DES WIDGETS (vérifiée)
# ─────────────────────────────────────────────────────────────────────────────
#  QLabel — zones d'affichage (vides, grande taille)
#    label_2   (191x141) → Image Originale
#    label_4   (511x141) → Histogramme Original
#    label_7   (191x141) → Image Égalisée
#    label_8   (511x141) → Histogramme Égalisé
#    label_12  (191x141) → Image Seuillée
#    label_13  (191x141) → Image Filtrée
#    label_14  (191x141) → Image Augmentée
#
#  QPushButton
#    pushButton   → Parcourir
#    pushButton_2 → Afficher Histogramme
#    pushButton_3 → Appliquer (égalisation)
#    pushButton_4 → Valider (seuillage)
#    pushButton_5 → Valider (filtrage)
#    pushButton_6 → Valider (opérations géo.)
#
#  QRadioButton
#    radioButton   → Seuillage binaire    radioButton_5 → Filtre Médian
#    radioButton_2 → Seuillage d'Otsu     radioButton_6 → Rotation
#    radioButton_3 → Filtre Gaussien      radioButton_7 → Extraction
#    radioButton_4 → Filtre Moyenneur     radioButton_8 → Aggrandissement
# ─────────────────────────────────────────────────────────────────────────────


class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):

    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)

        self.image_grise = None
        self.image_path  = None

        # Liaisons boutons → fonctions
        self.pushButton.clicked.connect(self.get_image)
        self.pushButton_2.clicked.connect(self.show_HistOriginal)
        self.pushButton_3.clicked.connect(self.show_ImgHistEqualized)
        self.pushButton_4.clicked.connect(self.show_ImgThresholding)
        self.pushButton_5.clicked.connect(self.show_ImgFiltered)
        self.pushButton_6.clicked.connect(self.show_ImgAugmented)

        # Sélection par défaut pour chaque groupe de radios
        self.radioButton.setChecked(True)    # Seuillage binaire
        self.radioButton_3.setChecked(True)  # Filtre Gaussien
        self.radioButton_6.setChecked(True)  # Rotation

    # ── Utilitaire : afficher une image dans un QLabel ────────────────────
    def makeFigure(self, widget, image_path):
        """Charge image_path et l'affiche dans le QLabel widget."""
        pixmap = QPixmap(image_path)
        pixmap = pixmap.scaled(widget.width(), widget.height(),
                               aspectRatioMode=1)  # KeepAspectRatio
        widget.setPixmap(pixmap)

    # ── 1. Chargement de l'image originale ───────────────────────────────
    def get_image(self):
        """
        Ouvre un explorateur de fichiers (*.jpg *.jpeg *.png).
        Convertit l'image en niveaux de gris et l'affiche dans label_2.
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Sélectionner une image", "", "Images (*.jpg *.jpeg *.png)")
        if not file_path:
            return
        self.image_path  = file_path
        image_couleur    = cv2.imread(file_path)
        self.image_grise = cv2.cvtColor(image_couleur, cv2.COLOR_BGR2GRAY)
        cv2.imwrite("Original_Image.png", self.image_grise)
        self.makeFigure(self.label_2, "Original_Image.png")

    # ── 2. Histogramme de l'image originale ──────────────────────────────
    def show_HistOriginal(self):
        """
        Calcule l'histogramme, génère le graphe matplotlib,
        l'enregistre sous Original_Histogram.png et l'affiche dans label_4.
        """
        if self.image_grise is None:
            QtWidgets.QMessageBox.warning(self, "Attention", "Chargez d'abord une image.")
            return
        hist = cv2.calcHist([self.image_grise], [0], None, [256], [0, 256])
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(hist, color='steelblue')
        ax.set_title("Original Histogram")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Nombre de pixels")
        ax.set_xlim([0, 256])
        fig.tight_layout()
        fig.savefig("Original_Histogram.png", dpi=100)
        plt.close(fig)
        self.makeFigure(self.label_4, "Original_Histogram.png")

    # ── 3. Égalisation d'histogramme ─────────────────────────────────────
    def show_ImgHistEqualized(self):
        """
        Applique cv2.equalizeHist.
        Affiche l'image égalisée dans label_7 et son histogramme dans label_8.
        """
        if self.image_grise is None:
            QtWidgets.QMessageBox.warning(self, "Attention", "Chargez d'abord une image.")
            return
        # Image égalisée
        img_eq = cv2.equalizeHist(self.image_grise)
        cv2.imwrite("Equalized_Image.png", img_eq)
        self.makeFigure(self.label_7, "Equalized_Image.png")
        # Histogramme de l'image égalisée
        hist = cv2.calcHist([img_eq], [0], None, [256], [0, 256])
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.plot(hist, color='royalblue')
        ax.set_title("Equalized Histogram")
        ax.set_xlabel("Intensité")
        ax.set_ylabel("Nombre de pixels")
        ax.set_xlim([0, 256])
        fig.tight_layout()
        fig.savefig("Equalized_Histogram.png", dpi=100)
        plt.close(fig)
        self.makeFigure(self.label_8, "Equalized_Histogram.png")

    # ── 4. Seuillage ─────────────────────────────────────────────────────
    def show_ImgThresholding(self):
        """
        radioButton   → Seuillage binaire (T = 127)
        radioButton_2 → Seuillage d'Otsu  (seuil calculé automatiquement)
        Résultat affiché dans label_12.
        """
        if self.image_grise is None:
            QtWidgets.QMessageBox.warning(self, "Attention", "Chargez d'abord une image.")
            return
        if self.radioButton.isChecked():
            _, img = cv2.threshold(self.image_grise, 127, 255, cv2.THRESH_BINARY)
        else:
            _, img = cv2.threshold(self.image_grise, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imwrite("Thresholding_Image.png", img)
        self.makeFigure(self.label_12, "Thresholding_Image.png")

    # ── 5. Filtrage spatial ───────────────────────────────────────────────
    def show_ImgFiltered(self):
        """
        radioButton_3 → Gaussien  : noyau 15x15, sigma=10
        radioButton_4 → Moyenneur : noyau 11x11
        radioButton_5 → Médian    : ouverture 13
        Résultat affiché dans label_13.
        """
        if self.image_grise is None:
            QtWidgets.QMessageBox.warning(self, "Attention", "Chargez d'abord une image.")
            return
        if self.radioButton_3.isChecked():
            img = cv2.GaussianBlur(self.image_grise, (15, 15), 10)
        elif self.radioButton_4.isChecked():
            img = cv2.blur(self.image_grise, (11, 11))
        else:
            img = cv2.medianBlur(self.image_grise, 13)
        cv2.imwrite("Filtered_Image.png", img)
        self.makeFigure(self.label_13, "Filtered_Image.png")

    # ── 6. Opérations géométriques ────────────────────────────────────────
    def show_ImgAugmented(self):
        """
        radioButton_6 → Rotation 45° autour du centre
        radioButton_7 → Extraction quart supérieur gauche
        radioButton_8 → Zoom numérique s ∈ [1.5 ; 4.0] + recadrage central
        Résultat affiché dans label_14.
        """
        if self.image_grise is None:
            QtWidgets.QMessageBox.warning(self, "Attention", "Chargez d'abord une image.")
            return
        h, w = self.image_grise.shape[:2]

        if self.radioButton_6.isChecked():
            # Rotation 45° — dimensions conservées
            M   = cv2.getRotationMatrix2D((w // 2, h // 2), 45, 1.0)
            img = cv2.warpAffine(self.image_grise, M, (w, h))

        elif self.radioButton_7.isChecked():
            # Extraction : quart supérieur gauche (50% H x 50% W)
            img = self.image_grise[0 : h // 2, 0 : w // 2]

        else:
            # Zoom numérique : agrandissement + recadrage central
            s      = np.random.uniform(1.5, 4.0)
            new_w  = int(w * s)
            new_h  = int(h * s)
            big    = cv2.resize(self.image_grise, (new_w, new_h),
                                interpolation=cv2.INTER_CUBIC)
            sy, sx = (new_h - h) // 2, (new_w - w) // 2
            img    = big[sy : sy + h, sx : sx + w]

        cv2.imwrite("Augmented_Image.png", img)
        self.makeFigure(self.label_14, "Augmented_Image.png")


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())