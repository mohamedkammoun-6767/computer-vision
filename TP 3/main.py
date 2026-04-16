#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TP3 - Détection des Contours
Application GUI avec PyQt5 et OpenCV
"""

from PyQt5 import QtWidgets, uic, QtGui
from PyQt5.QtWidgets import QFileDialog
from PyQt5.QtGui import QPixmap
import cv2
import numpy as np
import sys

# Définition du fichier UI et chargement automatique des classes
qtcreator_file = "design.ui"
Ui_MainWindow, QtBaseClass = uic.loadUiType(qtcreator_file)


class DesignWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self):
        super(DesignWindow, self).__init__()
        self.setupUi(self)
        
        # Variables pour stocker les images
        self.image = None
        self.gray_image = None
        self.mag_res = None
        
        # ============================================================
        # CONNEXION DES BOUTONS (avec détection automatique)
        # ============================================================
        
        # Bouton Parcourir (chargement d'image)
        self.BtnParcourir.clicked.connect(self.get_image)
        
        # Bouton Valider pour les filtres (Prewitt/Sobel)
        self.BtnValider.clicked.connect(self.apply_first_derivative)
        
        # Bouton Valider pour le seuillage (détection automatique du nom)
        self._connect_seuil_button()
        
        # Boutons des méthodes avancées
        self.BtnLaplacien.clicked.connect(self.apply_laplacian)
        self.BtnLoG.clicked.connect(self.apply_log)
        self.BtnCanny.clicked.connect(self.apply_canny)
    
    def _connect_seuil_button(self):
        """Trouve et connecte le bouton Valider du seuillage"""
        # Liste des noms possibles pour le bouton de seuillage
        possible_names = ['BtnValider2', 'BtnValider_2', 'BtnParcourir_3', 
                          'pushButton_2', 'pushButton2', 'BtnSeuil']
        
        for name in possible_names:
            if hasattr(self, name):
                getattr(self, name).clicked.connect(self.compute_gradient_edges)
                print(f"✓ Bouton de seuillage trouvé: {name}")
                return
        
        # Si aucun bouton trouvé, afficher un message d'aide
        print("\n" + "="*60)
        print("⚠️  ERREUR: Bouton de seuillage non trouvé!")
        print("="*60)
        print("\nNoms essayés:", possible_names)
        print("\n💡 Pour corriger:")
        print("1. Ouvrez design.ui dans QtDesigner")
        print("2. Cliquez sur le bouton 'Valider' de la zone de seuillage")
        print("3. Regardez la propriété 'objectName' dans Property Editor")
        print("4. Remplacez le nom dans le code ligne 41")
        print("="*60 + "\n")
    
    def cvToPixmap(self, img_opencv):
        """Convertit une image OpenCV en QPixmap"""
        if len(img_opencv.shape) == 2:
            h, w = img_opencv.shape
            q_img = QtGui.QImage(img_opencv.data, w, h, w, 
                                QtGui.QImage.Format_Grayscale8)
        else:
            h, w, ch = img_opencv.shape
            img_rgb = cv2.cvtColor(img_opencv, cv2.COLOR_BGR2RGB)
            q_img = QtGui.QImage(img_rgb.data, w, h, w * ch, 
                                QtGui.QImage.Format_RGB888)
        return QPixmap.fromImage(q_img)
    
    def get_image(self):
        """Charge une image et l'affiche en niveaux de gris"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Sélectionner une image", "", 
            "Images (*.jpg *.jpeg *.png *.bmp *.tif)"
        )
        
        if file_path:
            self.image = cv2.imread(file_path)
            if self.image is None:
                return
            self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
            self.ImageGris.setPixmap(self.cvToPixmap(self.gray_image))
            self.ImageGris.setScaledContents(True)
    
    def apply_first_derivative(self):
        """Applique Prewitt ou Sobel"""
        if self.gray_image is None:
            return
        
        if self.Prewitt.isChecked():
            Hx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
            Hy = np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]], dtype=np.float32)
        else:
            Hx = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
            Hy = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        
        gx = cv2.filter2D(self.gray_image, cv2.CV_64F, Hx)
        gy = cv2.filter2D(self.gray_image, cv2.CV_64F, Hy)
        mag = np.sqrt(gx**2 + gy**2)
        self.mag_res = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        self.ImageFiltree.setPixmap(self.cvToPixmap(self.mag_res))
        self.ImageFiltree.setScaledContents(True)
    
    def compute_gradient_edges(self):
        """Applique le seuillage"""
        if self.mag_res is None:
            print("Erreur : Veuillez d'abord appliquer le filtre Prewitt/Sobel.")
            return

        # 1. Nettoyage et conversion sécurisée des entrées
        try:
            txt_seuil1 = self.Seuil1.toPlainText().strip()
            txt_seuil2 = self.Seuil2.toPlainText().strip()
            
            seuil_bas = int(txt_seuil1) if txt_seuil1 else 50
            seuil_haut = int(txt_seuil2) if txt_seuil2 else 255
        except ValueError:
            print("Avertissement : Entrée invalide. Utilisation des seuils par défaut (50, 255).")
            seuil_bas, seuil_haut = 50, 255

        # 2. Application du seuillage binaire standard
        # Tout ce qui a un gradient supérieur à seuil_bas devient BLANC (255)
        _, contours = cv2.threshold(self.mag_res, seuil_bas, 255, cv2.THRESH_BINARY)
        
        # 3. Affichage sécurisé dans l'interface
        try:
            self.ImageSegmentee.setPixmap(self.cvToPixmap(contours))
            self.ImageSegmentee.setScaledContents(True)
        except AttributeError:
            print("⚠️ ERREUR : Le label 'ImageSegmentee' est introuvable.")
            print("Vérifie la propriété 'objectName' de ton label (Image...entee) dans Qt Designer.")
            print("Renomme-le exactement en 'ImageSegmentee'.")
    
    def apply_laplacian(self):
        """Applique le Laplacien"""
        if self.gray_image is None:
            return
        
        laplacian = cv2.Laplacian(self.gray_image, cv2.CV_64F)
        laplacian_res = cv2.convertScaleAbs(laplacian)
        
        self.Laplacien.setPixmap(self.cvToPixmap(laplacian_res))
        self.Laplacien.setScaledContents(True)
    
    def apply_log(self):
        """Applique LoG"""
        if self.gray_image is None:
            return
        
        blur = cv2.GaussianBlur(self.gray_image, (5, 5), 0)
        log = cv2.Laplacian(blur, cv2.CV_64F)
        log_res = cv2.convertScaleAbs(log)
        
        self.LoG.setPixmap(self.cvToPixmap(log_res))
        self.LoG.setScaledContents(True)
    
    def apply_canny(self):
        """Applique Canny"""
        if self.gray_image is None:
            return
        
        canny_edges = cv2.Canny(self.gray_image, 100, 200)
        
        self.Canny.setPixmap(self.cvToPixmap(canny_edges))
        self.Canny.setScaledContents(True)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()