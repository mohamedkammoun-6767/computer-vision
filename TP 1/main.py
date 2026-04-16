from PyQt6 import QtWidgets, uic, QtGui, QtCore
from PyQt6.QtWidgets import QFileDialog
from PyQt6.QtGui import QPixmap
import cv2
import sys
import matplotlib.pyplot as plt


class DesignWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        
        # Charger l'interface
        uic.loadUi("design.ui", self)
        
        # Variable pour stocker l'image
        self.img = None
        
        # Connecter les boutons aux fonctions
        self.BrowseBtn.clicked.connect(self.get_image)
        self.DisplayRedChan.clicked.connect(self.showRedChannel)
        self.DisplayGreenChan.clicked.connect(self.showGreenChannel)
        self.DisplayBlueChan.clicked.connect(self.showBlueChannel)
        self.DisplayColorHist.clicked.connect(self.show_HistColor)
        self.DisplayGrayImg.clicked.connect(self.show_UpdatedImgGray)
        self.DisplayGrayHist.clicked.connect(self.show_HistGray)
        
    def get_image(self):
        """Charger une image depuis le disque"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 
            "Choisir une image", 
            "", 
            "Images (*.jpg *.jpeg *.png)"
        )
        
        if file_path:
            self.img = cv2.imread(file_path)
            if self.img is not None:
                self.display_image(self.img, self.OriginalImg)
                self.showDimensions()
    
    def display_image(self, cv_img, label):
        """Afficher une image OpenCV dans un QLabel"""
        if cv_img is None:
            return
            
        # Conversion BGR → RGB
        rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        
        # Dimensions
        h, w, ch = rgb_img.shape
        bytes_per_line = ch * w
        
        # Créer QImage puis QPixmap
        qt_img = QtGui.QImage(rgb_img.data, w, h, bytes_per_line, QtGui.QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        
        # Redimensionner pour fit dans le label
        pixmap = pixmap.scaled(
            label.width(), 
            label.height(), 
            aspectRatioMode=QtCore.Qt.AspectRatioMode.KeepAspectRatio
        )
        
        label.setPixmap(pixmap)
    
    def showDimensions(self):
        """Afficher les dimensions de l'image - STYLE TP"""
        if self.img is not None:
            h, w, c = self.img.shape
            # Format exact comme dans le TP
            texte = f"Hauteur: {h}\nLargeur: {w}\nNombre de canaux: {c}"
            self.Dimensions.setText(texte)
            self.Dimensions.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
    
    def showRedChannel(self):
        """Afficher uniquement le canal rouge"""
        if self.img is not None:
            r_channel = self.img.copy()
            r_channel[:, :, 0] = 0  # B = 0
            r_channel[:, :, 1] = 0  # G = 0
            self.display_image(r_channel, self.RedChannel)
    
    def showGreenChannel(self):
        """Afficher uniquement le canal vert"""
        if self.img is not None:
            g_channel = self.img.copy()
            g_channel[:, :, 0] = 0  # B = 0
            g_channel[:, :, 2] = 0  # R = 0
            self.display_image(g_channel, self.GreenChannel)
    
    def showBlueChannel(self):
        """Afficher uniquement le canal bleu"""
        if self.img is not None:
            b_channel = self.img.copy()
            b_channel[:, :, 1] = 0  # G = 0
            b_channel[:, :, 2] = 0  # R = 0
            self.display_image(b_channel, self.BlueChannel)
    
    def show_HistColor(self):
        """Histogramme couleur - STYLE TP avec axe Y"""
        if self.img is not None:
            colors = ('b', 'g', 'r')
            
            # Figure style TP (fond blanc, pas de titre dans le graph)
            plt.figure(figsize=(10, 5), dpi=100, facecolor='white')
            
            for i, col in enumerate(colors):
                hist = cv2.calcHist([self.img], [i], None, [256], [0, 256])
                plt.plot(hist, color=col, linewidth=1.5)
            
            # Style minimaliste comme le TP
            plt.xlabel("")  # Pas de label X
            plt.ylabel("")  # Pas de label Y
            plt.grid(False)  # Pas de grille
            
            # Axe Y visible (comme sur l'image du TP)
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(True)
            plt.gca().spines['bottom'].set_visible(True)
            
            plt.tight_layout()
            plt.savefig("Color_Histogram.png", dpi=120, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            plt.close()
            
            # Afficher l'histogramme
            hist_img = cv2.imread("Color_Histogram.png")
            self.display_image(hist_img, self.ColorHist)
    
    def getContrast(self):
        """Lire la valeur du contraste"""
        try:
            return float(self.Contrast.text())
        except:
            return 1.0
    
    def getBrightness(self):
        """Lire la valeur de la luminosité"""
        try:
            return int(self.Brightness.text())
        except:
            return 0
    
    def show_UpdatedImgGray(self):
        """Afficher l'image en niveaux de gris avec contraste/luminosité"""
        if self.img is not None:
            alpha = self.getContrast()
            beta = self.getBrightness()
            
            # Conversion en gris
            gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            
            # Appliquer contraste et luminosité
            adjusted = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
            
            # Convertir pour affichage (BGR)
            adjusted_bgr = cv2.cvtColor(adjusted, cv2.COLOR_GRAY2BGR)
            self.display_image(adjusted_bgr, self.GrayImg)
    
    def show_HistGray(self):
        """Histogramme gris - STYLE TP"""
        if self.img is not None:
            alpha = self.getContrast()
            beta = self.getBrightness()
            
            # Conversion et ajustement
            gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
            adjusted = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
            
            # Figure style TP
            plt.figure(figsize=(10, 5), dpi=100, facecolor='white')
            hist = cv2.calcHist([adjusted], [0], None, [256], [0, 256])
            plt.plot(hist, color='black', linewidth=1.5)
            
            # Style minimaliste
            plt.xlabel("")
            plt.ylabel("")
            plt.grid(False)
            
            # Axes visibles
            plt.gca().spines['top'].set_visible(False)
            plt.gca().spines['right'].set_visible(False)
            plt.gca().spines['left'].set_visible(True)
            plt.gca().spines['bottom'].set_visible(True)
            
            plt.tight_layout()
            plt.savefig("Gray_Histogram.png", dpi=120, bbox_inches='tight',
                       facecolor='white', edgecolor='none')
            plt.close()
            
            # Afficher
            hist_img = cv2.imread("Gray_Histogram.png")
            self.display_image(hist_img, self.GrayHist)


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = DesignWindow()
    window.show()
    sys.exit(app.exec())