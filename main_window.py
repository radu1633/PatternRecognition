import sys
from PyQt5.QtWidgets import QApplication, QWidget, QGridLayout, QPushButton, QVBoxLayout, QLabel, QHBoxLayout, QRadioButton, QMessageBox, QComboBox, QFileDialog
from PyQt5.QtGui import QFont
from PyQt5.QtCore import Qt
import cv2
from algorithms import algorithms
from statistics_window import statistics_window

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas


class main_window(QWidget):
    
    def __init__(self):
        super().__init__()
        self.window()

        
    def window(self):
        self.setWindowTitle("Aplicatie Pattern Recognition")
        self.setFixedSize(900, 300)
        
        input_layout = QGridLayout()
        
        #left_layout = QVBoxLayout()
        
        self.main_layout = QGridLayout()
        
        algo_label = QLabel('Alegeti un algoritm:')
        algo_label.setFont(QFont("Abadi", 10))
        self.algo_box = QComboBox()
        self.algo_box.setFixedSize(90,25)
        self.algo_box.addItem('')
        self.algo_box.addItem('NN')
        self.algo_box.addItem('kNN')
        self.algo_box.addItem('eigenfaces')
        self.algo_box.addItem('eigenfaces RC')
        self.algo_box.addItem('lanczos')
        
        norm_label = QLabel('Alegeti o norma:')
        norm_label.setFont(QFont("Abadi", 10))
        self.norm_box = QComboBox()
        self.norm_box.setEnabled(False)
        self.norm_box.setFixedSize(90,25)
        self.norm_box.addItem('')
        self.norm_box.addItem('1')
        self.norm_box.addItem('2')
        self.norm_box.addItem('\u221E')
        self.norm_box.addItem('cos')
        
        k_label = QLabel('Alegeti un k:')
        k_label.setFont(QFont("Abadi", 10))
        self.k_box = QComboBox()
        self.k_box.setEnabled(False)
        self.k_box.setFixedSize(90,25)
        
        self.find_button = QPushButton('Cauta')
        self.find_button.setFixedSize(120, 30)
        self.find_button.setEnabled(False)
        self.statistics_button = QPushButton('Statistici')
        self.statistics_button.setFixedSize(120,30)
        self.choosephoto_button = QPushButton('Selecteaza', self)
        self.choosephoto_button.setFixedSize(120,30)
        
        select_photo = QLabel('Alegeti o poza (9.pgm/10.pgm): ')
        select_photo.setFont(QFont("Abadi", 10))
        
        input_layout.addWidget(algo_label, 0, 0)
        input_layout.addWidget(self.algo_box, 0, 1)
        input_layout.addWidget(norm_label, 1, 0)
        input_layout.addWidget(self.norm_box, 1, 1)
        input_layout.addWidget(k_label, 2, 0)
        input_layout.addWidget(self.k_box, 2, 1)
        input_layout.addWidget(select_photo, 3, 0)
        input_layout.addWidget(self.choosephoto_button, 3, 1)
        input_layout.addWidget(self.find_button, 4, 0)
        input_layout.addWidget(self.statistics_button, 4, 1)
        
        self.draw_plots()
        
        self.main_layout.addLayout(input_layout, 0, 0)
        self.main_layout.addWidget(self.canvas, 0, 1)
        
        self.setLayout(self.main_layout)
        
        self.choosephoto_button.clicked.connect(self.open_image)
        self.find_button.clicked.connect(self.search_image)
        self.algo_box.currentIndexChanged.connect(self.on_combo_change)
        self.statistics_button.clicked.connect(self.show_statistics)
        
    def draw_plots(self):
        self.fig = plt.figure(figsize=(10, 5))
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFixedSize(550, 300)
        
        self.ax1 = self.fig.add_subplot(1, 2, 1)
        self.ax1.set_title('Searching for...')
        self.ax1.set_xticks([])
        self.ax1.set_yticks([])
        
        self.ax2 = self.fig.add_subplot(1, 2, 2)
        self.ax2.set_title('Found:')
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])
        
    def draw_ax1(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax1.set_title('Searching for...')
        self.ax2.set_title('Found:')
        self.ax1.set_xticks([])
        self.ax1.set_yticks([])
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])
        self.ax1.imshow(self.photo_to_test, cmap='gray')
        self.canvas.draw()
                
    def draw_ax2(self):
        self.ax2.clear()
        self.ax1.set_title('Searching for...')
        self.ax2.set_title('Found:')
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])
        self.ax2.imshow(self.returned_photo, cmap='gray')
        self.canvas.draw()
        
    def clear_plot(self):
        self.ax1.clear()
        self.ax2.clear()
        self.ax1.set_title('Searching for...')
        self.ax2.set_title('Found:')
        self.ax1.set_xticks([])
        self.ax1.set_yticks([])
        self.ax2.set_xticks([])
        self.ax2.set_yticks([])
        self.canvas.draw()
                
    def on_combo_change(self):
        if self.algo_box.currentText() == 'kNN':
            self.norm_box.setEnabled(True)
            self.k_box.setEnabled(True)
            self.k_box.clear()
            self.k_box.addItem('')
            for i in range (3, 10, 2):
                self.k_box.addItem(str(i))
            self.clear_plot()
            self.find_button.setEnabled(False)
        elif self.algo_box.currentText() == 'NN':
            self.norm_box.setEnabled(True)
            self.k_box.clear()
            self.k_box.setEnabled(False)
            self.clear_plot()
            self.find_button.setEnabled(False)
        elif self.algo_box.currentText() == 'eigenfaces' or self.algo_box.currentText() == 'eigenfaces RC' or self.algo_box.currentText() == 'lanczos':
            self.norm_box.setEnabled(True)
            self.k_box.setEnabled(True)
            self.k_box.clear()
            self.k_box.addItem('')
            for i in range (20, 101, 20):
                self.k_box.addItem(str(i))
            self.clear_plot()
            self.find_button.setEnabled(False)
        else:
            self.norm_box.setEnabled(False)
            self.k_box.setEnabled(False)
            self.find_button.setEnabled(False)
            
    def open_image(self):
        file_path = None
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image File", "A:/Facultate/Anul 3/Pattern recognition/poze", "Image Files (*.pgm)")
        if (file_path[48] != '9' and (file_path[48] != '1' and file_path[49] != '0')) and (file_path[49] != '9' and (file_path[49] != '1' and file_path[50] != '0')):
            QMessageBox.warning(self, "Error", "Fotografia aleasa este una de antrenare!\nAlegeti o fotografie de tipul 9.pgm sau 10.pgm.", QMessageBox.Ok)
            return
        if file_path:
            self.photo_to_test = cv2.imread(file_path, 0)
            self.draw_ax1()
        self.find_button.setEnabled(True)
            
    def search_image(self):
        selected_algo = self.algo_box.currentText()
        selected_norm = self.check_norm(self.norm_box.currentText())
        if selected_algo == '':
            QMessageBox.warning(self, "Error", "Alegeti un algoritm!", QMessageBox.Ok)
            return
        algorithm = algorithms()
        
        if selected_algo == 'NN':
            if selected_norm == '':
                QMessageBox.warning(self, "Error", "Alegeti o norma!", QMessageBox.Ok)
                return
            self.returned_photo = algorithm.NN(self.photo_to_test, selected_norm)
            self.draw_ax2()
        elif selected_algo == 'kNN':
            selected_k = self.k_box.currentText()
            if selected_k == '' or selected_norm == '':
                QMessageBox.warning(self, "Error", "Alegeti norma sau k!", QMessageBox.Ok)
                return
                
            self.returned_photo = algorithm.kNN(self.photo_to_test, selected_norm, int(selected_k))
            self.draw_ax2()
        
        if selected_algo == 'eigenfaces':
            selected_k = self.k_box.currentText()
            if selected_k == '' or selected_norm == '':
                QMessageBox.warning(self, "Error", "Alegeti norma sau k!", QMessageBox.Ok)
                return
            
            self.returned_photo = algorithm.eigenfaces_lanczos(self.photo_to_test, int(selected_k), selected_norm, selected_algo)
            self.draw_ax2()
            
        if selected_algo == 'eigenfaces RC':
            selected_k = self.k_box.currentText()
            if selected_k == '' or selected_norm == '':
                QMessageBox.warning(self, "Error", "Alegeti norma sau k!", QMessageBox.Ok)
                return
            
            self.returned_photo = algorithm.eigenfaces_lanczos(self.photo_to_test, int(selected_k), selected_norm, selected_algo)
            self.draw_ax2()
        
        if selected_algo == 'lanczos':
            selected_k = self.k_box.currentText()
            if selected_k == '' or selected_norm == '':
                QMessageBox.warning(self, "Error", "Alegeti norma sau k!", QMessageBox.Ok)
                return
            
            self.returned_photo = algorithm.eigenfaces_lanczos(self.photo_to_test, int(selected_k), selected_norm, selected_algo)
            self.draw_ax2()
        
    def check_norm(self, selected_norm):
        if selected_norm == '1' or selected_norm == '2':
            return int(selected_norm)
        elif selected_norm == '\u221E':
            return 3
        elif selected_norm == 'cos':
            return 4
        else:
            return ''
        
    def show_statistics(self):
        selected_algo = self.algo_box.currentText()
        if selected_algo == '':
            QMessageBox.warning(self, "Error", "Alegeti un algoritm!", QMessageBox.Ok)
            return
        if selected_algo == 'NN':
            self.f = statistics_window(selected_algo, '0')
            self.f.show()
        elif selected_algo =='kNN':
            selected_k = self.k_box.currentText()
            if selected_k == '':
                QMessageBox.warning(self, "Error", "Alegeti un k!", QMessageBox.Ok)
                return
            self.f = statistics_window(selected_algo, selected_k)
            self.f.show()
        elif selected_algo =='eigenfaces RC':
            selected_k = self.k_box.currentText()
            if selected_k == '':
                QMessageBox.warning(self, "Error", "Alegeti un k!", QMessageBox.Ok)
                return
            self.f = statistics_window(selected_algo, selected_k)
            self.f.show()
        elif selected_algo =='eigenfaces':
            selected_k = self.k_box.currentText()
            if selected_k == '':
                QMessageBox.warning(self, "Error", "Alegeti un k!", QMessageBox.Ok)
                return
            self.f = statistics_window(selected_algo, selected_k)
            self.f.show()
        elif selected_algo =='lanczos':
            selected_k = self.k_box.currentText()
            if selected_k == '':
                QMessageBox.warning(self, "Error", "Alegeti un k!", QMessageBox.Ok)
                return
            self.f = statistics_window(selected_algo, selected_k)
            self.f.show()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = main_window()
    window.show()
    sys.exit(app.exec_())