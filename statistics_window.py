from PyQt5.QtWidgets import QApplication, QWidget, QGridLayout, QPushButton, QVBoxLayout, QLabel, QHBoxLayout, QRadioButton, QMessageBox, QComboBox, QFileDialog

import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

class statistics_window(QWidget):
    
    def __init__(self, algo, k):
        super().__init__()
        self.algo = algo
        #self.norm= norm
        self.k = k
        self.window()
        
    def window(self):
        self.setWindowTitle("Fereastra de statistici")
        self.setFixedSize(1500, 600)
        
        self.read_statistics()
        
        main_layout = QGridLayout()
        main_layout.addWidget(self.canvas, 0, 0)
    
        self.setLayout(main_layout)
        
        
    def read_statistics(self):
        
        if self.algo == 'NN':
            f = open('NN.txt', 'r')
            data = f.readlines()
            norm = []
            RR = []
            AQT = []
            for i in range(len(data)):
                segments = data[i].split()
                norm.append(int(segments[0]))
                RR.append(float(segments[1]))
                AQT.append(float(segments[2]))
            
            self.plot(norm, RR, AQT, self.k)
            
        if self.algo == 'kNN':
            f = open('kNN.txt', 'r')
            data = f.readlines()
            index = data.index(self.k +'\n')
            data = data[index + 1:index + 1 + 4]
            norm = []
            RR = []
            AQT = []
            for i in range(len(data)):
                segments = data[i].split()
                norm.append(int(segments[0]))
                RR.append(float(segments[1]))
                AQT.append(float(segments[2]))
            
            self.plot(norm, RR, AQT, self.k)
        
        if self.algo == 'eigenfaces' or self.algo == 'lanczos' or self.algo == 'eigenfaces RC':
            if self.algo == 'eigenfaces':
                f = open('eigenfaces.txt', 'r')
            elif self.algo == 'lanczos':
                f = open('lanczos.txt', 'r')
            elif self.algo == 'eigenfaces RC':
                f = open('eigenfaces_RC.txt', 'r')
            data = f.readlines()
            index = data.index(self.k + "\n")
            data1 = data[index + 2:index + 2 + 4]
            norm = []
            RR = []
            AQT = []
            ks = []
            preprocesare = []
            for i in range(len(data1)):
                segments = data1[i].split()
                norm.append(int(segments[0]))
                RR.append(float(segments[1]))
                AQT.append(float(segments[2]))
            
            for i in range (20,101, 20):
                index = data.index(str(i) + "\n")
                ks.append(int(data[index]))
                preprocesare.append(float(data[index + 1]))
                
               
            self.plot(norm, RR, AQT, self.k, ks, preprocesare)
            
        
    def plot(self, norm, RR, AQT, k, ks = 0, preprocesare = 0):
            self.fig = plt.figure(figsize=(10, 5))
            self.canvas = FigureCanvas(self.fig)
            
            
            if k != '0':
                self.fig.suptitle('Pentru k = {}'.format(k))
            
            if self.algo == 'NN' or self.algo =='kNN':
                self.canvas.setFixedSize(1000, 600)
                
                self.ax1 = self.fig.add_subplot(1, 2, 1)
                self.ax1.set_title('RR')
                self.ax1.plot(norm, RR, marker ='o', linestyle='-', color='b')
                self.ax1.set_yticks(RR)
                self.ax1.set_xticks(norm)
                self.ax1.set_xlabel('Norma')
                self.ax1.set_ylabel('RR')
                #self.ax1.yaxis.set
                
                self.ax2 = self.fig.add_subplot(1, 2, 2)
                self.ax2.set_title('AQT')
                self.ax2.plot(norm, AQT, marker ='o', linestyle='-', color='b')
                self.ax2.set_yticks(AQT)
                self.ax2.set_xticks(norm)
                self.ax2.set_xlabel('Norma')
                self.ax2.set_ylabel('AQT')
            
            if self.algo == 'eigenfaces' or self.algo == 'lanczos' or self.algo == 'eigenfaces RC':
                self.canvas.setFixedSize(1500, 600)
                
                
                self.ax1 = self.fig.add_subplot(1, 3, 1)
                self.ax1.set_title('RR')
                self.ax1.plot(norm, RR, marker ='o', linestyle='-', color='b')
                self.ax1.set_yticks(RR)
                self.ax1.set_xticks(norm)
                self.ax1.set_xlabel('Norma')
                self.ax1.set_ylabel('RR')
                #self.ax1.yaxis.set
                
                self.ax2 = self.fig.add_subplot(1, 3, 2)
                self.ax2.set_title('AQT')
                self.ax2.plot(norm, AQT, marker ='o', linestyle='-', color='b')
                self.ax2.set_yticks(AQT)
                self.ax2.set_xticks(norm)
                self.ax2.set_xlabel('Norma')
                self.ax2.set_ylabel('AQT')
                
                self.ax3 = self.fig.add_subplot(1, 3, 3)
                self.ax3.set_title('Timpul de preprocesare')
                self.ax3.plot(ks, preprocesare, marker ='o', linestyle='-', color='b')
                self.ax3.set_yticks(preprocesare)
                self.ax3.set_xticks(ks)
                self.ax3.set_xlabel('k')
                self.ax3.set_ylabel('Preprocesare')
               
            self.canvas.draw()
            
            