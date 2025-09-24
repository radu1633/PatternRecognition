import cv2, numpy as np
from statistics import mode

class algorithms():
    
    def __init__(self):
        nrPers = 40
        nrPozePers = 8
        rezolutie = 112*92

        caleDS=r'A:/Facultate/Anul 3/Pattern recognition/poze'
        
        self.A = self.creareMatrAntr(caleDS, nrPers, nrPozePers, rezolutie)
    
    def creareMatrAntr(self, caleDS, nrPers, nrPozePers, rezolutie) :
        A = np.zeros((rezolutie, nrPers * nrPozePers))
        for i in range (1, nrPers + 1) :
            caleFolder = caleDS + '/s' + str(i) + '/'
            for j in range (1,nrPozePers + 1) :
                calePoza = caleFolder + str(j) + '.pgm'
                poza = cv2.imread(calePoza,0)
                poza = np.array(poza)

                pozaVect = np.reshape(poza,(10304,))
                A[:,(i-1) * nrPozePers + j - 1] = pozaVect 

        return A
    
    def NN(self, photo, norm):
        photoToTest = np.array(photo)
        photoToTest = np.reshape(photoToTest,(10304,))
        
        z = np.zeros(len(self.A[0]))
        for i in range(len(z)):
            if norm >= 1 and norm <= 2:
                z[i] = np.linalg.norm(photoToTest - self.A[:, i], norm)
            if norm == 3:
                z[i] = np.linalg.norm(photoToTest - self.A[:, i], np.inf)
            if norm == 4:
                z[i] = (1 - np.dot(self.A[:,i], photoToTest)) / (np.linalg.norm(self.A[:,i], 2) * np.linalg.norm(photoToTest, 2))
                
        idx = np.argmin(z)
        poza = self.A[:, idx]
        poza = np.reshape(poza, (112,92))
        
        return poza
                
    def kNN(self, photo, norm, k):
        photoToTest = np.array(photo)
        photoToTest = np.reshape(photoToTest,(10304,))
       
        z = np.zeros(len(self.A[0]))
        for i in range(len(z)):
            if norm >= 1 and norm <= 2:
                z[i] = np.linalg.norm(photoToTest - self.A[:, i], norm)
            if norm == 3:
                z[i] = np.linalg.norm(photoToTest - self.A[:, i], np.inf)
            if norm == 4:
                z[i] = (1 - np.dot(self.A[:,i], photoToTest)) / (np.linalg.norm(self.A[:,i], 2) * np.linalg.norm(photoToTest, 2))
            
        index = mode(np.argsort(z)[:k] // 8 + 1)
            
        path = r'A:/Facultate/Anul 3/Pattern recognition/poze/s' + str(index) + '/1.pgm' 
        return cv2.imread(path, 0)
    
    def NN2(self, A, photoToTest, norm, nrPoze):
        
        z = np.zeros(nrPoze)
        for i in range(len(z)):
            if norm >= 1 and norm <= 2:
                z[i] = np.linalg.norm(photoToTest - A[:, i], norm)
            if norm == 3:
                z[i] = np.linalg.norm(photoToTest - A[:, i], np.inf)
            if norm == 4:
                z[i] = (1 - np.dot(A[:,i], photoToTest)) / (np.linalg.norm(A[:,i], 2) * np.linalg.norm(photoToTest, 2))
                
        return np.argmin(z)
    
    def preprocesareEF(self, k):
        A = self.A
        media = np.mean(A, axis=1)
        A = (A.T - media).T
        L = A.T @ A
        d,V = np.linalg.eig(L)
        
        idx = np.argsort(d)
        idx_k = idx[-1: -k-1: -1]
        HQPB = V[:, idx_k]
        HQPB = np.dot(A, HQPB)
        proiectie = np.dot(A.T, HQPB)
        
        return media, HQPB, proiectie
    
    def preprocesareEF_RC(self, k):
        RC = np.zeros((112*92, 40))
        nrPers = 40
        nrPozePers = 8 
        
        for i in range(nrPers):
            start_index = i * nrPozePers
            end_index = (i+1) * nrPozePers
            
            poze = self.A[:, start_index:end_index]
            reprez = np.mean(poze, axis=1)
            RC[:, i] = reprez
            
        media = np.mean(RC, axis=1)
        RC = (RC.T - media).T
        L = RC.T @ RC
        
        d,V = np.linalg.eig(L)
        idx = np.argsort(d)
        idx_k = idx[-1: -k-1: -1]
        HQPB = V[:, idx_k]
        HQPB = np.dot(RC, HQPB)
        proiectii = np.dot(RC.T, HQPB)
        
        return media, HQPB, proiectii

    
    def preprocesare_lanczos(self, k):
        A = self.A
        m = self.A.shape[0]
        Q = np.zeros((m, k + 2))
        media = np.mean(self.A, axis=1)
        self.A = (self.A.T - media).T
        
        Q[:, 0] = np.zeros(m)    
        Q[:, 1] = np.ones(m)
        Q[:, 1] = Q[:, 1]/np.linalg.norm(Q[:, 1])
        
        beta = 0
        alpha = 0
        
        for i in range(1, k):
                w = self.A @ (self.A.T @ Q[:, i]) - beta * Q[:, i - 1]
                
                alpha = np.dot(w, Q[:, i])
                w = w - alpha * Q[:, i]
                beta = np.linalg.norm(w)
                
                if beta != 0:
                    Q[:, i + 1] = w / beta
                
        HQPB = Q[:, 2:]
        proiectii = np.dot(self.A.T, HQPB)
        
        self.A = A
        return media, HQPB, proiectii
    
    def eigenfaces_lanczos(self, poza_test, k, norm, algo):
        poza = np.array(poza_test)
        poza = np.reshape(poza,(10304,))
        
        if algo == 'eigenfaces':
            media, V, proiectie = self.preprocesareEF(k)
            poza = poza - media
            pr_test = np.dot(poza, V)
            idx = self.NN2(proiectie.T, pr_test, norm, 320)
            returnedPhoto = self.A[:, idx]
            photo = np.reshape(returnedPhoto, (112,92))
            
        if algo == 'lanczos':
            media, V, proiectie = self.preprocesare_lanczos(k)
            poza = poza - media
            pr_test = np.dot(poza, V)
            idx = self.NN2(proiectie.T, pr_test, norm, 320)
            returnedPhoto = self.A[:, idx]
            photo = np.reshape(returnedPhoto, (112,92))
            
        if algo == 'eigenfaces RC':
            media, V, proiectie = self.preprocesareEF_RC(k)
            poza = poza - media
            pr_test = np.dot(poza, V)
            idx = self.NN2(proiectie.T, pr_test, norm, proiectie.T.shape[1]) + 1
            path = r'A:/Facultate/Anul 3/Pattern recognition/poze/s' + str(idx) + '/1.pgm' 
            photo = cv2.imread(path, 0)
            
        return photo