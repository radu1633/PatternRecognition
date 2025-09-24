import cv2, os, numpy as np, matplotlib.pyplot as plt
from statistics import mode
import time

def creareMatrAntr(caleDS, nrPers, nrPozePers, rezolutie) :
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

def createTestMatrix(caleDS, nrPers, nrPozeTest, rezolutie):
    B = np.zeros((rezolutie, nrPers * nrPozeTest))
    for i in range (1, nrPers + 1) :
        caleFolder = caleDS + '/s' + str(i) + '/'
        for j in range (9, 11) :
            calePoza = caleFolder + str(j) + '.pgm'
            poza = cv2.imread(calePoza,0)
            poza = np.array(poza)

            pozaVect = np.reshape(poza,(10304,))
            B[:,(i-1) * nrPozeTest + j - 9] = pozaVect 
    
    return B

def NN(A, nrPozeAntrenare, photoToTest, norm):
      
    z = np.zeros(nrPozeAntrenare)
    for i in range(len(z)):
        if norm >= 1 and norm <= 2:
            z[i] = np.linalg.norm(photoToTest - A[:, i], norm)
        if norm == 3:
            z[i] = np.linalg.norm(photoToTest - A[:, i], np.inf)
        if norm == 4:
            z[i] = (1 - np.dot(A[:,i], photoToTest)) / (np.linalg.norm(A[:,i], 2) * np.linalg.norm(photoToTest, 2))
            
    return np.argmin(z)

def preprocesare_lanczos(A, k):
    
    m = A.shape[0]
    Q = np.zeros((m, k + 2))
    media = np.mean(A, axis=1)
    A = (A.T - media).T
    
    Q[:, 0] = np.zeros(m)    
    Q[:, 1] = np.ones(m)
    Q[:, 1] = Q[:, 1]/np.linalg.norm(Q[:, 1])
    
    beta = 0
    alpha = 0
    

    for i in range(1, k):
            w = A @ (A.T @ Q[:, i]) - beta * Q[:, i - 1]
            
            alpha = np.dot(w, Q[:, i])
            w = w - alpha * Q[:, i]
            beta = np.linalg.norm(w)
            
            if beta != 0:
                Q[:, i + 1] = w / beta
            
    HQPB = Q[:, 2:]
    proiectii = np.dot(A.T, HQPB)
    
    return media, HQPB, proiectii

def lanczos(poza_test, k, norm, nrPozeAntrenare, media, V, proiectie):
    poza_test = poza_test - media
    pr_test = np.dot(poza_test, V)
    index = NN(proiectie.T, nrPozeAntrenare, pr_test, norm)
    return index
    
def calculate_statistics_preprocesare(A):
    f = open('preprocesare_lacnzos.txt', 'x')
    f = open('preprocesare_lanczos.txt', 'a')
    
    for k in range(20, 120, 20):
        x = k
        start_time = time.time();
        preprocesare_lanczos(A, x)
        end_time = time.time();
        
        exec_time = end_time - start_time
               
        f.writelines(['{} '.format(k), '{}\n'.format(exec_time)])
    
    f.close()
    print('done')
    
def calculate_statistics_lanczos(B, A):
    f = open('lanczos.txt', 'x')
    f = open('lanczos.txt', 'a')
    
    for k in range(20,120,20):
        start_time = time.time()
        media, V, proiectie = preprocesare_lanczos(A, k)
        end_time = time.time()
        preprocesare_time = end_time - start_time
        f.writelines(['{}\n'.format(k), '{}\n'.format(preprocesare_time)])
        for norm in range(1,5):
            contor_poze = 0 
            suma_timp = 0
            for i in range (len(B[0])):
                photo = np.array(B[:, i])
                x = norm
                y = k
                start_time = time.time();
                index_poza = lanczos(photo, y, x, 320, media, V, proiectie)
                end_time = time.time();
                
                exec_time = end_time - start_time
                suma_timp += exec_time
                
                eticheta_clasa = index_poza // 8 + 1#kNN -> index_poza
                if eticheta_clasa == i // 2 + 1:
                    contor_poze += 1
                
            RR = contor_poze/80
            AQT = suma_timp/80
            
            f.writelines(['{} '.format(norm), '{} '.format(RR * 100), '{}\n'.format(AQT)])
    
    f.close()
    print('done')    

nrPers = 40
nrPozePers = 8
rezolutie = 112*92
nrPozeTest = 2

caleDS=r'A:/Facultate/Anul 3/Pattern recognition/poze'

A = creareMatrAntr(caleDS, nrPers, nrPozePers, rezolutie)
B = createTestMatrix(caleDS, nrPers, nrPozeTest, rezolutie)

calePoza = r'A:/Facultate/Anul 3/Pattern recognition/poze/S30/9.pgm'
poza_test_normal = cv2.imread(calePoza,0)
poza = np.array(poza_test_normal)
poza = np.reshape(poza,(10304,))

calculate_statistics_preprocesare(A)
calculate_statistics_lanczos(B, A)

'''media, HQPB, proiectii = preprocesare_lanczos(A, 20)
pozitia = lanczos(poza, 20, 1, 320, media, HQPB, proiectii)

poza = A[:, pozitia]
poza = np.reshape(poza, (112, 92))

f = plt.figure(figsize = (10,7))
f.add_subplot(1, 2, 1)
plt.imshow(poza_test_normal, cmap='gray')

f.add_subplot(1, 2, 2)
plt.imshow(poza, cmap='gray')
plt.show()'''

    
    
    
    
    
    
    
    
    
    
    