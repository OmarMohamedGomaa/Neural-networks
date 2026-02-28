import numpy as np




class Neural_network:
    def __init__(self,layers):
        self.W = []
        self.b = []
        self.vw = []
        self.vb = []
        self.sw = []
        self.sb = []
        self.layers = layers 
        for i in range(len(layers)-1):
            self.W.append(np.random.randn(layers[i],layers[i+1])* np.sqrt(2/layers[i]))
            self.vw.append(np.zeros((layers[i],layers[i+1])))
            self.sw.append(np.zeros((layers[i],layers[i+1])))
            self.b.append(np.zeros((1,layers[i+1])))
            self.vb.append(np.zeros((1,layers[i+1])))
            self.sb.append(np.zeros((1,layers[i+1])))
    
    def leaky_relu(self, z):
        return np.maximum(0.01*z, z)

    def leaky_relu_deriv(self,z):
        return np.where(z > 0, 1, 0.01)

    def soft_max(self,z):
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)   
    
    def forward(self,X,keep_prob=1):
        Z = []
        #z 0 0 0 0
        #a x 0 0 0 S
        A = [X]
        D = []
        for i in range(len(self.layers)-1):
            Z.append(A[i] @ self.W[i] + self.b[i])
            if i < len(self.layers)-2: 
                a  = self.leaky_relu(Z[i])
                if keep_prob < 1:
                    d = (np.random.rand(*a.shape) < keep_prob)
                    a = a * d
                    D.append(d)
                    a = a / keep_prob
                    A.append(a)
                else:
                    A.append(a)
            else :
                A.append(self.soft_max(Z[i]))
                
        return A,Z,D
    
    
    def predict(self,X):
        a,z,d = self.forward(X)
        return a[-1]
    
    
    def loss(self,Y,S):
        return -np.sum(Y * np.log(S + 1e-8)) 
     
    def regularization_loss(self,lmda,m):
        loss = 0 
        for i in range(len(self.layers)-1):
            loss += np.sum(np.sum(self.W[i]**2,axis=1),axis=0) 
        return loss*lmda / m
    
    def backpropagate(self,X,Y,alpha, lmda,keep_prob=1, beta1 = 0, beta2 = 0.999,adam = False):
        #z 0 0 0 0
        #a x 0 0 0 S
        db = []
        dw = []
        m = len(X)
        A,Z,D = self.forward(X,keep_prob)
        
        dz = A[-1] - Y
        for i in reversed(range(len(Z))):
            # zi = wi ai + bi
            db.append(np.sum(dz,axis = 0,keepdims=True))
            dw.append(A[i].T @ dz)
            # da = dz @ self.W[i].T
            # a(i) = relu z (i-1)
            if i > 0:
                dz = dz @ self.W[i].T
                if keep_prob < 1:
                    dz = dz * D[i-1] / keep_prob

                dz = dz * self.leaky_relu_deriv(Z[i-1])
        
        
        dw.reverse()
        db.reverse()
        for i in range(len(self.W)):
            #regularization 
            dw[i] =  (dw[i] + lmda * self.W[i]) /m
            db[i] = db[i] /m
        
            #momentum
            self.vw[i] = beta1 * self.vw[i] + (1-beta1)* dw[i]
            self.vb[i] = beta1 * self.vb[i] + (1-beta1)* db[i]
            
            if adam:
                self.sw[i] = beta2 * self.sw[i] + (1-beta2)* dw[i]**2
                self.sb[i] = beta2 * self.sb[i] + (1-beta2)* db[i]
                self.W[i] -= alpha * self.vw[i]/(np.sqrt(self.sw[i]) + 1e-8)
                self.b[i] -= alpha * self.vb[i]/(np.sqrt(np.abs(self.sb[i])) + 1e-8)
            else:
                self.W[i] -= alpha * self.vw[i]
                self.b[i] -= alpha * self.vb[i]
            
                
        return self.loss(Y,A[-1]) + self.regularization_loss(lmda,m)
    
    
    def fit(self, train_data, labels, epochs, dev_data,dev_labels,learning_rate, batch_size=64,Weight_decay_coefficient = 0, keep_prob = 1 ,momentum = 0 , patience = 0 , min_improvement = -np.inf, adam =False,beta2 = 0.999):
        m = len(train_data)
        dev_cost = 0
        Pcounter = 0
        for epoch in range(epochs):
            print("epoch:", epoch+1)
            loss = 0
            for i in range(0, m, batch_size):
                X_batch = train_data[i:i+batch_size]
                Y_batch = labels[i:i+batch_size]
                loss += self.backpropagate(X_batch, Y_batch, alpha=learning_rate , lmda=Weight_decay_coefficient ,keep_prob=keep_prob,beta1=momentum,adam=adam,beta2=beta2)
            
            S = self.predict(dev_data)
            C = self.loss(dev_labels,S) + self.regularization_loss(Weight_decay_coefficient,len(dev_labels))
            print("Change : ",(dev_cost - C) / len(dev_labels))
            
            if ((dev_cost - C) / len(dev_labels)) < min_improvement :
                Pcounter += 1
            else:
                Pcounter = 0
            if(Pcounter > patience):
                print("early intterrupt")
                return
            
            dev_cost = C
            print("dev cost:", dev_cost/len(dev_labels))
            print("loss:", loss/m)
            print("-------------------------")