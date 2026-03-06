import numpy as np





class Neural_network:
    def __init__(self,layers):
        self.gamma = []
        self.W = []
        self.b = []
        self.sb = []
        self.vb = []
        self.vw = []
        self.sw = []
        self.sgamma = []
        self.vgamma = []
        self.layers = layers 
        for i in range(len(layers)-1):
            self.W.append(np.random.randn(layers[i],layers[i+1])* np.sqrt(2/layers[i]))
            self.vw.append(np.zeros((layers[i],layers[i+1])))
            self.sw.append(np.zeros((layers[i],layers[i+1])))
            
            self.gamma.append(np.ones((1,layers[i+1])))
            self.vgamma.append(np.zeros((1,layers[i+1])))
            self.sgamma.append(np.zeros((1,layers[i+1])))
            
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
        Z_norm = []
        Z_tilde = []
        Mu =[]
        var = []
        for i in range(len(self.layers)-1):
            Z.append(A[i] @ self.W[i])
            if i < len(self.layers)-2:
                mew = np.mean(Z[i],axis =0,keepdims=True) 
                variance = np.var(Z[i],axis=0,keepdims=True)
                Mu.append(mew)
                var.append(variance)
                z =(Z[i] - mew)/(np.sqrt(variance + 1e-8)) 
                Z_norm.append(z)
                z = z * self.gamma[i] + self.b[i]
                Z_tilde.append(z)
                a  = self.leaky_relu(z)
                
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
                
        return A,Z,D,Z_norm,Z_tilde,Mu,var
    
    
    def predict(self,X):
        a,z,d,zn,zt,m,v = self.forward(X)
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

        dw = [None] * len(self.W)
        dgamma = [None] * len(self.gamma)
        db  = [None] * len(self.b)
        m = len(X)
        A,Z,D,Z_norm,Z_tilde,Mu,var = self.forward(X,keep_prob)
        dz = A[-1] - Y
        dz_tilde = 0
        for i in reversed(range(len(Z))):
            #z_tilde = gamma Z_norm + B
            if i < len(Z)-1:
                dgamma[i] = np.sum(dz_tilde * Z_norm[i], axis=0, keepdims=True)
                db[i] = (np.sum(dz_tilde, axis=0, keepdims=True))
                dz_norm = dz_tilde * self.gamma[i]
                #Z_norm = (Z - μ) / sqrt(var + ε)
                dz  = (1/m) * (1/np.sqrt(var[i] + 1e-8)) * (m*dz_norm- np.sum(dz_norm, axis=0, keepdims=True)- Z_norm[i] * np.sum(dz_norm * Z_norm[i], axis=0, keepdims=True))
            # zi = wi ai 
            dw[i] = (A[i].T @ dz)

            # da = dz @ self.W[i].T
            # a(i) = relu z (i-1)
            if i > 0:
                da = dz @ self.W[i].T 
                if keep_prob < 1:
                    da = da * D[i-1] / keep_prob
                 
                dz_tilde = da * self.leaky_relu_deriv(Z_tilde[i-1])
        

        for i in range(len(self.W)):
            #regularization 
            dw[i] =  (dw[i] + lmda * self.W[i])/m
            
            #momentum
            self.vw[i] = beta1 * self.vw[i] + (1-beta1)* dw[i]
            if i < len(self.W)-1: 
                self.vgamma[i] = beta1 * self.vgamma[i] + (1 - beta1) * dgamma[i]
                self.vb[i] = beta1 * self.vb[i] + (1 - beta1) * db[i]
            if adam:
                self.sw[i] = beta2 * self.sw[i] + (1-beta2)* dw[i]**2
                self.W[i] -= alpha * self.vw[i]/(np.sqrt(self.sw[i]) + 1e-8)
                if i < len(self.W)-1:
                    self.sb[i] = beta2 * self.sb[i] + (1-beta2)* db[i]**2
                    self.sgamma[i] = beta2 * self.sgamma[i] + (1-beta2)* dgamma[i]**2
                    self.b[i] -= alpha * self.vb[i]/(np.sqrt(np.abs(self.sb[i])) + 1e-8)
                    self.gamma[i] -= alpha * self.vgamma[i]/(np.sqrt(self.sgamma[i]) + 1e-8)
            else:
                self.W[i] -= alpha * self.vw[i]
                if i < len(self.W)-1:
                    self.gamma[i] -= alpha * dgamma[i]/m
                    self.b[i] -= alpha * db[i]/m
                
        return self.loss(Y,A[-1]) + self.regularization_loss(lmda,m)
    
    
    def fit(self, train_data, labels, epochs, dev_data,dev_labels,learning_rate, batch_size=64,Weight_decay_coefficient = 0, keep_prob = 1 ,momentum = 0 , patience = 0 , min_improvement = -np.inf, adam =False,beta2 = 0.999):
        cost = []
        valdiation_cost = []
        m = len(train_data)
        dev_cost = 0
        Pcounter = 0
        for epoch in range(epochs):
            perm = np.random.permutation(m)
            train_data = train_data[perm]
            labels = labels[perm]
            print("epoch:", epoch+1)
            loss = 0
            for i in range(0, m, batch_size):
                X_batch = train_data[i:i+batch_size]
                Y_batch = labels[i:i+batch_size]
                loss += self.backpropagate(X_batch, Y_batch, alpha=learning_rate , lmda=Weight_decay_coefficient ,keep_prob=keep_prob,beta1=momentum,adam=adam,beta2=beta2)
            S = self.predict(dev_data)
            C = self.loss(dev_labels,S) 
            
            if ((dev_cost - C) / len(dev_labels)) < min_improvement :
                Pcounter += 1
            else:
                Pcounter = 0
            if(Pcounter > patience):
                print("early intterrupt")
                return np.array(cost), np.array(valdiation_cost),epoch
            cost.append(loss/m)
            valdiation_cost.append(C/len(dev_labels))
            dev_cost = C
        return np.array(cost), np.array(valdiation_cost),epochs