import numpy as np

class Neural_network:
    def __init__(self,layers):
        self.W = []
        self.b = []
        self.layers = layers 
        for i in range(len(layers)-1):
            self.W.append(np.random.randn(layers[i],layers[i+1])* np.sqrt(2/784))
            self.b.append(np.zeros((1,layers[i+1])))
   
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
        for i in range(len(self.layers)-1):
            Z.append(A[i] @ self.W[i] + self.b[i])
            if i < len(self.layers)-2: 
                a  = self.leaky_relu(Z[i])
                d = np.random.randn(a.shape) < keep_prob
                A.append(np.multiply(a,d))
            else :
                A.append(self.soft_max(Z[i]))
                
        return A,Z
    
    
    def predict(self,X):
        a,z = self.forward(X)
        return a[-1]
    
    
    def loss(self,Y,S):
        return -np.sum(Y * np.log(S + 1e-8)) 
     
    def regularization_loss(self,lmda,m):
        loss = 0 
        for i in range(len(self.layers)-1):
            loss += np.sum(np.sum(self.W[i]**2,axis=1),axis=0) 
        return loss*lmda / m
    
    def backpropagate(self,X,Y,alpha, lmda,keep_prob=1):
        #z 0 0 0 0
        #a x 0 0 0 S
        db = []
        dw = []
        m = len(X)
        A,Z = self.forward(X,keep_prob)
        
        dz = A[-1] - Y
        for i in reversed(range(len(Z))):
            # zi = wi ai + bi
            db.append(np.sum(dz,axis = 0,keepdims=True))
            dw.append(A[i].T @ dz)
            # da = dz @ self.W[i].T
            # a(i) = relu z (i-1)
            if i > 0:
                dz = self.leaky_relu_deriv(Z[i-1]) * (dz @ self.W[i].T)
        
        
        dw.reverse()
        db.reverse()
        for i in range(len(self.W)):
            self.W[i] -= (dw[i] + lmda * self.W[i]) * alpha /m
            self.b[i] -= db[i] * alpha /m
        
        return self.loss(Y,A[-1]) + self.regularization_loss(lmda,m)
    
    def fit(self, train_data, labels, epochs, dev_data,dev_labels,learning_rate, batch_size=32,lmda = 0, keep_prob = 1):
        m = len(train_data)
        dev_cost = 0
        for epoch in range(epochs):
            print("epoch:", epoch+1)
            loss = 0
            
            for i in range(0, m, batch_size):
                X_batch = train_data[i:i+batch_size]
                Y_batch = labels[i:i+batch_size]
                loss += self.backpropagate(X_batch, Y_batch, learning_rate ,lmda ,keep_prob)
            S = self.predict(dev_data)
            C = self.loss(dev_labels,S) + self.regularization_loss(lmda,len(dev_labels))
            print("Change : ",(dev_cost - C) / len(dev_labels))
            if ((dev_cost - C) / len(dev_labels)) < 0.00001 and dev_cost > 0:
                print("Early interrupt")
                return 
            dev_cost = C
            print("dev cost:", dev_cost/len(dev_labels))
            print("loss:", loss/m)
            print("-------------------------")