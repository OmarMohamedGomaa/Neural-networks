from Neural_network import Neural_network as nn
import pandas as pd
import numpy as np

train_data = pd.read_csv("train.csv")
labels = train_data["label"]
train_values = train_data.drop(columns=["label"])
train_values = np.array(train_values)
train_labels = np.zeros((labels.shape[0],10))

for i in range(len(labels)):
    train_labels[i][labels[i]] = 1
    
dev_values =  train_values[40000:]/255
dev_labels =   train_labels[40000:]
train_values =  train_values[:40000]/255
train_labels = train_labels[:40000]
model = nn([784 , 128 , 64 , 64, 10])
model.fit(train_data=train_values,labels =train_labels,dev_data=dev_values,dev_labels=dev_labels,learning_rate=0.005,epochs=50)
m = len(train_values[40000:])


predictions = model.predict(dev_labels)
print ("model1 loss on unseen data: ",(model.loss(dev_labels,predictions) )/m)
wrong_count = 0

for i in range(len(predictions)):
    if predictions[i] != dev_labels[i]:
        wrong_count +=1
     
print(wrong_count/len(predictions)*100,"%","error on unseen data")

trained_predictions = model.predict(train_values)
wrong_count = 0
for i in range(len(trained_predictions)):
    if trained_predictions[i] != train_labels[i]:
        wrong_count +=1
     
print(wrong_count/len(trained_predictions)*100,"%","error on seen data")