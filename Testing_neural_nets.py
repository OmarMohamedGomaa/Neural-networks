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


model.fit(train_data=train_values,
    labels=train_labels,
    dev_data=dev_values,
    dev_labels=dev_labels,
    momentum=0.9,
    learning_rate=0.0003,
    epochs=20,
    Weight_decay_coefficient=0.00766831,
    adam=True,
    patience= 3,
    min_improvement=0.005
    )


wrong_count = 0
trained_predictions = model.predict(train_values)
pred_classes = np.argmax(trained_predictions, axis=1)
true_classes = np.array(labels[:40000])

wrong_count = np.sum(pred_classes != true_classes)

print(wrong_count / len(pred_classes) * 100, "%"," error on seen data")

untrained_predictions = model.predict(dev_values)
pred_classes = np.argmax(untrained_predictions, axis=1)
true_classes = np.array(labels[40000:])
wrong_count = np.sum(pred_classes != true_classes)

print(wrong_count/len(untrained_predictions)*100,"%","error on unseen data")