# Task 3. Evaluate the Impact of Activation Function on Classification Accuracy

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

data = np.loadtxt('diabetes.csv', delimiter=',', skiprows=1)
[n,p] = np.shape(data)

# training data 
num_train = int(0.5*n)
sample_train = data[0:num_train,0:-1]
label_train = data[0:num_train,-1]
# testing data 
num_test = int(0.5*n)
sample_test = data[n-num_test:,0:-1]
label_test = data[n-num_test:,-1]

# ----------------------- #
# --- Hyper-Parameter --- #
# ----------------------- #
k = 16   #fixed neurons per layer for task 3
m = 3    #fixed number of layers for task 3
activations = ['identity', 'logistic', 'tanh', 'relu']

print(f"{'Activation Function':<22}{'Training Error':<18}{'Testing Error':<15}")
for act in activations:
    # train a MLP classification model
    model = MLPClassifier(
        hidden_layer_sizes=(k,) * m,
        activation=act,
        max_iter=2000,
        random_state=42
    )
    model.fit(sample_train, label_train)

    # evaluate training error and testing error
    pred_train = model.predict(sample_train)
    pred_test = model.predict(sample_test)

    er_train = 1 - accuracy_score(label_train, pred_train)
    er_test = 1 - accuracy_score(label_test, pred_test)
    print(f"{act:<22}{er_train:<18.4f}{er_test:<15.4f}")