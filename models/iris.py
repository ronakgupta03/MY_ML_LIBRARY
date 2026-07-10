import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score 
from MyPerceptron import MyPerceptron

data = pd.read_csv('/home/asus-ronak/Desktop/my_ml_library/models/Iris.csv')

X = data.iloc[:, 0:-1].values
y = data.iloc[:, -1].values

# FIX: Convert the string labels into a binary integer target (1 or 0)
# Let's train the model to detect 'Iris-setosa' vs everything else
y = np.where(y == 'Iris-setosa', 1, 0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print(X_train.shape)
print(y_train.shape)

clf = MyPerceptron()
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))