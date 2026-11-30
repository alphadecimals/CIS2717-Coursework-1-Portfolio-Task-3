#import necessary libraries

import scipy as sp
import sklearn
from sklearn import model_selection
from sklearn import tree
from sklearn import metrics
from sklearn import ensemble
from sklearn import preprocessing
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv('CIS2717CW13/processed_loan_train_no_id.csv', header=0)

# Print the data head and the information about the data
# This is the data that I preprocessed in the previous task and saved as a CSV file. I will now load it into a pandas dataframe and print the head and info of the data to see what it looks like.
print(data.head())
print(data.info())

# Now I need to split it into features (x) and targets(y).
x = data.drop("Loan_Status", axis=1)
y = data["Loan_Status"]

#Splitting into training and testing data.
x_train, x_test, y_train, y_test = model_selection.train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)

#Impleqmenting the Decision Tree Classifier.
#Creating instance of the Decision Tree Classifier
dtc = tree.DecisionTreeClassifier(random_state=42)
training = dtc.fit(x_train, y_train)
# Now I will use the trained model to make predictions on the test data and evaluate the performance of the model using accuracy score and confusion matrix.
accuracy_score = metrics.accuracy_score
confusion_matrix = metrics.confusion_matrix
y_pred = dtc.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))

classification_report1 = metrics.classification_report(y_test, y_pred)
print("Classification Report: \n", classification_report1)

print("Decision Tree Accuracy on Test Set: ", dtc.score(x_test, y_test))
print("Decision Tree Accuracy on Training Set: ", dtc.score(x_train, y_train))

# Now I will use Random Forest Classifier.
ftc = ensemble.RandomForestClassifier(random_state=42)
ftc.fit(x_train, y_train)
y_pred = ftc.predict(x_test)
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))

classification_report1 = metrics.classification_report(y_test, y_pred)
print("Classification Report: \n", classification_report1)
print("Random Forest Accuracy on Test Set: ", ftc.score(x_test, y_test))
print("Random Forest Accuracy on Training Set: ", ftc.score(x_train, y_train))

#Now I will be using SVM Classifier.
ss = preprocessing.StandardScaler()
x_train_scaled = ss.fit_transform(x_train)
x_test_scaled = ss.transform(x_test)

#Creating instance of the SVM Classifier
svc = SVC(random_state=42)
svc.fit(x_train_scaled, y_train)
y_pred = svc.predict(x_test_scaled)
print("Accuracy: ", accuracy_score(y_test, y_pred))
print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))

# Now for Additional evaluation metrics.
#Implementing Classification reports, and the test vs train accuracy on all models, so I've inserted the code I've used for this throughout.
classification_report1 = metrics.classification_report(y_test, y_pred)
print("Classification Report: \n", classification_report1)
print("SVM Accuracy on Test Set: ", svc.score(x_test_scaled, y_test))
print("SVM Accuracy on Training Set: ", svc.score(x_train_scaled, y_train))

#Now to implement cross validation on all three model.
# Cross-validation for Decision Tree
cross_val_score = model_selection.cross_val_score
dtc_scores = cross_val_score(dtc, x_train, y_train, cv=5)
print("Decision Tree Cross-Validation Scores: ", dtc_scores)
print("Decision Tree Mean CV Score: ", dtc_scores.mean())
print("Decision Tree Standard Deviation of CV Scores: ", dtc_scores.std())

# Cross-validation for Random Forest
ftc_scores = cross_val_score(ftc, x_train, y_train, cv=5)
print("Random Forest Cross-Validation Scores: ", ftc_scores)
print("Random Forest Mean CV Score: ", ftc_scores.mean())
print("Random Forest Standard Deviation of CV Scores: ", ftc_scores.std())
# Cross-validation for SVM
svc_scores = make_pipeline(ss, svc)
svc_scores = cross_val_score(svc_scores, x_train, y_train, cv=5)
print("SVM Cross-Validation Scores: ", svc_scores)
print("SVM Mean CV Score: ", svc_scores.mean())
print("SVM Standard Deviation of CV Scores: ", svc_scores.std())

