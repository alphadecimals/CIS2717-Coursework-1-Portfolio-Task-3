#import necessary libraries

import scipy as sp
import sklearn
from sklearn import model_selection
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