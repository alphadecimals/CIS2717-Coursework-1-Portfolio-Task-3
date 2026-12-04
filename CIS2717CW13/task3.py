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

def readData():
    # Read the data from the CSV file and return it as a pandas' dataframe.
    # Print the data head and the information about the data
    # This is the data that I preprocessed in the previous task and saved as a CSV file. I will now load it into a pandas' dataframe and print the head and info of the data to see what it looks like.
    data = pd.read_csv('CIS2717CW13/processed_loan_train_no_id.csv', header=0)
    print(data.head())
    print(data.info())
    return data

def splitData(data):
    # Split the data into features (x) and targets(y).
    x = data.drop("Loan_Status", axis=1)
    y = data["Loan_Status"]
    #Splitting into training and testing data.
    x_train, x_test, y_train, y_test = model_selection.train_test_split(x, y, test_size=0.2, stratify=y, random_state=42)
    return x, y, x_train, x_test, y_train, y_test


def decisionTreeClassifier(x_train, x_test, y_train, y_test):
    #Impleqmenting the Decision Tree Classifier.
    #Creating instance of the Decision Tree Classifier
    dtc = tree.DecisionTreeClassifier(random_state=42)
    training = dtc.fit(x_train, y_train)
    # Now I will use the trained model to make predictions on the test data and evaluate the performance of the model using accuracy score and confusion matrix.
    confusion_matrix = metrics.confusion_matrix
    y_pred = dtc.predict(x_test)
    print("Accuracy: ", metrics.accuracy_score(y_test, y_pred))
    print("Confusion Matrix: \n", confusion_matrix(y_test, y_pred))

    classification_report1 = metrics.classification_report(y_test, y_pred)
    print("Classification Report: \n", classification_report1)

    print("Decision Tree Accuracy on Test Set: ", dtc.score(x_test, y_test))
    print("Decision Tree Accuracy on Training Set: ", dtc.score(x_train, y_train))

# Now I will use Random Forest Classifier.
def randomForestClassifier(x_train, x_test, y_train, y_test):
    ftc = ensemble.RandomForestClassifier(random_state=42)
    ftc.fit(x_train, y_train)
    y_pred = ftc.predict(x_test)
    print("Accuracy: ", metrics.accuracy_score(y_test, y_pred))
    print("Confusion Matrix: \n", metrics.confusion_matrix(y_test, y_pred))

    classification_report1 = metrics.classification_report(y_test, y_pred)
    print("Classification Report: \n", classification_report1)
    print("Random Forest Accuracy on Test Set: ", ftc.score(x_test, y_test))
    print("Random Forest Accuracy on Training Set: ", ftc.score(x_train, y_train))

#Now I will be using SVM Classifier.
def svmClassifier(x_train, x_test, y_train, y_test):
    ss = preprocessing.StandardScaler()
    x_train_scaled = ss.fit_transform(x_train)
    x_test_scaled = ss.transform(x_test)

    #Creating instance of the SVM Classifier
    svc = SVC(random_state=42)
    svc.fit(x_train_scaled, y_train)
    y_pred = svc.predict(x_test_scaled)
    print("Classification Report: \n", metrics.classification_report(y_test, y_pred))
    print("Accuracy: ", metrics.accuracy_score(y_test, y_pred))
    print("Confusion Matrix: \n", metrics.confusion_matrix(y_test, y_pred))

def additionalEvaluationMetrics(x_train, x_test, y_train, y_test):
    ss = preprocessing.StandardScaler()
    x_train_scaled = ss.fit_transform(x_train)
    x_test_scaled = ss.transform(x_test)
    svc = SVC(random_state=42)
    svc.fit(x_train_scaled, y_train)
    y_pred = svc.predict(x_test_scaled)
    
    # Now for Additional evaluation metrics.
    classification_report1 = metrics.classification_report(y_test, y_pred)
    print("Classification Report: \n", classification_report1)
    print("SVM Accuracy on Test Set: ", svc.score(x_test_scaled, y_test))
    print("SVM Accuracy on Training Set: ", svc.score(x_train_scaled, y_train))

    #Now to implement cross validation on all three models.
    # Cross-validation for Decision Tree
    dtc = tree.DecisionTreeClassifier(random_state=42)
    cross_val_score = model_selection.cross_val_score
    dtc_scores = cross_val_score(dtc, x_train, y_train, cv=5)
    print("Decision Tree Cross-Validation Scores: ", dtc_scores)
    print("Decision Tree Mean CV Score: ", dtc_scores.mean())
    print("Decision Tree Standard Deviation of CV Scores: ", dtc_scores.std())

    # Cross-validation for Random Forest
    ftc = ensemble.RandomForestClassifier(random_state=42)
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

def hyperparameterTuning(x_train, x_test, y_train, y_test):
    dtc = tree.DecisionTreeClassifier(random_state=42)
    ftc = ensemble.RandomForestClassifier(random_state=42)
    ss = preprocessing.StandardScaler()
    svc = SVC(random_state=42)
    #Now to implement Hyperparameter tuning.
    model_selection.GridSearchCV
    # Decision Tree Hyperparameter Tuning
    dtc_param_grid = {
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    dtc_grid_search = model_selection.GridSearchCV(dtc, dtc_param_grid, cv=5)
    dtc_grid_search.fit(x_train, y_train)
    print("Decision Tree Best Parameters: ", dtc_grid_search.best_params_)
    print("Decision Tree Best Cross-Validation Score: ", dtc_grid_search.best_score_)

    # Random Forest Hyperparameter Tuning
    ftc_param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 5, 10, 15],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }   

    ftc_grid_search = model_selection.GridSearchCV(ftc, ftc_param_grid, cv=5)
    ftc_grid_search.fit(x_train, y_train)
    print("Random Forest Best Parameters: ", ftc_grid_search.best_params_)
    print("Random Forest Best Cross-Validation Score: ", ftc_grid_search.best_score_)

    # SVM Hyperparameter Tuning
    svc_param_grid = {
        'svc__C': [0.1, 1, 10],
        'svc__gamma': [0.001, 0.01, 0.1],
        'svc__kernel': ['linear', 'rbf']
    }
    svc_scores = make_pipeline(ss, svc)
    svc_grid_search = model_selection.GridSearchCV(svc_scores, svc_param_grid, cv=5)
    svc_grid_search.fit(x_train, y_train)
    print("SVM Best Parameters: ", svc_grid_search.best_params_)
    print("SVM Best Cross-Validation Score: ", svc_grid_search.best_score_)
    print("SVM Best Cross-Validation Score: ", svc_grid_search.best_score_)

    #Now for final model evaluation & visualisations.

    best_dtc = dtc_grid_search.best_estimator_
    best_ftc = ftc_grid_search.best_estimator_
    best_svc = svc_grid_search.best_estimator_

    print("Decision Tree Test Score: ", best_dtc.score(x_test, y_test))
    print("Decision Tree Test Predictions: ", best_dtc.predict(x_test))
    print("Decision Tree Test Confusion Matrix: \n", metrics.confusion_matrix(y_test, best_dtc.predict(x_test)))
    print("Decision Tree Test Classification Report: \n", metrics.classification_report(y_test, best_dtc.predict(x_test)))

    print("Decision Tree Training Score: ", best_dtc.score(x_train, y_train))
    print("Decision Tree Training Predictions: ", best_dtc.predict(x_train))
    print("Decision Tree Training Confusion Matrix: \n", metrics.confusion_matrix(y_train, best_dtc.predict(x_train)))
    print("Decision Tree Training Classification Report: \n", metrics.classification_report(y_train, best_dtc.predict(x_train)))

    print("Random Forest Test Score: ", best_ftc.score(x_test, y_test))
    print("Random Forest Test Predictions: ", best_ftc.predict(x_test))
    print("Random Forest Test Confusion Matrix: \n", metrics.confusion_matrix(y_test, best_ftc.predict(x_test)))
    print("Random Forest Test Classification Report: \n", metrics.classification_report(y_test, best_ftc.predict(x_test)))

    print("Random Forest Training Score: ", best_ftc.score(x_train, y_train))
    print("Random Forest Training Predictions: ", best_ftc.predict(x_train))
    print("Random Forest Training Confusion Matrix: \n", metrics.confusion_matrix(y_train, best_ftc.predict(x_train)))
    print("Random Forest Training Classification Report: \n", metrics.classification_report(y_train, best_ftc.predict(x_train)))

    print("SVM Test Score: ", best_svc.score(x_test, y_test))
    print("SVM Test Predictions: ", best_svc.predict(x_test))
    print("SVM Test Confusion Matrix: \n", metrics.confusion_matrix(y_test, best_svc.predict(x_test)))
    print("SVM Test Classification Report: \n", metrics.classification_report(y_test, best_svc.predict(x_test)))

    print("SVM Training Score: ", best_svc.score(x_train, y_train))
    print("SVM Training Predictions: ", best_svc.predict(x_train))
    print("SVM Training Confusion Matrix: \n", metrics.confusion_matrix(y_train, best_svc.predict(x_train)))
    print("SVM Training Classification Report: \n", metrics.classification_report(y_train, best_svc.predict(x_train)))

    metrics.ConfusionMatrixDisplay.from_predictions(y_test, best_svc.predict(x_test))
    return best_dtc, best_ftc, best_svc
# Bar chart comparing test-set accuracy for all three tuned models.

def graphicalEvaluation(best_dtc, best_ftc, best_svc, x_train, x_test, y_train, y_test):
    models = ['Decision Tree', 'Random Forest', 'SVM']
    test_accuracies = [
        best_dtc.score(x_test, y_test),
        best_ftc.score(x_test, y_test),
        best_svc.score(x_test, y_test),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, np.asarray(test_accuracies, dtype=float), color=['#4C72B0', '#55A868', '#C44E52'])
    ax.set_xlabel('Models')
    ax.set_ylabel('Accuracy')
    ax.set_title('Tuned Model Test Accuracy')
    ax.set_ylim(0, 1)
    ax.bar_label(bars, fmt='%.3f')
    plt.tight_layout()
    plt.savefig('CIS2717CW13/test_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Bar chart comparing training-set accuracy for all three tuned models.
    training_accuracies = [
        best_dtc.score(x_train, y_train),
        best_ftc.score(x_train, y_train),
        best_svc.score(x_train, y_train),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(models, np.asarray(training_accuracies, dtype=float), color=['#4C72B0', '#55A868', '#C44E52'])
    ax.set_xlabel('Models')
    ax.set_ylabel('Accuracy')
    ax.set_title('Tuned Model Training Accuracy')
    ax.set_ylim(0, 1)
    ax.bar_label(bars, fmt='%.3f')
    plt.tight_layout()
    plt.savefig('CIS2717CW13/training_accuracy.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Display all test-set confusion matrices in separate subplots.
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, model_name, model in zip(
        axes,
        models,
        [best_dtc, best_ftc, best_svc],
    ):
        metrics.ConfusionMatrixDisplay.from_predictions(
            y_test,
            model.predict(x_test),
            ax=ax,
            cmap='Blues',
        )
        ax.set_title(f'{model_name} Confusion Matrix')

    plt.tight_layout()
    plt.savefig('CIS2717CW13/confusion_matrix_heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    data = readData()
    x, y, x_train, x_test, y_train, y_test = splitData(data)
    decisionTreeClassifier(x_train, x_test, y_train, y_test)
    randomForestClassifier(x_train, x_test, y_train, y_test)
    svmClassifier(x_train, x_test, y_train, y_test)
    additionalEvaluationMetrics(x_train, x_test, y_train, y_test)
    best_dtc, best_ftc, best_svc = hyperparameterTuning(x_train, x_test, y_train, y_test)
    graphicalEvaluation(best_dtc, best_ftc, best_svc, x_train, x_test, y_train, y_test)


if __name__ == '__main__':
    main()