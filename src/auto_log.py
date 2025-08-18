"""
without explicitely mentioning what to log,
mlflow can also log important information automatically,
is called autolog
"""

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn

# this line of code change the mlflow uri starts with http
mlflow.set_tracking_uri("http://localhost:5000")

mlflow.get_tracking_uri

wine = load_wine()
x = wine.data
y = wine.target

# train and test split
x_train, x_test,y_train, y_test = train_test_split(x,y,test_size=0.10, random_state=42)

# Define the parameters for RF
max_depth = 5
n_estimators = 8

# mention the experiment name
mlflow.autolog()
mlflow.set_experiment("my mlflow project using autolog")

with mlflow.start_run(): # to start mlflow ( this is called context manager)
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(x_train,y_train)
    prediction = rf.predict(x_test)
    accuracy = accuracy_score(y_test,prediction)

    # mlflow.log_metric("accuracy", accuracy)
    # mlflow.log_param("max_depth",max_depth)
    # mlflow.log_param("n_estimator", n_estimators)

    # creating a confusion matrix plot
    cm = confusion_matrix(y_test,prediction)
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, xticklabels=wine.target_names,yticklabels=wine.target_names)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title("Coinfusion Matix")
    plt.savefig("confusion matirx.png")

    # logging the artifact using mlflow
    # mlflow.log_artifact("confusion matirx.png")

    # logging the code using mlflow
    # autolog does not log file automatically
    mlflow.log_artifact(__file__)

    #3 tagging
    # autolog does not log it
    mlflow.set_tags({'Author':'Bani','Project':'wine-classification'})
    
    # model logging
    # done automatically by autolog
    # mlflow.sklearn.log_model(rf, "random-forest-model")

    print(accuracy)