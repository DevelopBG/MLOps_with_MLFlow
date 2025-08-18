"""
Here we will do the same as file1, but it will be completely remote server
using DagsHub
"""

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn

import dagshub
dagshub.init(repo_owner='DevelopBG', repo_name= "MLOps_with_MLFlow", mlflow=True)

# this uri can be acquired form  dagshub "desired repo->remote->experiments"
mlflow.set_tracking_uri("https://dagshub.com/DevelopBG/MLOps_with_MLFlow.mlflow")


wine = load_wine()
x = wine.data
y = wine.target

# train and test split
x_train, x_test,y_train, y_test = train_test_split(x,y,test_size=0.10, random_state=42)

# Define the parameters for RF
max_depth = 8
n_estimators = 5

# mention the experiment name
mlflow.set_experiment("my mlflow project2")

with mlflow.start_run(): # to start mlflow ( this is called context manager)
    rf = RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(x_train,y_train)
    prediction = rf.predict(x_test)
    accuracy = accuracy_score(y_test,prediction)

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("max_depth",max_depth)
    mlflow.log_param("n_estimator", n_estimators)

    # creating a confusion matrix plot
    cm = confusion_matrix(y_test,prediction)
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, xticklabels=wine.target_names,yticklabels=wine.target_names)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    plt.title("Coinfusion Matix")
    plt.savefig("confusion matirx.png")

    # logging the artifact using mlflow
    mlflow.log_artifact("confusion matirx.png")

    # logging the code using mlflow
    mlflow.log_artifact(__file__)

    #3 tagging
    mlflow.set_tags({'Author':'Bani','Project':'wine-classification'})
    # model logging
    mlflow.sklearn.save_model(rf, path="random-forest-model")

    print(accuracy)