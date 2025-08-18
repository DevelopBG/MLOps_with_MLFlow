from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
import pandas as pd
import mlflow

# loading dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns= data.feature_names)
y = pd.Series(data.target, name= 'target')


x_train, x_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42)

# defining classifier
rf = RandomForestClassifier(random_state=42)

param_grid = {
    'n_estimators':[10, 50, 199],
    'max_depth':[None, 10,20,30]
}

# Applying grid search

grid_search = GridSearchCV(estimator=rf, param_grid=param_grid,cv=5, n_jobs=-1, verbose=2)

# runing without mlflow-------------------------
# grid_search.fit(x_tain, y_train)
# best_param = grid_search.best_params_
# best_score = grid_search.best_score_
# print(best_param)
# print(best_score)

# now it will be done using mlflow---------------
mlflow.set_experiment("breast-cancer-rf-hp1")

with mlflow.start_run() as parent:
    grid_search.fit(x_train,y_train)

    # log all the child run
    for i in range(len(grid_search.cv_results_['params'])):

        # this is to be done to log all the cv experiments not only just the best one
        with mlflow.start_run(nested=True) as child:
            mlflow.log_params(grid_search.cv_results_['params'][i])
            mlflow.log_metric("accuracy",grid_search.cv_results_["mean_test_score"][i])

    # displaying the best parameters and the best score
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    # log params
    mlflow.log_params(best_params)

    # log metrics
    mlflow.log_metric('accuracy', best_score)

    # log training data
    train_df = x_train.copy()
    train_df['target'] = y_train

    train_df = mlflow.data.from_pandas(train_df) # mlflow cannot just log data, we need to put it through a frame
    mlflow.log_input(train_df, "training")

    # log for test data
    test_df = x_test.copy()
    test_df['target']= y_test

    test_df= mlflow.data.from_pandas(test_df,'testing')

    mlflow.log_artifact(__file__)

    # model saving
    mlflow.sklearn.log_model(grid_search.best_estimator_, "random_forest")

    # set tag
    mlflow.set_tags({'author':'bani','experiment':'random_forest_breast_cancer'})

    print(best_params)
    print(best_score)


