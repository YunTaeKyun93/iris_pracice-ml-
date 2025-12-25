import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split



def get_split_data():
  
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def get_full_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    return X, y, iris.target_names, iris.feature_names