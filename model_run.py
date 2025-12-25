import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


def get_data():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name="target")
    # 층화 추출(stratify)로 클래스 비율 유지하며 분리
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y), iris.target_names, iris.feature_names

(X_train, X_test, y_train, y_test), target_names, feature_names = get_data()


pipelines = {
    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(random_state=42))
    ]),
    'Decision Tree (Depth=3)': Pipeline([
        ('scaler', StandardScaler()),
        ('model', DecisionTreeClassifier(max_depth=3, random_state=42)) 
    ])
}


results = {}

print(f" {'Model':<25} | {'Accuracy':<10}")
print("-" * 40)

for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    
    y_pred = pipe.predict(X_test)
    

    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    
    print(f"{name:<25} | {acc:.4f}")
    

print("-" * 40)


best_tree_model = pipelines['Decision Tree (Depth=3)'].named_steps['model']

plt.figure(figsize=(12, 6))
plot_tree(
    best_tree_model, 
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True
)
plt.title("DesicionTre e depth 3개")
plt.show()

log_pred = pipelines['Logistic Regression'].predict(X_test)
cm = confusion_matrix(y_test, log_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=target_names, yticklabels=target_names)
plt.title("Confusion Matrix (Logistic Regression)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()