import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


from data_set import get_split_data


plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


X_train, X_test, y_train, y_test = get_split_data()


classifiers = {
    'Logistic Regression': LogisticRegression(),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'Random Forest': RandomForestClassifier(max_depth=3, random_state=42),
    'SVM': SVC(),
    'KNN': KNeighborsClassifier(n_neighbors=3)
}


print(f"{'Model':<20} | Score")
print("-" * 30)

results = {}
for name, model in classifiers.items():
    
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])
    
    pipe.fit(X_train, y_train)
    score = pipe.score(X_test, y_test)
    results[name] = score
    print(f"{name:<20} | {score:.4f}")


plt.figure(figsize=(10, 5))
sns.barplot(x=list(results.keys()), y=list(results.values()), palette='viridis')
plt.title("지도 학습(Classification) 모델 성능 비교")
plt.ylim(0.8, 1.0)
plt.show()