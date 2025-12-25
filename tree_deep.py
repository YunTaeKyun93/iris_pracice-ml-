import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import confusion_matrix, classification_report
from data_set import get_split_data

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


X_train, X_test, y_train, y_test = get_split_data()

tree_model = DecisionTreeClassifier(max_depth=3, random_state=42)
tree_model.fit(X_train,y_train)

y_pred = tree_model.predict(X_test)
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
#심화 시각화 (두 개를 동시에 띄웁니다) block False하면서 해봣는데 너무 불편해서 찾아보니까 2개 띄우는것도 있엇음;;
fig, ax = plt.subplots(1, 2, figsize=(18, 6))
plot_tree(tree_model, 
          feature_names=X_train.columns,  
          class_names=['Setosa(0)', 'Versicolor(1)', 'Virginica(2)'], 
          filled=True, ax=ax[0])
ax[0].set_title("트리 구조 (어떤 질문을 던지는가?)")
sns.barplot(x=tree_model.feature_importances_, y=X_train.columns, ax=ax[1])
ax[1].set_title("특성 중요도 (어떤 변수가 결정적인가?)")

plt.tight_layout()
plt.show()