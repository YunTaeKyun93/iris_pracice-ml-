from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from data_set import get_iris_data 


X_train, X_test, y_train, y_test = get_iris_data()

model = LogisticRegression(
  max_iter=1009,
  random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)
print(y_pred[:10])
print(y_proba[:5])
print('===============')
print(accuracy_score(y_test, y_pred))

iris_confusion_matrix = confusion_matrix(y_test, y_pred)
print('===============')
print(iris_confusion_matrix)
print('===============')
print(classification_report(y_test, y_pred))



