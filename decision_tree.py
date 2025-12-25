from sklearn.metrics import confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier,plot_tree
import matplotlib.pyplot as plt
from data_set import get_iris_data 


X_train, X_test, y_train, y_test = get_iris_data()


tree  = DecisionTreeClassifier(
  random_state=42
)

tree.fit(X_train,y_train)
y_pred = tree.predict(X_test)
print('===============')
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


# plt.figure(figsize=(16, 10))
# plot_tree(
#   tree, 
#   feature_names=iris.feature_names,
#   class_names=iris.target_names,
#   filled=True
# )
# plt.show()
print('===============LIMITED===============')

#지금 표를 보면 얼추 제대로 되는거 같은데 과적합 의심 되는곳이 샘플 1~2 개짜리 즉 조그만한거 맞추려고 조건을 계속 쪼개다보니까 이건 암기에 가깝다!!!!
# 그래서 max_depth을 제한을 둬서 조금 덜 똑똑하게 만들어서 해보자


tree_limited = DecisionTreeClassifier(
  max_depth=3,
  random_state=42
)

tree_limited.fit(X_train,y_train)
y_pred = tree_limited.predict(X_test)
print('===============')
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))


plt.figure(figsize=(16, 10))
plot_tree(
  tree_limited, 
  feature_names=iris.feature_names,
  class_names=iris.target_names,
  filled=True
)
plt.show()

