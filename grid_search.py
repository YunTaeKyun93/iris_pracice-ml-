import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score
from data_set import get_split_data

X_train, X_test, y_train, y_test = get_split_data()

dt_params = {
    'max_depth': [3, 5, 7, None],          
    'min_samples_split': [2, 3, 5]         
}


rf_params = {
    'n_estimators': [50, 100, 200],        
    'max_depth': [3, 5, 7, None]           
}


print("1. Decision Tree 최적화 시작#!@#@!#@!#@!#@!#@!#@!")
grid_dt = GridSearchCV(DecisionTreeClassifier(random_state=42), dt_params, cv=5, n_jobs=-1)
grid_dt.fit(X_train, y_train)

print(f"최적의 설정값: {grid_dt.best_params_}")
print(f"교차 검증 최고 점수: {grid_dt.best_score_:.4f}")


print("2. Random Forest 최적화 시작#!@#@!#@!#@!#@!#@!#@!")
grid_rf = GridSearchCV(RandomForestClassifier(random_state=42), rf_params, cv=5, n_jobs=-1)
grid_rf.fit(X_train, y_train)

print(f"최적의 설정값: {grid_rf.best_params_}")
print(f"교차 검증 최고 점수: {grid_rf.best_score_:.4f}")

print("3. 최종 테스트 데이터 평가 (Test Set)#!@#@!#@!#@!#@!#@!#@!")

best_dt = grid_dt.best_estimator_
best_rf = grid_rf.best_estimator_


acc_dt = accuracy_score(y_test, best_dt.predict(X_test))
acc_rf = accuracy_score(y_test, best_rf.predict(X_test))

print(f"Decision Tree 최종 정확도: {acc_dt:.4f}")
print(f"Random Forest 최종 정확도: {acc_rf:.4f}")