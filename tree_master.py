import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from data_set import get_split_data

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


X_train, X_test, y_train, y_test = get_split_data()


X_train_vis = X_train.iloc[:, 2:4]
y_train_vis = y_train


# 서로 비교하고 싶은 코드를 만들고 싶엇는데 ai한테 물어보니 해당 코드를 만들어줫는데 해석하는데 중점을 둬야할듯 

models = {
    'Decision Tree': DecisionTreeClassifier(max_depth=None, random_state=42), 
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42)
}


def plot_boundaries(models, X, y):
    x_min, x_max = X.iloc[:, 0].min() - 1, X.iloc[:, 0].max() + 1
    y_min, y_max = X.iloc[:, 1].min() - 1, X.iloc[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

# 이게 핵심입니다. 컴퓨터는 "배경을 칠해!"라고 하면 못 알아듣습니다. 
# "여기 (0.1, 0.1) 좌표는 무슨 색? (0.1, 0.2) 좌표는 무슨 색?"
# 이렇게 점 하나하나를 다 찍어줘야 색칠을 할 수 있습니다.


    plt.figure(figsize=(15, 5))
    
    for i, (name, model) in enumerate(models.items()):
        
        model.fit(X, y)

        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        ax = plt.subplot(1, 3, i + 1)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap='viridis') 
        ax.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y, s=20, edgecolor='k', cmap='viridis') 
        ax.set_title(name)
        ax.set_xlabel("Petal Length")
        ax.set_ylabel("Petal Width")
    
    plt.tight_layout()
    plt.show()


plot_boundaries(models, X_train_vis, y_train_vis)



#아직까진 좀 직관적으로 바로 이해는 안가는데 우선 이렇다고 하는데 다시 공부 해봐야함
# 한 눈에 보는 데이터 변신 과정
# 2차원 판 (meshgrid) ⬇️ (펴기)

# 1차원 줄 (ravel) ⬇️ (합치기)

# 좌표 리스트 (np.c_) [[1,10], [2,10]...] <-- 모델 투입! ⬇️ (예측)

# 정답 리스트 [0, 0, 1, 2] ⬇️ (모양 잡기)

# 2차원 정답 판 (reshape) ⬇️ (그리기)

# 완성된 그림 (contourf)