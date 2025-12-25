import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


from data_set import get_full_data


plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False


X, y, target_names, feature_names = get_full_data()


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


kmeans = KMeans(n_clusters=3, random_state=42)
cluster_labels = kmeans.fit_predict(X_scaled)


fig, axes = plt.subplots(1, 2, figsize=(16, 6))


sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=target_names[y], palette='deep', ax=axes[0])
axes[0].set_title("실제 정답 (Original Labels)")


sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=cluster_labels, palette='viridis', ax=axes[1])
axes[1].set_title("K-Means 군집화 결과 (No Labels)")

plt.show()



#여기 결과를 보고 형태는 같은데 섞여잇는게 달라서 궁금해서 ai한테 물어봄 아래가 결과

# 요약
# 위치(좌우)가 바뀐 것: PCA 계산 과정에서 부호가 바뀐 것이니 정상입니다. (거울 모드)

# 모양이 다른 것: K-Means가 섞인 데이터를 억지로 3등분 하려다 보니 생긴 오차입니다.

# "위치는 거울처럼 바뀔 수 있고, 기계는 억지로 나누려고 한다." 이 두 가지만 기억하면 비지도 학습 결과 해석은 끝입니다!