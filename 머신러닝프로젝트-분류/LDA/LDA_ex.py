'''
    LDA(선형판별분석)은 고차원 데이터를 저차원으로 축소하는데 사용되는 기법으로
    주로 분류 문제에서 데이터의 클래스를 잘 구분할 수 있는 축을 찾는데 초점을 둠
    클래스 간 분산은 최대화하고, 클래스 내 분산은 최소화하는 방식으로 작동함

'''

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("train.csv")
train = train.drop(['index', 'type'], axis=1)
# print(train.head())

# 독립 / 종속변수 설정
x_train = train.drop('quality', axis=1)
y_train = train['quality']

# 데이터 표준화
scaler = StandardScaler()
scaler.fit(x_train)
scaled_train = scaler.transform(x_train)

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA

# LDA 객체 생성
lda = LDA()

# LDA를 훈련 데이터에 적용
lda.fit(scaled_train, y_train)
lda_transformed_train = lda.transform(scaled_train)

# LDA로 생성된 컬럼명을 작성하기 위함
lda_columns = [f'lda{i+1}' for i in range(lda_transformed_train.shape[1])]

lda_df = pd.DataFrame(lda_transformed_train, columns=lda_columns)
# print(lda_df.head())

# LDA 시각화
# LDA의 Scree Plot은 각 LDA 특성이 설명하는 분산의 비율을 나타냄
# plt.figure(figsize=(10,6))
# plt.plot(range(1, lda_transformed_train.shape[1] + 1), lda.explained_variance_ratio_)
# plt.xlabel('LDA Components')
# plt.ylabel('Explained Variance Ratio')
# plt.title('Scree Plot for LDA')
# plt.show()

# PCA를 이용한 분산 설명률 및 구성 요소 시각화
# PCA의 Scree Plot은 각 주성분(Components)이 데이터의 분산에 기여하는 정도를 나타냄
from sklearn.decomposition import PCA

pca = PCA()

# 훈련 데이터에 PCA 적용
pca.fit(scaled_train, y_train)
pca_transformed_train = pca.transform(scaled_train)

# Scree Plot 그리기
# plt.figure(figsize=(10,6))
# plt.plot(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_, marker='o')
# plt.title('Scree Plot for PCA')
# plt.xlabel('Number of Components')
# plt.ylabel('Explaiend Variance Ratio')
# plt.xticks(range(1, len(pca.explained_variance_ratio_) + 1))
# plt.show()

# LDA, PCA 객체 재생성
lda = LDA(n_components=2)
pca = PCA(n_components=4)

# LDA, PCA를 훈련 데이터에 적용
lda.fit(scaled_train, y_train)
pca.fit(scaled_train)

# 차원 축소가 완료된 각 데이터
lda_transformed_train = lda.transform(scaled_train)
pca_transformed_train = pca.transform(scaled_train)


# PCA 변환된 데이터를 이용하여 2차원 시각화를 수행합니다.
# 코드를 드래그 한 뒤 `ctrl + /` 단축키를 사용하면 주석을 일괄해제할 수 있습니다.
plt.figure(figsize=(16, 8))

# LDA 변환 결과 시각화
plt.subplot(1, 2, 1)
sns.scatterplot(x=lda_transformed_train[:, 0], y=lda_transformed_train[:, 1], hue=y_train, palette=plt.cm.rainbow)
plt.title('2D Projection from LDA')
plt.xlabel('LDA Component 1')
plt.ylabel('LDA Component 2')

# PCA 변환 결과 시각화 (처음 두 주성분 사용)
plt.subplot(1, 2, 2)
sns.scatterplot(x=pca_transformed_train[:, 0], y=pca_transformed_train[:, 1], hue=y_train, palette=plt.cm.rainbow)
plt.title('2D Projection from PCA')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')

plt.show()

# LDA, PCA를 3D로 시각화
from mpl_toolkits.mplot3d import Axes3D

fig = plt.figure(figsize=(20,10))

# LDA 3D 시각화 (가상의 3번째 축 추가)
ax = fig.add_subplot(1,2,1,projection='3d')
scatter = ax.scatter(xs=lda_transformed_train[:,0]
                    , ys=lda_transformed_train[:,1]
                    , zs=np.zeros_like(lda_transformed_train[:,0])
                    , c=y_train
                    , cmap=plt.cm.rainbow)
ax.set_title('LDA: 2D Projection with Zero Third Dimemsion')
ax.set_xlabel('LDA Component 1')
ax.set_ylabel('LDA Component 2')
ax.set_zlabel('Zero Axis')

# PCA 3D 시각화 (처음 세 주성분 사용)
ax = fig.add_subplot(1,2,2,projection='3d')
scatter = ax.scatter(xs=pca_transformed_train[:,0]
                    , ys=pca_transformed_train[:,1]
                    , zs=pca_transformed_train[:,2]
                    , c=y_train
                    , cmap=plt.cm.rainbow)
ax.set_title('PCA: First 3 Components')
ax.set_xlabel('PCA Component 1')
ax.set_ylabel('PCA Component 2')
ax.set_zlabel('PCA Component 3')

legend = ax.legend(*scatter.legend_elements(), title='Classes')
ax.add_artist(legend)

plt.show()