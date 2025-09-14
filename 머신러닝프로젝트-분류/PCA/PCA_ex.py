'''
    1. 데이터 준비
'''
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
submission = pd.read_csv("sample_submission.csv")

# PCA를 수행할 때, ID와 타겟의 정보는 불필요하므로 제거
train = train.drop(['ID', 'Outcome'], axis=1)
test = test.drop(['ID'], axis=1)

# 예시 이미지 파일을 넘파이 배열로 변환
original_image = Image.open('car.jpg')
image_array = np.array(original_image)


# 원본 이미지 확인
# plt.figure(figsize=(8,4))
# plt.imshow(image_array)
# plt.axis('off')
# plt.show()


'''
    2. 이미지 차원축소
'''
# RGB 채널 분리
r = image_array[:,:,0]
g = image_array[:,:,1]
b = image_array[:,:,2]

print(r.shape)
# 각 채널에 대해 PCA 수행
pca_R = PCA(n_components=0.8, svd_solver='full')
pca_G = PCA(n_components=0.8, svd_solver='full')
pca_B = PCA(n_components=0.8, svd_solver='full')

pca_R.fit(r)
pca_G.fit(g)
pca_B.fit(b)

R_transformed = pca_R.transform(r)
G_transformed = pca_G.transform(g)
B_transformed = pca_B.transform(b)

# 변환된 데이터로부터 각 채널 복원
R_restored = pca_R.inverse_transform(R_transformed)
G_restored = pca_G.inverse_transform(G_transformed)
B_restored = pca_B.inverse_transform(B_transformed)

# 복원된 채널을 결합하여 최종 이미지 생성
image_restored = np.stack((R_restored, G_restored, B_restored), axis=2)

# 원본 이미지와 복원된 이미지 시각화 및 저장
# fig, ax = plt.subplots(1, 2, figsize=(12,6))
# ax[0].imshow(image_array)
# ax[0].set_title('Original Image')
# ax[0].axis('off')

# ax[1].imshow(image_restored.astype('uint8'))
# ax[1].set_title('Restored Image')
# ax[1].axis('off')

# plt.show()

'''
    3. 데이터 전처리
'''
# PCA를 수행하기 전에 결측치를 처리하고 스케일링을 수행하여 데이터 분산을 올바르게 파악할 수 있도록 해야함
from sklearn.preprocessing import StandardScaler

columns_to_replace = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

for col in columns_to_replace:
    mean_val = train[col].replace(0, np.nan).mean()
    train[col] = train[col].replace(0, mean_val)
    test[col] = train[col].replace(0, mean_val)

# 데이터에 대한 표준화 : 평균을 0, 표준편차를 1로 조정
scaler = StandardScaler()
scaled_train = scaler.fit_transform(train)
scaled_test = scaler.transform(test)


'''
    4. PCA 구현(1) : 특잇값 분해
    PCA를 수행하는데에는 고유값 및 고유벡터를 사용하는 방법과 특이값 분해(Singular Value Decomposition(SVD))를 사용하는 방법이 있음
    주로 SVD가 선호되는데, SVD는 고유값 분해에 비해 수치적으로 더 안정적임(특히, 고차원 데이터나 특이값이 매우 작은 경우에 이점이 있음)
    또한, 고차원 데이터에 대해서도 효율적으로 작동하며, 분산이 낮은 주성분을 빠르게 제거할 수 있음
'''
# np.linalg.svd() 함수는 SVD를 수행함
# U : 왼쪽 특이 벡터들을 담고 있는 행렬로, 원본 데이터의 행과 관련된 변환을 나타냄
# S : 특이값들이 대각선에 위치하는 대각 행렬로, 데이터의 각 축에 대한 분산을 나타냄
# Vt : 오른쪽 특이 벡터들의 전치 행렬로, 원본 데이터의 특성(열)과 관련된 정보를 담고 있음
U, S, Vt = np.linalg.svd(scaled_train, full_matrices=False)
print(f"Vt의 shape은 {Vt.shape}입니다.")
print(Vt)


'''
    5. PCA 구현(2) : 주성분 선택
'''
# 주성분 개수 설정
n_components = 3

# n_components에 해당하는 주성분만 선택
components_train = Vt[:n_components]

print(components_train.shape)

'''
    6. PCA 구현(3) : 데이터 투영
'''
# 학습 데이터를 주성분에 투영
pca_train = np.dot(scaled_train, components_train.T)

# 테스트 데이터를 주성분에 투영
pcat_test = np.dot(scaled_test, components_train.T)

print(f"PCA가 완료된 train 데이터의 shape은 {pca_train.shape}입니다.")


'''
    7. 사이킷런을 활용한 정형데이터 PCA
    위와 같은 복잡한 절차를 수행할 필요 없이 간단하게 주성분을 도와주는 클래스
'''
from sklearn.decomposition import PCA

pca = PCA(n_components=3)
pca.fit(scaled_train)

train_pca = pca.transform(scaled_train)
test_pca = pca.transform(scaled_test)

print(pd.DataFrame(train_pca))
print(f"각 주성분의 설명 비율은 {pca.explained_variance_ratio_}입니다.")