import pandas as pd

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 데이터프레임 정보 추출
# print(train.head(5))
# print(train.info())
# print(train.shape)
# print(train.columns)
# print(test.columns)
# print(train.dtypes)
# print(train['Glucose'].dtype)

# 인덱스 설정하기
# print(train.index)
train_ID_index = train.set_index("ID")
# print(train_ID_index)

# 인덱스 기반 행 접근
# print(train_ID_index.iloc[0])
# print(train_ID_index.iloc[2])
# print(train_ID_index.loc['TRAIN_000'])

# 인덱스 기반 다중 행 접근
# print(train_ID_index.loc[['TRAIN_000', 'TRAIN_002', 'TRAIN_004']])
# print(train_ID_index.iloc[[0,2,4]])
# print(train_ID_index.iloc[0:3])
# print(train_ID_index.loc['TRAIN_000':'TRAIN_003']) # 끝값 포함 됨

# 열 접근
# print(train_ID_index["Glucose"])
# print(type(train_ID_index["Glucose"]))
'''
Series는 인덱스가 함께 포함되며 데이터프레임과 달리 1차원 배열처럼 다룰 수 있고 수치 연산 및 다양한 pandas 함수 적용이 가능함
'''

# 행, 열 동시 접근
# print(train_ID_index.loc[:, "Glucose"])

# 다중 열 접근
# print(train_ID_index[["Glucose", "BloodPressure"]])
# print(train_ID_index.loc[:, ["Glucose", "BloodPressure"]])
# print(train_ID_index.loc[:,"Pregnancies":"BloodPressure"])
# print(train_ID_index.iloc[:,[1,2]])
# print(train_ID_index.iloc[:,1:4])

# 다중 행, 다중 열 동시 접근
# print(train_ID_index.loc[["TRAIN_000", "TRAIN_002"], ["Glucose", "BloodPressure"]])
# print(train_ID_index.loc["TRAIN_000":"TRAIN_003", "Glucose":"BMI"])
# print(train_ID_index.iloc[[0,2],[1,2]])
# print(train_ID_index.iloc[0:4, 1:5])

# 5. 탐색적 데이터 분석(EDA)과 기본 전처리
# print(train.describe()) # 데이터 기본 통계 확인
# print(train['Outcome'].value_counts()) # 고유값 및 그 개수 확인
# print(train['Outcome'].value_counts(normalize=True)) # 고유값 및 그 개수를 비율로 확인
# print(train['Outcome'].value_counts(ascending=True)) # 고유값 및 그 개수를 오름차순으로 확인
# print(train['Outcome'].value_counts().index)
# print(train['Outcome'].value_counts().values)

# outcome_labels = train['Outcome'].value_counts().index
# outcome_values = train['Outcome'].value_counts().values

# print(outcome_labels)
# print(outcome_values)

'''
    6. EDA(Exploratory Data Analysis) : 탐색적 데이터 분석
'''
# import matplotlib.pyplot as plt
# import seaborn as sns

'''
    6.1 출력 값의 분포를 막대그래프로 출력
'''
# 그래프 크기 설정
# plt.figure(figsize=(6,4))

# Outcome 값(0,1) 개수를 막대그래프로 시각화
# sns.barplot(x=outcome_labels, y=outcome_values)

# 그래프 출력
# plt.show()

'''
    6.2 컬럼 값의 히스토그램 출력
'''
# 그래프 크기 설정
# plt.figure(figsize=(6,4))

# 시각화할 변수 선택
# glucose_hist = train["Glucose"]

# Glucose의 분포를 히스토그램으로 시각화
# sns.histplot(x = glucose_hist)

# 그래프 제목 설정
# plt.title("혈당 값의 분포")

# 그래프 출력
# plt.show()

'''
    6.3 이상치 확인
'''
# 그래프 크기 설정
# plt.figure(figsize=(3,4))

# 시각화할 변수 선택
# BMI_box = train['BMI']

# BMT의 분포를 박스플롯(Box Plot)으로 시각화
# sns.boxplot(y=BMI_box)

# Y축 라벨 설정
# plt.ylabel("BMI (체질량지수)")

# 그래프 제목 설정
# plt.title("BMI의 이상치 확인")

# 그래프 출력
# plt.show()

'''
    6.4 산점도(Scatter Plot) - 두 변수 간 관계 시각화
'''
# plt.figure(figsize=(5,4))

# x축, y축 시각화할 변수 선택
# x_Glucose_scatter = train["Glucose"]
# y_Insulin_scatter = y=train["Insulin"]

# 혈당(Glucose)과 인슐린(Insulin)의 관계를 산점도(scatter plot)로 시각화
# sns.scatterplot(x=x_Glucose_scatter, y=y_Insulin_scatter)

# x축, y축 라벨 설정
# plt.xlabel("Glucose (혈당)")
# plt.ylabel("Insulin (인슐린)")

# 그래프 제목 설정
# plt.title("혈당과 인슐린의 관계")

# 그래프 출력
# plt.show()

'''
    6.5 결측치 찾기
'''
# print(train.isnull().sum())

'''
    6.6 이상치 제거
'''
# BMI값이 0인 데이터 찾기
# print(train["BMI"] == 0)
# print((train["BMI"] == 0).sum())

# BMI값이 0인 행 제거하기
# print(train["BMI"] != 0)
# print(train[train["BMI"] != 0])

# BMI값이 0인 행을 제거한 새로운 데이터프레임 생성
# train_filtered = train[train["BMI"] != 0]
# print(train.shape)
# print(train_filtered.shape)

'''
    6.7 이상치를 중앙값으로 대체하기
'''
# BMI의 중앙값 계산
# bmi_median = train["BMI"].median()
# print(bmi_median)

# BMI값이 0인 경우 중앙값으로 대체
# train["BMI"] = train["BMI"].replace(0, bmi_median)
# print(train["BMI"])

# BMI값이 0인 데이터 개수 계산
# print((train["BMI"] == 0).sum())

'''
    7. Feature Engineering : 특성 공학
'''

'''
    7.2 BloodPressure 컬럼의 0값을 중앙값으로 대체하기
'''
# BloodPressure_median = train["BloodPressure"].median()
# train["BloodPressure"] = train["BloodPressure"].replace(0, BloodPressure_median)

# import matplotlib.pyplot as plt
# import seaborn as sns

# 혈압의 분포 시각화
# plt.figure(figsize=(6,4))

# BloodPressure_hist = train["BloodPressure"]
# sns.histplot(x=BloodPressure_hist)

# plt.title("혈압 값의 분포")
# plt.show()

# 저혈압(혈압 <= 60) 개수 확인
# print((train["BloodPressure"] <= 60).sum())

# 고혈압(혈압 > 80) 개수 확인
# print((train["BloodPressure"] > 80).sum())

# 정상혈압 개수 확인
# print(((train["BloodPressure"] > 60) & (train["BloodPressure"] <= 80)).sum())

# 저혈압의 모든 행의 모든 열 출력
# print(train.loc[train["BloodPressure"] <= 60, :])

'''
    7.3 loc을 활용하여 혈압 그룹 추가하기
'''
# train.loc[train["BloodPressure"] <= 60, "BP_Category_loc"] = "저혈압"
# train.loc[(train["BloodPressure"] > 60) & (train["BloodPressure"] <= 80), "BP_Category_loc"] = "정상"
# train.loc[train["BloodPressure"] > 80, "BP_Category_loc"] = "고혈압"
# print(train)
# print(train["BP_Category_loc"].value_counts())

'''
    7.4 apply 함수 활용하기 : 데이터 변환 및 범주화
'''
# data = {"이름" : ["철수","영희","민수"], "나이":[15,22,18]}
# df = pd.DataFrame(data)
# print(df)

# def add_one(x):
#     return x + 1

# df["나이_플러스1"] = df["나이"].apply(add_one)
# print(df)

# def categorize_age(age):
#     if age >= 20:
#         return "성인"
#     else:
#         return "청소년"

# df["구분"] = df["나이"].apply(categorize_age)
# print(df)

# def categorize_blood_pressure(bp):
#     if bp<=60:
#         return "저혈압"
#     elif bp >= 80:
#         return "고혈압"
#     else:
#         return "정상"

# train["BP_Category_apply"] = train["BloodPressure"].apply(categorize_blood_pressure)
# print(train.head())

'''
    7.5 StandardScaler를 사용한 데이터 변환 및 정규화 확인
'''
# from sklearn.preprocessing import StandardScaler

# 정규화를 적용할 수치형 변수 선택(Outcome 제외)
# numeric_columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

# StandardScaler 객체 생성
# scaler = StandardScaler()

# StandardScaler를 사용하여 평균과 표준편차 계산
# scaler.fit(train[numeric_columns])

# print("각 열의 평균값: ", scaler.mean_)
# print("각 열의 표준편차: ", scaler.scale_)

# StandardScaler를 사용한 데이터 변환
# 원본 데이터를 유지하면서 변환된 데이터 생성
# train_scaled = train.copy()

# transform()을 사용하여 데이터 변환
# train_scaled[numeric_columns] = scaler.transform(train_scaled[numeric_columns])

# 변환된 데이터 확인
# print(train_scaled.head())

# 변환된 데이터의 평균과 표준편차 확인
# import numpy as np

# 평균과 표준편차 계산
# train_scaled_mean = train_scaled[numeric_columns].mean()
# train_scaled_std = train_scaled[numeric_columns].std()

# 평균과 표준편차 출력
# print("각 열의 정규화된 평균: ", np.round(train_scaled_mean, 4))
# print("각 열의 정규화된 표준편차: ", np.round(train_scaled_std, 4))


'''
    9. 모델 학습과 예측
'''
'''
    9.1 Feature화 Target 분리
'''
# Feature(입력 데이터, X) 설정
# X_train = train.drop(columns=["Outcome", "ID"])
# print(X_train)

# Target(정답 데이터, y) 설정
# y_train = train["Outcome"]
# print(y_train)

'''
    9.2 모델 학습
'''
# 로지스틱 회귀
# from sklearn.linear_model import LogisticRegression

# 모델 객체 생성
# model = LogisticRegression()

# 모델 학습(훈련)
# model.fit(X_train, y_train)

'''
    9.3 Test 데이터 전처리
'''
# test = pd.read_csv("test.csv")
# X_test = test.drop(columns=["ID"])

# print(X_train.head(3))
# print(X_test.head(3))

'''
    9.4 예측 수행(Test 데이터 사용)
'''
# y_prob = model.predict_proba(X_test)
# print(y_prob[:5])

# y_test = model.predict(X_test)
# print(y_test[:5])

'''
    9.5 예측 결과 저장하기 (Submission 파일 생성)
'''
# submission = pd.read_csv("sample_submission.csv")
# print(submission)
# submission["Outcome"] = y_test
# print(submission.head(5))

'''
    9.6 문자열을 제거 하지 않고 학습한 경우
'''
# import pandas as pd
# from sklearn.linear_model import LogisticRegression

# 데이터 불러오기
# train = pd.read_csv("train.csv")
# test = pd.read_csv("test.csv")

# Feature & Target 설정 (ID 제거)
# X = train.drop(columns=["Outcome, ID"])
# y = train["Outcome"]

# 모델 학습
# model = LogisticRegression() # 로지스틱 회귀 모델은 숫자 데이터(수치형 Feature)만 학습할 수 있음
# model.fit(X,y)


'''
    9.7 검증 데이터를 분리한 경우 : 학습과 평가 기능
'''
# from sklearn.model_selection import train_test_split

# train = pd.read_csv("train.csv")

# Feature & Target 설정 (ID 제거)
# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# print("X: ", X)
# print("y: ", y)

# X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, shuffle=False)

# print("X_train: ", X_train.shape)
# print("X_train: ", X_train)

# print("X_valid: ", X_valid.shape)
# print("X_valid: ", X_valid)

# print("y_train: ", y_train.shape)
# print("y_train: ", y_train)

# print("y_valid: ", y_valid.shape)
# print("y_valid: ", y_valid)

# model = LogisticRegression()
# model.fit(X_train, y_train)

# y_pred_valid = model.predict(X_valid)

# 예측값 출력
# print("예측값: ", y_pred_valid)

# 실제 정답값 출력
# print("실제 정답: ", y_valid.values)


'''
    9.8 검증 데이터를 분리하지 않은 경우
'''
# import pandas as pd
# from sklearn.linear_model import LogisticRegression

# 데이터 불러오기
# train = pd.read_csv("train.csv")
# test = pd.read_csv("test.csv")
# submission = pd.read_csv("sample_submission.csv")

# Feature & Target 설정 (ID 제거)
# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# 모델 학습 (Train 데이터 사용)
# model = LogisticRegression()
# model.fit(X,y) # 학습

# 예측 수행 (Test 데이터 사용)
# x_test = test.drop(columns=["ID"])
# y_pred = model.predict(x_test)

# 예측 결과를 sample_submission.csv 에 넣기
# submission["Outcome"] = y_pred
# print(submission.head())

# submission.to_csv("submission.csv", index=False)

'''
    10. 모델 평가
'''
'''
    10.1 검증 데이터가 있을 때의 모델 평가
'''
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression

# train = pd.read_csv("train.csv")

# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, shuffle=False)

# model = LogisticRegression()
# model.fit(X_train, y_train)

# y_pred_valid = model.predict(X_valid)

# print("예측값 : ", y_pred_valid)
# print("실제 정답: ", y_valid.values)

'''
    10.2 모델 평가 : 정확도(Accuracy) 계산
'''
# total_predictions = len(y_valid)
# print("전체 개수 : ", total_predictions)

# correct_predictions = (y_valid == y_pred_valid).sum()


'''
    11. 모델 평가
'''
'''
    11.1 검증 데이터로 모델 학습 및 예측
'''
# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LogisticRegression

# train = pd.read_csv("train.csv")

# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, shuffle=False)

# model = LogisticRegression()
# model.fit(X_train, y_train)

# y_pred_valid = model.predict(X_valid)

# print("예측값: ", y_pred_valid)
# print("실제 정답: ", y_valid.values)

'''
    11.2 정확도 계산
'''
# 정확도 직접 계산
# total_predictions = len(y_valid)
# print("전체 개수 : ", total_predictions)

# correct_predictions = (y_valid.values == y_pred_valid).sum()
# print("맞춘 개수 : ", correct_predictions)
# print(type(y_valid.values))

# accuracy_manual = correct_predictions / total_predictions
# print(f"직접 계산한 정확도 : {accuracy_manual:.4f}")

# # accuracy_score() 함수로 정확도 계산
# from sklearn.metrics import accuracy_score

# accuracy_valid = accuracy_score(y_valid, y_pred_valid)
# print(f"sklearn의 accuracy_score()로 계산한 정확도 : {accuracy_valid:.4f}")

'''
    11.3 검증 데이터가 없을 때의 모델 평가
'''
# import pandas as pd
# from sklearn.linear_model import LogisticRegression

# train = pd.read_csv("train.csv")
# test = pd.read_csv("test.csv")
# submission = pd.read_csv("sample_submission.csv")

# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# model = LogisticRegression()
# model.fit(X, y)

# x_test = test.drop(columns=["ID"])
# y_pred = model.predict(x_test)

# submission["Outcome"] = y_pred
# submission.to_csv("submission.csv", index=False)

'''
    13. 과적합
'''
# import pandas as pd
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt

# train = pd.read_csv("train.csv")

# X = train.drop(columns=["Outcome", "ID"])
# y = train["Outcome"]

# X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.2, shuffle=False)

'''
    13.1 의사결정나무 모델 학습 및 평가
'''
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.metrics import accuracy_score

# 의사결정나무 모델 학습 (과적합 가능성 있음)
# overfit_model = DecisionTreeClassifier()
# overfit_model.fit(X_train, y_train)

# Train 데이터 정확도
# y_pred_train = overfit_model.predict(X_train)
# accuracy_train = accuracy_score(y_train, y_pred_train)

# Validation 데이터 정확도
# y_pred_valid = overfit_model.predict(X_valid)
# accuracy_valid = accuracy_score(y_valid, y_pred_valid)

# print(f"과적합 모델 - Train 데이터 정확도: {accuracy_train:.4f}")
# print(f"과적합 모델 - Validation 데이터 정확도: {accuracy_valid:.4f}")
# print("Train 데이터에서 정확도가 높은데 Validation 데이터에서 크게 떨어진다면 과적합이 의심됩니다.")

'''
    14. 최종 모델 구축 및 제출 : 모든 과정 종합하기
'''
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler

train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_submission = pd.read_csv("sample_submission.csv")

# Train, Test에 범주화 적용
def categorize_blood_pressure(bp):
    if bp <= 60: return "저혈압"
    elif bp >= 80: return "고혈압"
    else: return "정상"

train["BP_Category_apply"] = train["BloodPressure"].apply(categorize_blood_pressure)
test["BP_Category_apply"] = test["BloodPressure"].apply(categorize_blood_pressure)

# 범주를 숫자로 변환
bp_mapping = {"저혈압" : 0, "정상" : 1, "고혈압" : 2}

train["BP_Category_apply"] = train["BP_Category_apply"].replace(bp_mapping) # Series의 replace는 딕셔너리도 인자로 받을 수 있음
test["BP_Category_apply"] = test["BP_Category_apply"].replace(bp_mapping)

# BloodPressure 컬럼 삭제
train = train.drop(columns=["BloodPressure"])
test = test.drop(columns=["BloodPressure"])

# X, y 분리(Outcome, ID 제거)
X_train = train.drop(columns=["Outcome", "ID"])
y_train = train["Outcome"]

X_test = test.drop(columns=["ID"])

# 0값을 중앙값으로 대체(Train 데이터 기준)
Glucose_median = X_train["Glucose"].median()
SkinThickness_median = X_train["SkinThickness"].median()
Insulin_median = X_train["Insulin"].median()
BMI_median = X_train["BMI"].median()

# Train, Test에 동일한 중앙값 적용
X_train["Glucose"] = X_train["Glucose"].replace(0, Glucose_median)
X_train["SkinThickness"] = X_train["SkinThickness"].replace(0, SkinThickness_median)
X_train["Insulin"] = X_train["Insulin"].replace(0, Insulin_median)
X_train["BMI"] = X_train["BMI"].replace(0, BMI_median)

X_test["Glucose"] = X_test["Glucose"].replace(0, Glucose_median)
X_test["SkinThickness"] = X_test["SkinThickness"].replace(0, SkinThickness_median)
X_test["Insulin"] = X_test["Insulin"].replace(0, Insulin_median)
X_test["BMI"] = X_test["BMI"].replace(0, BMI_median)

# StandardScaler(표준화) 적용
normalize_cols = ["Pregnancies", "Glucose", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]

scaler = StandardScaler()
X_train[normalize_cols] = scaler.fit_transform(X_train[normalize_cols])
X_test[normalize_cols] = scaler.fit_transform(X_test[normalize_cols])

# 모델 학습(의사결정나무)
model = DecisionTreeClassifier(max_depth=3) # 과적합 방지를 위해 max_depth 조정
model.fit(X_train, y_train)
y_test = model.predict(X_test)

sample_submission["Outcome"] = y_test
sample_submission.to_csv("submission.csv", index=False)