import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 读取文件
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\训练数据集_样本重构.xlsx')

# 获取指定工作表中的数据
df = excel_file.parse('Sheet1')

# 定义特征和目标变量
X = df.drop(['target'], axis=1)
y = df['target']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 构建决策树模型
dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(X_train, y_train)

# 进行预测
y_pred = dtc.predict(X_test)

# 评估模型
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print('模型评估指标：')
print(f'准确率：{accuracy}')
print(f'精确率：{precision}')
print(f'召回率：{recall}')
print(f'F1 分数：{f1}')