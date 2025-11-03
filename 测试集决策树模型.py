import pandas as pd
import numpy as np

# ---------------------- Step 1：读取测试集数据 ----------------------
# 读取测试集（路径与训练集路径保持一致，需确保文件存在）
df_test = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx', sheet_name='Sheet1')
# 保留id列（用于后续预测结果匹配）
test_id = df_test['id'].copy()

# ---------------------- Step 2：特征增强（与训练集完全一致） ----------------------
# 1. 基于业务知识的特征组合
# 计算收入负债比（避免分母为0，测试集amount均为正数，无需额外处理）
df_test['income_debt_ratio'] = df_test['income'] / df_test['amount']
# 计算信用使用率（测试集credict_limit均为正数，无需额外处理）
df_test['credit_utilization'] = df_test['credict_used_amount'] / df_test['credict_limit']

# 2. 对分类变量（housing、purpose）进行独热编码
df_test = pd.get_dummies(df_test, columns=['housing', 'purpose'])

# 3. 创建衍生特征：信用风险得分
df_test['credit_risk_score'] = (df_test['overdue_times'] * 0.4 +
                               df_test['default_times'] * 0.4 +
                               df_test['inquire_times'] * 0.2)

# ---------------------- Step 3：保存特征增强后的测试集 ----------------------
df_test.to_excel(r'C:\Users\Lenovo\Desktop\测试集_特征增强.xlsx', index=False)
print("测试集特征增强完成，已保存为：测试集_特征增强.xlsx")

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# ---------------------- Step 1：加载训练数据（样本重构后的训练集） ----------------------
# 读取样本重构后的训练集（用于训练决策树，路径与样本重构输出一致）
df_train_resampled = pd.read_excel(r'C:\Users\Lenovo\Desktop\训练数据集_混合采样1.xlsx', sheet_name='Sheet1')
# 定义训练集特征（排除target，训练集无id，与《决策树模型.py》逻辑一致）
X_train = df_train_resampled.drop(['target'], axis=1)
y_train = df_train_resampled['target']

# ---------------------- Step 2：加载特征增强后的测试集 ----------------------
df_test_enhanced = pd.read_excel(r'C:\Users\Lenovo\Desktop\测试集_特征增强.xlsx')
# 定义测试集特征（排除id，与训练集特征列对齐，缺失列填充0）
X_test = df_test_enhanced.drop(['id'], axis=1)
# 关键：对齐训练集与测试集的特征列（避免独热编码类别差异导致的特征不匹配）
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# ---------------------- Step 3：训练决策树模型（与训练集参数一致） ----------------------
# 构建决策树（random_state=42，与《决策树模型.py》保持一致）
dtc = DecisionTreeClassifier(random_state=42)
dtc.fit(X_train, y_train)
print("决策树模型训练完成")

# ---------------------- Step 4：测试集预测与结果保存 ----------------------
# 预测测试集目标变量
y_test_pred = dtc.predict(X_test)
# 构建预测结果（包含id与对应预测值）
result_df = pd.DataFrame({
    'id': df_test_enhanced['id'],
    'target_pred': y_test_pred  # target_pred为预测结果（0/1，代表风险类别）
})
# 保存预测结果
result_df.to_excel(r'C:\Users\Lenovo\Desktop\测试集_决策树预测结果1.xlsx', index=False)
print("测试集预测完成，结果已保存为：测试集_决策树预测结果.xlsx")