import pandas as pd

# 读取训练集和测试集
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx')
train_df = excel_file.parse()
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx')
test_df = excel_file.parse()

# 对类别型变量进行独热编码
train_df_encoded = pd.get_dummies(train_df, columns=['housing', 'purpose'])
test_df_encoded = pd.get_dummies(test_df, columns=['housing', 'purpose'])
test_df_encoded = test_df_encoded.drop('housing_其他', axis=1)

# 构造基础新特征
# 信用使用率
train_df_encoded['credit_utilization_rate'] = train_df_encoded['credict_used_amount'] / train_df_encoded['credict_limit']
test_df_encoded['credit_utilization_rate'] = test_df_encoded['credict_used_amount'] / test_df_encoded['credict_limit']

# 逾期频率
train_df_encoded['overdue_frequency'] = train_df_encoded['overdue_times'] / (train_df_encoded['last_overdue_months'] + 1)
test_df_encoded['overdue_frequency'] = test_df_encoded['overdue_times'] / (test_df_encoded['last_overdue_months'] + 1)

# 构造交叉项特征
## 1. 数值特征间交叉
# 信用使用率与逾期频率的交互（反映信用使用与逾期的综合影响）
train_df_encoded['utilization_overdue_interact'] = train_df_encoded['credit_utilization_rate'] * train_df_encoded['overdue_frequency']
test_df_encoded['utilization_overdue_interact'] = test_df_encoded['credit_utilization_rate'] * test_df_encoded['overdue_frequency']

# 信用额度与逾期次数的交互（反映高额度下的逾期风险）
train_df_encoded['limit_overdue_interact'] = train_df_encoded['credict_limit'] * train_df_encoded['overdue_times']
test_df_encoded['limit_overdue_interact'] = test_df_encoded['credict_limit'] * test_df_encoded['overdue_times']

## 2. 数值与类别特征交叉（使用独热编码后的类别特征）
# 获取独热编码后的类别列名
housing_cols = [col for col in train_df_encoded.columns if col.startswith('housing_')]
purpose_cols = [col for col in train_df_encoded.columns if col.startswith('purpose_')]

# 信用使用率与住房类型的交叉
for col in housing_cols:
    train_df_encoded[f'credit_utilization_{col}'] = train_df_encoded['credit_utilization_rate'] * train_df_encoded[col]
    test_df_encoded[f'credit_utilization_{col}'] = test_df_encoded['credit_utilization_rate'] * test_df_encoded[col]

# 逾期频率与贷款用途的交叉
for col in purpose_cols:
    train_df_encoded[f'overdue_frequency_{col}'] = train_df_encoded['overdue_frequency'] * train_df_encoded[col]
    test_df_encoded[f'overdue_frequency_{col}'] = test_df_encoded['overdue_frequency'] * test_df_encoded[col]

# 区分特征和目标变量
X_train = train_df_encoded.drop(['id', 'target'], axis=1)
y_train = train_df_encoded['target']
X_test = test_df_encoded.drop('id', axis=1)

# ----------------------
# 替换为PCA特征降维
# ----------------------
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# 1. 特征标准化（PCA对特征尺度敏感，必须进行标准化）
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # 用训练集拟合并标准化
X_test_scaled = scaler.transform(X_test)        # 用训练集的标准化参数处理测试集

# 2. 应用PCA降维
# 可通过n_components指定主成分数量（如n_components=10）或解释方差比例（如n_components=0.95表示保留95%方差）
pca = PCA(n_components=0.9, random_state=42)  # 保留95%的方差
X_train_pca = pca.fit_transform(X_train_scaled)  # 用训练集拟合PCA并转换
X_test_pca = pca.transform(X_test_scaled)        # 用训练集的PCA参数转换测试集

# 3. 输出PCA信息
print(f"PCA保留的主成分数量: {pca.n_components_}")
print(f"累计解释方差比例: {sum(pca.explained_variance_ratio_):.4f}")
print("各主成分解释方差比例:")
for i, ratio in enumerate(pca.explained_variance_ratio_, 1):
    print(f"PC{i}: {ratio:.4f}")

# 4. 准备保存数据（合并id、主成分和目标变量）
# 主成分列名
pca_columns = [f'PC{i}' for i in range(1, pca.n_components_ + 1)]

# 训练集：合并id、主成分和target
train_pca_df = pd.DataFrame(X_train_pca, columns=pca_columns)
train_pca_df['id'] = train_df_encoded['id'].reset_index(drop=True)  # 保持id对应
train_pca_df['target'] = y_train.reset_index(drop=True)
# 调整列顺序（id在前，主成分中间，target在后）
train_pca_df = train_pca_df[['id'] + pca_columns + ['target']]

# 测试集：合并id和主成分
test_pca_df = pd.DataFrame(X_test_pca, columns=pca_columns)
test_pca_df['id'] = test_df_encoded['id'].reset_index(drop=True)
# 调整列顺序（id在前，主成分在后）
test_pca_df = test_pca_df[['id'] + pca_columns]

# 保存PCA处理后的数据集
train_pca_df.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_PCA降维.xlsx', index=False)
test_pca_df.to_excel(r'C:\Users\Lenovo\Desktop\测试集_PCA降维.xlsx', index=False)