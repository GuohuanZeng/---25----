import pandas as pd

# 读取训练集和测试集
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx')
train_df = excel_file.parse()
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx')
test_df = excel_file.parse()

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

# 对类别型变量进行独热编码
train_df_encoded = pd.get_dummies(train_df, columns=['housing', 'purpose'])
test_df_encoded = pd.get_dummies(test_df, columns=['housing', 'purpose'])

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

# 使用随机森林进行特征选择（包含交叉项特征）
rf = RandomForestClassifier(n_estimators=100, random_state=42)
selector = SelectFromModel(rf, threshold='median')
selector.fit(X_train, y_train)

# 获取选择的特征及重要性
selected_features = X_train.columns[selector.get_support()]
selected_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': selector.estimator_.feature_importances_[selector.get_support()]
})
selected_importance_sorted = selected_importance.sort_values('importance', ascending=False)
sorted_selected_features = selected_importance_sorted['feature'].tolist()

print("按重要性排序的选中特征（含交叉项）：", sorted_selected_features)

# 保存选择后的数据集
cols_to_select = ['id'] + list(selected_features) + ['target']
train_df = train_df_encoded[cols_to_select]
cols_to_select = ['id'] + list(selected_features)
test_df = test_df_encoded[cols_to_select]

train_df.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征选择（含交叉项）.xlsx', index=False)
test_df.to_excel(r'C:\Users\Lenovo\Desktop\测试集_特征选择（含交叉项）.xlsx', index=False)