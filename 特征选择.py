import pandas as pd

# 读取训练集
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx')
train_df = excel_file.parse()

# 读取测试集
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx')
test_df = excel_file.parse()

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

# 对训练集和测试集的类别型变量进行独热编码
train_df_encoded = pd.get_dummies(train_df, columns=['housing', 'purpose'])
test_df_encoded = pd.get_dummies(test_df, columns=['housing', 'purpose'])

# 构造新特征
# 信用使用率
train_df_encoded['credit_utilization_rate'] = train_df_encoded['credict_used_amount'] / train_df_encoded['credict_limit']
test_df_encoded['credit_utilization_rate'] = test_df_encoded['credict_used_amount'] / test_df_encoded['credict_limit']

# 逾期频率
train_df_encoded['overdue_frequency'] = train_df_encoded['overdue_times'] / (train_df_encoded['last_overdue_months'] + 1)
test_df_encoded['overdue_frequency'] = test_df_encoded['overdue_times'] / (test_df_encoded['last_overdue_months'] + 1)

# 区分特征和目标变量
X_train = train_df_encoded.drop(['id', 'target'], axis=1)
y_train = train_df_encoded['target']
X_test = test_df_encoded.drop('id', axis=1)

# 使用随机森林进行特征选择
rf = RandomForestClassifier(n_estimators=100, random_state=42)
selector = SelectFromModel(rf, threshold='median')
selector.fit(X_train, y_train)

# 获取选择的特征
selected_features = X_train.columns[selector.get_support()]

# 获取选中特征的重要性得分
selected_importance = pd.DataFrame({
    'feature': selected_features,
    'importance': selector.estimator_.feature_importances_[selector.get_support()]
})

# 按重要性降序排序
selected_importance_sorted = selected_importance.sort_values('importance', ascending=False)
sorted_selected_features = selected_importance_sorted['feature'].tolist()

print("按重要性排序的选中特征：", sorted_selected_features)

cols_to_select = ['id'] + list(selected_features) + ['target']
train_df = train_df_encoded[cols_to_select]
cols_to_select = ['id'] + list(selected_features)
test_df = test_df_encoded[cols_to_select]

# 将结果保存为新的 Excel 文件
train_df.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征选择.xlsx', index=False)
test_df.to_excel(r'C:\Users\Lenovo\Desktop\测试集_特征选择.xlsx', index=False)