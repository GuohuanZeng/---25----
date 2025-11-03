import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier  # 新增GradientBoostingClassifier导入
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# 读取训练数据
df = pd.read_excel(r'C:\Users\Lenovo\Desktop\训练数据集_混合采样2（含交叉项）.xlsx', sheet_name='Sheet1')

# 划分特征和目标变量
X = df.drop(['target'], axis=1)
y = df['target']

# 划分训练集和验证集
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 选择模型并训练（替换为梯度提升树模型）
gb = GradientBoostingClassifier(random_state=42)  # 梯度提升树模型
gb.fit(X_train, y_train)

# 在训练集上进行预测（用于计算训练集指标）
y_train_pred = gb.predict(X_train)
y_train_proba = gb.predict_proba(X_train)[:, 1]  # 获取正类的预测概率

# 计算训练集混淆矩阵
tn, fp, fn, tp = confusion_matrix(y_train, y_train_pred).ravel()

# 计算训练集指标
error_rate = (fp + fn) / (tn + fp + fn + tp)  # 错判率
tpr = tp / (tp + fn) if (tp + fn) != 0 else 0  # 真正例率（召回率）
fpr = fp / (fp + tn) if (fp + tn) != 0 else 0  # 假正例率
auc = roc_auc_score(y_train, y_train_proba)     # AUC值

# 输出训练集指标
print("训练集模型评估指标：")
print(f"错判率: {error_rate:.4f}")
print(f"TPR (真正例率): {tpr:.4f}")
print(f"FPR (假正例率): {fpr:.4f}")
print(f"AUC值: {auc:.4f}\n")

# 在验证集上进行预测和评估
y_pred = gb.predict(X_val)
print("验证集分类报告：")
print(classification_report(y_val, y_pred))

# 处理测试集并预测
test_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\测试集_特征选择_标准化（含交叉项）.xlsx')
X_test = test_df.drop(['id'], axis=1)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)  # 对齐特征列

# 测试集预测
test_predictions = gb.predict(X_test)

# 保存预测结果（修改文件名以区分模型）
result_df = pd.DataFrame({
    'id': test_df['id'],
    'target': test_predictions
})
result_df.to_excel(r'C:\Users\Lenovo\Desktop\测试集_梯度提升树预测结果2（含交叉项）.xlsx', index=False)
print("\n测试集预测完成，结果已保存为：测试集_梯度提升树预测结果2（含交叉项）.xlsx")