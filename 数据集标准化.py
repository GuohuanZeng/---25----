import pandas as pd

# 读取训练数据集
train_data = pd.read_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征选择（含交叉项）.xlsx')

# 读取测试集
test_data = pd.read_excel(r'C:\Users\Lenovo\Desktop\测试集_特征选择（含交叉项）.xlsx')

from sklearn.preprocessing import StandardScaler

# 定义训练集需要标准化的列
train_columns_to_standardize = [col for col in train_data.columns if col not in ['id', 'target']]

# 定义测试集需要标准化的列
test_columns_to_standardize = [col for col in test_data.columns if col not in ['id']]

# 创建标准化对象
scaler = StandardScaler()

# 对训练集进行标准化
train_data[train_columns_to_standardize] = scaler.fit_transform(train_data[train_columns_to_standardize])

# 对测试集进行标准化
test_data[test_columns_to_standardize] = scaler.transform(test_data[test_columns_to_standardize])

# 将结果保存为 Excel 文件
train_path = r'C:\Users\Lenovo\Desktop\训练数据集_特征选择_标准化（含交叉项）.xlsx'
test_path = r'C:\Users\Lenovo\Desktop\测试集_特征选择_标准化（含交叉项）.xlsx'
train_data.to_excel(train_path, index=False)
test_data.to_excel(test_path, index=False)
