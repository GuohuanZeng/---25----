import pandas as pd
import numpy as np

# 读取Excel文件
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx')

# 获取所有表名
sheet_names = excel_file.sheet_names

# 读取数据
df = excel_file.parse('Sheet1')

# 查看数据基本信息
print('数据基本信息：')
df.info()

# 查看数据集行数和列数
rows, columns = df.shape
print(f"\n数据集形状：{rows} 行, {columns} 列")

# 查看前几行数据
print('\n数据前5行：')
print(df.head())

# 检查缺失值
print('\n各列缺失值统计：')
missing_values = df.isnull().sum()
print(missing_values)

# 检查重复值
duplicate_count = df.duplicated().sum()
print(f'\n重复行数量: {duplicate_count}')

# 查看数值型变量的描述性统计
numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
print("数值型变量描述性统计：")
print(df[numeric_columns].describe())

# 查看分类变量
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
print("\n分类变量：")
print(categorical_columns)

# 查看分类变量的分布
for col in categorical_columns:
    print(f"\n{col} 分布：")
    print(df[col].value_counts())

import matplotlib.pyplot as plt
# 定义检测异常值的函数
def detect_outliers_iqr(df, column):
    """使用IQR方法检测异常值"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers, lower_bound, upper_bound


# 检查可能存在异常值的列
columns_to_check = ['amount', 'income', 'last_overdue_months', 'recent_account_months',
                    'credict_used_amount', 'credict_limit', 'last_credict_card_months']

outlier_info = {}

print("异常值检测结果：")
print("=" * 50)

for col in columns_to_check:
    outliers, lower_bound, upper_bound = detect_outliers_iqr(df, col)
    outlier_info[col] = {
        'count': len(outliers),
        'lower_bound': lower_bound,
        'upper_bound': upper_bound,
        'outlier_indices': outliers.index.tolist()
    }
    print(f"{col}:")
    print(f"  正常范围: [{lower_bound:.2f}, {upper_bound:.2f}]")
    print(f"  异常值数量: {len(outliers)}")
    if len(outliers) > 0:
        print(f"  异常值: {outliers[col].tolist()}")
    print("-" * 30)

# 特别关注一些极值
print("\n特别关注的极值：")
print("=" * 50)
print(f"income最大值: {df['income'].max()} (ID: {df.loc[df['income'].idxmax(), 'id']})")
print(f"credict_limit最大值: {df['credict_limit'].max()} (ID: {df.loc[df['credict_limit'].idxmax(), 'id']})")
print(
    f"recent_account_months最大值: {df['recent_account_months'].max()} (ID: {df.loc[df['recent_account_months'].idxmax(), 'id']})")
print(
    f"credict_used_amount最大值: {df['credict_used_amount'].max()} (ID: {df.loc[df['credict_used_amount'].idxmax(), 'id']})")

from sklearn.preprocessing import StandardScaler

# 选择需要标准化的数值列（排除id和target列）
columns_to_scale = [col for col in numeric_columns if col not in ['id', 'target']]

# 创建标准化器
scaler = StandardScaler()

# 对数据进行标准化
df_scaled = df.copy()
df_scaled[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])

# 查看标准化后的数据统计信息
print("标准化后的数据统计信息：")
print(df_scaled[columns_to_scale].describe())

# 保存标准化参数，便于后续使用
scaling_params = {
    'means': scaler.mean_,
    'stds': scaler.scale_,
    'columns': columns_to_scale
}

print("\n标准化参数：")
for i, col in enumerate(columns_to_scale):
    print(f"{col}: 均值={scaler.mean_[i]:.4f}, 标准差={scaler.scale_[i]:.4f}")

# 创建可视化图表展示异常值和标准化效果
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
# 设置中文字体（解决中文显示乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 1. 原始数据箱线图（展示异常值）
df[['amount', 'income', 'credict_used_amount', 'credict_limit']].boxplot(ax=axes[0,0])
axes[0,0].set_title('原始数据箱线图（部分数值特征）')
axes[0,0].tick_params(axis='x', rotation=45)

# 2. 标准化后数据箱线图
df_scaled[['amount', 'income', 'credict_used_amount', 'credict_limit']].boxplot(ax=axes[0,1])
axes[0,1].set_title('标准化后数据箱线图（部分数值特征）')
axes[0,1].tick_params(axis='x', rotation=45)

# 3. 特定列的直方图（原始数据）
axes[1,0].hist(df['income'], bins=30, alpha=0.7, color='skyblue')
axes[1,0].set_title('收入分布（原始数据）')
axes[1,0].set_xlabel('收入')
axes[1,0].set_ylabel('频次')

# 4. 特定列的直方图（标准化后）
axes[1,1].hist(df_scaled['income'], bins=30, alpha=0.7, color='lightcoral')
axes[1,1].set_title('收入分布（标准化后）')
axes[1,1].set_xlabel('标准化收入')
axes[1,1].set_ylabel('频次')
plt.tight_layout()

# 展示异常值数量统计
plt.figure(figsize=(12, 6))
outlier_counts = [outlier_info[col]['count'] for col in columns_to_check]
plt.bar(range(len(columns_to_check)), outlier_counts, color=plt.cm.tab20c(0))
plt.xlabel('特征')
plt.ylabel('异常值数量')
plt.title('各特征异常值数量')
plt.xticks(range(len(columns_to_check)), columns_to_check, rotation=45)
plt.tight_layout()

# 创建一个包含异常值标记的新数据框
df_with_outliers = df.copy()

# 添加异常值标记列
for col in columns_to_check:
    outlier_col_name = f'{col}_is_outlier'
    df_with_outliers[outlier_col_name] = False
    df_with_outliers.loc[outlier_info[col]['outlier_indices'], outlier_col_name] = True

# 保存标准化后的数据
df_scaled.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_标准化.xlsx', index=False)
print("标准化后的数据已保存为 训练数据集_标准化.xlsx")


# 输出处理结果总结
print("\n数据处理完成！")