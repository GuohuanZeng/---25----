import pandas as pd
import numpy as np
from statsmodels.graphics.mosaicplot import mosaic
import matplotlib.pyplot as plt
import seaborn as sns

# 读取文件
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx')

# 获取指定工作表中的数据
df = excel_file.parse('Sheet1')

# 查看数据的基本信息
print('数据基本信息：')
df.info()

# 查看数据集行数和列数
rows, columns = df.shape
print('数据前几行内容信息：')
print(df.head().to_csv(sep='\t', na_rep='nan'))

# 对数值型变量进行描述性统计分析，结果保留两位小数
numeric_desc = df.select_dtypes(include='number').describe().round(2)

# 对分类型变量进行描述性统计分析
object_desc = df.select_dtypes(include='object').describe()

# 输出结果
print('数值型变量描述性统计：')
print(numeric_desc)
print('分类型变量描述性统计：')
print(object_desc)

# 对object类型数据进行编码
object_columns = df.select_dtypes(include=['object']).columns
for col in object_columns:
    df[col] = df[col].astype('category').cat.codes

# 计算相关性矩阵（排除id列）
correlation_matrix = df.drop(columns='id').corr()

# 提取每个变量与target的相关性
correlation_with_target = correlation_matrix['target'].drop('target')
print('各变量与target的相关性：')
print(correlation_with_target)

# 连续型变量直方图
# 设置图片清晰度
plt.rcParams['figure.dpi'] = 300
# 设置中文字体（解决中文显示乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# 设置全局字体大小（核心：缩小文字避免遮挡）
plt.rcParams['font.size'] = 9

# 筛选出所有连续型变量（除去target列和id列）
continuous_columns = df.drop(columns=['target', 'id']).select_dtypes(include=['int64', 'float64']).columns

# 进一步筛选出取值种类多于5个的变量
filtered_columns = [col for col in continuous_columns if df[col].nunique() > 5]

# 计算需要绘制的子图数量
num_plots = len(filtered_columns)

# 计算需要多少页（每张图2行3列）
num_pages = (num_plots + 5) // 6

# 循环绘制每一页的子图
for page in range(num_pages):
    start_index = page * 6
    end_index = min((page + 1) * 6, num_plots)

    # 创建一个2x3的子图布局
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()

    for i in range(start_index, end_index):
        col = filtered_columns[i]
        ax = axes[i - start_index]
        sns.histplot(df[col], bins=10, kde=False, ax=ax)
        ax.set_title(f'{col} 直方图')
        ax.set_xlabel(col)
        ax.set_ylabel('频次')

    # 隐藏多余的子图
    for i in range(end_index - start_index, 6):
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()
