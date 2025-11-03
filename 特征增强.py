import pandas as pd
import numpy as np
from statsmodels.graphics.mosaicplot import mosaic
import matplotlib.pyplot as plt
import seaborn as sns

# 读取文件
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\训练数据集_标准化.xlsx')

# 获取指定工作表中的数据
df = excel_file.parse('Sheet1')

# 1. 基于业务知识的特征组合
# 计算收入负债比（假设amount为负债相关）
df['income_debt_ratio'] = df['income'] / df['amount']

# 计算信用使用率
df['credit_utilization'] = df['credict_used_amount'] / df['credict_limit']

# 2. 对分类变量进行独热编码
# 对housing和purpose进行独热编码
df = pd.get_dummies(df, columns=['housing', 'purpose'])

# 3. 创建衍生特征
# 计算信用风险得分（简单示例：逾期次数、违约次数和征信查询次数加权和）
df['credit_risk_score'] = df['overdue_times'] * 0.4 + df['default_times'] * 0.4 + df['inquire_times'] * 0.2

# 将结果保存为新的 Excel 文件
df.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征增强.xlsx', index=False)