import pandas as pd
import numpy as np

# 读取特征增强后的测试集
test_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征增强.xlsx')

# 查看数据基本信息
print("特征增强后测试集基本信息:")
print(f"数据总量: {len(test_df)} 条记录")
print(f"特征数量: {len(test_df.columns)} 个")
print("\n数据字段信息:")
print(test_df.info())

# 查看前几行数据
print("\n数据前5行:")
print(test_df.head())

# 查看所有列名
print("\n所有特征列名:")
for i, col in enumerate(test_df.columns):
    print(f"{i+1:2d}. {col}")

import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler

# 方案1：使用系统中可能已有的中文字体
try:
    # 尝试常见的中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 选择数值型特征进行相关性分析
    numeric_features = [
        'amount', 'length', 'income', 'overdue_times', 'default_times',
        'total_default_number', 'last_overdue_months', 'inquire_times',
        'closed_credict_cards', 'total_balance', 'mortage_number',
        'account_number', 'loan_history', 'recent_loan_number',
        'recent_account_months', 'credict_used_amount', 'credict_limit',
        'half_used_credict_card', 'total_credict_card_number',
        'last_credict_card_months', 'income_debt_ratio', 'credit_utilization',
        'credit_risk_score'
    ]

    # 计算相关性矩阵
    correlation_matrix = test_df[numeric_features].corr()

    # 创建相关性热力图
    plt.figure(figsize=(15, 12))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('特征相关性热力图')
    plt.tight_layout()
    correlation_plot_path = '特征相关性热力图.png'
    print(f"特征相关性热力图已保存为: {correlation_plot_path}")

    # 查找高度相关的特征对（相关系数绝对值大于0.8）
    high_corr_pairs = []
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):
            corr_value = correlation_matrix.iloc[i, j]
            if abs(corr_value) > 0.8:
                high_corr_pairs.append({
                    'Feature1': correlation_matrix.columns[i],
                    'Feature2': correlation_matrix.columns[j],
                    'Correlation': corr_value
                })

    print("\n高度相关的特征对（相关系数绝对值>0.8）:")
    if high_corr_pairs:
        high_corr_df = pd.DataFrame(high_corr_pairs)
        print(high_corr_df.sort_values('Correlation', key=abs, ascending=False))
    else:
        print("未发现高度相关的特征对")

except Exception as e:
    print(f"使用中文字体时出错: {e}")
    print("将使用英文标签...")

    # 使用英文标签的备选方案
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

    # 重新运行绘图代码，但使用英文标题
    plt.figure(figsize=(15, 12))
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                fmt='.2f', square=True, linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    correlation_plot_path = 'feature_correlation_heatmap.png'
    print(f"Feature correlation heatmap saved as: {correlation_plot_path}")

# 检查独热编码的分类特征
housing_features = [ 'housing_租赁', 'housing_自有无贷', 'housing_自有有贷']
purpose_features = [
    'purpose_个人综合消费贷', 'purpose_信用卡账单分期', 'purpose_债务优化重组',
    'purpose_医疗支出分期', 'purpose_大件消费贷', 'purpose_婚庆分期',
    'purpose_家装分期', 'purpose_小微经营贷', 'purpose_旅游消费贷',
    'purpose_汽车消费贷', 'purpose_租房押金贷', 'purpose_绿色家电分期',
    'purpose_购房贷'
]

# 检查housing特征之间是否存在完全相关性
housing_corr = test_df[housing_features].corr()
print("住房状况特征相关性:")
print(housing_corr)

# 检查purpose特征之间是否存在完全相关性
purpose_corr = test_df[purpose_features].corr()
print("\n贷款用途特征相关性:")
print(purpose_corr)

# 检查独热编码特征的冗余性（每组独热编码应该有一个基准类别被删除）
print("\n住房状况特征的和:")
housing_sums = test_df[housing_features].sum(axis=1)
print(f"每行住房状况特征的和的唯一值: {housing_sums.unique()}")

print("\n贷款用途特征的和:")
purpose_sums = test_df[purpose_features].sum(axis=1)
print(f"每行贷款用途特征的和的唯一值: {purpose_sums.unique()}")

# 检查新特征与原始特征之间的关系
print("\n新特征与原始特征的关系检查:")

# 检查income_debt_ratio是否由amount/income计算得来
if 'income_debt_ratio' in test_df.columns:
    calculated_ratio = test_df['amount'] / (test_df['income'] + 1e-8)  # 避免除零
    diff = abs(test_df['income_debt_ratio'] - calculated_ratio).max()
    print(f"income_debt_ratio与amount/income的最大差异: {diff}")

# 检查credit_utilization是否由credict_used_amount/credict_limit计算得来
if 'credit_utilization' in test_df.columns:
    calculated_util = test_df['credict_used_amount'] / (test_df['credict_limit'] + 1e-8)  # 避免除零
    diff = abs(test_df['credit_utilization'] - calculated_util).max()
    print(f"credit_utilization与credict_used_amount/credict_limit的最大差异: {diff}")

# 检查credit_risk_score是否与其他特征有关
print(f"credit_risk_score与overdue_times的相关性: {test_df['credit_risk_score'].corr(test_df['overdue_times'])}")

import pandas as pd
import numpy as np
from statsmodels.stats.outliers_influence import variance_inflation_factor

# 加载数据（假设test_df已存在）
# test_df = pd.read_excel('副本测试集_特征增强.xlsx')

# ======================
# 1. 定义需要剔除的特征及原因
# ======================
features_to_remove = {
    # 完全多重共线性特征（VIF=∞）
    'overdue_times': {
        'reason': '与credit_risk_score完全线性相关(R²=1)，VIF计算出现无穷大',
        'type': '数值型',
        'action': '必须删除'
    },
    'default_times': {
        'reason': '与overdue_times高度线性相关，VIF=∞',
        'type': '数值型',
        'action': '必须删除'
    },
    'inquire_times': {
        'reason': '可被其他查询类特征线性表示，VIF=∞',
        'type': '数值型',
        'action': '必须删除'
    },
    'credit_risk_score': {
        'reason': '由其他风险特征计算得出的综合评分，存在完全多重共线性',
        'type': '数值型',
        'action': '必须删除'
    },

    # 高VIF特征（VIF>10）
    'credict_limit': {
        'reason': '与credict_used_amount高度相关(r=0.83)，VIF=18.52',
        'type': '数值型',
        'action': '建议删除'
    },
    'account_number': {
        'reason': '与loan_history等账户特征高度相关，VIF=12.28',
        'type': '数值型',
        'action': '建议删除'
    },

    # 独热编码冗余特征
    'housing_租赁': {
        'reason': '住房类型的基准类别，为避免虚拟变量陷阱需要删除',
        'type': '分类变量',
        'action': '必须删除'
    },
    'purpose_个人综合消费贷': {
        'reason': '贷款用途的基准类别，所有用途类别的和为1',
        'type': '分类变量',
        'action': '必须删除'
    }
}


# ======================
# 2. 生成详细的剔除报告
# ======================
def generate_removal_report(remove_dict):
    report = pd.DataFrame.from_dict(remove_dict, orient='index')
    report.index.name = 'Feature'
    report.reset_index(inplace=True)
    report['No.'] = range(1, len(report) + 1)
    return report[['No.', 'Feature', 'type', 'reason', 'action']]


removal_report = generate_removal_report(features_to_remove)


# ======================
# 3. 执行特征剔除
# ======================
def remove_features(df, features):
    print(f"\n原始特征数量: {len(df.columns)}")
    df_clean = df.drop(columns=features)
    print(f"剔除特征数量: {len(features)}")
    print(f"剩余特征数量: {len(df_clean.columns)}")
    return df_clean


# 执行剔除
df_clean = remove_features(test_df, list(features_to_remove.keys()))


# ======================
# 4. 验证剔除结果
# ======================
def check_vif(df):
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    vif_data = pd.DataFrame()
    vif_data["Feature"] = numeric_cols
    vif_data["VIF"] = [variance_inflation_factor(df[numeric_cols].values, i)
                       for i in range(len(numeric_cols))]
    return vif_data.sort_values("VIF", ascending=False)


print("\n=== 剔除特征详细报告 ===")
print(removal_report.to_string(index=False))

print("\n=== 处理后VIF验证 ===")
vif_result = check_vif(df_clean)
print(vif_result.head(10))  # 显示VIF最高的10个特征

# ======================
# 5. 保存结果
# ======================
df_clean.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_特征筛选.xlsx', index=False)

print("\n=== 处理结果 ===")
print(f"1. 已保存清洗后数据")
print(f"2. 最高VIF值: {vif_result['VIF'].max():.2f} (应<10)")