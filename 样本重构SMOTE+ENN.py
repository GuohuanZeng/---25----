# 导入所需库（新增可视化和统计相关库）
from imblearn.combine import SMOTEENN, SMOTETomek
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题

# ===================== 1. 数据读取与预处理（与原逻辑一致）=====================
# 读取Excel文件
excel_file = pd.ExcelFile(r'C:\Users\Lenovo\Desktop\训练数据集_特征选择_标准化（含交叉项）.xlsx')
df = excel_file.parse('Sheet1')

# 定义特征（X）和目标变量（y）：排除id（唯一标识）和target（标签）
X = df.drop(['id', 'target'], axis=1)
y = df['target']

# 记录采样前的基础信息
original_total = len(y)
original_class_count = Counter(y)
original_minority_class = min(original_class_count.keys(), key=lambda k: original_class_count[k])  # 少数类标签
original_majority_class = max(original_class_count.keys(), key=lambda k: original_class_count[k])  # 多数类标签


# ===================== 2. 混合采样（二选一，推荐SMOTEENN）=====================
# 选项1：SMOTE+ENN（过采样少数类后，用ENN删除重叠/孤立样本，降低过拟合）
sampler = SMOTEENN(random_state=42)
sampler_name = "SMOTE+ENN"

# 选项2：SMOTE+Tomek Links（过采样少数类后，删除多数类与少数类的Tomek对，保留更多样本）
# sampler = SMOTETomek(random_state=42)
# sampler_name = "SMOTE+Tomek Links"

# 执行采样
X_resampled, y_resampled = sampler.fit_resample(X, y)

# 记录采样后的信息
resampled_total = len(y_resampled)
resampled_class_count = Counter(y_resampled)


# ===================== 3. 可视化：采样前后类别分布对比（柱状图）=====================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))  # 1行2列子图，总宽度12，高度5

# 子图1：采样前类别分布
classes = list(original_class_count.keys())
counts_original = list(original_class_count.values())
bars1 = ax1.bar(classes, counts_original, color=['#3498db', '#e74c3c'], width=0.6)
ax1.set_title(f'采样前类别分布\n（总样本数：{original_total}）', fontsize=14, pad=15)
ax1.set_xlabel('目标类别（0/1）', fontsize=12)
ax1.set_ylabel('样本数量', fontsize=12)
ax1.set_xticks(classes)
ax1.grid(axis='y', alpha=0.3)  # 添加水平网格线，便于读数

# 在柱子上添加数值标签
for bar, count in zip(bars1, counts_original):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 2,
             f'{count}\n（{count/original_total*100:.1f}%）',
             ha='center', va='bottom', fontsize=11)

# 子图2：采样后类别分布
counts_resampled = list(resampled_class_count.values())
bars2 = ax2.bar(classes, counts_resampled, color=['#3498db', '#e74c3c'], width=0.6)
ax2.set_title(f'采样后类别分布（{sampler_name}）\n（总样本数：{resampled_total}）', fontsize=14, pad=15)
ax2.set_xlabel('目标类别（0/1）', fontsize=12)
ax2.set_ylabel('样本数量', fontsize=12)
ax2.set_xticks(classes)
ax2.grid(axis='y', alpha=0.3)

# 在柱子上添加数值标签
for bar, count in zip(bars2, counts_resampled):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 2,
             f'{count}\n（{count/resampled_total*100:.1f}%）',
             ha='center', va='bottom', fontsize=11)

# 调整子图间距，避免重叠
plt.tight_layout()

# 保存图片到桌面（格式为PNG，分辨率300dpi，清晰可用）
plt.savefig(r'C:\Users\Lenovo\Desktop\采样1前后类别分布对比.png', dpi=300, bbox_inches='tight')
plt.close()  # 关闭画布，释放内存


# ===================== 4. 生成结构化分析报告（控制台输出）=====================
print("="*60)
print(f"          {sampler_name}混合采样效果分析报告")
print("="*60)

# 4.1 数据基础信息
print(f"\n一、数据基础信息")
print(f"  • 特征数量：{X.shape[1]} 个（已排除id和target）")
print(f"  • 采样前总样本数：{original_total} 个")
print(f"  • 采样后总样本数：{resampled_total} 个")
print(f"  • 样本变化量：{resampled_total - original_total} 个（{((resampled_total/original_total)-1)*100:.1f}%）")

# 4.2 采样前后类别分布对比
print(f"\n二、采样前后类别分布详情")
print(f"  采样前：")
print(f"    • 多数类（{original_majority_class}）：{original_class_count[original_majority_class]} 个（{original_class_count[original_majority_class]/original_total*100:.1f}%）")
print(f"    • 少数类（{original_minority_class}）：{original_class_count[original_minority_class]} 个（{original_class_count[original_minority_class]/original_total*100:.1f}%）")
print(f"    • 类别不平衡比例：{original_class_count[original_majority_class]/original_class_count[original_minority_class]:.1f}:1")

print(f"\n  采样后：")
print(f"    • 类别{original_majority_class}：{resampled_class_count[original_majority_class]} 个（{resampled_class_count[original_majority_class]/resampled_total*100:.1f}%）")
print(f"    • 类别{original_minority_class}：{resampled_class_count[original_minority_class]} 个（{resampled_class_count[original_minority_class]/resampled_total*100:.1f}%）")
print(f"    • 类别平衡比例：{max(resampled_class_count.values())/min(resampled_class_count.values()):.1f}:1")

# 4.3 采样效果核心指标
minority_growth = resampled_class_count[original_minority_class] - original_class_count[original_minority_class]
print(f"\n三、核心效果指标")
print(f"  • 少数类样本增长：{minority_growth} 个（增长比例：{minority_growth/original_class_count[original_minority_class]*100:.1f}%）")
print(f"  • 采样后平衡度：{'优秀（接近1:1）' if max(resampled_class_count.values())/min(resampled_class_count.values()) < 1.1 else '良好（1.1-1.5:1）' if max(resampled_class_count.values())/min(resampled_class_count.values()) < 1.5 else '待优化'}")
print(f"  • 重叠样本处理：{'已删除（ENN算法）' if sampler_name == 'SMOTE+ENN' else '已删除（Tomek Links）'}，降低模型过拟合风险")

# 4.4 结果文件说明
print(f"\n四、输出文件")
print(f"  • 重构后数据集：已保存为「训练数据集_样本重构_混合采样.xlsx」（桌面）")
print(f"  • 分布对比图：已保存为「采样前后类别分布对比.png」（桌面）")
print("="*60)


# ===================== 5. 保存重构后的数据（与原逻辑一致）=====================
resampled_df = pd.concat([
    pd.DataFrame(X_resampled, columns=X.columns),  # 采样后的特征
    pd.Series(y_resampled, name='target')          # 采样后的标签
], axis=1)

# 保存到桌面，不保留索引
resampled_df.to_excel(r'C:\Users\Lenovo\Desktop\训练数据集_混合采样1（含交叉项）.xlsx', index=False)