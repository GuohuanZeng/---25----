import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, GridSearchCV, cross_val_score,
                                     StratifiedShuffleSplit)
from sklearn.preprocessing import StandardScaler, OneHotEncoder, KBinsDiscretizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (precision_recall_curve, auc, recall_score, precision_score,
                             classification_report, confusion_matrix, f1_score, roc_auc_score)
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from imblearn.under_sampling import RandomUnderSampler
from scipy.linalg import sqrtm
import warnings

warnings.filterwarnings('ignore')
plt.style.use('ggplot')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


# -------------------------- 1. 分布偏差分析工具（保留PSI，补充对抗验证）--------------------------
def calculate_psi(expected, actual, bins=10):
    """修复：区分数值/类别特征处理，支持NaN"""
    is_numeric = np.issubdtype(expected.dtype, np.number) and np.issubdtype(actual.dtype, np.number)

    if is_numeric:
        expected_clean = expected[~np.isnan(expected)]
        actual_clean = actual[~np.isnan(actual)]
        if len(expected_clean) < 2 or len(actual_clean) < 2:
            return 0.0
        if len(np.unique(expected_clean)) <= bins:
            bins = np.unique(expected_clean)
        else:
            bins = np.percentile(expected_clean, np.linspace(0, 100, bins + 1))
            bins = np.unique(bins)
    else:
        all_categories = np.union1d(expected, actual)
        bins = all_categories
        if len(bins) == 1:
            return 0.0

    expected_counts = np.histogram(expected, bins=bins)[0] / len(expected)
    actual_counts = np.histogram(actual, bins=bins)[0] / len(actual)
    expected_counts = np.where(expected_counts == 0, 1e-10, expected_counts)
    actual_counts = np.where(actual_counts == 0, 1e-10, actual_counts)

    psi = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return round(psi, 4)


# -------------------------- 2. 数据加载与初步探索（保持不变）--------------------------
train_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx', sheet_name='Sheet1')
test_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx', sheet_name='Sheet1')
print("训练集原始形状:", train_df.shape)
print("测试集原始形状:", test_df.shape)
print("\n训练集目标变量分布:")
print(train_df['target'].value_counts(normalize=True))

# 分离特征和标签
X_train = train_df.drop('target', axis=1)
y_train = train_df['target']
X_test = test_df.copy()

# 定义特征类型（排除ID列）
id_cols = [col for col in X_train.columns if 'id' in col.lower()]
numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_features = [col for col in numeric_features if col not in id_cols]
categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
categorical_features = [col for col in categorical_features if col not in id_cols]

print("\n数值型特征:", numeric_features)
print("类别型特征:", categorical_features)
key_distribution_features = categorical_features + ['income']  # 核心分布特征


# -------------------------- 3. 数据预处理（保持不变，确保无缺失值）--------------------------
def handle_outliers(df, columns, method='iqr', z_threshold=3, train_stats=None):
    df_clean = df.copy()
    if train_stats is None:
        stats = {}
        for col in columns:
            if method == 'iqr':
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                stats[col] = (lower_bound, upper_bound)
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean = df_clean[col].mean()
                std = df_clean[col].std()
                median = df_clean[col].median()
                stats[col] = (mean, std, median)
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean[col] = np.where(z_scores > z_threshold, median, df_clean[col])
        return df_clean, stats
    else:
        for col in columns:
            if method == 'iqr':
                lower_bound, upper_bound = train_stats[col]
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean, std, median = train_stats[col]
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean[col] = np.where(z_scores > z_threshold, median, df_clean[col])
        return df_clean


# 1. 数值特征异常值处理
X_train_clean, outlier_stats = handle_outliers(X_train, numeric_features, method='iqr')
X_test_clean = handle_outliers(X_test, numeric_features, method='iqr', train_stats=outlier_stats)

# 2. 类别特征缺失值填充（关键：避免后续分箱NaN）
for feat in categorical_features:
    X_train_clean[feat] = X_train_clean[feat].fillna('Unknown')
    X_test_clean[feat] = X_test_clean[feat].fillna('Unknown')


# -------------------------- 4. 对抗验证（诊断分布偏差，核心新增）--------------------------
def adversarial_validation(X_train, X_test, cat_feats, num_feats, random_state=42):
    """
    诊断训练集（历史产品）与测试集（新产品）的分布差异：
    1. 构建“区分训练/测试样本”的对抗任务
    2. 训练分类器评估分布差异（AUC越高，差异越大）
    3. 输出关键差异特征（指导后续域适应）
    """
    # 准备对抗数据集（训练集标0，测试集标1）
    X_adv = pd.concat([X_train[cat_feats + num_feats], X_test[cat_feats + num_feats]], ignore_index=True)
    y_adv = np.hstack([np.zeros(len(X_train)), np.ones(len(X_test))])

    # 预处理（避免数据泄漏，用联合统计量）
    # 数值特征：联合标准化
    num_imputer = SimpleImputer(strategy='median')
    joint_num = np.vstack([X_train[num_feats], X_test[num_feats]])
    num_imputer.fit(joint_num)
    X_adv[num_feats] = num_imputer.transform(X_adv[num_feats])

    scaler = StandardScaler()
    scaler.fit(joint_num)
    X_adv[num_feats] = scaler.transform(X_adv[num_feats])

    # 类别特征：联合OneHot
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    joint_cat = np.vstack([X_train[cat_feats], X_test[cat_feats]])
    ohe.fit(joint_cat)
    X_cat = ohe.transform(X_adv[cat_feats])
    X_num = X_adv[num_feats].values
    X_adv_processed = np.hstack([X_num, X_cat])

    # 划分对抗任务的训练/验证集
    X_adv_tr, X_adv_val, y_adv_tr, y_adv_val = train_test_split(
        X_adv_processed, y_adv, test_size=0.2, random_state=random_state, stratify=y_adv
    )

    # 训练对抗分类器（随机森林，可解释性强）
    adv_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
    adv_clf.fit(X_adv_tr, y_adv_tr)

    # 评估分布差异（AUC）
    y_adv_val_proba = adv_clf.predict_proba(X_adv_val)[:, 1]
    adv_auc = roc_auc_score(y_adv_val, y_adv_val_proba)

    # 计算特征重要性（合并数值+类别特征名）
    cat_feature_names = ohe.get_feature_names_out(cat_feats)
    all_feat_names = num_feats + list(cat_feature_names)
    feat_importance = pd.Series(adv_clf.feature_importances_, index=all_feat_names).sort_values(ascending=False)

    # 预测训练集样本的“测试集相似度”（用于后续构建验证集）
    X_train_adv_processed = np.hstack([
        scaler.transform(num_imputer.transform(X_train[num_feats])),
        ohe.transform(X_train[cat_feats])
    ])
    X_train['test_similarity'] = adv_clf.predict_proba(X_train_adv_processed)[:, 1]

    # 输出结果
    print("\n=== 对抗验证（分布偏差诊断）===")
    print(f"对抗分类器AUC: {adv_auc:.4f}")
    print("AUC解读：<0.6=分布差异小；0.6-0.8=中等差异；>0.8=显著差异")
    print(f"\nTop 10 分布差异特征:")
    print(feat_importance.head(10))

    return adv_auc, feat_importance, X_train


# 执行对抗验证
adv_auc, diff_features, X_train_clean = adversarial_validation(
    X_train_clean, X_test_clean,
    cat_feats=categorical_features,
    num_feats=numeric_features
)


# -------------------------- 5. 构建目标验证集（模拟测试集分布，替换原随机划分）--------------------------
def build_target_val_set(X_train, y_train, val_size=0.2, random_state=42):
    """
    基于“测试集相似度”构建验证集：
    1. 按相似度降序排序（相似度高=更接近新产品分布）
    2. 分层抽样保持类别平衡，确保验证集能反映新产品泛化能力
    """
    if 'test_similarity' not in X_train.columns:
        raise ValueError("需先执行对抗验证生成'test_similarity'列")

    # 按相似度降序排序
    X_sorted = X_train.sort_values(by='test_similarity', ascending=False).reset_index(drop=True)
    y_sorted = y_train[X_sorted.index].reset_index(drop=True)

    # 分层抽样（确保类别分布一致）
    class_counts = y_sorted.value_counts()
    val_counts = (class_counts * val_size).round().astype(int)
    val_counts = val_counts.apply(lambda x: max(x, 1))  # 避免类别样本数为0

    # 按类别选取高相似度样本
    val_indices = []
    for cls in class_counts.index:
        cls_indices = X_sorted[y_sorted == cls].index.tolist()
        val_indices.extend(cls_indices[:val_counts[cls]])

    # 划分训练/验证集
    X_val = X_sorted.loc[val_indices].drop('test_similarity', axis=1)
    y_val = y_sorted.loc[val_indices]
    X_train_split = X_sorted.drop(val_indices).drop('test_similarity', axis=1)
    y_train_split = y_sorted.drop(val_indices)

    # 验证分布一致性（PSI）
    print(f"\n=== 目标验证集构建结果 ===")
    print(f"目标训练集大小: {len(X_train_split)}, 目标验证集大小: {len(X_val)}")
    print(f"目标验证集类别分布:\n{y_val.value_counts(normalize=True).round(3)}")
    print(f"\n验证集与测试集PSI（Top5差异特征）:")
    top_diff_feats = diff_features.head(5).index.tolist()
    psi_df = pd.DataFrame(index=top_diff_feats, columns=['验证集-测试集PSI'])
    for feat in top_diff_feats:
        if feat in X_train_split.columns:
            is_num = np.issubdtype(X_train_split[feat].dtype, np.number)
            psi = calculate_psi(X_val[feat].values, X_test_clean[feat].values, bins=3 if is_num else 'auto')
            psi_df.loc[feat] = psi
    print(psi_df)

    return X_train_split, y_train_split, X_val, y_val


# 构建目标验证集
X_train_split, y_train_split, X_val_split, y_val_split = build_target_val_set(
    X_train_clean, y_train, val_size=0.2
)


# -------------------------- 6. 域适应（CORAL特征对齐，核心新增）--------------------------
def coral_alignment(X_source, X_target):
    """
    CORAL（相关对齐）：减少训练集与测试集的分布差异
    公式：X_source_aligned = X_source * (C_source^-0.5) * C_target^0.5
    其中C_source/target为源域/目标域的协方差矩阵
    """
    # 计算协方差矩阵
    cov_source = np.cov(X_source, rowvar=False)
    cov_target = np.cov(X_target, rowvar=False)

    # 数值稳定的协方差平方根
    def sqrtm_stable(mat):
        mat = (mat + mat.T) / 2  # 确保对称
        eigvals, eigvecs = np.linalg.eigh(mat)
        eigvals = np.maximum(eigvals, 1e-6)  # 避免负特征值
        return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T

    # 特征对齐
    cov_source_sqrt = sqrtm_stable(cov_source)
    cov_source_inv_sqrt = np.linalg.inv(cov_source_sqrt)
    cov_target_sqrt = sqrtm_stable(cov_target)
    X_aligned = X_source @ cov_source_inv_sqrt @ cov_target_sqrt

    return X_aligned


# 对数值特征执行CORAL对齐（类别特征OneHot后无需对齐）
if adv_auc > 0.6:  # 仅当分布差异中等以上时执行
    X_train_num = X_train_split[numeric_features].values
    X_test_num = X_test_clean[numeric_features].values
    X_val_num = X_val_split[numeric_features].values

    # 对齐训练集和验证集到测试集分布
    X_train_split[numeric_features] = coral_alignment(X_train_num, X_test_num)
    X_val_split[numeric_features] = coral_alignment(X_val_num, X_test_num)

    print(f"\n=== CORAL特征对齐完成 ===")
    print(f"对齐前训练集协方差迹: {np.trace(cov_source):.4f}")
    print(f"对齐后训练集协方差迹: {np.trace(np.cov(X_train_split[numeric_features], rowvar=False)):.4f}")
    print(f"测试集协方差迹: {np.trace(cov_target):.4f}")


# -------------------------- 7. 伪标签技术（利用测试集分布，核心新增）--------------------------
def pseudo_labeling(X_source, y_source, X_target, cat_feats, num_feats, conf_thresh=0.8, random_state=42):
    """
    利用测试集伪标签扩展训练集：
    1. 训练基础模型预测测试集，筛选高置信度伪标签
    2. 混合伪标签样本与源域数据，提升泛化能力
    """
    # 构建基础模型管道
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_feats),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                              ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_feats)
        ])

    base_model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state))
    ])

    # 训练基础模型
    base_model.fit(X_source, y_source)

    # 预测测试集伪标签（筛选高置信度）
    y_target_proba = base_model.predict_proba(X_target)
    y_target_pseudo = np.argmax(y_target_proba, axis=1)
    y_target_conf = np.max(y_target_proba, axis=1)
    high_conf_mask = y_target_conf > conf_thresh

    # 混合数据
    X_target_high_conf = X_target[high_conf_mask].copy()
    y_target_high_conf = y_target_pseudo[high_conf_mask]
    X_combined = pd.concat([X_source, X_target_high_conf], ignore_index=True)
    y_combined = np.hstack([y_source, y_target_high_conf])

    # 输出结果
    print(f"\n=== 伪标签处理结果 ===")
    print(f"测试集总样本: {len(X_target)}, 高置信度伪标签样本: {len(X_target_high_conf)}")
    print(f"伪标签类别分布:\n{pd.Series(y_target_high_conf).value_counts(normalize=True).round(3)}")

    return X_combined, y_combined


# 执行伪标签（仅分布差异大时使用）
if adv_auc > 0.7:
    X_train_combined, y_train_combined = pseudo_labeling(
        X_train_split, y_train_split,
        X_test_clean,
        cat_feats=categorical_features,
        num_feats=numeric_features
    )
else:
    X_train_combined, y_train_combined = X_train_split, y_train_split
    print("\n对抗验证AUC≤0.7，分布差异小，不使用伪标签")


# -------------------------- 8. 特征工程（保持不变，输入替换为组合训练集）--------------------------
def create_business_features(df):
    df_new = df.copy()
    if 'amount' in df.columns and 'income' in df.columns:
        df_new['loan_burden_ratio'] = df_new['amount'] / (df_new['income'] + 1)
    if 'overdue_times' in df.columns and 'loan_history' in df.columns:
        df_new['overdue_risk_index'] = df_new['overdue_times'] / (df_new['loan_history'] + 1)
    if 'amount' in df.columns and 'length' in df.columns and 'income' in df.columns:
        df_new['monthly_payment_pressure'] = df_new['amount'] / (df_new['length'] * df_new['income'] + 1)
    if 'loan_history' in df.columns and 'recent_account_months' in df.columns:
        df_new['credit_history_depth'] = df_new['loan_history'] / (df_new['recent_account_months'] + 1)
    if 'amount' in df.columns and 'credict_limit' in df.columns:
        df_new['credit_limit_usage'] = df_new['amount'] / (df_new['credict_limit'] + 1)
    if 'income' in df.columns and 'total_balance' in df.columns and 'amount' in df.columns:
        df_new['income_debt_ratio'] = df_new['income'] / (df_new['total_balance'] + df_new['amount'] + 1)
    return df_new


# 生成业务特征（使用组合训练集）
X_train_with_feats = create_business_features(X_train_combined)
X_val_with_feats = create_business_features(X_val_split)
X_test_with_feats = create_business_features(X_test_clean)

# 更新特征列表
new_num_feats = X_train_with_feats.select_dtypes(include=['int64', 'float64']).columns.tolist()
new_num_feats = [col for col in new_num_feats if col not in id_cols]
new_cat_feats = X_train_with_feats.select_dtypes(include=['object', 'category']).columns.tolist()
new_cat_feats = [col for col in new_cat_feats if col not in id_cols]
print(f"\n增强后的数值特征: {new_num_feats}")
print(f"增强后的类别特征: {new_cat_feats}")

# -------------------------- 9. 预处理管道与特征筛选（保持不变）--------------------------
# 预处理管道
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, new_num_feats),
        ('cat', categorical_transformer, new_cat_feats)
    ])

# 特征预处理
X_train_prep = preprocessor.fit_transform(X_train_with_feats)
X_val_prep = preprocessor.transform(X_val_with_feats)
X_test_prep = preprocessor.transform(X_test_with_feats)

# 特征名生成
new_cat_feat_names = preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(new_cat_feats)
all_feat_names = new_num_feats + list(new_cat_feat_names)
print(f"\n特征增强后总数量: {len(all_feat_names)}")


# 特征筛选（低方差+高相关性+重要性）
def advanced_feature_selection(X, feat_names, y=None, corr_thresh=0.8, var_thresh=0.01):
    df = pd.DataFrame(X, columns=feat_names)
    # 低方差筛选
    var_selector = VarianceThreshold(threshold=var_thresh)
    X_var = var_selector.fit_transform(df)
    selected_vars = df.columns[var_selector.get_support()].tolist()
    df = pd.DataFrame(X_var, columns=selected_vars)
    print(f"低方差筛选后保留: {len(selected_vars)} 特征")

    # 高相关性筛选
    if len(df.columns) > 1:
        corr_matrix = df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        to_drop = [col for col in upper.columns if any(upper[col] > corr_thresh)]
        df = df.drop(to_drop, axis=1)
    print(f"高相关性筛选后保留: {df.shape[1]} 特征")

    # 重要性筛选
    if y is not None and len(df.columns) > 0:
        selector = SelectFromModel(RandomForestClassifier(n_estimators=100, random_state=42), threshold='0.1*mean')
        X_selected = selector.fit_transform(df, y)
        selected_feats = df.columns[selector.get_support()].tolist()
        df = pd.DataFrame(X_selected, columns=selected_feats)
    print(f"特征重要性筛选后保留: {len(df.columns)} 特征")

    return df.values, df.columns.tolist()


# 执行筛选
X_train_filtered, filtered_feats = advanced_feature_selection(
    X_train_prep, all_feat_names, y=y_train_combined, corr_thresh=0.8, var_thresh=0.01
)
X_val_filtered = pd.DataFrame(X_val_prep, columns=all_feat_names)[filtered_feats].values
X_test_filtered = pd.DataFrame(X_test_prep, columns=all_feat_names)[filtered_feats].values
print(f"最终筛选后特征数量: {len(filtered_feats)}")

# -------------------------- 10. 类别不平衡处理（保持不变）--------------------------
print("\n=== 类别不平衡处理 ===")
print("处理前训练集分布:", np.bincount(y_train_combined) / len(y_train_combined))
count_0, count_1 = np.bincount(y_train_combined) if len(y_train_combined) > 0 else (1, 1)
imbalance_ratio = count_0 / count_1
print(f"不平衡比例 (0:1): {imbalance_ratio:.2f}:1")


# 采样策略（控制最大比例5:1）
def get_sampling_strategy(y, max_ratio=5):
    count_0, count_1 = np.bincount(y)
    new_majority = min(count_0, count_1 * max_ratio)
    return {0: new_majority, 1: count_1}


# 执行下采样
if len(y_train_combined) > 0 and count_1 > 0:
    sampling_strategy = get_sampling_strategy(y_train_combined, max_ratio=5)
    resampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
    X_train_resampled, y_train_resampled = resampler.fit_resample(X_train_filtered, y_train_combined)
    new_count_0, new_count_1 = np.bincount(y_train_resampled)
    print(f"重采样后分布: {new_count_0}:{new_count_1} (比例 {new_count_0 / new_count_1:.2f}:1)")
else:
    X_train_resampled, y_train_resampled = X_train_filtered, y_train_combined
    print("警告：跳过重采样")

# 可视化分布
if len(y_train) > 0 and len(y_train_resampled) > 0 and len(y_val_split) > 0:
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    sns.countplot(x=y_train)
    plt.title('原始训练集分布')
    plt.subplot(1, 3, 2)
    sns.countplot(x=y_train_resampled)
    plt.title('重采样后训练集分布')
    plt.subplot(1, 3, 3)
    sns.countplot(x=y_val_split)
    plt.title('目标验证集分布（模拟新产品）')
    plt.tight_layout()
    plt.show()

# -------------------------- 11. 模型训练与优化（保持不变，评估基于目标验证集）--------------------------
print("\n===== 模型训练与优化 =====")
# 基础模型
base_models = {
    'Logistic Regression': LogisticRegression(class_weight='balanced', max_iter=1000, C=0.1, random_state=42),
    'Random Forest': RandomForestClassifier(class_weight='balanced', n_estimators=100, max_depth=15, min_samples_leaf=5,
                                            random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
}


# 模型评估（含F1分数）
def evaluate_model(model, X_tr, y_tr, X_val, y_val, name):
    if len(X_tr) == 0 or len(X_val) == 0:
        print(f"{name} - 数据为空，跳过")
        return 0.0, 0.0
    model.fit(X_tr, y_tr)
    # PR-AUC
    y_val_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, 'predict_proba') else np.zeros(len(X_val))
    precision, recall, _ = precision_recall_curve(y_val, y_val_proba)
    pr_auc = auc(recall, precision)
    # F1分数
    y_val_pred = model.predict(X_val)
    f1 = f1_score(y_val, y_val_pred)
    # 交叉验证
    cv_score = cross_val_score(model, X_tr, y_tr, cv=min(5, len(X_tr) // 5), scoring='average_precision').mean()
    print(f"{name} - 验证集PR-AUC: {pr_auc:.4f}, F1: {f1:.4f}, 交叉验证PR-AUC: {cv_score:.4f}")
    return pr_auc, f1


# 评估基础模型
val_results = {}
for name, model in base_models.items():
    pr_auc, f1 = evaluate_model(model, X_train_resampled, y_train_resampled, X_val_filtered, y_val_split, name)
    val_results[name] = (pr_auc, f1)

# 选择Top3模型调参
sorted_models = sorted(val_results.items(), key=lambda x: x[1][0], reverse=True)
top_models = [name for name, _ in sorted_models[:3]] if len(sorted_models) >= 3 else [name for name in
                                                                                      base_models.keys()]
print(f"\n选择调参模型: {top_models}")

# 模型调参
tuned_models = {}
# 随机森林调参
if 'Random Forest' in top_models and len(X_train_resampled) > 0:
    print("\n随机森林调参中...")
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    param_grid = {'n_estimators': [50, 100], 'max_depth': [10, 15], 'min_samples_leaf': [5, 10]}
    grid = GridSearchCV(rf, param_grid, cv=min(5, len(X_train_resampled) // 5), scoring='average_precision', n_jobs=-1)
    grid.fit(X_train_resampled, y_train_resampled)
    best_rf = grid.best_estimator_
    # 评估
    y_val_proba = best_rf.predict_proba(X_val_filtered)[:, 1]
    precision, recall, _ = precision_recall_curve(y_val_split, y_val_proba)
    pr_auc = auc(recall, precision)
    f1 = f1_score(y_val_split, best_rf.predict(X_val_filtered))
    print(f"随机森林最佳参数: {grid.best_params_}, 验证集PR-AUC: {pr_auc:.4f}, F1: {f1:.4f}")
    tuned_models['Random Forest (Tuned)'] = best_rf

# 逻辑回归调参
if 'Logistic Regression' in top_models and len(X_train_resampled) > 0:
    print("\n逻辑回归调参中...")
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    param_grid = {'C': [0.01, 0.1], 'penalty': ['l2'], 'solver': ['liblinear']}
    grid = GridSearchCV(lr, param_grid, cv=min(5, len(X_train_resampled) // 5), scoring='average_precision', n_jobs=-1)
    grid.fit(X_train_resampled, y_train_resampled)
    best_lr = grid.best_estimator_
    y_val_proba = best_lr.predict_proba(X_val_filtered)[:, 1]
    precision, recall, _ = precision_recall_curve(y_val_split, y_val_proba)
    pr_auc = auc(recall, precision)
    f1 = f1_score(y_val_split, best_lr.predict(X_val_filtered))
    print(f"逻辑回归最佳参数: {grid.best_params_}, 验证集PR-AUC: {pr_auc:.4f}, F1: {f1:.4f}")
    tuned_models['Logistic Regression (Tuned)'] = best_lr

# 集成模型（Voting）
if len(tuned_models) >= 2:
    print("\n集成模型训练中...")
    voting_clf = VotingClassifier(
        estimators=[(name.split()[0].lower(), model) for name, model in tuned_models.items()],
        voting='soft'
    )
    voting_clf.fit(X_train_resampled, y_train_resampled)
    y_val_proba = voting_clf.predict_proba(X_val_filtered)[:, 1]
    precision, recall, _ = precision_recall_curve(y_val_split, y_val_proba)
    pr_auc = auc(recall, precision)
    f1 = f1_score(y_val_split, voting_clf.predict(X_val_filtered))
    print(f"集成模型验证集PR-AUC: {pr_auc:.4f}, F1: {f1:.4f}")
    tuned_models['Voting Classifier'] = voting_clf

# -------------------------- 12. 最佳模型选择与测试集预测（保持不变）--------------------------
print("\n===== 选择最佳模型 =====")
if len(tuned_models) > 0:
    # 评估调优后模型
    tuned_val_results = {}
    for name, model in tuned_models.items():
        y_val_proba = model.predict_proba(X_val_filtered)[:, 1] if hasattr(model, 'predict_proba') else np.zeros(
            len(X_val_filtered))
        precision, recall, _ = precision_recall_curve(y_val_split, y_val_proba)
        pr_auc = auc(recall, precision)
        f1 = f1_score(y_val_split, model.predict(X_val_filtered))
        tuned_val_results[name] = (pr_auc, f1)
    # 选PR-AUC最高的模型
    best_model_name = max(tuned_val_results, key=lambda x: tuned_val_results[x][0])
    best_model = tuned_models[best_model_name]
    print(f"最佳模型: {best_model_name}")
    print(
        f"最佳模型性能 - PR-AUC: {tuned_val_results[best_model_name][0]:.4f}, F1: {tuned_val_results[best_model_name][1]:.4f}")

    # 全量数据微调（训练集+验证集）
    print("\n全量数据微调最佳模型...")
    X_full_train = np.vstack([X_train_filtered, X_val_filtered])
    y_full_train = np.hstack([y_train_combined, y_val_split])
    X_full_resampled, y_full_resampled = resampler.fit_resample(X_full_train, y_full_train)
    best_model.fit(X_full_resampled, y_full_resampled)
else:
    print("警告：调参失败，使用默认随机森林")
    best_model = RandomForestClassifier(class_weight='balanced', n_estimators=100, random_state=42)
    best_model.fit(X_train_resampled, y_train_resampled)
    best_model_name = "Default Random Forest"

# 测试集预测
print("\n===== 测试集预测 =====")
if len(X_test_filtered) > 0:
    y_test_pred = best_model.predict(X_test_filtered)
    y_test_proba = best_model.predict_proba(X_test_filtered)[:, 1] if hasattr(best_model,
                                                                              'predict_proba') else np.array(
        [0.5] * len(X_test_filtered))

    # 保存结果
    result_df = pd.DataFrame({
        "id": test_df.get('id', test_df.index),
        "target": y_test_pred,
        "target_proba": y_test_proba
    })
    result_df.to_csv(r'C:\Users\Lenovo\Desktop\测试集预测结果4.csv', index=False)
    print("预测结果已保存！")
    print("预测分布:", pd.Series(y_test_pred).value_counts())
    print("前5条预测结果:")
    print(result_df.head())
else:
    print("警告：测试集特征为空，无法预测")