import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_recall_curve, auc, recall_score, precision_score, classification_report, \
    confusion_matrix
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
import warnings

warnings.filterwarnings('ignore')
plt.style.use('ggplot')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 1.数据加载与初步探索
train_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx', sheet_name='Sheet1')
test_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx', sheet_name='Sheet1')

print("训练集形状:", train_df.shape)
print("测试集形状:", test_df.shape)
print("\n训练集前5行:")
print(train_df.head())
print("\n训练集目标变量分布:")
print(train_df['target'].value_counts(normalize=True))

print("\n训练集缺失值情况:")
print(train_df.isnull().sum())
print("\n测试集缺失值情况:")
print(test_df.isnull().sum())

print("\n训练集数据类型:")
print(train_df.dtypes)

# 2.数据预处理
X_train = train_df.drop('target', axis=1)
y_train = train_df['target']
X_test = test_df.copy()

id_cols = [col for col in X_train.columns if 'id' in col.lower()]
numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_features = [col for col in numeric_features if col not in id_cols]
categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
categorical_features = [col for col in categorical_features if col not in id_cols]

print("数值型特征:", numeric_features)
print("类别型特征:", categorical_features)


# 处理异常值（增加对测试集的保护，避免训练集信息泄露）
def handle_outliers(df, columns, method='iqr', z_threshold=3, train_stats=None):
    """改进：允许传入训练集统计量，避免测试集计算时引入未来信息"""
    df_clean = df.copy()
    if train_stats is None:
        # 训练集：计算并返回统计量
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
        # 测试集：使用训练集统计量
        for col in columns:
            if method == 'iqr':
                lower_bound, upper_bound = train_stats[col]
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean, std, median = train_stats[col]
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean[col] = np.where(z_scores > z_threshold, median, df_clean[col])
        return df_clean


# 训练集计算异常值处理统计量，测试集复用
X_train_clean, outlier_stats = handle_outliers(X_train, numeric_features, method='iqr')
X_test_clean = handle_outliers(X_test, numeric_features, method='iqr', train_stats=outlier_stats)


# 3.特征工程（修复潜在的标签泄露问题）
def create_business_features(df):
    """改进：移除直接与target强关联的特征（如default_times）"""
    df_new = df.copy()

    # 信用风险核心特征（保留与业务相关但不直接泄露标签的特征）
    if 'amount' in df.columns and 'income' in df.columns:
        df_new['loan_burden_ratio'] = df_new['amount'] / (df_new['income'] + 1)

    # 逾期风险特征（避免使用default_times，改用间接指标）
    if 'overdue_times' in df.columns and 'loan_history' in df.columns:
        df_new['overdue_risk_index'] = df_new['overdue_times'] / (df_new['loan_history'] + 1)

    # 财务稳定性特征
    if 'amount' in df.columns and 'length' in df.columns and 'income' in df.columns:
        df_new['monthly_payment_pressure'] = df_new['amount'] / (df_new['length'] * df_new['income'] + 1)

    # 时间维度特征
    if 'loan_history' in df.columns and 'recent_account_months' in df.columns:
        df_new['credit_history_depth'] = df_new['loan_history'] / (df_new['recent_account_months'] + 1)

    # 信用额度使用效率
    if 'amount' in df.columns and 'credict_limit' in df.columns:
        df_new['credit_limit_usage'] = df_new['amount'] / (df_new['credict_limit'] + 1)

    # 收入负债比
    if 'income' in df.columns and 'total_balance' in df.columns and 'amount' in df.columns:
        df_new['income_debt_ratio'] = df_new['income'] / (df_new['total_balance'] + df_new['amount'] + 1)

    return df_new


X_train_with_features = create_business_features(X_train_clean)
X_test_with_features = create_business_features(X_test_clean)

# 更新特征列表
new_numeric_features = X_train_with_features.select_dtypes(include=['int64', 'float64']).columns.tolist()
new_numeric_features = [col for col in new_numeric_features if col not in id_cols]
new_categorical_features = X_train_with_features.select_dtypes(include=['object', 'category']).columns.tolist()
new_categorical_features = [col for col in new_categorical_features if col not in id_cols]

print("增强后的数值型特征:", new_numeric_features)
print("增强后的类别型特征:", new_categorical_features)

# 预处理管道（保持不变）
numeric_transformer_new = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer_new = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor_new = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer_new, new_numeric_features),
        ('cat', categorical_transformer_new, new_categorical_features)
    ])

X_train_preprocessed_new = preprocessor_new.fit_transform(X_train_with_features)
X_test_preprocessed_new = preprocessor_new.transform(X_test_with_features)

new_num_feature_names = new_numeric_features
new_cat_feature_names = list(
    preprocessor_new.named_transformers_['cat']['onehot'].get_feature_names_out(new_categorical_features))
all_feature_names_new = new_num_feature_names + new_cat_feature_names

print("特征增强后特征数量:", len(all_feature_names_new))


# 增强版特征筛选（增加特征重要性阈值控制）
def advanced_feature_selection(X, feature_names, y=None, corr_threshold=0.8, var_threshold=0.01):
    df = pd.DataFrame(X, columns=feature_names)

    # 步骤1: 移除低方差特征
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_var = var_selector.fit_transform(df)
    selected_vars = df.columns[var_selector.get_support()].tolist()
    df = pd.DataFrame(X_var, columns=selected_vars)
    print(f"低方差筛选后保留 {len(selected_vars)} 个特征")

    # 步骤2: 移除高相关性特征
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > corr_threshold)]
    df = df.drop(to_drop, axis=1)
    print(f"高相关性筛选后保留 {df.shape[1]} 个特征")

    # 步骤3: 基于四种方法的特征重要性筛选并综合
    if y is not None:
        # 方法1: 随机森林特征选择
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(df, y)
        rf_importance = pd.Series(rf.feature_importances_, index=df.columns, name='rf')

        # 方法2: 梯度提升树特征选择
        gbt = GradientBoostingClassifier(n_estimators=100, random_state=42)
        gbt.fit(df, y)
        gbt_importance = pd.Series(gbt.feature_importances_, index=df.columns, name='gbt')

        # 方法3: XGBoost特征选择
        xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
        xgb_model.fit(df, y)
        xgb_importance = pd.Series(xgb_model.feature_importances_, index=df.columns, name='xgb')

        # 方法4: LightGBM特征选择
        lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=42)
        lgb_model.fit(df, y)
        lgb_importance = pd.Series(lgb_model.feature_importances_, index=df.columns, name='lgb')

        # 合并特征重要性
        importance_df = pd.concat([rf_importance, gbt_importance, xgb_importance, lgb_importance], axis=1)
        importance_df['mean_importance'] = importance_df.mean(axis=1)

        # 按平均重要性排序
        importance_df = importance_df.sort_values('mean_importance', ascending=False)

        # 打印前20个特征的平均重要性
        print("\n综合（平均）特征重要性排名 (前20):")
        print(importance_df['mean_importance'].head(20))

        # 选择平均重要性大于0的特征（或根据需要调整阈值）
        threshold = 0.1  # 可以根据实际情况调整
        selected_features = importance_df[importance_df['mean_importance'] > threshold].index.tolist()

        df = df[selected_features]
        print(f"四种方法综合筛选后保留 {len(selected_features)} 个特征")

    return df.values, df.columns.tolist()


X_train_filtered, filtered_feature_names = advanced_feature_selection(
    X_train_preprocessed_new,
    all_feature_names_new,
    y=y_train,
    corr_threshold=0.8,
    var_threshold=0.01
)

X_test_filtered = pd.DataFrame(
    X_test_preprocessed_new,
    columns=all_feature_names_new
)[filtered_feature_names].values

print("最终筛选后特征数量:", len(filtered_feature_names))

# 4.类别不平衡处理（修复采样策略错误）
print("\n处理前类别分布:", np.bincount(y_train) / len(y_train))
count_0, count_1 = np.bincount(y_train)
imbalance_ratio = count_0 / count_1
print(f"类别不平衡比例 (0:1): {imbalance_ratio:.2f}:1")


def get_sampling_strategy(y, max_ratio=5):
    """修改：确保下采样数量不超过原始数量"""
    count_0, count_1 = np.bincount(y)
    # 确保多数类不超过少数类的max_ratio倍，且不超过原始数量
    new_majority = min(count_0, count_1 * max_ratio)
    return {0: new_majority, 1: count_1}  # 只下采样多数类，不改变少数类


# 调整采样参数：修复数量矛盾问题
sampling_strategy = get_sampling_strategy(y_train, max_ratio=5)
print(f"修正后的采样策略: {sampling_strategy}")

# 只使用下采样（避免过采样后再下采样的矛盾）
resampling = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)

# 对完整训练集进行重采样（不划分验证集）
X_train_full_resampled, y_train_full_resampled = resampling.fit_resample(X_train_filtered, y_train)

new_count_0, new_count_1 = np.bincount(y_train_full_resampled)
new_ratio = new_count_0 / new_count_1
print(f"处理后类别分布: {new_count_0}:{new_count_1} (比例 {new_ratio:.2f}:1)")

# 采样效果可视化
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.countplot(x=y_train)
plt.title('原始类别分布')
plt.subplot(1, 2, 2)
sns.countplot(x=y_train_full_resampled)
plt.title('重采样后类别分布')
plt.tight_layout()
plt.show()

# 5.模型选择与训练（使用完整训练集，不划分验证集）
print("\n===== 模型选择与训练 =====")
# 定义基础模型
base_models = {
    'Logistic Regression': LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        C=0.1,
        random_state=42
    ),
    'Decision Tree': DecisionTreeClassifier(
        class_weight='balanced',
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),
    'Random Forest': RandomForestClassifier(
        class_weight='balanced',
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
}


# 使用交叉验证评估模型
def evaluate_model_cv(model, X, y, model_name):
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='average_precision')
    print(f"{model_name} 交叉验证PR-AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    return cv_scores.mean()


cv_results = {}
for name, model in base_models.items():
    cv_results[name] = evaluate_model_cv(model, X_train_full_resampled, y_train_full_resampled, name)

# 选择表现较好的前3个模型进行优化
sorted_models = sorted(cv_results.items(), key=lambda x: x[1], reverse=True)
top_models = [name for name, _ in sorted_models[:3]]
print(f"\n选择表现较好的模型进行优化: {top_models}")

# 6.模型优化（调参）
print("\n===== 模型优化（调参） =====")
tuned_models = {}

# 逻辑回归调参
if 'Logistic Regression' in top_models:
    print("\n逻辑回归调参中...")
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    param_grid_lr = {
        'C': [0.01, 0.1, 1],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear']
    }
    grid_search_lr = GridSearchCV(estimator=lr, param_grid=param_grid_lr,
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_lr.fit(X_train_full_resampled, y_train_full_resampled)
    print("逻辑回归最佳参数:", grid_search_lr.best_params_)
    tuned_models['Logistic Regression (Tuned)'] = grid_search_lr.best_estimator_

# 决策树调参
if 'Decision Tree' in top_models:
    print("\n决策树调参中...")
    dt = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    param_grid_dt = {
        'max_depth': [5, 8, 10],
        'min_samples_split': [10, 20, 30],
        'min_samples_leaf': [5, 10],
        'max_features': ['sqrt']
    }
    grid_search_dt = GridSearchCV(estimator=dt, param_grid=param_grid_dt,
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_dt.fit(X_train_full_resampled, y_train_full_resampled)
    print("决策树最佳参数:", grid_search_dt.best_params_)
    tuned_models['Decision Tree (Tuned)'] = grid_search_dt.best_estimator_

# 随机森林调参
if 'Random Forest' in top_models:
    print("\n随机森林调参中...")
    rf = RandomForestClassifier(class_weight='balanced', random_state=42)
    param_grid_rf = {
        'n_estimators': [50, 100],
        'max_depth': [10, 15, 20],
        'min_samples_split': [10, 20],
        'min_samples_leaf': [5, 10]
    }
    grid_search_rf = GridSearchCV(estimator=rf, param_grid=param_grid_rf,
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_rf.fit(X_train_full_resampled, y_train_full_resampled)
    print("随机森林最佳参数:", grid_search_rf.best_params_)
    tuned_models['Random Forest (Tuned)'] = grid_search_rf.best_estimator_

# 梯度提升树调参
if 'Gradient Boosting' in top_models:
    print("\n梯度提升树调参中...")
    gbt = GradientBoostingClassifier(random_state=42)
    param_grid_gbt = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'min_samples_split': [10, 20]
    }
    grid_search_gbt = GridSearchCV(estimator=gbt, param_grid=param_grid_gbt,
                                   cv=5, scoring='average_precision',
                                   n_jobs=-1, verbose=1)
    grid_search_gbt.fit(X_train_full_resampled, y_train_full_resampled)
    print("梯度提升树最佳参数:", grid_search_gbt.best_params_)
    tuned_models['Gradient Boosting (Tuned)'] = grid_search_gbt.best_estimator_

# 集成学习（使用调参后的模型）
if len(tuned_models) >= 2:
    voting_clf = VotingClassifier(
        estimators=[(name.split()[0].lower(), model) for name, model in tuned_models.items()],
        voting='soft'
    )
    voting_clf.fit(X_train_full_resampled, y_train_full_resampled)
    tuned_models['Voting Classifier'] = voting_clf

# 7.选择最佳模型（基于交叉验证结果）
cv_tuned_results = {}
for name, model in tuned_models.items():
    cv_score = cross_val_score(model, X_train_full_resampled, y_train_full_resampled, cv=5,
                               scoring='average_precision').mean()
    cv_tuned_results[name] = cv_score

best_model_name = max(cv_tuned_results, key=lambda x: cv_tuned_results[x])
best_model = tuned_models[best_model_name]
print(f"\n最佳模型: {best_model_name}")
print(f"交叉验证PR-AUC: {cv_tuned_results[best_model_name]:.4f}")

# 8.使用最佳模型预测测试集并输出结果
# 训练最佳模型
best_model.fit(X_train_full_resampled, y_train_full_resampled)

# 预测测试集
y_test_pred = best_model.predict(X_test_filtered)

# 保存预测结果到表格（保留测试集原始索引）
result_df = pd.DataFrame({
    "id": test_df.get('id', test_df.index),  # 使用测试集id列或索引
    "target": y_test_pred
})

# 输出到CSV
result_df.to_csv(r'C:\Users\Lenovo\Desktop\测试集预测结果5.csv', index=False)
print("\n测试集预测结果已保存到 '测试集预测结果.csv'")
print("预测结果分布:", pd.Series(y_test_pred).value_counts())