#!/usr/bin/env python
# LOAN DEFAULT PREDICTION - PYSPARK IMPLEMENTATION
# Module 7153CEM - Big Data Analytics & Data Visualisation
# Kaggle Dataset: hemanthsai7/loandefault

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from datetime import datetime

# ================================================================
# INITIALIZE SPARK SESSION
# ================================================================

spark = SparkSession.builder \
    .appName("LoanDefaultPrediction-7153CEM") \
    .config("spark.sql.shuffle.partitions", "200") \
    .getOrCreate()

print("=" * 70)
print("SPARK SESSION INITIALIZED")
print(f"Spark Version: {spark.version}")
print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# ================================================================
# LOAD DATA
# ================================================================

print("\n[STEP 1] Loading Training Data...")
df = spark.read.csv("train.csv", header=True, inferSchema=True)
print(f"✓ Loaded {df.count()} records, {len(df.columns)} columns")

# Fix column names - lowercase and replace spaces with underscores
for col_name in df.columns:
    new_col_name = col_name.lower().replace(" ", "_").replace("-", "_")
    df = df.withColumnRenamed(col_name, new_col_name)

print("✓ Column names cleaned")

# ================================================================
# EXPLORE DATA
# ================================================================

print("\n[STEP 2] EXPLORATORY DATA ANALYSIS")
print("-" * 70)

df.show(5)
print("\nData Schema:")
df.printSchema()

# Target distribution
print("\nTarget Variable Distribution:")
df.groupBy("loan_status").count().show()
default_rate = (df.filter(col("loan_status") == 1).count() / df.count()) * 100
print(f"✓ Default Rate: {default_rate:.2f}%")

# ================================================================
# DATA CLEANING
# ================================================================

print("\n[STEP 3] DATA CLEANING")
print("-" * 70)

initial_count = df.count()
df_clean = df.dropna(subset=["loan_status"]).dropDuplicates()

# Fill missing values with median
numerical_cols = ["funded_amount", "interest_rate", "loan_amount", "debit_to_income",
                  "open_account", "public_record", "revolving_balance", "total_accounts"]

for col_name in numerical_cols:
    if col_name in df_clean.columns:
        median_value = df_clean.agg({col_name: "median"}).collect()[0][0]
        if median_value is not None:
            df_clean = df_clean.fillna({col_name: median_value})

print(f"✓ Initial: {initial_count:,} → Final: {df_clean.count():,} records")

# ================================================================
# FEATURE ENGINEERING
# ================================================================

print("\n[STEP 4] FEATURE ENGINEERING")
print("-" * 70)

df_feature = df_clean \
    .withColumn("income_to_loan",
                when(col("loan_amount") > 0, col("debit_to_income") / col("loan_amount")).otherwise(0)) \
    .withColumn("funded_to_loan",
                when(col("loan_amount") > 0, col("funded_amount") / col("loan_amount")).otherwise(0))

print("✓ 2 new features created")

# ================================================================
# PREPARE FEATURES
# ================================================================

print("\n[STEP 5] FEATURE PREPARATION & SCALING")
print("-" * 70)

numerical_features = ["funded_amount", "interest_rate", "loan_amount", "debit_to_income",
                      "open_account", "public_record", "revolving_balance", "total_accounts",
                      "income_to_loan", "funded_to_loan"]

# Keep only existing columns
numerical_features = [c for c in numerical_features if c in df_feature.columns]

print(f"Using {len(numerical_features)} numeric features")

# Assemble features
assembler = VectorAssembler(inputCols=numerical_features, outputCol="features")
df_assembled = assembler.transform(df_feature)

# Scale features
scaler = StandardScaler(inputCol="features", outputCol="scaled_features", withMean=True, withStd=True)
df_scaled = scaler.fit(df_assembled).transform(df_assembled)

print(f"✓ Total features: {len(numerical_features)}")
print(f"✓ Features scaled successfully")

# ================================================================
# TRAIN-TEST SPLIT
# ================================================================

print("\n[STEP 6] TRAIN-TEST SPLIT")
print("-" * 70)

train_df, test_df = df_scaled.randomSplit([0.8, 0.2], seed=42)
print(f"✓ Training: {train_df.count():,} | Testing: {test_df.count():,}")

# ================================================================
# MODEL 1: LOGISTIC REGRESSION
# ================================================================

print("\n[STEP 7A] LOGISTIC REGRESSION")
print("-" * 70)

lr = LogisticRegression(featuresCol="scaled_features", labelCol="loan_status", maxIter=100)
lr_model = lr.fit(train_df)
lr_pred = lr_model.transform(test_df)

evaluator_binary = BinaryClassificationEvaluator(labelCol="loan_status")
evaluator_multi = MulticlassClassificationEvaluator(labelCol="loan_status", predictionCol="prediction")

lr_auc = evaluator_binary.evaluate(lr_pred)
lr_acc = evaluator_multi.evaluate(lr_pred, {evaluator_multi.metricName: "accuracy"})
print(f"✓ AUC: {lr_auc:.4f} | Accuracy: {lr_acc:.4f}")

# ================================================================
# MODEL 2: RANDOM FOREST
# ================================================================

print("\n[STEP 7B] RANDOM FOREST")
print("-" * 70)

rf = RandomForestClassifier(featuresCol="features", labelCol="loan_status", 
                           numTrees=50, maxDepth=8, maxBins=100, seed=42)
rf_model = rf.fit(train_df)
rf_pred = rf_model.transform(test_df)

rf_auc = evaluator_binary.evaluate(rf_pred)
rf_acc = evaluator_multi.evaluate(rf_pred, {evaluator_multi.metricName: "accuracy"})
print(f"✓ AUC: {rf_auc:.4f} | Accuracy: {rf_acc:.4f}")

# ================================================================
# MODEL 3: GRADIENT BOOSTING
# ================================================================

print("\n[STEP 7C] GRADIENT BOOSTING")
print("-" * 70)

gbt = GBTClassifier(featuresCol="features", labelCol="loan_status", 
                   maxIter=30, maxDepth=5, maxBins=100, seed=42)
gbt_model = gbt.fit(train_df)
gbt_pred = gbt_model.transform(test_df)

gbt_auc = evaluator_binary.evaluate(gbt_pred)
gbt_acc = evaluator_multi.evaluate(gbt_pred, {evaluator_multi.metricName: "accuracy"})
print(f"✓ AUC: {gbt_auc:.4f} | Accuracy: {gbt_acc:.4f}")

# ================================================================
# MODEL COMPARISON
# ================================================================

print("\n[STEP 8] MODEL COMPARISON")
print("=" * 70)
print(f"{'Model':<20} {'AUC':<10} {'Accuracy':<10}")
print("-" * 70)
print(f"{'Logistic Regression':<20} {lr_auc:<10.4f} {lr_acc:<10.4f}")
print(f"{'Random Forest':<20} {rf_auc:<10.4f} {rf_acc:<10.4f}")
print(f"{'Gradient Boosting':<20} {gbt_auc:<10.4f} {gbt_acc:<10.4f}")
print("=" * 70)

best_model = max([("Logistic Regression", lr_auc), ("Random Forest", rf_auc), ("Gradient Boosting", gbt_auc)], key=lambda x: x[1])
print(f"\n✓ BEST MODEL: {best_model[0]} (AUC: {best_model[1]:.4f})")

print("\n✓ Analysis Complete!")
spark.stop()
