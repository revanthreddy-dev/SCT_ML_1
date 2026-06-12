import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

# ==============================
# 1. Load the datasets
# ==============================
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

# ==============================
# 2. Separate features and target
# ==============================
X = train.drop("SalePrice", axis=1)
y = train["SalePrice"]

# ==============================
# 3. Identify numeric and categorical columns
# ==============================
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(exclude=["int64", "float64"]).columns

# ==============================
# 4. Preprocessing pipelines
# ==============================
numeric_transformer = SimpleImputer(strategy="median")

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# ==============================
# 5. Build the model
# ==============================
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# ==============================
# 6. Train the model
# ==============================
model.fit(X, y)

# ==============================
# 7. Predict on the test set
# ==============================
predictions = model.predict(test)

# ==============================
# 8. Create Kaggle submission file
# ==============================
submission = pd.DataFrame({
    "Id": test["Id"],
    "SalePrice": predictions
})

# ==============================
# 9. Save the submission
# ==============================
submission.to_csv("submission.csv", index=False)

print("Submission file created successfully!")
print(submission.head())