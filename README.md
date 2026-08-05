# 🤖 Predicting Chatbot System Capacity

Author: Nguyen Gia Khang

This project develops a supervised machine learning workflow for predicting `TARGET_Capacity`, a measure of how long a chatbot can maintain a meaningful conversation. It was completed as an individual assessment for COSC2753 - Machine Learning.

The workflow covers data inspection, cleaning, exploratory data analysis, data preprocessing, regression model comparison, holdout evaluation, and prediction of an unseen test set.

## 🎯 Objectives

- Explore relationships between chatbot capacity and operational, reliability, infrastructure, adoption, and efficiency indicators.
- Make preprocessing decisions using training data while protecting the holdout data from leakage.
- Compare linear, regularised, kernel-based, and tree-based regression models.
- Evaluate model performance using R2, RMSE, and MAE.
- Select a defensible final model and generate predictions for the unseen Canvas test set.

## 📊 Dataset

The dataset contains numerical indicators describing chatbot systems across different countries and years.

- `datasets/train.csv`: 2,071 rows and 26 columns, including `TARGET_Capacity`.
- Cleaned modelling data: 2,060 rows and 25 columns after removing incomplete rows, an invalid status record, and the identifier column.
- Holdout split: 1,648 training rows and 412 testing rows using `random_state=42`.
- `datasets/test.csv`: 867 unseen records without `TARGET_Capacity`.

The features describe several aspects of chatbot systems:

- Reliability and failure behaviour
- Infrastructure spending and compute utilisation
- Security, vulnerability, and patch coverage
- Integration and query efficiency
- Adoption and active-user activity
- Funding and dataset diversity
- Country, release year, and update status

The complete feature dictionary is available in [`datasets/README.md`](datasets/README.md).

## 📁 Repository Structure

```text
.
|-- notebook.ipynb
|-- pyproject.toml
|-- uv.lock
|-- chatbot.png
|-- datasets/
|   |-- train.csv
|   |-- test.csv
|   `-- s4034066_predictions.csv
|-- models/
|   |-- linear_regression.pkl
|   |-- elastic_net_degree_2.pkl
|   |-- elastic_net_degree_3.pkl
|   |-- svr.pkl
|   |-- random_forest.pkl
|   |-- xgboost.pkl
|   `-- catboost.pkl
`-- pipelines/
    `-- preprocess_pipeline.pkl
```

## 🔬 Methodology

### 🧹 Data Cleaning

- Rows with missing values are removed because only a small number of records are incomplete.
- Records with an invalid `Status` value outside the expected binary range of 0 and 1 are removed.
- `RecordID` is excluded from model inputs because it is an identifier rather than a chatbot attribute.

### 🔒 Train-Holdout Separation

The cleaned data is divided into training and holdout testing portions before EDA-driven preprocessing decisions and model training.

- The training data is used for EDA, feature preparation, preprocessing, cross-validation, and fitting models.
- The holdout testing data is reserved for evaluating trained models. It provides an estimate of true performance, indicates possible underfitting or overfitting, and helps assess whether the model can generalise.
- Splitting first reduces the risk that patterns from the holdout data influence decisions made using the training data.

### 📈 Exploratory Data Analysis

The EDA uses several graph types to guide later modelling decisions:

- Distribution plots with KDE assess feature shape, spread, and skewness.
- Box plots and IQR analysis identify extreme values and outlier rates.
- The year trend plot examines changes in average capacity over time.
- The status violin plot compares capacity distributions between update-status groups.
- Scatter plots examine predictor-target relationships and possible nonlinear patterns.
- The correlation heatmap identifies target relationships and overlapping information among predictors.

## ⚙️ Preprocessing

The saved preprocessing pipeline is available at [`pipelines/preprocess_pipeline.pkl`](pipelines/preprocess_pipeline.pkl).

The preprocessing decisions include:

- Removing `CaseCount` because its near-perfect relationship with `TARGET_Capacity` may indicate target leakage or overlapping information.
- Removing `Country` and `ActiveUserBase` because their observed direct relationships with the target are weak and they introduce modelling concerns.
- Removing selected highly redundant variables identified through correlation and VIF analysis, including `ModelFailureRate-T`, `ModelFailureRate-NT`, `InferenceLatency`, and `Complexity`.
- Combining `TeenQueryEfficiency` and `ChildQueryEfficiency` into `UnderageQueryEfficiency`.
- Applying selected value caps and IQR-based winsorisation to reduce the influence of extreme observations.
- Applying feature-specific transformations and standardisation where feature scale or distribution shape requires attention.

The linear, Elastic Net, and SVR workflows use the reusable preprocessing pipeline. The tree-based models use their tree-model input setup, with `CaseCount` excluded before training.

## 🧪 Models and Evaluation

Five-fold shuffled cross-validation is used during training, with randomised hyperparameter search applied to tunable models. Each trained model is then evaluated on the separate 20% holdout set.

- **R2** measures the proportion of target variation explained by the model; higher values are better.
- **RMSE** measures prediction error while penalising larger errors more heavily; lower values are better.
- **MAE** measures the average absolute prediction error in target units; lower values are better.

### 🏆 Holdout Results

| Model | R2 | RMSE | MAE |
|---|---:|---:|---:|
| XGBoost | 0.9160 | 2.6738 | 2.0696 |
| Random Forest | 0.9154 | 2.6829 | 2.0849 |
| CatBoost | 0.9090 | 2.7827 | 2.1701 |
| SVR | 0.8946 | 2.9949 | 2.2746 |
| Elastic Net (degree = 3) | 0.8778 | 3.2250 | 2.4627 |
| Elastic Net (degree = 2) | 0.8681 | 3.3510 | 2.4451 |
| Linear Regression | 0.7900 | 4.2281 | 3.3631 |

## 🚀 Final Model and Prediction Output

XGBoost achieves the highest holdout performance by a very small margin. Random Forest is selected for the final submission because it performs almost identically, handles nonlinear relationships and feature interactions well, is easier to interpret, and is the model used by the final prediction workflow.

The selected model predicts the unseen records in `datasets/test.csv`. The generated submission file is [`datasets/s4034066_predictions.csv`](datasets/s4034066_predictions.csv) and contains:

| Column | Description |
|---|---|
| `ID` | Preserved row identifier from the unseen test data |
| `TARGET_Capacity` | Predicted chatbot capacity |

The true performance on the unseen Canvas test set is not available locally.

## 🛠️ Installation and Usage

The project uses Python `3.12.0` and declares its dependencies in [`pyproject.toml`](pyproject.toml). The repository also includes [`uv.lock`](uv.lock) for reproducible dependency resolution.

Before running the project, make sure `uv` is installed globally and available from your terminal.

**macOS/Linux**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows PowerShell**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

For alternative installation methods and troubleshooting, visit the [official uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

From the repository root, run:

```bash
uv sync
uv run jupyter notebook notebook.ipynb
```

Execute the notebook cells in order to reproduce data cleaning, EDA, preprocessing, model training, holdout evaluation, and final prediction generation. The notebook uses relative paths, so it should be opened from the project root.

## ⚠️ Limitations

- Holdout results are based on one fixed random split, although five-fold cross-validation is also used during training.
- The final Canvas test-set score cannot be calculated because the unseen target values are unavailable.
- Some feature-removal decisions depend on correlations and VIF values observed in this dataset.
- Unusual and extreme values may affect how well the selected model generalises to new chatbot systems.
