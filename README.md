# 🏦 Loan Approval Prediction using Decision Tree

A beginner-friendly **Machine Learning classification project** that predicts whether a loan application will be **Approved** or **Rejected** based on applicant information such as income, education, credit history, marital status, loan amount, and property area.

The project uses the **Loan Prediction Dataset** from Kaggle and a **Decision Tree Classifier**. It also includes a Streamlit web application for interactive loan approval prediction.

## 📌 Project Overview

**Problem Type:** Classification  
**Target Variable:** `Loan_Status`  
**Machine Learning Model:** `DecisionTreeClassifier`  
**Deployment:** Streamlit  
**Model Saving:** Joblib

The model predicts one of two outcomes:

```text
Y = Loan Approved
N = Loan Rejected
```

After preprocessing, the target is encoded as:

```text
1 = Approved
0 = Rejected
```

## 🎯 Objective

The objective of this project is to build a machine learning system that predicts whether a customer's loan application will be approved or rejected using applicant details.

## 📊 Dataset

The project documentation uses the **Loan Prediction Dataset** from Kaggle.

**Dataset:** Loan Prediction Problem Dataset  
**Source:** Kaggle  
**Dataset URL:** https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset

### Important Columns

- `Loan_ID`
- `Gender`
- `Married`
- `Dependents`
- `Education`
- `Self_Employed`
- `ApplicantIncome`
- `CoapplicantIncome`
- `LoanAmount`
- `Loan_Amount_Term`
- `Credit_History`
- `Property_Area`
- `Loan_Status`

## 🎯 Target Variable

```text
Loan_Status
```

| Value | Meaning |
|---|---|
| `Y` | Approved |
| `N` | Rejected |

The training code converts these values to:

```text
Y → 1
N → 0
```

## 🧾 Input Features

The model uses the following applicant features:

- `Gender`
- `Married`
- `Dependents`
- `Education`
- `Self_Employed`
- `ApplicantIncome`
- `CoapplicantIncome`
- `LoanAmount`
- `Loan_Amount_Term`
- `Credit_History`
- `Property_Area`

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Streamlit
- Matplotlib
- Seaborn
- Jupyter Notebook / Google Colab

## 🔄 Machine Learning Workflow

```text
Loan Dataset
     ↓
Load CSV
     ↓
Inspect Dataset
     ↓
Check Missing Values
     ↓
Remove Loan_ID
     ↓
Handle Missing Values
     ↓
Convert Categorical Data
     ↓
Separate Features and Target
     ↓
Train/Test Split
     ↓
Decision Tree Classifier
     ↓
Prediction
     ↓
Model Evaluation
     ↓
Save Model with Joblib
     ↓
Streamlit Web App
     ↓
Loan Approved / Loan Rejected
```

## 🧹 Data Preprocessing

The project performs these preprocessing steps:

1. Load the dataset.
2. Display the first five rows.
3. Check dataset information.
4. Check missing values.
5. Remove the `Loan_ID` column because it is not useful for prediction.
6. Fill missing values.
7. Convert `Dependents` value `3+` into `3`.
8. Convert categorical values into numeric values.
9. Separate input features and target variable.
10. Split the dataset into training and testing sets.

### Missing Value Handling

The training implementation fills missing values using:

- Mode for categorical columns such as `Gender`, `Married`, `Dependents`, `Self_Employed`, `Loan_Amount_Term`, and `Credit_History`
- Median for `LoanAmount`

## 🔢 Categorical Encoding

The project uses the following mappings:

| Feature | Original Value | Encoded Value |
|---|---|---:|
| Gender | Male | 1 |
| Gender | Female | 0 |
| Married | Yes | 1 |
| Married | No | 0 |
| Education | Graduate | 1 |
| Education | Not Graduate | 0 |
| Self_Employed | Yes | 1 |
| Self_Employed | No | 0 |
| Property_Area | Rural | 0 |
| Property_Area | Semiurban | 1 |
| Property_Area | Urban | 2 |
| Loan_Status | Y | 1 |
| Loan_Status | N | 0 |

`Dependents` is converted into an integer after replacing `3+` with `3`.

## 🤖 Machine Learning Model

### Decision Tree Classifier

The project uses:

```python
DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)
```

### Why Decision Tree?

According to the project documentation:

- Easy to visualize
- Handles categorical data well
- Simple to interpret

## 📏 Evaluation Metrics

Because loan approval prediction is a **classification problem**, the project uses classification metrics.

### Accuracy

Measures the overall percentage of correctly classified loan applications.

### Precision

Measures how many predicted positive cases are actually positive.

### Recall

Measures how many actual positive cases are correctly identified.

### F1 Score

Combines precision and recall into a single metric.

### Confusion Matrix

Shows the number of correct and incorrect predictions for each class.

The training code calculates:

```python
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)
```

> **Note:** The actual metric values depend on the dataset and training run. This README does not claim a fixed accuracy score.

## 📁 Project Structure

```text
loan_approval_project/
│
├── loan_train.csv
├── train_model.py
├── app.py
├── requirements.txt
├── loan_model.pkl
└── loan_features.pkl
```

### File Description

| File | Purpose |
|---|---|
| `loan_train.csv` | Loan prediction dataset used for training |
| `train_model.py` | Data preprocessing, model training, evaluation, and model saving |
| `app.py` | Streamlit prediction application |
| `requirements.txt` | Python dependencies |
| `loan_model.pkl` | Trained Decision Tree model |
| `loan_features.pkl` | Saved feature-column order used during prediction |

## 📦 Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd loan_approval_project
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Or install them manually:

```bash
pip install pandas numpy scikit-learn streamlit joblib
```

## 🧠 Train the Model

Run:

```bash
python train_model.py
```

The training script:

- Loads `loan_train.csv`
- Removes `Loan_ID`
- Handles missing values
- Converts categorical values into numeric form
- Splits the dataset into training and testing data
- Trains the Decision Tree Classifier
- Generates predictions
- Calculates accuracy
- Displays the confusion matrix
- Displays the classification report
- Saves the trained model
- Saves the feature column names

Generated files:

```text
loan_model.pkl
loan_features.pkl
```

## 🌐 Run the Streamlit App

After training the model, run:

```bash
streamlit run app.py
```

The Streamlit application accepts:

- Gender
- Married status
- Dependents
- Education
- Self-employed status
- Applicant Income
- Coapplicant Income
- Loan Amount
- Loan Amount Term
- Credit History
- Property Area

Click **Predict Loan Status** to receive the prediction.

Possible results:

```text
✅ Loan Approved
```

or

```text
❌ Loan Rejected
```

## 💡 Example Prediction

The project documentation provides this example:

```text
Applicant Income: 5000
Loan Amount: 150
Credit History: 1
Education: Graduate
Property Area: Urban
```

Example result:

```text
Prediction: Loan Approved
```

This is the documented example output and is not a guaranteed result for every dataset or model training run.

## 🧪 Classification vs Regression

Loan approval prediction is a **classification problem** because the output belongs to predefined categories:

```text
Approved
Rejected
```

Therefore, classification metrics such as:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

are appropriate for evaluating the model.

## 🚀 Future Improvements

Possible improvements for a more robust version include:

- Add exploratory data analysis visualizations
- Perform cross-validation
- Tune Decision Tree hyperparameters
- Compare Decision Tree with Random Forest, Logistic Regression, and other classifiers
- Add feature importance visualization
- Improve Streamlit UI
- Add input validation
- Add model versioning
- Deploy the Streamlit application online

## 👨‍💻 Learning Outcomes

This project demonstrates practical understanding of:

- Data cleaning
- Missing-value handling
- Categorical encoding
- Feature/target separation
- Train/test splitting
- Decision Tree Classification
- Classification evaluation metrics
- Confusion matrix
- Classification report
- Model persistence using Joblib
- Streamlit deployment
- End-to-end machine learning workflow

## ⚠️ Important Note

This project is an educational machine learning implementation. A model prediction should not be treated as an actual financial or lending decision.

## 📄 Project Documentation

This README is based on the provided project documentation for **“Loan Approval Prediction using Decision Tree”**, including the dataset description, preprocessing workflow, Decision Tree configuration, evaluation metrics, project structure, training script, Streamlit application, and example output.
