#load library
import pandas as pd 
import joblib
from sklearn.model_selection import train_test_split 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#load dataset
data = pd.read_csv("loan_train.csv")

#display 5 rows first
print(data.head())

#dataset cheak information
print(data.info())

#dataset cheak missing vlues
print(data.isnull().sum())

#drop loan_id because it is not useful for prediction
data = data.drop("Loan_ID",axis=1)

#fill missing vlues
data["Gender"] = data["Gender"].fillna(data["Gender"].mode()[0]) 
data["Married"] = data["Married"].fillna(data["Married"].mode()[0]) 
data["Dependents"] = data["Dependents"].fillna(data["Dependents"].mode()[0]) 
data["Self_Employed"] = data["Self_Employed"].fillna(data["Self_Employed"].mode()[0]) 
data["LoanAmount"] = data["LoanAmount"].fillna(data["LoanAmount"].median()) 
data["Loan_Amount_Term"] = data["Loan_Amount_Term"].fillna(data["Loan_Amount_Term"].mode()[0]) 
data["Credit_History"] = data["Credit_History"].fillna(data["Credit_History"].mode()[0])
print(data)
#Convert Dependents value 3+ into 3
data["Dependents"] = data["Dependents"].replace("3+", "3")


#Convert categorical columns into numeric form
data["Gender"] = data["Gender"].map({"Male": 1, "Female": 0}) 
data["Married"] = data["Married"].map({"Yes": 1, "No": 0}) 
data["Education"] = data["Education"].map({"Graduate": 1, "Not Graduate": 0}) 
data["Self_Employed"] = data["Self_Employed"].map({"Yes": 1, "No": 0}) 
data["Property_Area"] = data["Property_Area"].map({ 
    "Rural": 0, 
    "Semiurban": 1, 
    "Urban": 2 
}) 
#data["Credit_History"] = data["Credit_History"].map({"Y": 1, "N": 0})
#print(data)

# Convert Dependents column into integer
data["Dependents"] = data["Dependents"].astype(int)
#print(data)


#Separate input features and target variable
X = data.drop("Credit_History", axis=1) 
y = data["Credit_History"]

#Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split( 
    X, 
    y, 
    test_size=0.2, 
    random_state=42 
) 


#Create Decision Tree model
model = DecisionTreeClassifier( 
    criterion="gini", 
    max_depth=4, 
    random_state=42 
) 
print(data["Credit_History"].isnull().sum())
print(model)
#Train the model
model.fit(X_train, y_train)

#Predict test data
y_pred = model.predict(X_test) 

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred) 
cm = confusion_matrix(y_test, y_pred) 
report = classification_report(y_test, y_pred) 
print("Accuracy:", accuracy) 
print("Confusion Matrix:") 
print(cm) 
print("Classification Report:") 
print(report)

#Save trained model
joblib.dump(model, "loan_model.pkl")

# Save feature column names
joblib.dump(X.columns, "loan_features.pkl") 
print("Model and features saved successfully!")
