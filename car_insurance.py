import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import LabelEncoder
from sklearn.discriminant_analysis import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier

# DATA IMPORT


# Load the data
data = pd.read_csv('car_insurance.csv')

# Display basic information about the DataFrame
print("DataFrame Information:\n")
data.info()

# Display the first 5 rows of the DataFrame
print("\nFirst 5 rows of the dataset:\n")
print(data.head())

# Display the last 5 rows of the DataFrame
print("\nLast 5 rows of the dataset:\n")
print(data.tail())



# DATA REVIEW
print("\n\n\nData Review:\n")

print("Dataset shape: ", data.shape)

# Data description
print("\nData Desrciption: \n", data.describe())

# Check for missing values
print("\nMissing Values: \n", data.isna().sum())
print("\nOR\n", data.isnull().sum())

# Qualitative (categorical) variables
qualitative_columns = data.select_dtypes(include=['object']).columns
print("\nQualitative Columns:\n", qualitative_columns.tolist())

# Quantitative (numerical) variables
quantitative_columns = data.select_dtypes(include=['int64', 'float64']).columns
print("\nQuantitative Columns:\n", quantitative_columns.tolist())

# # Histograms for numerical variables
data[quantitative_columns].hist(bins=20, figsize=(35, 30), edgecolor='black')
plt.suptitle("Histograms for Numerical Variables")
plt.show()

# Boxplots for numerical variables 
data[quantitative_columns].plot(kind='box', subplots=True, layout=(13, 13), figsize=(35, 35), sharex=False, sharey=False)
plt.suptitle("Boxplots for Numerical Variables")
plt.show()

# Replace missing values with the median of each column
data['credit_score'].fillna(data['credit_score'].median(), inplace=True)
data['annual_mileage'].fillna(data['annual_mileage'].median(), inplace=True)

# Verify if there are any missing values left
print(data.isnull().sum())

# Encode categorical variables 
categorical_columns = data.select_dtypes(include=['object']).columns
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

X = data.drop(columns=['outcome'])
y = data['outcome']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 7: Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 8: Train multiple classifiers
models = {
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Perceptron": Perceptron(random_state=42),  
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5)  
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name} Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    print("-" * 50)

    # Number of folds for cross-validation
cv_folds = 5  # You can change this to 10 or any other value

for name, model in models.items():
    # Perform cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')  # Scoring by accuracy
    mean_cv_score = cv_scores.mean()  # Average of cross-validation scores
    print(f"{name} Mean Cross-Validation Accuracy: {mean_cv_score:.4f}")
    print(f"Cross-Validation Scores: {cv_scores}")
    print("-" * 50)

    # Step 9: Save the best model
best_model = max(models.items(), key=lambda x: accuracy_score(y_test, x[1].predict(X_test)))[1]
joblib.dump(best_model, 'best_model.pkl')
print("Best model saved successfully!")

# Step 10: Load the model for future use
loaded_model = joblib.load('best_model.pkl')
print("Model loaded successfully!")