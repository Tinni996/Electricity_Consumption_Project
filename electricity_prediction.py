# ============================================================
# AI-BASED ELECTRICITY CONSUMPTION LEVEL PREDICTION SYSTEM
# ============================================================

# ------------------------------------------------------------
# STEP 1: IMPORT LIBRARIES
# ------------------------------------------------------------
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning libraries
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
# ------------------------------------------------------------
# STEP 2: LOAD DATASET
# ------------------------------------------------------------

file_path = r"F:\Electricity_Consumption_Project\smart_meter_data.csv"

df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")


# ------------------------------------------------------------
# STEP 3: BASIC DATASET INFORMATION
# ------------------------------------------------------------

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset information:")
df.info()

# ------------------------------------------------------------
# STEP 4: CONVERT TIMESTAMP
# ------------------------------------------------------------

df['Timestamp'] = pd.to_datetime(df['Timestamp'])

print("\nTimestamp data type:")
print(df['Timestamp'].dtype)

# ------------------------------------------------------------
# STEP 5: EXTRACT TIME FEATURES
# ------------------------------------------------------------

df['Year'] = df['Timestamp'].dt.year
df['Month'] = df['Timestamp'].dt.month
df['Day'] = df['Timestamp'].dt.day
df['Hour'] = df['Timestamp'].dt.hour
df['DayOfWeek'] = df['Timestamp'].dt.dayofweek

# Weekend indicator
# 0 = Weekday
# 1 = Weekend
df['Is_Weekend'] = (df['DayOfWeek'] >= 5).astype(int)

print("\nTime features created:")
print(df[['Timestamp',
          'Year',
          'Month',
          'Day',
          'Hour',
          'DayOfWeek',
          'Is_Weekend']].head())

# ------------------------------------------------------------
# STEP 6: CHECK UPDATED DATASET
# ------------------------------------------------------------

print("\nUpdated dataset shape:")
print(df.shape)

print("\nUpdated columns:")
print(df.columns.tolist())

# ------------------------------------------------------------
# STEP 7: CREATE PAST CONSUMPTION FEATURES (part2)
# ------------------------------------------------------------

# Sort data by time
df = df.sort_values('Timestamp').reset_index(drop=True)

# Previous electricity consumption
df['Consumption_Lag_1'] = (
    df['Electricity_Consumed'].shift(1)
)

# Consumption from 3 hours earlier
df['Consumption_Lag_3'] = (
    df['Electricity_Consumed'].shift(3)
)

# Consumption from 6 hours earlier
df['Consumption_Lag_6'] = (
    df['Electricity_Consumed'].shift(6)
)

# Consumption from 24 hours earlier
df['Consumption_Lag_24'] = (
    df['Electricity_Consumed'].shift(24)
)

# Remove rows where past values are unavailable
df = df.dropna().reset_index(drop=True)

print("\nPast consumption features created successfully!")

print(
    df[
        [
            'Timestamp',
            'Electricity_Consumed',
            'Consumption_Lag_1',
            'Consumption_Lag_3',
            'Consumption_Lag_6',
            'Consumption_Lag_24'
        ]
    ].head(30)
) 

# ------------------------------------------------------------
# STEP 7: CHRONOLOGICAL TRAIN-TEST SPLIT
# ------------------------------------------------------------

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

print("\nTraining dataset shape:")
print(train_df.shape)

print("\nTesting dataset shape:")
print(test_df.shape)

# ------------------------------------------------------------
# STEP 8: CREATE CONSUMPTION LEVELS
# ------------------------------------------------------------

low_threshold = train_df['Electricity_Consumed'].quantile(0.33)
high_threshold = train_df['Electricity_Consumed'].quantile(0.67)

print("\nConsumption thresholds:")
print("Low threshold:", low_threshold)
print("High threshold:", high_threshold)

# ------------------------------------------------------------
# STEP 9: LABEL CONSUMPTION LEVEL
# ------------------------------------------------------------

def create_consumption_level(value):
    if value <= low_threshold:
        return 'Low'
    elif value <= high_threshold:
        return 'Medium'
    else:
        return 'High'


train_df['Consumption_Level'] = (
    train_df['Electricity_Consumed']
    .apply(create_consumption_level)
)

test_df['Consumption_Level'] = (
    test_df['Electricity_Consumed']
    .apply(create_consumption_level)
)

print("\nTraining class distribution:")
print(train_df['Consumption_Level'].value_counts())

print("\nTesting class distribution:")
print(test_df['Consumption_Level'].value_counts())

# ------------------------------------------------------------
# STEP 10: VISUALIZE CONSUMPTION LEVELS
# ------------------------------------------------------------

plt.figure(figsize=(5, 2))

sns.countplot(
    data=train_df,
    x='Consumption_Level'
)

plt.title('Electricity Consumption Level Distribution')
plt.xlabel('Consumption Level')
plt.ylabel('Number of Records')

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# STEP 11: DEFINE FEATURES AND TARGET
# ------------------------------------------------------------

features = [
    'Temperature',
    'Humidity',
    'Wind_Speed',
    'Avg_Past_Consumption',

    # Time features
    'Year',
    'Month',
    'Day',
    'Hour',
    'DayOfWeek',
    'Is_Weekend',

    # Historical consumption features
    'Consumption_Lag_1',
    'Consumption_Lag_3',
    'Consumption_Lag_6',
    'Consumption_Lag_24'
]

X_train = train_df[features]
y_train = train_df['Consumption_Level']

X_test = test_df[features]
y_test = test_df['Consumption_Level']

print("\nX_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("\ny_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# ------------------------------------------------------------
# STEP 12: DISPLAY FINAL TRAINING DATA
# ------------------------------------------------------------

print("\nTraining features:")
print(X_train.head())

print("\nTraining target:")
print(y_train.head())

print("\nTesting features:")
print(X_test.head())

print("\nTesting target:")
print(y_test.head())

# ------------------------------------------------------------
# STEP 13: CREATE MACHINE LEARNING MODELS
# ------------------------------------------------------------

models = {

    'Logistic Regression': Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000))
    ]),

    'Decision Tree': DecisionTreeClassifier(
        random_state=42
    ),

    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    'KNN': Pipeline([
        ('scaler', StandardScaler()),
        ('model', KNeighborsClassifier(n_neighbors=5))
    ]),

    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42
    )
}

print("\nFive machine learning models created successfully!")

# ------------------------------------------------------------
# STEP 14: TRAIN THE MODELS
# ------------------------------------------------------------

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

print("\nAll models trained successfully!")

# ------------------------------------------------------------
# STEP 15: MAKE PREDICTIONS
# ------------------------------------------------------------

predictions = {}

for name, model in models.items():

    y_pred = model.predict(X_test)

    predictions[name] = y_pred

print("\nPredictions generated for all models!")

# ------------------------------------------------------------
# STEP 16: MODEL PERFORMANCE EVALUATION
# ------------------------------------------------------------

results = []

for name in models:

    y_pred = predictions[name]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average='weighted',
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average='weighted',
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average='weighted',
        zero_division=0
    )

    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    })


results_df = pd.DataFrame(results)

print("\n============================================")
print("MODEL PERFORMANCE COMPARISON")
print("============================================")

print(results_df.to_string(index=False))

# ------------------------------------------------------------
# STEP 17: SELECT BEST MODEL
# ------------------------------------------------------------

best_model_name = results_df.loc[
    results_df['F1-Score'].idxmax(),
    'Model'
]

print("\n============================================")
print("BEST MODEL")
print("============================================")

print("Best Model:", best_model_name)

best_f1 = results_df.loc[
    results_df['F1-Score'].idxmax(),
    'F1-Score'
]

print("Best F1-Score:", round(best_f1, 4))

# ------------------------------------------------------------
# STEP 18: MODEL PERFORMANCE COMPARISON GRAPH
# ------------------------------------------------------------

results_plot = results_df.set_index('Model')

results_plot[['Accuracy', 'Precision', 'Recall', 'F1-Score']].plot(
    kind='bar',
    figsize=(8, 4)
)

plt.title('Machine Learning Model Performance Comparison')
plt.xlabel('Machine Learning Model')
plt.ylabel('Score')
plt.ylim(0, 1.05)

plt.xticks(rotation=20)
plt.legend()
plt.tight_layout()

plt.show()

# ------------------------------------------------------------
# STEP 19: CONFUSION MATRICES
# ------------------------------------------------------------

class_names = ['Low', 'Medium', 'High']

for name in models:

    y_pred = predictions[name]

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_names
    )

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.title(f'Confusion Matrix - {name}')
    plt.xlabel('Predicted Class')
    plt.ylabel('Actual Class')

    plt.tight_layout()
    plt.show()
    
    # ------------------------------------------------------------
# STEP 20: CLASSIFICATION REPORT FOR BEST MODEL
# ------------------------------------------------------------

best_model = models[best_model_name]

best_predictions = predictions[best_model_name]

print("\n============================================")
print("CLASSIFICATION REPORT")
print("============================================")

print(
    classification_report(
        y_test,
        best_predictions,
        labels=class_names,
        target_names=class_names,
        zero_division=0
    )
)

# ============================================================
# STEP 20.1: SAVE CONFUSION MATRIX
# ============================================================

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=class_names
)

fig, ax = plt.subplots(figsize=(6, 5))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

disp.plot(
    ax=ax,
    values_format='d'
)

plt.title("Confusion Matrix - Best Model")
plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\nConfusion matrix saved successfully!")
# ------------------------------------------------------------
# STEP 21: SAVE MODEL RESULTS
# ------------------------------------------------------------

results_df.to_csv(
    'model_comparison_results.csv',
    index=False
)

print("\nModel comparison results saved!")

# ------------------------------------------------------------
# STEP 22: SAVE BEST MODEL
# ------------------------------------------------------------

joblib.dump(
    best_model,
    'best_electricity_model.pkl'
)

print("\nBest model saved as:")
print("best_electricity_model.pkl")

# ============================================================
# STEP 23: FEATURE IMPORTANCE ANALYSIS
# ============================================================

from sklearn.inspection import permutation_importance

print("\n============================================")
print("FEATURE IMPORTANCE ANALYSIS")
print("============================================")

# Calculate permutation importance
importance = permutation_importance(
    best_model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring='f1_weighted'
)

# Create a DataFrame
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': importance.importances_mean
})

# Sort from highest to lowest
feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Save feature importance results
feature_importance.to_csv(
    'feature_importance.csv',
    index=False
)

print("\nFeature importance saved successfully!")

# Plot feature importance
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance['Feature'],
    feature_importance['Importance']
)

plt.xlabel('Permutation Importance')
plt.ylabel('Feature')
plt.title('Feature Importance for Electricity Consumption Prediction')

plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()


# ============================================================
# STEP 24: ELECTRICITY CONSUMPTION PREDICTION FUNCTION
# ============================================================

def predict_consumption(
    temperature,
    humidity,
    wind_speed,
    avg_past_consumption,
    year,
    month,
    day,
    hour,
    day_of_week,
    is_weekend,
    consumption_lag_1,
    consumption_lag_3,
    consumption_lag_6,
    consumption_lag_24
):

    # Create input data
    input_data = pd.DataFrame([[
        temperature,
        humidity,
        wind_speed,
        avg_past_consumption,
        year,
        month,
        day,
        hour,
        day_of_week,
        is_weekend,
        consumption_lag_1,
        consumption_lag_3,
        consumption_lag_6,
        consumption_lag_24
    ]], columns=features)

    # Make prediction
    prediction = best_model.predict(input_data)

   # Model already returns the class name
    predicted_class = prediction[0]

    return predicted_class

# ============================================================
# STEP 25: TEST THE PREDICTION SYSTEM
# ============================================================

result = predict_consumption(
    temperature=0.60,
    humidity=0.50,
    wind_speed=0.40,
    avg_past_consumption=0.50,
    year=2024,
    month=6,
    day=15,
    hour=19,
    day_of_week=5,
    is_weekend=1,
    consumption_lag_1=0.50,
    consumption_lag_3=0.48,
    consumption_lag_6=0.45,
    consumption_lag_24=0.52
)

print("\n============================================")
print("ELECTRICITY CONSUMPTION PREDICTION")
print("============================================")

print("Predicted Consumption Level:", result)

print("============================================")


# ============================================================
# STEP 26: ENERGY-SAVING RECOMMENDATION SYSTEM
# ============================================================

def get_recommendation(consumption_level):

    if consumption_level == "Low":

        recommendation = (
            "Your electricity consumption is LOW.\n"
            "Continue using electricity efficiently.\n"
            "Turn off appliances when they are not needed."
        )

        alert = "LOW CONSUMPTION - Good energy usage!"

    elif consumption_level == "Medium":

        recommendation = (
            "Your electricity consumption is MEDIUM.\n"
            "Consider reducing unnecessary appliance usage.\n"
            "Switch off lights, fans and other devices when not required."
        )

        alert = "MEDIUM CONSUMPTION - Consider saving energy."

    elif consumption_level == "High":

        recommendation = (
            "Your electricity consumption is HIGH.\n"
            "Reduce unnecessary appliance usage.\n"
            "Switch off high-power appliances when they are not required.\n"
            "Consider checking which appliances are consuming the most energy."
        )

        alert = "HIGH CONSUMPTION - Energy saving is recommended!"

    else:

        recommendation = "Unable to generate recommendation."
        alert = "Unknown consumption level."

    return alert, recommendation

# ============================================================
# STEP 27: DISPLAY PREDICTION AND RECOMMENDATION
# ============================================================

alert, recommendation = get_recommendation(result)

print("\n============================================")
print("AI-BASED ENERGY DECISION SUPPORT")
print("============================================")

print("\nPredicted Consumption Level:", result)

print("\nAlert:")
print(alert)

print("\nRecommendation:")
print(recommendation)

print("\n============================================")

# ============================================================
# STEP 29: USER INPUT PREDICTION
# ============================================================

print("\n============================================")
print("ELECTRICITY CONSUMPTION PREDICTION SYSTEM")
print("============================================")

temperature = float(input("Enter Temperature (0-1): "))
humidity = float(input("Enter Humidity (0-1): "))
wind_speed = float(input("Enter Wind Speed (0-1): "))

avg_past_consumption = float(
    input("Enter Average Past Consumption (0-1): ")
)

year = int(input("Enter Year: "))
month = int(input("Enter Month (1-12): "))
day = int(input("Enter Day: "))
hour = int(input("Enter Hour (0-23): "))
day_of_week = int(input("Enter Day of Week (0=Monday, 6=Sunday): "))

is_weekend = int(
    input("Is it weekend? (1=Yes, 0=No): ")
)

consumption_lag_1 = float(
    input("Enter Consumption 1 hour ago (0-1): ")
)

consumption_lag_3 = float(
    input("Enter Consumption 3 hours ago (0-1): ")
)

consumption_lag_6 = float(
    input("Enter Consumption 6 hours ago (0-1): ")
)

consumption_lag_24 = float(
    input("Enter Consumption 24 hours ago (0-1): ")
)


# Make prediction
user_result = predict_consumption(
    temperature,
    humidity,
    wind_speed,
    avg_past_consumption,
    year,
    month,
    day,
    hour,
    day_of_week,
    is_weekend,
    consumption_lag_1,
    consumption_lag_3,
    consumption_lag_6,
    consumption_lag_24
)


# Generate recommendation
user_alert, user_recommendation = get_recommendation(
    user_result
)


# Display result
print("\n============================================")
print("PREDICTION RESULT")
print("============================================")

print("Predicted Consumption Level:", user_result)

print("\nAlert:")
print(user_alert)

print("\nRecommendation:")
print(user_recommendation)

print("============================================")

