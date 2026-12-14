import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

def extract_features(X_raw):
    """
    Input: X_raw shape (n_windows, 128, 9)
    Output: X_features shape (n_windows, 45)
    """
    X_features = []
    
    # Loop through each window in the dataset
    for window in X_raw:
        all_windows_features = []
        
        # Loop through each of the 9 sensor columns
        for i in range(6):
            # Get all 128 rows for this specific column
            axis_data = window[:, i]
            
            # Calculates the 5 formulas here
            mean_val = np.mean(axis_data)
            std_val = np.std(axis_data)
            min_val = np.min(axis_data)
            max_val = np.max(axis_data)
            jitter = np.mean(np.abs(np.diff(axis_data)))
        
        # Adds these 5 numbers to window_features
            all_windows_features.extend([mean_val, std_val, min_val, max_val, jitter])
            
        # Adds the 45 numbers of this window to the main features list
        X_features.append(all_windows_features)
        
    # Covenrts the list into a 2D numpy array and returns it
    X_features = np.array(X_features)
    
    return X_features


# MODULE 1: LOAD DATA
X_train = np.load("data/split/X_train.npy")
y_train = np.load("data/split/y_train.npy")

X_test = np.load("data/split/X_test.npy")
y_test = np.load("data/split/y_test.npy")

# MODULE 2: EXTRACT FEATURES
X_train_features = extract_features(X_train)
X_test_features = extract_features(X_test)

# MODULE 3: CREATE MODEL
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
model.fit(X_train_features, y_train)

# MODULE 4: TEST MODEL
y_pred = model.predict(X_test_features)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# MODULE 5: SAVE MODEL
joblib.dump(model, "afk_model.joblib")
print("Model saved successfully as afk_model.joblib")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
            xticklabels=["A", "A_Prime", "B", "C"],
            yticklabels=["A", "A_Prime", "B", "C"])
plt.title('Random Forest: 4-State Confusion Matrix')
plt.ylabel('Actual State')
plt.xlabel('Predicted State')
plt.savefig('rf_confusion_matrix.png')
plt.show()


# --- REPLACEMENT FOR SCATTERPLOT: Feature Importance ---
feature_names = []
for sensor in ["AccX","AccY","AccZ","GyrX","GyrY","GyrZ","GravX","GravY","GravZ"]:
    for stat in ["Mean","Std","Min","Max","Jitter"]:
        feature_names.append(f"{sensor} {stat}")

importances = model.feature_importances_
top = np.argsort(importances)[-10:]

plt.figure(figsize=(10, 6))
plt.barh(range(len(top)), importances[top], color="purple")
plt.yticks(range(len(top)), [feature_names[i] for i in top])
plt.title("Top 10 Features Learned by Random Forest")
plt.xlabel("Importance")
plt.savefig("rf_feature_importance.png")
plt.show()
