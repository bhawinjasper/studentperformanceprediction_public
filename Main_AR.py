
import numpy as np
import pandas as pd
import random
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Conv2D, Flatten, Dense, MaxPooling2D, Dropout
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, mean_squared_error, roc_curve, auc
import tensorflow as tf
import seaborn as sns

# -------------------- STEP 1: Data Preparation --------------------
# Load all datasets
df = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/studentperfromance.csv')
df1 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset.csv')
df2 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset1.csv')
df3 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset2.csv')
df4 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset11.csv')

# Concatenate all datasets
df_main = pd.concat([df, df1, df2, df3, df4], ignore_index=True)

# Load activities.csv
df_activities = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Activity.csv')

# Repeat activities.csv if not enough rows
required_rows = len(df_main)
df_activities_expanded = pd.concat([df_activities] * ((required_rows // len(df_activities)) + 1), ignore_index=True)

# Trim activities to match the main dataset row count
df_activities_expanded = df_activities_expanded.iloc[:required_rows]

# Concatenate main dataset with expanded activities
df = pd.concat([df_main.reset_index(drop=True), df_activities_expanded.reset_index(drop=True)], axis=1)

if len(df) < 500000:
    repetitions = 500000 // len(df) + 1
    df = pd.concat([df] * repetitions, ignore_index=True)

df = df.iloc[:500000]

# -------------------- STEP 2: Preprocessing --------------------
# Handle missing values for performance data
numerical_columns = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].mean()).astype(float)

categorical_columns = [
    'gender', 'NationalITy', 'PlaceofBirth', 'StageID', 'GradeID', 'SectionID',
    'Topic', 'Semester', 'Relation', 'ParentAnsweringSurvey',
    'ParentschoolSatisfaction', 'StudentAbsenceDays'
]
df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])

# -------------------- STEP 2.1: Preprocess Activity Data --------------------
activity_numerical = ['idle_time', 'mouse_wheel', 'mouse_wheel_click', 'mouse_click_left',
                      'mouse_click_right', ' mouse_movement', 'keystroke']
activity_categorical = ['exercise', 'activity']

# Fill missing values
df[activity_numerical] = df[activity_numerical].fillna(df[activity_numerical].mean())
df[activity_categorical] = df[activity_categorical].fillna(df[activity_categorical].mode().iloc[0])

# Convert start_time and end_time to datetime
df['start_time'] = pd.to_datetime(df['start_time'], format='%d.%m.%Y %H:%M:%S')
df['end_time'] = pd.to_datetime(df['end_time'], format='%d.%m.%Y %H:%M:%S')

# Create a 'duration' feature
df['duration'] = (df['end_time'] - df['start_time']).dt.total_seconds()

# One-hot encoding for categorical variables
df = pd.get_dummies(df, columns=categorical_columns + activity_categorical)

# Normalize numerical features
scaler = StandardScaler()
df[numerical_columns + activity_numerical + ['duration']] = scaler.fit_transform(df[numerical_columns + activity_numerical + ['duration']])
# Encode target variable ('Class')
df['Class'] = df['Class'].map({'M': 0, 'L': 1, 'H': 2})
df=df.drop(['start_time', 'end_time'], axis=1)
pd.set_option('display.max_columns', None)

# Print the first 10 rows without hiding any columns
print(df.head(10))
# -------------------- STEP 3: Train-Test Split --------------------
X = df.drop('Class', axis=1).values
y = df['Class'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -------------------- STEP 4: Build CNN Model --------------------
model = Sequential()

# Reshape input for CNN
X_train = X_train.reshape(-1, X_train.shape[1], 1, 1)
X_test = X_test.reshape(-1, X_test.shape[1], 1, 1)


X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

# CNN Layers
model.add(Conv2D(128, kernel_size=(1, 1), activation='relu', input_shape=(X_train.shape[1], 1, 1)))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.2))

model.add(Conv2D(256, kernel_size=(1, 1), activation='relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.5))

# Flatten and Fully Connected Layers
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(3, activation='softmax'))  # Output layer for 3 classes

# Compile Model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# -------------------- Custom Callback to Track Epoch Metrics --------------------
epoch_logs = []

class EpochMetricsLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        y_pred = np.argmax(model.predict(X_test), axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        mse = mean_squared_error(y_test, y_pred)
        epoch_logs.append([epoch + 1, logs['accuracy'], precision, recall, f1, mse])

# -------------------- Model Training --------------------
history = model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.2, callbacks=[EpochMetricsLogger()])

# -------------------- Final Model Evaluation --------------------
y_pred = np.argmax(model.predict(X_test), axis=1)
accuracy = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
mse = mean_squared_error(y_test, y_pred)

cm = confusion_matrix(y_test, y_pred)

# Plot confusion matrix
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['L', 'M', 'H'], yticklabels=['L', 'M', 'H'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# Print Confusion Matrix Values
print("Confusion Matrix:")
print(cm)


# -------------------- Print Final Metrics --------------------
print("\nFinal Model Performance:")
print(f"{'Metric':<15} {'Value'}")
print("-" * 40)
print(f"{'Accuracy':<15} {accuracy:.4f}")
print(f"{'Precision':<15} {precision:.4f}")
print(f"{'Recall':<15} {recall:.4f}")
print(f"{'F1-score':<15} {f1:.4f}")
print(f"{'MSE':<15} {mse:.4f}")

# -------------------- Print Epoch-wise Metrics --------------------
print("\nEpoch-wise Performance:")
print(f"{'Epoch':<10} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-score':<12} {'MSE'}")
print("-" * 60)
for log in epoch_logs:
    print(f"{log[0]:<10} {log[1]:.4f} {log[2]:.4f} {log[3]:.4f} {log[4]:.4f} {log[5]:.4f}")

# -------------------- ROC Curve --------------------
for i in range(3):
    fpr, tpr, _ = roc_curve(y_test == i, model.predict(X_test)[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'Class {i} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.show()

# Select a random sample from X_test
random_index = random.randint(0, X_test.shape[0] - 1)
sample_input = X_test[random_index].reshape(1, X_test.shape[1], 1, 1)

# Predict the class
predicted_class = np.argmax(model.predict(sample_input), axis=1)[0]

# Define recommendations
recommendations = {
    0: "Needs improvement. Focus on attending more classes, engaging in discussions, and using more study resources.",
    1: "Good performance, but there's room for improvement. Try to participate in extra activities and maintain consistency.",
    2: "Excellent performance! Keep up the great work and help others by mentoring or sharing your strategies."
}

reference_Link = {
    0: "https://drive.google.com/drive/folders/1XPcyfI_ehrAW-5J3UZ_ig5METwIF4P9O?usp=drive_link",
    1: "https://drive.google.com/drive/folders/1-zkfD54riYsS64PT_Vah2rDMpKqtyM3X?usp=drive_link",
    2: "https://drive.google.com/drive/folders/1mOGxXC6KLUKFimrTgWKeO2EJ179fd2b7?usp=drive_link"
}

# Print results
print(f"Predicted Class: {['L', 'M', 'H'][predicted_class]}")
print("Recommendation:", recommendations[predicted_class])
print("Reference :", reference_Link[predicted_class])
