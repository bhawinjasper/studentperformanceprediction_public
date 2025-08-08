import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Conv2D, Flatten, Dense, MaxPooling2D, Dropout
from sklearn.metrics import accuracy_score, confusion_matrix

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

# -------------------- STEP 5: Train Model --------------------
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2)

# -------------------- STEP 6: Evaluate Model --------------------
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

accuracy = accuracy_score(y_test, y_pred_classes)
conf_matrix = confusion_matrix(y_test, y_pred_classes)

print(f"Accuracy: {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)
