import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Conv2D, Flatten, Dense, MaxPooling2D, Dropout
from sklearn.metrics import accuracy_score, confusion_matrix

# Step 1: Preprocess the data
df = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/studentperfromance.csv')
df1 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset.csv')
df2 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset1.csv')
df3 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset2.csv')
df4 = pd.read_csv('E:/JUT_SOLUTION/nxtlogic/Varsha(Student performance)/Project/DataSet/Dataset11.csv')

df= pd.concat([df, df1, df2, df3, df4], ignore_index=True)
# Handle missing values and preprocess the data (same as before)
numerical_columns = ['raisedhands', 'VisITedResources', 'AnnouncementsView', 'Discussion']
df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].mean())
df[numerical_columns] = df[numerical_columns].astype(float)

categorical_columns = ['gender', 'NationalITy', 'PlaceofBirth', 'StageID', 'GradeID', 'SectionID', 'Topic', 'Semester', 'Relation', 'ParentAnsweringSurvey', 'ParentschoolSatisfaction', 'StudentAbsenceDays']
df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])

df = pd.get_dummies(df, columns=categorical_columns)

# Normalize numerical features
scaler = StandardScaler()
df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

# Map 'Class' to numeric values
df['Class'] = df['Class'].map({'M': 0, 'L': 1, 'H': 2})

X = df.drop('Class', axis=1).values
y = df['Class'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Build a more complex model
model = Sequential()

# Reshape input for CNN
X_train = X_train.reshape(-1, X_train.shape[1], 1, 1)
X_test = X_test.reshape(-1, X_test.shape[1], 1, 1)

X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

# CNN Layer - Increase the number of filters
model.add(Conv2D(128, kernel_size=(1, 1), activation='relu', input_shape=(X_train.shape[1], 1, 1)))
model.add(MaxPooling2D(pool_size=(1, 1)))  # Use smaller pooling size
model.add(Dropout(0.2))  # Add Dropout to prevent overfitting

# Add more convolution layers
model.add(Conv2D(256, kernel_size=(1, 1), activation='relu'))
model.add(MaxPooling2D(pool_size=(1, 1)))
model.add(Dropout(0.5))

# Flatten and ANN Layer
model.add(Flatten())
model.add(Dense(128, activation='relu'))
model.add(Dropout(0.5))  # Dropout in the fully connected layer to prevent overfitting
model.add(Dense(3, activation='softmax'))  # 3 classes (M, L, H)

# Compile model with a learning rate scheduler or small learning rate
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train the model for more epochs
model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2)

# Step 4: Evaluate the model
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)

# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred_classes)
conf_matrix = confusion_matrix(y_test, y_pred_classes)

print(f"Accuracy: {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)


