"""
Artificial Neural Network (ANN) for Binary Classification
Using TensorFlow/Keras with StandardScaler preprocessing
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import matplotlib.pyplot as plt
import seaborn as sns

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ========================================
# 1. LOAD AND EXPLORE DATA
# ========================================
print("Loading dataset...")
df = pd.read_csv('spam.csv', encoding='latin-1')

# Display basic information
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nDataset info:\n{df.info()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# ========================================
# 2. DATA PREPROCESSING
# ========================================
print("\n" + "="*50)
print("PREPROCESSING DATA")
print("="*50)

# Drop unnecessary columns if they exist (common in spam datasets)
# Adjust column names based on your actual dataset
if 'Unnamed: 2' in df.columns:
    df = df.drop(['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'], axis=1, errors='ignore')

# Assuming the target column is named 'v1' or similar (adjust as needed)
# Common spam dataset structure: first column = label, rest = features
target_column = df.columns[0]  # First column is typically the target
print(f"\nTarget column: {target_column}")
print(f"Class distribution:\n{df[target_column].value_counts()}")

# Encode target variable (if categorical)
if df[target_column].dtype == 'object':
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    df[target_column] = label_encoder.fit_transform(df[target_column])
    print(f"\nEncoded classes: {dict(enumerate(label_encoder.classes_))}")

# Separate features and target
X = df.drop(target_column, axis=1)
y = df[target_column]

# Handle text features if present (for spam detection)
if X.select_dtypes(include=['object']).shape[1] > 0:
    print("\nText features detected. Applying TF-IDF vectorization...")
    from sklearn.feature_extraction.text import TfidfVectorizer
    
    # Combine all text columns into one if multiple exist
    text_column = X.select_dtypes(include=['object']).columns[0]
    vectorizer = TfidfVectorizer(max_features=3000, stop_words='english')
    X_vectorized = vectorizer.fit_transform(X[text_column]).toarray()
    X = pd.DataFrame(X_vectorized)
    print(f"Vectorized features shape: {X.shape}")

# Convert to numeric if needed
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ========================================
# 3. TRAIN-TEST SPLIT
# ========================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape}")
print(f"Testing set size: {X_test.shape}")

# ========================================
# 4. FEATURE SCALING (StandardScaler)
# ========================================
print("\nApplying StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Scaling completed!")

# ========================================
# 5. BUILD ANN MODEL
# ========================================
print("\n" + "="*50)
print("BUILDING NEURAL NETWORK")
print("="*50)

# Get input dimension
input_dim = X_train_scaled.shape[1]
print(f"\nInput dimension (features): {input_dim}")

# Determine output layer configuration
n_classes = len(np.unique(y))
if n_classes == 2:
    # Binary classification
    output_units = 1
    output_activation = 'sigmoid'
    loss_function = 'binary_crossentropy'
    print("Classification type: Binary")
else:
    # Multi-class classification
    output_units = n_classes
    output_activation = 'softmax'
    loss_function = 'sparse_categorical_crossentropy'
    print(f"Classification type: Multi-class ({n_classes} classes)")

# Build Sequential Model
model = Sequential([
    # Input Layer + First Hidden Layer
    Dense(units=128, activation='relu', input_dim=input_dim, name='hidden_layer_1'),
    Dropout(0.3),  # Prevent overfitting
    
    # Second Hidden Layer
    Dense(units=64, activation='relu', name='hidden_layer_2'),
    Dropout(0.3),
    
    # Output Layer
    Dense(units=output_units, activation=output_activation, name='output_layer')
])

# ========================================
# 6. COMPILE MODEL
# ========================================
model.compile(
    optimizer='adam',
    loss=loss_function,
    metrics=['accuracy']
)

# Display model architecture
print("\nModel Architecture:")
model.summary()

# ========================================
# 7. TRAIN MODEL
# ========================================
print("\n" + "="*50)
print("TRAINING MODEL")
print("="*50)

# Add early stopping to prevent overfitting
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

# Train the model
history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)

print("\nTraining completed!")

# ========================================
# 8. EVALUATE MODEL
# ========================================
print("\n" + "="*50)
print("MODEL EVALUATION")
print("="*50)

# Predictions on test set
if n_classes == 2:
    y_pred_prob = model.predict(X_test_scaled)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
else:
    y_pred_prob = model.predict(X_test_scaled)
    y_pred = np.argmax(y_pred_prob, axis=1)

# Accuracy
test_accuracy = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(f"\nConfusion Matrix:\n{cm}")

# Classification Report
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred))

# ========================================
# 9. VISUALIZATIONS
# ========================================
print("\n" + "="*50)
print("GENERATING VISUALIZATIONS")
print("="*50)

# Plot training history
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Loss plot
axes[1].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("\nSaved: training_history.png")

# Plot confusion matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Class 0', 'Class 1'] if n_classes == 2 else range(n_classes),
            yticklabels=['Class 0', 'Class 1'] if n_classes == 2 else range(n_classes))
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrix.png")

# ========================================
# 10. SAVE MODEL
# ========================================
model.save('ann_model.h5')
print("\nModel saved: ann_model.h5")

# Save scaler for future use
import pickle
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler saved: scaler.pkl")

print("\n" + "="*50)
print("PROCESS COMPLETED SUCCESSFULLY!")
print("="*50)

# ========================================
# SUMMARY
# ========================================
print("\n📊 SUMMARY:")
print(f"  • Input Features: {input_dim}")
print(f"  • Training Samples: {X_train.shape[0]}")
print(f"  • Test Samples: {X_test.shape[0]}")
print(f"  • Model Architecture: {input_dim} → 128 → 64 → {output_units}")
print(f"  • Test Accuracy: {test_accuracy*100:.2f}%")
print(f"  • Epochs Trained: {len(history.history['loss'])}")
