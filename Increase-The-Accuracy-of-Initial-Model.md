# Input Layer:
# Number of Input Features: 2 (based on input_dim specified during model building)

# Hidden Layers:
# Layer 1: Dense layer with 32 neurons, Sigmoid activation function
# Layer 2: Dense layer with 32 neurons, ReLU activation function
# Layer 3: Dense layer with 32 neurons, Sigmoid activation function
# Layer 4: Dense layer with 32 neurons, ReLU activation function

# Output Layer:
# Dense layer with 1 neuron, Linear activation function (for regression)

# Model Training and Evaluation:
# Data Splitting:
# Total Samples: 4,000
# Training Set: 2,800 samples (70%)
# Validation Set: 600 samples (20% of the remaining after training split)
# Test Set: 200 samples (10%)

# Normalization:
# Features (RSRQ and Dis_Serving) are normalized using StandardScaler.

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

# Define the neural network architecture
def build_model(input_dim):
    model = Sequential([
        Dense(32, activation='sigmoid', input_shape=(input_dim,)),
        Dense(32, activation='relu'),
        Dense(32, activation='sigmoid'),
        Dense(32, activation='relu'),
        Dense(1, activation='linear')  # Output layer with linear activation for regression
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# Function to plot the loss
def plot_loss(history, title):
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='validation')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss / Mean Squared Error')
    plt.legend()
    plt.show()

# Function to calculate and print the accuracy
def calculate_accuracy(model, X_test, y_test, title):
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    range_of_target = y_test.max() - y_test.min()
    accuracy = 100 * (1 - mae / range_of_target)
    print(f'{title} - MAE: {mae:.4f}, Accuracy: {accuracy:.2f}%')

# Function to train and evaluate the model
def train_and_evaluate(data, features, target, sample_size, test_size=200, epochs=300):
    # Select the sample
    data_sample = data.sample(n=sample_size, random_state=42)

    # Normalize the features
    scaler = StandardScaler()
    X = scaler.fit_transform(data_sample[features])
    y = data_sample[target].values

    # Split the data into 70% training and 30% combined validation and test
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)

    # Further split the combined 30% into 200 samples for testing and the rest for validation
    X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, test_size=len(y_temp) - test_size, random_state=42)

    # Build the model
    model = build_model(input_dim=X_train.shape[1])

    # Callbacks for early stopping and learning rate reduction
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-5)

    # Train the model
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), batch_size=32, callbacks=[early_stopping, reduce_lr])

    # Plot the loss
    plot_loss(history, f'Loss / Mean Squared Error with {sample_size} Samples')

    # Calculate accuracy and MAE
    calculate_accuracy(model, X_test, y_test, f'Model with {sample_size} Samples')

# Define features and target
features = ['RSRQ', 'Dis_Serving']
target = 'RSRP'

# Ensure df is defined for testing purposes
# Example DataFrame definition (replace this with actual data loading)
df = pd.DataFrame({
    'RSRQ': np.random.randn(15000) * 5 - 10,
    'Dis_Serving': np.random.rand(15000) * 1000,
    'RSRP': np.random.randn(15000) * 10 - 80,
})

# Evaluate with 4,000 samples
train_and_evaluate(df, features, target, sample_size=4000)

The Accuracy of this model is: 85.63% 
![رابع مودل](https://github.com/mohameddobea/RECEIVED-POWER-PREDICTION/assets/74762084/f90de4a6-8fbe-42bd-a8f6-69d2c8665ad1)
