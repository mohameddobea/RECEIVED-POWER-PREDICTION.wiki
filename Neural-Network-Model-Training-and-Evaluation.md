Define Helper Functions
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

def plot_loss(history, title):
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='validation')
    plt.title(title)
    plt.xlabel('Epoch')
    plt.ylabel('Loss / Mean Squared Error')
    plt.legend()
    plt.show()

def calculate_accuracy(model, X_test, y_test, title):
    loss, mae = model.evaluate(X_test, y_test, verbose=0)
    range_of_target = y_test.max() - y_test.min()
    accuracy = 100 * (1 - mae / range_of_target)
    print(f'{title} - MAE: {mae:.4f}, Accuracy: {accuracy:.2f}%')

Train and Evaluate the Model

def train_and_evaluate(data, features, target, sample_size, test_size=200, epochs=300):
    # Select the sample
    data_sample = data.sample(n=sample_size, random_state=42)

    # Normalize the features
    scaler = StandardScaler()
    X = scaler.fit_transform(data_sample[features])
    y = data_sample[target].values

    # Split the data into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # Build the model
    model = Sequential([
        Dense(2, activation='relu', input_shape=(X_train.shape[1],)),
        Dense(4, activation='sigmoid'),
        Dense(8, activation='sigmoid'),
        Dense(16, activation='relu'),
        Dense(1, activation='linear')
    ])

    # Compile the model
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    # Callbacks for early stopping and learning rate reduction
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-5)

    # Train the model
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), batch_size=32, callbacks=[early_stopping, reduce_lr])

    # Plot the loss
    plot_loss(history, f'Loss / Mean Squared Error with {sample_size} Samples')

    # Evaluate on test data
    X_test = scaler.transform(data.sample(test_size, random_state=42)[features])
    y_test = data.sample(test_size, random_state=42)[target].values
    calculate_accuracy(model, X_test, y_test, f'Model with {sample_size} Samples')

# Example DataFrame definition (replace this with your actual data loading)
df = pd.DataFrame({
    'RSRQ': np.random.randn(15000) * 5 - 10,
    'Dis_Serving': np.random.rand(15000) * 1000,
    'RSRP': np.random.randn(15000) * 10 - 80,
})

# Define features and target
features = ['RSRQ', 'Dis_Serving']
target = 'RSRP'

# Evaluate with 6,000 samples
train_and_evaluate(df, features, target, sample_size=6000)

Detailed Neural Network Architecture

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
        Dense(64, activation='relu', input_shape=(input_dim,)),
        Dense(64, activation='sigmoid'),
        Dense(64, activation='sigmoid'),
        Dense(64, activation='relu'),
        Dense(1, activation='linear')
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
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), batch_size=32


Accuracy: 83.82% for this model
![اول مودل](https://github.com/mohameddobea/RECEIVED-POWER-PREDICTION/assets/74762084/bf50a012-492d-4d52-97d3-47d51d3a6cb7)
![تاني مودل](https://github.com/mohameddobea/RECEIVED-POWER-PREDICTION/assets/74762084/33c39d67-da91-428e-a329-1ebf2eb76eef)
