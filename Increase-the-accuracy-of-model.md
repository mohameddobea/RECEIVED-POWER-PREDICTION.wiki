# Neural Network Model Summary:
# -----------------------------

# Input Layer:
# ------------
# - Number of neurons: 2
# - Activation function: ReLU
# - Input shape: Determined by the input dimension of the data

# Hidden Layers:
# --------------
# 1. Dense Layer 1:
#    - Number of neurons: 16
#    - Activation function: Sigmoid

# 2. Dense Layer 2:
#    - Number of neurons: 16
#    - Activation function: Sigmoid

# 3. Dense Layer 3:
#    - Number of neurons: 32
#    - Activation function: ReLU

# Output Layer:
# -------------
# - Number of neurons: 1
# - Activation function: Linear (for regression)

# Compilation:
# ------------
# - Optimizer: Adam
# - Loss function: Mean Squared Error (MSE)
# - Metrics: Mean Absolute Error (MAE)


import pandas as pd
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
        Dense(2, activation='relu', input_shape=(input_dim,)),
        Dense(16, activation='sigmoid'),
        Dense(16, activation='sigmoid'),
        Dense(32, activation='relu'),
        Dense(1,  activation='linear'),  # Output layer with linear activation for regression
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# Function to plot the loss
def plot_loss(history, title):
    plt.plot(history.history['loss'], label='train')
    plt.plot(history.history['val_loss'], label='test')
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
def train_and_evaluate(data, features, target, sample_size, test_size=0.3, epochs=300):
    # Select the sample
    data_sample = data.sample(n=sample_size, random_state=42)




    # Normalize the features
    scaler = StandardScaler()
    X = scaler.fit_transform(data_sample[features])
    y = data_sample[target].values

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    # Build the model
    model = build_model(input_dim=X_train.shape[1])

    # Callbacks for early stopping and learning rate reduction
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=10, min_lr=1e-5)

    # Train the model
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_test, y_test), batch_size=32, callbacks=[early_stopping, reduce_lr])

    # Plot the loss
    plot_loss(history, f'Loss / Mean Squared Error with {sample_size} Samples')

    # Calculate accuracy and MAE
    calculate_accuracy(model, X_test, y_test, f'Model with {sample_size} Samples')



# Define features and target
features = ['RSRQ', 'Dis_Serving']
target = 'RSRP'

# Ensure df is defined for testing purposes
df = pd.DataFrame({

    'RSRQ': np.random.randn(15000) * 5 - 10,
    'Dis_Serving': np.random.rand(15000) * 1000,
    'RSRP': np.random.randn(15000) * 10 - 80,
    'Azimuth': np.random.rand(15000) * 360,
    'RS SINR Carrier 1': np.random.randn(15000),
})


# Evaluate with 8,000 samples
train_and_evaluate(df, features, target, sample_size=8000)

The accuracy of this model is: 96.50% 


![مودل15](https://github.com/mohameddobea/RECEIVED-POWER-PREDICTION/assets/74762084/87e84c65-d8a3-417d-afff-29d92ca1945d)
