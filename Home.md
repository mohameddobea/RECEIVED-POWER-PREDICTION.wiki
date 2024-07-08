This project focuses on predicting the received signal power (RSRP) in a mobile network using a neural network model. The project involves data preprocessing, feature importance analysis, and model training and evaluation.

Step 1: Data Loading and Exploratory Data Analysis
1.1 Import Libraries and Load Data
import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from google.colab import files

# Load data
uploaded = files.upload()

# Find the uploaded file name
data = list(uploaded.keys())[0]

# Read the data file
data = pd.read_csv(data)
