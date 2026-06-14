# -*- coding: utf-8 -*-
"""NN_XOR_XNOR.ipynb

Original file is located at
    https://colab.research.google.com/drive/1wEUeGsJwcXNBSv3t6gjtEBH91rILtuTR

## Implementing XNOR and XOR Gates with a Neural Network
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

"""### Define Input and Output Data for XOR Gate"""

# Input data for XOR gate (2 inputs, 4 samples)
X_xor = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

# Output data for XOR gate
y_xor = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=np.float32)

print("XOR Inputs:\n", X_xor)
print("XOR Outputs:\n", y_xor)

"""### Build, Compile, and Train the XOR Model"""

# Build the model for XOR
model_xor = Sequential([
    #Dense(6, input_dim=2, activation='relu'),  # Hidden layer with 6 neurons and relu activation
    Dense(4, input_dim=2, activation='tanh'),  # Hidden layer with 4 neurons and Tanh activation
    Dense(1, activation='sigmoid')             # Output layer with 1 neuron and Sigmoid activation
])
#tanh 4 featres,2 input 1.0 accurancy
#relu 4 features,2 input 0.74 accuracy
#relu 2 feataure,2 input 0.5 accuracy

model_xor.summary()
# Compile the model
model_xor.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
print("\nTraining XOR model...")
history_xor = model_xor.fit(X_xor, y_xor, epochs=1000, verbose=0)

print("XOR model trained. Final accuracy:", history_xor.history['accuracy'][-1])

"""### Evaluate and Predict with the XOR Model"""

# Evaluate the model
loss_xor, accuracy_xor = model_xor.evaluate(X_xor, y_xor, verbose=0)
print(f"\nXOR Model Evaluation: Loss={loss_xor:.4f}, Accuracy={accuracy_xor:.4f}")

# Make predictions
predictions_xor = (model_xor.predict(X_xor) > 0.5).astype(int)

print("\nXOR Predictions:")
for i in range(len(X_xor)):
    print(f"Input: {X_xor[i]}, Expected: {y_xor[i][0]}, Predicted: {predictions_xor[i][0]}")

"""### Define Input and Output Data for XNOR Gate"""

# Input data is the same as XOR
X_xnor = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=np.float32)

# Output data for XNOR gate (inverse of XOR)
y_xnor = np.array([
    [1],
    [0],
    [0],
    [1]
], dtype=np.float32)

print("XNOR Inputs:\n", X_xnor)
print("XNOR Outputs:\n", y_xnor)

"""### Build, Compile, and Train the XNOR Model"""

# Build the model for XNOR
model_xnor = Sequential([
    Dense(6, input_dim=2, activation='tanh'),  # Hidden layer with 2 neurons and tanh activation
    #Dense(6, input_dim=2, activation='relu'),  # Hidden layer with 2 neurons and ReLU activation
    Dense(1, activation='sigmoid')             # Output layer with 1 neuron and Sigmoid activation
])
#2 hidden layer with relu 4,2 and 6,2  gives 1 accurancy
model_xnor.summary()

# Compile the model
model_xnor.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
print("\nTraining XNOR model...")
history_xnor = model_xnor.fit(X_xnor, y_xnor, epochs=1000, verbose=0)

print("XNOR model trained. Final accuracy:", history_xnor.history['accuracy'][-1])

"""### Evaluate and Predict with the XNOR Model"""

# Evaluate the model
loss_xnor, accuracy_xnor = model_xnor.evaluate(X_xnor, y_xnor, verbose=0)
print(f"\nXNOR Model Evaluation: Loss={loss_xnor:.4f}, Accuracy={accuracy_xnor:.4f}")

# Make predictions
predictions_xnor = (model_xnor.predict(X_xnor) > 0.5).astype(int)

print("\nXNOR Predictions:")
for i in range(len(X_xnor)):
    print(f"Input: {X_xnor[i]}, Expected: {y_xnor[i][0]}, Predicted: {predictions_xnor[i][0]}")