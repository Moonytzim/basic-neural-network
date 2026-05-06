import numpy as np
import struct
import os

folder = r"/workspaces/102811221/project/MNIST_dataset"

def load_images(filepath):
    with open(filepath, 'rb') as f:
        magic, num, rows, cols = struct.unpack('>IIII', f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        images = images.reshape(num, rows * cols)
    return images

def load_labels(filepath):
    with open(filepath, 'rb') as f:
        magic, num = struct.unpack('>II', f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels

train_images = load_images(os.path.join(folder, "train-images.idx3-ubyte")) # [60,000 x 784]
train_labels = load_labels(os.path.join(folder, "train-labels.idx1-ubyte")) # [60,000]

test_images  = load_images(os.path.join(folder, "t10k-images.idx3-ubyte")) # [10,000 x 784]
test_labels  = load_labels(os.path.join(folder, "t10k-labels.idx1-ubyte")) # [10,000]

train_images = train_images / 255.0
test_images  = test_images  / 255.0


# Start implementing the neural network:
def relu(x):
    return np.maximum(0, x)

def softmax(inputs):
    # Unnormalized probabilities
    exp_values = np.exp(inputs - np.max(inputs, axis = 1, keepdims=True))
    # Normalize them for each sample
    probabilities = exp_values / np.sum(exp_values, axis = 1, keepdims=True)
    return probabilities

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

corrects = 0         # For counting success percentage at the end
learning_rate = 0.005 # The speed of moving down the slope

NEURONS = 100 # Also written as K, set this value 0-100 for quicker training.
DIGITS = 10

# Initiating random values:
w_0 = np.random.randn(784, NEURONS) * np.sqrt(2.0 / 784)     # w_0 (784 x K)
b_0 = np.zeros((1, NEURONS))                                 # b_0 (1 x K

w_1 = np.random.randn(NEURONS, DIGITS) * np.sqrt(2.0 / 10)   # w_1 (K x 10)
b_1 = np.zeros((1, DIGITS))                                  # b_1 (1 x 10)

# Training through each image
for i, image in enumerate(range(len(train_images))):
    # 1st Layer:
    z_0 = np.dot(train_images[image], w_0) + b_0 # (1 x 784) @ (784 x K) + (1 x K)
    a_0 = relu(z_0) # (1 x K)

    # 2nd Layer:
    z_1 = np.dot(a_0, w_1) + b_1 # (1 x K) @ (K x 10) + (1 x 10)

    p = softmax(z_1) # (1 x 10)
    p = p.flatten() # (10)

    loss = -np.log(p[train_labels[image]]) # Lower loss when correct answer is more certain

    #  Running through back propagation:
    # Partial derivatives:

    delta = np.zeros(DIGITS)
    delta[int(train_labels[image])] = 1

    dL_dz1 = np.array(p - delta).reshape(1, DIGITS)    # [1 x 10]
    dz1_da0 = w_1                  # [K x 10]
    da0_dz0 = relu_derivative(z_0) # [1 x K]
    dz0_dw0 = np.array(train_images[image]).reshape(1, 784)  # [1 x 784]

    dL_da0 = np.dot(dL_dz1, dz1_da0.T) # [1 x 10] @ [10 x K] = [1 x K]
    dL_dz0 = dL_da0 * da0_dz0          # [1 x K] * [1 x K]  = [1 x K]

    dL_dw0 = np.dot(dz0_dw0.T, dL_dz0) # [784 x 1] @ [1 x K] = [784 x K]
    dL_db0 = dL_dz0                    # [1 x K]

    dL_dw1 = np.dot(a_0.T, dL_dz1)     # [K x 1] @ [1 x K]  = [K x K]
    dL_db1 = dL_dz1                    # [1 x K]

    w_0 = w_0 - learning_rate * dL_dw0 # w_0 (784 x K)
    b_0 = b_0 - learning_rate * dL_db0 # b_0 (1 x K)

    w_1 = w_1 - learning_rate * dL_dw1 # w_1 (K x K)
    b_1 = b_1 - learning_rate * dL_db1 # b_1 (1 x K)

    # Printing loss every 600 iterations
    if ( image % 600 == 0 ):
        print(f"{i / 60000:.0%}: Training [ Loss: {loss} ]")


for image in range(len(test_images)):
    # 1st Layer:
    z_0 = np.dot(test_images[image], w_0) + b_0 # (1 x 784) @ (784 x K) + (1 x K)
    a_0 = relu(z_0) # (1 x K)

    # 2nd Layer:
    z_1 = np.dot(a_0, w_1) + b_1 # (1 x K) @ (K x 10) + (1 x 10)

    p = softmax(z_1.reshape(1, -1)).flatten()
    p = np.clip(p, 1e-15, 1.0)

    loss = -np.log(p[test_labels[image]]) # Lower loss when correct answer is more certain

    if(np.argmax(p) == int(test_labels[image])):
        corrects += 1
    else:
        None
    # Printing loss every 600 iterations
    if ( image % 600 == 0 ):
        print(f"Testing [ Loss: {loss} ]")

print(f"Success percentage: {(corrects / 10000) * 100}%")

# Saving results for later use
np.savez('weights.npz', w_1=w_1, b_1=b_1, w_0=w_0, b_0=b_0)

