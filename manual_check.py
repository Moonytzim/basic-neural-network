import numpy as np
from PIL import Image
import os

data = np.load('weights.npz')

folder = r"/workspaces/102811221/project/images/set3"

# Loading trained matrices:
w_1 = data['w_1']
b_1 = data['b_1']
w_0 = data['w_0']
b_0 = data['b_0']

def relu(x):
    return np.maximum(0, x)

def softmax(inputs):
    # Unnormalized probabilities
    exp_values = np.exp(inputs - np.max(inputs, axis = 1, keepdims=True))
    # Normalize them for each sample
    probabilities = exp_values / np.sum(exp_values, axis = 1, keepdims=True)
    return probabilities

def load_image(filepath):
    img = Image.open(filepath).convert('L')
    img = img.resize((28, 28))
    image = np.array(img, dtype=np.uint8)

    return image.flatten().reshape(1, 784)

def load_all_images(folder='.'):
    """
    Loads 1.png through 9.png from the given folder.
    Returns:
        images: np.ndarray of shape (9, 784)
        labels: list of ints [1, 2, ..., 9]
    """
    images = []
    labels = []

    for digit in range(10):
        filepath = os.path.join(folder, f'{digit}.png')
        img_array = load_image(filepath)   # shape (1, 784)
        images.append(img_array)
        labels.append(digit)

    images = np.vstack(images)  # shape (9, 784)
    return images, labels


# Usage
images, labels = load_all_images(folder=folder)
"""
print(images.shape)   # (9, 784)
print(labels)         # [1, 2, 3, 4, 5, 6, 7, 8, 9]
"""

for i, image in enumerate(images):
    # 1st Layer:
    z_0 = np.dot(image, w_0) + b_0
    a_0 = relu(z_0)
    # 2nd Layer:
    z_1 = np.dot(a_0, w_1) + b_1

    p = softmax(z_1.reshape(1, -1)).flatten()
    p = np.clip(p, 1e-15, 1.0) # Making sure values of p in (1e-15, 1.0) // we need this for preventing devision by 0
    prediction = np.argmax(p)
    loss = -np.log(p[int(labels[i])])

    confidence = p[np.argmax(p)] # Probability of most certain answer
    true_prob = p[int(labels[i])] # Probability of correct answer

    print(f"Label: {labels[i]} | Predicted: {prediction} | Confidence: {confidence:.2%} | True class prob: {true_prob:.4f} | Loss: {loss:.4f}")

    """
    if(np.argmax(p) == int(label)):
        None
    else:
        None
    """
