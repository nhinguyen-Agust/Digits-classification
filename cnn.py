import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np
import cv2

# =========================
# 1. Load dataset MNIST
# =========================
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Chuẩn hóa
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = np.expand_dims(x_train, -1)
x_test = np.expand_dims(x_test, -1)

# =========================
# 2. Build CNN model
# =========================
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input

model = Sequential([
    Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# =========================
# 3. Train model
# =========================
model.fit(x_train, y_train, epochs=20, batch_size=64, validation_split=0.1,
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

# Evaluate test set
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("Test accuracy:", test_acc)

# =========================
# 4. Predict với mẫu từ MNIST
# =========================
# Chọn một mẫu ngẫu nhiên từ tập test để dự đoán
sample_idx = np.random.randint(0, len(x_test))  # Chọn ngẫu nhiên một mẫu
sample_image = x_test[sample_idx]
sample_label = y_test[sample_idx]

# Chuẩn bị ảnh cho dự đoán
img_input = sample_image.reshape(1, 28, 28, 1)

# Hiển thị ảnh mẫu
plt.imshow(sample_image.squeeze(), cmap='gray')
plt.title(f"Mẫu từ MNIST (Số thật: {sample_label})")
plt.show()

# Predict
pred = model.predict(img_input)
predicted_digit = np.argmax(pred)
print("Dự đoán số:", predicted_digit)
print("Xác suất chi tiết:", np.round(pred, 3))