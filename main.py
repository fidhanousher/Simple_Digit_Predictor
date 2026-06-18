import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Flatten, Dense
import matplotlib.pyplot as plt


# -------------------------------
# Load handwritten digit dataset
# -------------------------------

(x_train, y_train), (test_images, test_labels) = (
    tf.keras.datasets.mnist.load_data()
)



# -------------------------------
# Scale pixel values
# -------------------------------

x_train = x_train / 255.0
test_images = test_images / 255.0




# -------------------------------
# Create neural network model
# -------------------------------

digit_model = Sequential([

    Flatten(input_shape=(28, 28)),

    Dense(
        128,
        activation="relu"
    ),

    Dense(
        10,
        activation="softmax"
    )

])




# -------------------------------
# Configure training process
# -------------------------------

digit_model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)




# -------------------------------
# Train the model
# -------------------------------

history = digit_model.fit(

    x_train,

    y_train,

    epochs=5

)




# -------------------------------
# Check model performance
# -------------------------------

loss, accuracy = digit_model.evaluate(
    test_images,
    test_labels
)


print(
    f"Model accuracy on test data: {accuracy:.4f}"
)




# -------------------------------
# Predict digit
# -------------------------------

result = digit_model.predict(test_images)



sample = 0

predicted_digit = result[sample].argmax()



# -------------------------------
# Show result
# -------------------------------

plt.figure(figsize=(4,4))

plt.imshow(
    test_images[sample],
    cmap="gray"
)

plt.title(
    f"AI Prediction: {predicted_digit}"
)

plt.axis("off")

plt.show()