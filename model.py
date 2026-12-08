"""Shared CNN with age-regression and gender-classification outputs."""
from tensorflow import keras
from tensorflow.keras import layers

def build_model(input_shape=(64, 64, 3)):
    inputs = keras.Input(shape=input_shape, name="face_image")
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    age_output = layers.Dense(1, activation="linear", name="age")(x)
    gender_output = layers.Dense(1, activation="sigmoid", name="gender")(x)
    model = keras.Model(inputs, {"age": age_output, "gender": gender_output},
                        name="age_gender_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={"age": "mean_squared_error", "gender": "binary_crossentropy"},
        loss_weights={"age": 1.0, "gender": 1.0},
        metrics={"age": [keras.metrics.MeanAbsoluteError(name="mae")],
                 "gender": [keras.metrics.BinaryAccuracy(name="accuracy")]},
    )
    return model
