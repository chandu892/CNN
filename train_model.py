import os
import pickle
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# -----------------------------------
# CONFIGURATION
# -----------------------------------

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

TRAIN_DIR = "data/train"

# -----------------------------------
# LOAD DATASET
# -----------------------------------

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    color_mode="rgb"
)

# -----------------------------------
# SAVE CLASS NAMES
# -----------------------------------

print("Classes Found:")

print(train_ds.class_names)

os.makedirs(
    "models",
    exist_ok=True
)

pickle.dump(
    train_ds.class_names,
    open(
        "models/class_names.pkl",
        "wb"
    )
)

# -----------------------------------
# PERFORMANCE
# -----------------------------------

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)

# -----------------------------------
# DATA AUGMENTATION
# -----------------------------------

data_augmentation = keras.Sequential([

    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        0.1
    ),

    layers.RandomZoom(
        0.1
    )
])

# -----------------------------------
# CNN MODEL
# -----------------------------------

model = keras.Sequential([

    keras.Input(
        shape=(128,128,3)
    ),

    data_augmentation,

    layers.Rescaling(
        1./255
    ),

    layers.Conv2D(
        32,
        3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.Conv2D(
        64,
        3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.Conv2D(
        128,
        3,
        activation="relu"
    ),

    layers.MaxPooling2D(),

    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(
        0.5
    ),

    layers.Dense(
        1,
        activation="sigmoid"
    )
])

# -----------------------------------
# COMPILE
# -----------------------------------

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=["accuracy"]
)

# -----------------------------------
# CALLBACKS
# -----------------------------------

early_stop = keras.callbacks.EarlyStopping(

    monitor="val_accuracy",

    patience=3,

    restore_best_weights=True
)

# -----------------------------------
# TRAIN
# -----------------------------------

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=[early_stop],

    verbose=1
)

# -----------------------------------
# SAVE MODEL
# -----------------------------------

model.save(
    "models/cnn_pet_classifier.h5"
)

print(
    "\nModel Saved Successfully!"
)

# -----------------------------------
# FINAL ACCURACY
# -----------------------------------

loss, accuracy = model.evaluate(
    val_ds
)

print(
    f"\nValidation Accuracy: {accuracy:.4f}"
)

print(
    "\nClass Mapping:"
)

for index, name in enumerate(
    train_ds.class_names
):

    print(
        f"{index} -> {name}"
    )