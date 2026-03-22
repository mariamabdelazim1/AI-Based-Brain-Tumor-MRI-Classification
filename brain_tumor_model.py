# brain_tumor_model.py

import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from pathlib import Path


class BrainTumorModel:
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        if not self.base_path.exists():
            raise FileNotFoundError(f"Dataset folder not found: {self.base_path}")

        # Filter only relevant classes (avoid __pycache__ etc.)
        allowed_classes = {"glioma", "healthy", "meningioma", "pituitary"}
        self.classes = sorted([d.name for d in self.base_path.iterdir() if d.is_dir() and d.name in allowed_classes])
        self.num_classes = len(self.classes)
        if self.num_classes == 0:
            raise ValueError("No valid class folders found in dataset path.")

        # Settings
        self.IMG_SIZE = (128, 128)
        self.BATCH_SIZE = 8
        self.SEED = 42
        self.AUTOTUNE = tf.data.AUTOTUNE

        # These will be initialized later
        self.train_ds_cnn = None
        self.val_ds_cnn = None
        self.train_ds_tl = None
        self.val_ds_tl = None

        self.class_weight = None
        self.cnn_model = None
        self.tl_model = None

    def show_samples(self, folder, n=2):
        imgs = list(folder.glob("*.*"))
        for img_path in random.sample(imgs, min(n, len(imgs))):
            img = Image.open(img_path).convert("RGB")
            plt.imshow(img)
            plt.title(folder.name)
            plt.axis("off")
            plt.show()

    def prepare_datasets(self):
        print("Dataset found at:", self.base_path.resolve())
        print("Classes:", self.classes)

        for c in self.classes:
            count = len(list((self.base_path / c).glob("*.*")))
            print(f"{c}: {count} images")

        print("\nSample images:")
        for c in self.classes:
            self.show_samples(self.base_path / c)

        # Load datasets
        train_ds = tf.keras.preprocessing.image_dataset_from_directory(
            self.base_path,
            validation_split=0.2,
            subset="training",
            seed=self.SEED,
            image_size=self.IMG_SIZE,
            batch_size=self.BATCH_SIZE,
        )
        val_ds = tf.keras.preprocessing.image_dataset_from_directory(
            self.base_path,
            validation_split=0.2,
            subset="validation",
            seed=self.SEED,
            image_size=self.IMG_SIZE,
            batch_size=self.BATCH_SIZE,
        )

        # Preprocessing pipelines
        normalization = layers.Rescaling(1. / 255)

        augmentation = keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.08),
            layers.RandomContrast(0.08),
        ])

        def preprocess_cnn(ds, augment=False):
            ds = ds.map(lambda x, y: (normalization(x), y),
                        num_parallel_calls=self.AUTOTUNE)
            if augment:
                ds = ds.map(lambda x, y: (augmentation(x, training=True), y),
                            num_parallel_calls=self.AUTOTUNE)
            return ds.prefetch(self.AUTOTUNE)

        self.train_ds_cnn = preprocess_cnn(train_ds, augment=True)
        self.val_ds_cnn = preprocess_cnn(val_ds)

        mobilenet_preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

        def preprocess_tl(ds):
            ds = ds.map(lambda x, y: (mobilenet_preprocess(x), y),
                        num_parallel_calls=self.AUTOTUNE)
            return ds.prefetch(self.AUTOTUNE)

        self.train_ds_tl = preprocess_tl(train_ds)
        self.val_ds_tl = preprocess_tl(val_ds)

        # Compute class weights
        self.class_weight = self.get_class_weights(train_ds)

        return self.classes

    def get_class_weights(self, ds):
        counts = np.zeros(self.num_classes)
        for _, labels in ds.unbatch():
            counts[labels.numpy()] += 1
        total = counts.sum()
        weights = {i: total / (self.num_classes * counts[i]) for i in range(self.num_classes)}
        print("Class weights:", weights)
        return weights

    def build_cnn(self):
        inputs = keras.Input(shape=self.IMG_SIZE + (3,))
        x = layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(64, activation="relu")(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)
        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        self.cnn_model = model
        return model

    def train_cnn(self, epochs, callbacks=None):
        if self.cnn_model is None:
            self.build_cnn()
        history = self.cnn_model.fit(
            self.train_ds_cnn,
            validation_data=self.val_ds_cnn,
            epochs=epochs,
            class_weight=self.class_weight,
            callbacks=callbacks
        )
        return history

    def build_transfer_learning(self):
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=self.IMG_SIZE + (3,),
            include_top=False,
            weights="imagenet"
        )
        base_model.trainable = False

        inputs = keras.Input(shape=self.IMG_SIZE + (3,))
        x = base_model(inputs, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dense(128, activation="relu")(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(self.num_classes, activation="softmax")(x)

        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        self.tl_model = model
        return model

    def train_transfer_learning(self, epochs, callbacks=None):
        if self.tl_model is None:
            self.build_transfer_learning()
        history = self.tl_model.fit(
            self.train_ds_tl,
            validation_data=self.val_ds_tl,
            epochs=epochs,
            class_weight=self.class_weight,
            callbacks=callbacks
        )
        return history

    def evaluate_model(self, model):
        y_true, y_pred = [], []
        val_ds = self.val_ds_cnn if model == self.cnn_model else self.val_ds_tl
        for x, y in val_ds:
            preds = np.argmax(model.predict(x, verbose=0), axis=1)
            y_true.extend(y.numpy())
            y_pred.extend(preds)

        report = classification_report(y_true, y_pred, target_names=self.classes)
        print(report)

        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d",
                    xticklabels=self.classes,
                    yticklabels=self.classes,
                    cmap="Blues")
        plt.title("Confusion Matrix")
        plt.show()

        return report, cm
