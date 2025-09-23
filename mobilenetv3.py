# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %%
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import pickle
from itertools import cycle

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc
)

from imblearn.over_sampling import RandomOverSampler

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# =====================
# Load & Preprocess Data
# =====================
base_dir = "Segmented"
IMAGE_SIZE = (240, 240)
X, y = [], []

valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}

for root, dirs, files in os.walk(base_dir):
    dirs[:] = [d for d in dirs if '.ipynb_checkpoints' not in d]
    for file in files:
        if os.path.splitext(file)[1].lower() in valid_extensions:
            path = os.path.join(root, file)
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB").resize(IMAGE_SIZE)
                    X.append(np.array(img))
                    y.append(os.path.basename(root))
            except:
                continue

X = np.array(X, dtype='float32') / 255.0
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_cat = to_categorical(y_encoded)

class_names = le.classes_
num_classes = len(class_names)

# Save label encoder
with open("label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

# =====================
# Train-Test Split
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

y_test_cat = to_categorical(y_test)

# =====================
# Oversample Training Data
# =====================
ros = RandomOverSampler(
    sampling_strategy={label: max(300, sum(y_train == label)) for label in np.unique(y_train)},
    random_state=42)

X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_ros_flat, y_ros = ros.fit_resample(X_train_flat, y_train)
X_ros = X_ros_flat.reshape(-1, 240, 240, 3)
y_ros_cat = to_categorical(y_ros)

# =====================
# Validation Split
# =====================
X_train_ros, X_val_ros, y_train_ros, y_val_ros = train_test_split(
    X_ros, y_ros_cat, test_size=0.1, stratify=y_ros, random_state=42)

# =====================
# Build MobileNetV3 Model
# =====================
def build_mobilenetv3_model():
    base = MobileNetV3Large(
        input_tensor=Input(shape=(240, 240, 3)),
        include_top=False,
        weights='imagenet',
        include_preprocessing=False
    )
    
    for layer in base.layers:
        layer.trainable = True

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=output)
    return model

model = build_mobilenetv3_model()
model.compile(optimizer=Adam(learning_rate=1e-5),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# =====================
# Fine-Tune Training
# =====================
early_stop = EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True)

history = model.fit(
    X_train_ros, y_train_ros,
    validation_data=(X_val_ros, y_val_ros),
    epochs=50,
    batch_size=16,
    callbacks=[early_stop],
    verbose=1
)

model.save("mobilenetv3_finetuned.h5")

# =====================
# Plot Accuracy & Loss
# =====================
def plot_training_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc)+1)

    plt.figure(figsize=(14,5))
    plt.subplot(1,2,1)
    plt.plot(epochs, acc, 'bo-', label='Train Accuracy')
    plt.plot(epochs, val_acc, 'ro-', label='Val Accuracy')
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs'); plt.ylabel('Accuracy'); plt.legend(); plt.grid(True)

    plt.subplot(1,2,2)
    plt.plot(epochs, loss, 'bo-', label='Train Loss')
    plt.plot(epochs, val_loss, 'ro-', label='Val Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epochs'); plt.ylabel('Loss'); plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.show()

plot_training_history(history)

# =====================
# Evaluation
# =====================
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Accuracy & Classification
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"✅ Test Accuracy: {acc:.4f}")
print(f"🎯 Precision    : {prec:.4f}")
print(f"🔁 Recall       : {rec:.4f}")
print(f"🏅 F1 Score     : {f1:.4f}")
print("\n📋 Classification Report:\n")
print(classification_report(y_test, y_pred, target_names=class_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(xticks_rotation=90, cmap="Blues")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()

# =====================
# ROC & AUC
# =====================
fpr = dict()
tpr = dict()
roc_auc = dict()

for i in range(num_classes):
    fpr[i], tpr[i], _ = roc_curve(y_test_cat[:, i], y_pred_probs[:, i])
    roc_auc[i] = auc(fpr[i], tpr[i])

plt.figure(figsize=(10,8))
colors = cycle(['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan'])
for i, color in zip(range(num_classes), colors):
    plt.plot(fpr[i], tpr[i], color=color, lw=2,
             label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')

plt.plot([0, 1], [0, 1], 'k--', lw=1)
plt.xlim([0.0, 1.05])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves (Multiclass)')
plt.legend(loc='lower right')
plt.grid()
plt.show()


# %%
# 1. Rebuild the exact same model architecture
model = build_mobilenetv3_model()

# 2. Load the weights only (not the full model)
model.load_weights("mobilenetv3_finetuned.h5")




# %%
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.optimizers import Adam

# Build the model architecture again
def build_mobilenetv3_model():
    base = MobileNetV3Large(
        input_tensor=Input(shape=(240, 240, 3)),
        include_top=False,
        weights='imagenet',
        include_preprocessing=False
    )

    for layer in base.layers:
        layer.trainable = True

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(len(class_names), activation='softmax')(x)

    model = Model(inputs=base.input, outputs=output)
    return model

# Rebuild and load weights
model = build_mobilenetv3_model()
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
model.load_weights("mobilenetv3_finetuned.h5")


# %%
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)


# %%
# Run prediction
y_pred_probs = model.predict(X_test)

# Convert to predicted class labels
y_pred = np.argmax(y_pred_probs, axis=1)

# Print shape or values to confirm
print("Predicted probabilities shape:", y_pred_probs.shape)
print("Predicted class labels:", y_pred[:10])  # Print first 10 predictions


# %%
from sklearn.metrics import accuracy_score

test_acc = accuracy_score(y_test, y_pred)
print(f"✅ Test Accuracy: {test_acc * 100:.2f}%")


# %%

import numpy as np
import matplotlib.pyplot as plt
import random
import pickle
from tensorflow.keras.models import Model
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.layers import Input, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.optimizers import Adam
from PIL import Image
import os

# ---------------------
# Constants
# ---------------------
IMAGE_SIZE = (240, 240)
base_dir = "Segmented"
valid_extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}

# ---------------------
# Load Images and Labels
# ---------------------
X, y = [], []

for root, dirs, files in os.walk(base_dir):
    dirs[:] = [d for d in dirs if '.ipynb_checkpoints' not in d]
    for file in files:
        if os.path.splitext(file)[1].lower() in valid_extensions:
            path = os.path.join(root, file)
            try:
                with Image.open(path) as img:
                    img = img.convert("RGB").resize(IMAGE_SIZE)
                    X.append(np.array(img))
                    y.append(os.path.basename(root))
            except:
                continue

X = np.array(X, dtype='float32') / 255.0

# ---------------------
# Load Label Encoder
# ---------------------
with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

y_encoded = le.transform(y)
y_cat = to_categorical(y_encoded)
class_names = le.classes_

# ---------------------
# Train-Test Split
# ---------------------
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42)

# ---------------------
# Rebuild Model and Load Weights
# ---------------------
def build_mobilenetv3_model(num_classes):
    base = MobileNetV3Large(
        input_tensor=Input(shape=(240, 240, 3)),
        include_top=False,
        weights='imagenet',
        include_preprocessing=False
    )
    for layer in base.layers:
        layer.trainable = True

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.3)(x)
    output = Dense(num_classes, activation='softmax')(x)

    model = Model(inputs=base.input, outputs=output)
    return model

model = build_mobilenetv3_model(len(class_names))
model.compile(optimizer=Adam(learning_rate=1e-5), loss='categorical_crossentropy', metrics=['accuracy'])

# ✅ Load weights only — NOT the full .h5 model
model.load_weights("mobilenetv3_finetuned.h5")

# ---------------------
# Predict on Test Set
# ---------------------
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# ---------------------
# Visualize Predictions
# ---------------------
def show_predictions(X_test, y_test, y_pred, class_names, num_samples=10):
    indices = random.sample(range(len(X_test)), num_samples)

    plt.figure(figsize=(15, 5))
    for i, idx in enumerate(indices):
        img = X_test[idx]
        true_label = class_names[y_test[idx]]
        pred_label = class_names[y_pred[idx]]

        plt.subplot(2, num_samples // 2, i + 1)
        plt.imshow(img)
        plt.axis('off')
        color = 'green' if true_label == pred_label else 'red'
        plt.title(f'True: {true_label}\nPred: {pred_label}', color=color)

    plt.tight_layout()
    plt.show()

show_predictions(X_test, y_test, y_pred, class_names, num_samples=10)



# %%
