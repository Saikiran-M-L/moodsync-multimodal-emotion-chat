import numpy as np
import argparse
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "test"
MODEL_PATH = BASE_DIR / "model.weights.h5"
PLOT_PATH = BASE_DIR / "plot.png"
CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"

# command line argument
ap = argparse.ArgumentParser()
ap.add_argument("--mode",help="train/display")
mode = ap.parse_args().mode

# plots accuracy and loss curves
def plot_model_history(model_history):
    """
    Plot Accuracy and Loss curves given the model_history
    """
    fig, axs = plt.subplots(1,2,figsize=(15,5))
    # summarize history for accuracy
    axs[0].plot(range(1,len(model_history.history['accuracy'])+1),model_history.history['accuracy'])
    axs[0].plot(range(1,len(model_history.history['val_accuracy'])+1),model_history.history['val_accuracy'])
    axs[0].set_title('Model Accuracy')
    axs[0].set_ylabel('Accuracy')
    axs[0].set_xlabel('Epoch')
    axs[0].set_xticks(np.arange(1, len(model_history.history['accuracy']) + 1))
    axs[0].legend(['train', 'val'], loc='best')
    # summarize history for loss
    axs[1].plot(range(1,len(model_history.history['loss'])+1),model_history.history['loss'])
    axs[1].plot(range(1,len(model_history.history['val_loss'])+1),model_history.history['val_loss'])
    axs[1].set_title('Model Loss')
    axs[1].set_ylabel('Loss')
    axs[1].set_xlabel('Epoch')
    axs[1].set_xticks(np.arange(1, len(model_history.history['loss']) + 1))
    axs[1].legend(['train', 'val'], loc='best')
    fig.savefig(PLOT_PATH)
    plt.show()

# Class order matches ImageDataGenerator.flow_from_directory (subfolders sorted alphabetically):
# angry, disgusted, fearful, happy, neutral, sad, surprised
EMOTION_LABELS = ["Angry", "Disgusted", "Fearful", "Happy", "Neutral", "Sad", "Surprised"]


def draw_emotion_probability_bars(frame, probs, top_left, panel_width=260):
    """Draw horizontal bars for all softmax probabilities (BGR frame)."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    x0, y0 = int(top_left[0]), int(top_left[1])
    row_h = 26
    margin = 8
    label_w = 95
    bar_x0 = x0 + margin + label_w
    bar_max_w = panel_width - margin * 2 - label_w - 44
    n = len(EMOTION_LABELS)
    panel_h = n * row_h + margin * 2

    cv2.rectangle(frame, (x0, y0), (x0 + panel_width, y0 + panel_h), (32, 32, 32), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + panel_width, y0 + panel_h), (180, 180, 180), 1)

    max_idx = int(np.argmax(probs))
    for i in range(n):
        py = y0 + margin + i * row_h
        active = i == max_idx
        color = (0, 220, 255) if active else (140, 140, 140)
        cv2.putText(
            frame,
            EMOTION_LABELS[i],
            (x0 + margin, py + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
        bw = int(bar_max_w * float(np.clip(probs[i], 0.0, 1.0)))
        cv2.rectangle(frame, (bar_x0, py + 8), (bar_x0 + bw, py + 22), color, -1)
        pct_text = f"{100.0 * probs[i]:.0f}%"
        cv2.putText(
            frame,
            pct_text,
            (bar_x0 + bar_max_w + 4, py + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )


# Define data generators
train_dir = TRAIN_DIR
val_dir = VAL_DIR

num_train = 28709
num_val = 7178
batch_size = 64
num_epoch = 50

train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(48,48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode='categorical')

validation_generator = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=(48,48),
        batch_size=batch_size,
        color_mode="grayscale",
        class_mode='categorical')

# Create the model
model = Sequential()

model.add(Input(shape=(48, 48, 1)))
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu'))
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(128, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

model.add(Flatten())
model.add(Dense(1024, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(7, activation='softmax'))

# If you want to train the same model or try other models, go for this
if mode == "train":
    model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.0001), metrics=['accuracy'])
    model_info = model.fit(
            train_generator,
            steps_per_epoch=num_train // batch_size,
            epochs=num_epoch,
            validation_data=validation_generator,
            validation_steps=num_val // batch_size)
    plot_model_history(model_info)
    model.save_weights(MODEL_PATH)

# emotions will be displayed on your face from the webcam feed
elif mode == "display":
    model.load_weights(MODEL_PATH)

    # prevents openCL usage and unnecessary logging messages
    cv2.ocl.setUseOpenCL(False)

    emotion_dict = {i: EMOTION_LABELS[i] for i in range(len(EMOTION_LABELS))}

    cap = cv2.VideoCapture(0)
    facecasc = cv2.CascadeClassifier(str(CASCADE_PATH))
    panel_w = 260

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = facecasc.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
        fw = frame.shape[1]

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y - 50), (x + w, y + h + 10), (255, 0, 0), 2)
            roi_gray = gray[y:y + h, x:x + w]
            cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0)
            prediction = model.predict(cropped_img, verbose=0)
            probs = prediction[0]
            maxindex = int(np.argmax(probs))
            conf_pct = 100.0 * float(probs[maxindex])
            headline = f"{emotion_dict[maxindex]} — {conf_pct:.0f}% confidence"
            cv2.putText(
                frame,
                headline,
                (x + 10, max(y - 62, 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            px = x + w + 12
            py = y
            if px + panel_w > fw:
                px = max(x - panel_w - 12, 0)
            # draw_emotion_probability_bars(frame, probs, (px, py), panel_width=panel_w)

        cv2.imshow('Video', cv2.resize(frame,(1600,960),interpolation = cv2.INTER_CUBIC))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()