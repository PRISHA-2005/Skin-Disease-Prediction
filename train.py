

import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
data_dir = "dataset"
img_size = 224
data = []
labels = []

dataset_path = "dataset"

for folder in os.listdir(dataset_path):
    path = os.path.join(dataset_path, folder)
    
    if not os.path.isdir(path):
        continue
    print("Loading folder:", folder)

    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        
        image = cv2.imread(img_path)
        image = cv2.resize(image,(224,224))
        
        data.append(image)
        labels.append(folder)
data = np.array(data)
labels = np.array(labels)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
labels = le.fit_transform(labels)
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(
data,labels,test_size=0.2)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D,MaxPooling2D,Flatten,Dense

model = Sequential()

model.add(Conv2D(32,(3,3),activation='relu',input_shape=(224,224,3)))
model.add(MaxPooling2D())

model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D())

model.add(Flatten())

model.add(Dense(128,activation='relu'))
model.add(Dense(7,activation='softmax'))
model.compile(
optimizer='adam',
loss='sparse_categorical_crossentropy',
metrics=['accuracy'])
model.fit(
X_train,y_train,
epochs=10,
validation_data=(X_test,y_test)
)
model.save("model/skin_model.h5")
model.evaluate(X_test,y_test)