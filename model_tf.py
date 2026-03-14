import tensorflow as tf
import numpy as np

model = tf.keras.applications.MobileNetV2(weights="imagenet")

def predict_tf(img):

    img = img.resize((224,224))
    img = np.array(img)/255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)

    return str(np.argmax(preds))