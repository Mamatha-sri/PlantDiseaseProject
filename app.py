from flask import Flask, render_template, request
import numpy as np
import cv2
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("plant_model.h5")

classes = [
"Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
"Blueberry___healthy",
"Cherry___Powdery_mildew","Cherry___healthy",
"Corn___Cercospora_leaf_spot","Corn___Common_rust","Corn___Northern_Leaf_Blight","Corn___healthy",
"Grape___Black_rot","Grape___Esca","Grape___Leaf_blight","Grape___healthy",
"Orange___Haunglongbing",
"Peach___Bacterial_spot","Peach___healthy",
"Pepper_bell___Bacterial_spot","Pepper_bell___healthy",
"Potato___Early_blight","Potato___Late_blight","Potato___healthy",
"Raspberry___healthy",
"Soybean___healthy",
"Squash___Powdery_mildew",
"Strawberry___Leaf_scorch","Strawberry___healthy",
"Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight",
"Tomato___Leaf_Mold","Tomato___Septoria_leaf_spot","Tomato___Spider_mites",
"Tomato___Target_Spot","Tomato___Yellow_Leaf_Curl_Virus",
"Tomato___Mosaic_virus","Tomato___healthy"
]
@app.route('/',methods=['GET','POST'])

def home():

    disease=None
    confidence=None

    if request.method=='POST':

        file=request.files['image']
        file.save("test.jpg")

        img=cv2.imread("test.jpg")
        img=cv2.resize(img,(128,128))
        img=img/255
        img=np.reshape(img,(1,128,128,3))

        pred=model.predict(img)

        index=np.argmax(pred)

        disease=classes[index]
        confidence=round(float(np.max(pred))*100,2)

    return render_template("index.html",disease=disease,confidence=confidence)

app.run(debug=True)