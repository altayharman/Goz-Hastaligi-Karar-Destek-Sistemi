# -*- coding: utf-8 -*-
from flask import Flask, render_template, request
# ... geri kalan kodlar aynı kalacak
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
import cv2

app = Flask(__name__)

# Eğittiğimiz modeli yüklüyoruz
model = tf.keras.models.load_model('goz_modeli.h5')

# Sınıf isimleri (Klasör sırasıyla aynı olmalı)
class_names = [
    'Central_Serous', 'Diabetic_Retinopathy', 'Disc_Edema', 
    'Glaucoma', 'Healthy', 'Macular_Scar', 'Myopia', 
    'Pterygium', 'Retinal_Detachment', 'Retinitis_Pigmentosa'
]

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['file']
        if file:
            img_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            img_resized = cv2.resize(img, (224, 224))
            img_array = np.expand_dims(img_resized / 255.0, axis=0)

            predictions = model.predict(img_array)
            result = class_names[np.argmax(predictions)]
            return render_template('index.html', result=result)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)