import tensorflow as tf
from tensorflow.keras import layers, models

# Veri yolu (C altındaki klasör isminle aynı olmalı)
data_dir = r"C:\goz_verisi"

# Eğitim verilerini yükle
train_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# Doğrulama verilerini yükle
val_ds = tf.keras.utils.image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# Basit CNN Modeli
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(224, 224, 3)),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# Eğitimi Başlat
model.fit(train_ds, validation_data=val_ds, epochs=10)
model.save('goz_modeli.h5')
print("Model başarıyla kaydedildi!")