# import tensorflow as tf
# from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input

# # 1. Prepare Data (Pointed to your folder names)
# train_datagen = ImageDataGenerator(
#     rescale=1./255,
#     rotation_range=40,      # Tilts the note
#     width_shift_range=0.2,  # Moves it left/right
#     height_shift_range=0.2, # Moves it up/down
#     shear_range=0.2,
#     zoom_range=0.3,         # Simulates different distances
#     horizontal_flip=True,
#     fill_mode='nearest'
# )
# test_datagen = ImageDataGenerator(rescale=1./255)

# # Note: 'Train' and 'Test' are capitalized exactly like your folders
# training_set = train_datagen.flow_from_directory('Train', target_size=(128, 128), batch_size=32, class_mode='categorical')
# test_set = test_datagen.flow_from_directory('Test', target_size=(128, 128), batch_size=32, class_mode='categorical')

# # 2. Build the CNN Model
# model = Sequential([
#     # Use Input layer first to avoid the warning and set the 128x128 size
#     Input(shape=(128, 128, 3)), 
    
#     Conv2D(32, (3, 3), activation='relu'),
#     MaxPooling2D(2, 2),
    
#     Conv2D(64, (3, 3), activation='relu'),
#     MaxPooling2D(2, 2),
    
#     Conv2D(128, (3, 3), activation='relu'), # The new deeper layer
#     MaxPooling2D(2, 2),
    
#     Flatten(), # This now automatically handles the 128x128 data
    
#     Dense(128, activation='relu'),
#     Dense(7, activation='softmax')
# ])

# model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# # Now run the fit again
# model.fit(training_set, epochs=100, validation_data=test_set)
# model.save('currency_model.h5')
# print("Success: Model saved as currency_model.h5")

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ... (Keep your train_datagen and test_datagen exactly as they are)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,      # Tilts the note
    width_shift_range=0.2,  # Moves it left/right
    height_shift_range=0.2, # Moves it up/down
    shear_range=0.2,
    zoom_range=0.3,         # Simulates different distances
    horizontal_flip=True,
    fill_mode='nearest'
)
test_datagen = ImageDataGenerator(rescale=1./255)

# Note: 'Train' and 'Test' are capitalized exactly like your folders
training_set = train_datagen.flow_from_directory('Train', target_size=(128, 128), batch_size=32, class_mode='categorical')
test_set = test_datagen.flow_from_directory('Test', target_size=(128, 128), batch_size=32, class_mode='categorical')

# 1. Load Pre-trained MobileNetV2
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(128, 128, 3))
base_model.trainable = False  # Freeze the expert "brain"

# 2. Add your custom "Currency" layers on top
model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(256, activation='relu'),
    Dropout(0.5), # Prevents the model from being too "cocky" and memorizing
    Dense(7, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. Smart Callbacks
# Stops training if validation accuracy doesn't improve for 10 epochs
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Lowers the learning rate if the model gets stuck
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=0.00001)

# 4. Train
model.fit(
    training_set, 
    epochs=100, 
    validation_data=test_set, 
    callbacks=[early_stop, reduce_lr]
)

model.save('currency_model.h5')
print("High Accuracy Model saved!")