### Importing Libraries
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Flatten, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Nadam

### Preprocessing the dataset
train_datagen = ImageDataGenerator(
    rescale = 1./255,
    horizontal_flip = True,
    rotation_range=20,
    zoom_range=0.2
)

training_set = train_datagen.flow_from_directory(
    'Dataset/train_dataset',
    target_size = (224, 224),
    batch_size = 32,
    class_mode = 'binary'
)

test_datagen = ImageDataGenerator(rescale = 1./255)

test_set = test_datagen.flow_from_directory(
    'Dataset/test_dataset',
    target_size = (224, 224),
    batch_size = 32,
    class_mode = 'binary'
)

### Loading Pretrained MobileNetV2 (Transfer Learning)
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

### Freeze the base model layers
for layer in base_model.layers:
    layer.trainable = False

### Adding custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
output_layer = Dense(1, activation='sigmoid')(x)

### Final Model
model = Model(inputs=base_model.input, outputs=output_layer)

### Compiling the model
model.compile(
    optimizer=Nadam(),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

### Training
history = model.fit(
    training_set,
    epochs=20,
    validation_data=test_set
)

### Saving model
model.save('down_syndrome_mobilenetv2.h5')
