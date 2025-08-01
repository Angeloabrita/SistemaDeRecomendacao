import os
import tensorflow as tf
from tensorflow.keras.applications import ResNet50 # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense # type: ignore
from tensorflow.keras.models import Model # type: ignore

# Configuracoes
DATASET_PATH = 'dataset/' #Defina o caminho para o diretório onde estão armazenados os dados do dataset.
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_CLASSES = 4
MODEL_SAVE_PATH = 'model/resnet50_model.h5' #Especifique o caminho onde o modelo treinado será salvo.
os.makedirs('model/', exist_ok=True)

# Função que lê as coordenadas dos bounding boxes a partir dos arquivos de rótulos.
def read_bounding_boxes(label_dir):
    bounding_boxes = {}
    for class_dir in os.listdir(label_dir):
        class_path = os.path.join(label_dir, class_dir, 'Label')
        if os.path.isdir(class_path):
            for label_file in os.listdir(class_path):
                file_path = os.path.join(class_path, label_file)
                with open(file_path, 'r') as f:
                    boxes = []
                    for line in f:
                        parts = line.strip().split()
                        # Verifica se há pelo menos 5 elementos (nome da classe + 4 coordenadas)
                        if len(parts) >= 5:
                            # Ignora o nome da classe e converte as coordenadas em inteiros
                            coordinates = list(map(float, parts[1:]))
                            boxes.append(coordinates)
                    bounding_boxes[label_file] = boxes
    return bounding_boxes

#Função que prepara as imagens para o treinamento ou validação, aplicando pré-processamento necessário.
def preprocess_images(image_dir, image_size, bounding_boxes):
    datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    generator = datagen.flow_from_directory(
        image_dir,
        target_size=image_size,
        batch_size=BATCH_SIZE,
        class_mode='categorical'
    )
    return generator, bounding_boxes
  
#Função principal para construir e treinar o modelo ResNet50 com os dados fornecidos.
def build_and_train_model(train_gen, val_gen, save_path):
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    predictions = Dense(NUM_CLASSES, activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=10,
        steps_per_epoch=train_gen.samples // BATCH_SIZE,
        validation_steps=val_gen.samples // BATCH_SIZE
    )
    
    model.save(save_path)
    return model

if __name__ == '__main__':
    label_dir = DATASET_PATH
    bounding_boxes = read_bounding_boxes(label_dir)
    train_generator, bounding_boxes = preprocess_images(DATASET_PATH + 'train/', IMAGE_SIZE, bounding_boxes)
    val_generator, _ = preprocess_images(DATASET_PATH + 'val/', IMAGE_SIZE, bounding_boxes)

    # Treinamento do Modelo
    build_and_train_model(train_generator, val_generator, MODEL_SAVE_PATH)