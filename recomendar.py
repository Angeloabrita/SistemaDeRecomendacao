import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model # type: ignore
from tensorflow.keras.applications.resnet50 import preprocess_input # type: ignore
import matplotlib.pyplot as plt
import heapq  # Para obter os 'top_n' itens mais próximos de forma eficiente

# Configuracoes
DATASET_PATH = 'dataset/'
IMAGE_SIZE = (224, 224)
MODEL_SAVE_PATH = 'model/resnet50_model.h5'
QUERY_IMAGES = {
    'relógio': 'C:/DIO/sistema_recomendacao/recomendacao/relogio.jpg',
    'camiseta': 'C:/DIO/sistema_recomendacao/recomendacao/camiseta.jpg',
    'bicicleta': 'C:/DIO/sistema_recomendacao/recomendacao/bicicleta.jpg',
    'televisão': 'C:/DIO/sistema_recomendacao/recomendacao/televisao.jpg'
}


# Configurar a GPU para ser usada
def configure_gpu():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Limitar a memória usada pela GPU (opcional)
            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=8192)])  # 8GB de memória
        except RuntimeError as e:
            print(e)

# Carrega o modelo previamente treinado a partir do caminho especificado.
def load_model(save_path):
    return tf.keras.models.load_model(save_path)

def generate_embeddings(model, image):  # Gera embeddings de características para uma imagem usando o modelo fornecido.
    feature_extractor = Model(inputs=model.input, outputs=model.layers[-2].output)
    image = cv2.resize(image, IMAGE_SIZE)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    
    # Calcular o embedding utilizando a GPU se disponível
    with tf.device('/GPU:0'):  # Usando a primeira GPU (se disponível)
        return feature_extractor.predict(image)[0]

# Recomenda itens similares à imagem de consulta, calculando a distância entre embeddings.
def recommend_similar_items(model, query_image, dataset_path, top_n=10):
    query_embedding = generate_embeddings(model, query_image)
    similarities = []

    for class_dir in os.listdir(dataset_path):
        class_path = os.path.join(dataset_path, class_dir)
        for img_file in os.listdir(class_path):
            if img_file.endswith('.jpg') or img_file.endswith('.png'):
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path)
                if img is None:  # Verifica se a imagem foi carregada corretamente
                    print(f"Erro ao carregar a imagem: {img_path}")
                    continue  # Pula para a próxima imagem
                img_embedding = generate_embeddings(model, img)
                similarity = np.linalg.norm(query_embedding - img_embedding)

                # Inserir de forma ordenada na lista de similaridades
                if len(similarities) < top_n:
                    heapq.heappush(similarities, (-similarity, img_path))  # Armazena a similaridade negativa para garantir que a heap seja ordenada de forma decrescente
                else:
                    heapq.heappushpop(similarities, (-similarity, img_path))

    # Ordenar pela similaridade (menor distância, maior similaridade)
    similarities.sort(key=lambda x: x[0])
    return [(img_path, -similarity) for similarity, img_path in similarities]

# Plota a imagem de consulta e os resultados recomendados para visualização.
def plot_results(query_image_path, results):
    query_image = cv2.imread(query_image_path)
    plt.figure(figsize=(15, 5))

    plt.subplot(1, len(results) + 1, 1)
    plt.imshow(cv2.cvtColor(query_image, cv2.COLOR_BGR2RGB))
    plt.title('Query Image')

    for i, (result_path, _) in enumerate(results):
        img = cv2.imread(result_path)
        plt.subplot(1, len(results) + 1, i + 2)
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.title(f'Result {i + 1}')

    plt.show()

if __name__ == '__main__':
    configure_gpu()  # Configurar a GPU para ser usada

    # Carregamento do modelo
    model = load_model(MODEL_SAVE_PATH)

    # Recomendacao e visualizacao para cada classe
    for class_name, query_image_path in QUERY_IMAGES.items():
        print(f'Resultados para a classe: {class_name}')
        query_image = cv2.imread(query_image_path)
        results = recommend_similar_items(model, query_image, DATASET_PATH, top_n=10)  # Limitar a 10 itens
        plot_results(query_image_path, results)
