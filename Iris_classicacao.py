# -------------------------
# Importação de bibliotecas



import numpy as np  # Para manipulação de arrays e cálculos
import tensorflow as tf  # Para criar e treinar a rede neural
import pandas as pd  # Para manipulação e visualização de dados
from sklearn.datasets import load_iris  # Para carregar o conjunto de dados Iris
from sklearn.model_selection import train_test_split  # Para dividir os dados em treino e teste
from sklearn.preprocessing import StandardScaler  # Para normalizar os dados
import matplotlib.pyplot as plt  # Para criar gráficos

# -------------------------
# Passo 1: Carregar os dados Iris


iris = load_iris()  # Carrega o dataset Iris do scikit-learn
X = iris.data  # Características das flores comprimento e largura de sépala e pétala
y = iris.target  # Classes das flores 0=Setosa 1=Versicolor 2=Virginica

# -------------------------

# Passo 2: Pré-processamento
# Dividindo os dados em treino e teste


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
# Normalizando os dados (média 0 e desvio 1) para melhor performance do modelo
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------
# Passo 3: Construção do modelo de rede neural


model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=(X.shape[1],)),  # Primeira camada com 10 neurônios e ReLU
    tf.keras.layers.Dense(8, activation='relu'),  # Segunda camada com 8 neurônios e ReLU
    tf.keras.layers.Dense(3, activation='softmax')  # Saída com 3 neurônios (uma para cada classe) usando Softmax
])

# -------------------------
# Passo 4: Compilação e treinamento do modelo

# Adam é o otimizador, sparse_categorical_crossentropy e a função de perda para múltiplas classes
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
# Treinamento do modelo por 50 épocas, usando 20% dos dados de treino para validação
history = model.fit(X_train, y_train, epochs=50, validation_split=0.2, verbose=0)
# Avaliação do modelo usando o conjunto de teste
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

# -------------------------
# Passo 5: Funções que podem ser chamadas pelo menu
# -------------------------

# Função para mostrar a precisão do modelo
def mostrar_precisao():
    print(f"\nPrecisão do modelo: {accuracy*100:.2f}%\n")
    input("\n\nPressione Enter para voltar ao menu...")  # Pausa para o usuário ver o resultado

# Função para prever a classe de uma flor do conjunto de teste
def prever_flor():
    try:
        index = int(input(f"Digite o índice da flor para previsão (0-{len(X_test)-1}): "))
        if 0 <= index < len(X_test):
            sample = X_test[index].reshape(1, -1)  # Ajusta o formato do dado para o modelo
            prediction = model.predict(sample, verbose=0)  # Faz a previsão
            predicted_class = np.argmax(prediction)  # Escolhe a classe com maior probabilidade
            # Exibe os resultados
            print("\n=================== Resultado ===================")
            print("Entrada (características):", X_test[index])
            print("Classe prevista:", iris.target_names[predicted_class])
            print("Classe real:", iris.target_names[y_test[index]])
            print("================================================\n")
        else:
            print("Índice inválido!\n")
    except ValueError:
        print("Entrada inválida! Digite um número.\n")
    input("Pressione Enter para voltar ao menu...")  # Pausa para o usuário

# Função para mostrar gráfico da evolução da precisão durante o treinamento
def mostrar_grafico():
    plt.plot(history.history['accuracy'], label='Treino')  # Precisão no conjunto de treino
    plt.plot(history.history['val_accuracy'], label='Validação')  # Precisão no conjunto de validação
    plt.title('Evolução da precisão do modelo')  # Título do gráfico
    plt.xlabel('Épocas')  # Eixo X: número de épocas
    plt.ylabel('Precisão')  # Eixo Y: precisão do modelo
    plt.legend()  # Adiciona legenda
    plt.show()  # Mostra o gráfico
    input("Pressione Enter para voltar ao menu...")  # Pausa para o usuário
