# ====================================================================
# Laboratorio: NLP en Español - Experimentos de Clasificación
# Tema: Comparación de Modelos y Expansión de Dataset
# ====================================================================
import pandas as pd
import numpy as np
import re
import seaborn as sns
import matplotlib.pyplot as plt
import nltk
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# --- CONFIGURACIÓN INICIAL ---
# Se asume que las stopwords ya fueron descargadas. Si no, ejecutar 'descargar_datos.py'.
try:
    stop_words = set(stopwords.words('spanish'))
except LookupError:
    print("Error: No se encontraron las 'stopwords'. Por favor, ejecuta el script de descarga.")
    print(">>> python descargar_datos.py")
    exit()

# --- 1. DATASET EXPANDIDO ---
# Se añaden comentarios de productos y servicios locales para un análisis más rico.
data = {
    'review': [
        # Originales
        "Me encanta este producto, es increíble!",
        "Horrible, no lo volveré a comprar.",
        "Excelente calidad, muy recomendable.",
        "Muy malo, se rompió al primer día.",
        "La mejor compra que he hecho este año.",
        "Terrible, pérdida de dinero.",
        "Estoy muy satisfecho con este artículo.",
        "No es bueno, llegó dañado.",
        # Nuevos comentarios locales
        "El café de Chiapas es el mejor que he probado, muy aromático.",
        "El servicio en ese restaurante fue pésimo, tardaron mucho.",
        "Compré un textil en San Cristóbal y la calidad es excepcional.",
        "La comida estaba fría y sin sabor, no lo recomiendo.",
        "Los dulces típicos de la región son una delicia inigualable.",
        "La artesanía que me vendieron se rompió fácilmente, muy frágil.",
        "El pozol de cacao es refrescante y delicioso, una joya local.",
        "El lugar estaba sucio y descuidado, una mala experiencia."
    ],
    'sentiment': [
        # Originales
        'positivo', 'negativo', 'positivo', 'negativo',
        'positivo', 'negativo', 'positivo', 'negativo',
        # Nuevos
        'positivo', 'negativo', 'positivo', 'negativo',
        'positivo', 'negativo', 'positivo', 'negativo'
    ]
}
df = pd.DataFrame(data)

print("="*50)
print("1. DATASET EXPANDIDO")
print("="*50)
print(df)

# --- 2. LIMPIEZA DE TEXTO ---
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-záéíóúñ\s]', '', text)
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

df['clean_review'] = df['review'].apply(clean_text)

# --- 3. PREPARACIÓN DE DATOS ---
print("\n" + "="*50)
print("2. PREPARACIÓN DE DATOS")
print("="*50)
# Vectorización (Bag of Words)
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df['clean_review'])
y = df['sentiment']

# División de datos (Entrenamiento y Prueba) de forma estratificada
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"Dataset dividido en: {X_train.shape[0]} para entrenamiento y {X_test.shape[0]} para prueba.")

# --- 4. ENTRENAMIENTO Y EVALUACIÓN DE MODELOS ---
print("\n" + "="*50)
print("3. COMPARACIÓN DE MODELOS")
print("="*50)

models = {
    "Naive Bayes": MultinomialNB(),
    "Regresión Logística": LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(random_state=42)
}

trained_models = {}

for name, model in models.items():
    print(f"\n--- Modelo: {name} ---")
    # Entrenamiento
    model.fit(X_train, y_train)
    trained_models[name] = model
    
    # Evaluación
    y_pred = model.predict(X_test)
    
    print("\nReporte de Clasificación:")
    # Usamos np.unique(y_test) para manejar casos donde una clase no está en la predicción
    print(classification_report(y_test, y_pred, labels=np.unique(y_test)))
    
    # Matriz de Confusión
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", 
                xticklabels=np.unique(y_test), yticklabels=np.unique(y_test))
    plt.title(f"Matriz de Confusión - {name}")
    plt.xlabel("Predicción")
    plt.ylabel("Real")
    plt.show()

# --- 5. PRUEBA CON NUEVAS FRASES ---
print("\n" + "="*50)
print("4. PRUEBA CON NUEVAS FRASES")
print("="*50)

nuevas_frases = [
    "Este lugar es una joya escondida, volveré pronto.",
    "No cumplió mis expectativas, el producto es de baja calidad.",
    "Simplemente espectacular, lo mejor de la ciudad.",
    "Una completa decepción, no gasten su dinero aquí.",
    "El ambiente es bueno, pero la comida regular."
]

# Se limpian y vectorizan las nuevas frases
nuevas_clean = [clean_text(text) for text in nuevas_frases]
nuevas_vect = vectorizer.transform(nuevas_clean)

# Se itera sobre las frases y sus vectores correspondientes para predecir
for i, text in enumerate(nuevas_frases):
    print(f"\nFrase: '{text}'")
    frase_vect = nuevas_vect[i]
    for name, model in trained_models.items():
        prediccion = model.predict(frase_vect)[0]
        print(f"  -> Predicción ({name}): {prediccion}")
