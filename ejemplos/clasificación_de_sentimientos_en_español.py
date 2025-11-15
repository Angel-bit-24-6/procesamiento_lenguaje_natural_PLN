# ============================================ 
# Laboratorio: NLP en Español 
# Tema: Clasificación de Sentimientos 
# ============================================ 
import pandas as pd 
from textblob import TextBlob 
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.metrics import classification_report, confusion_matrix 
import seaborn as sns 
import matplotlib.pyplot as plt 
import nltk 
from nltk.corpus import stopwords 
import re 
 
# Se asume que las stopwords en español ya fueron descargadas. 
# Si recibes un error 'LookupError', ejecuta primero el script 'descargar_datos.py'. 
stop_words = set(stopwords.words('spanish')) 
 
# 1. Dataset de ejemplo con etiquetas manuales
# Para un ejemplo tan pequeño, es más fiable y robusto etiquetar los datos manualmente
# que depender de un servicio de traducción que puede fallar.
data = {
    'review': [
        "Me encanta este producto, es increíble!",
        "Horrible, no lo volveré a comprar.",
        "Excelente calidad, muy recomendable.",
        "Muy malo, se rompió al primer día.",
        "La mejor compra que he hecho este año.",
        "Terrible, pérdida de dinero.",
        "Estoy muy satisfecho con este artículo.",
        "No es bueno, llegó dañado."
    ],
    # Etiquetas corregidas manualmente para un mejor entrenamiento
    'sentiment': [
        'positivo',
        'negativo',
        'positivo',
        'negativo',
        'positivo',
        'negativo',
        'positivo',
        'negativo'
    ]
}
df = pd.DataFrame(data)
print("Dataset con etiquetas manuales:")
print(df)

# 2. Limpieza de texto
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-záéíóúñ\s]', '', text)  # quitar puntuación
    words = [word for word in text.split() if word not in stop_words]
    return " ".join(words)

df['clean_review'] = df['review'].apply(clean_text)

# El paso 3 (Análisis con TextBlob) ya no es necesario, usamos las etiquetas manuales.
# Esto hace el script más rápido y elimina la dependencia de internet para el etiquetado.
print("\nDataFrame limpio listo para el entrenamiento:")
print(df[['clean_review', 'sentiment']]) 
# 4. Vectorización (Bag of Words) 
vectorizer = CountVectorizer() 
X = vectorizer.fit_transform(df['clean_review']) 
y = df['sentiment'] 
 
# 5. Dividir datos 
# Añadimos 'stratify=y' para asegurar que tanto el conjunto de entrenamiento como el de prueba 
# tengan una proporción equilibrada de etiquetas 'positivo' y 'negativo'. 
# Esto es crucial en datasets pequeños para obtener una evaluación más fiable. 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y) 

# 6. Entrenar modelo Naive Bayes 
model = MultinomialNB() 
model.fit(X_train, y_train) 

# 7. Evaluación 
y_pred = model.predict(X_test) 
print("\nReporte de clasificación:\n") 
print(classification_report(y_test, y_pred)) 
# Matriz de confusión 
cm = confusion_matrix(y_test, y_pred) 
sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=['negativo','positivo'], 
yticklabels=['negativo','positivo']) 
plt.xlabel("Predicción") 
plt.ylabel("Real") 
plt.title("Matriz de Confusión") 
plt.show() 
# 8. Probar nuevos comentarios 
nuevos = ["Me decepcionó, esperaba más.", "¡Producto fantástico, muy feliz con la compra!"] 
nuevos_clean = [clean_text(text) for text in nuevos] 
nuevos_vect = vectorizer.transform(nuevos_clean) 
predicciones = model.predict(nuevos_vect) 
for text, pred in zip(nuevos, predicciones):
    print(f"'{text}' => {pred}") 
# -*- codigo: utf-8 -*-;