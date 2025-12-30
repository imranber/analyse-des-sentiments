
import re
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Ensure NLTK data is available
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# --- Load Saved Model and Tokenizer ---
print("Loading the saved multi-class LSTM model and tokenizer...")
try:
    model = load_model('lstm_model_multiclass.h5')
    tokenizer = joblib.load('tokenizer_multiclass.pkl')
    print("Model and tokenizer loaded successfully!")
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    print("Please ensure 'lstm_model_multiclass.h5' and 'tokenizer_multiclass.pkl' are in the same directory.")
    exit()

# --- Text Preprocessing Function ---
def preprocess_text(text):
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#','', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text_tokens = text.split()
    filtered_words = [word for word in text_tokens if word not in stop_words]
    lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_words]
    return " ".join(lemmatized_words)

# --- Prediction Function ---
def predict_sentiment(text, max_sequence_length=150):
    """
    Predicts the sentiment of a given text string.
    """
    # Define the sentiment labels
    sentiment_labels = ['Negative', 'Neutral', 'Positive']
    
    # Preprocess the input text
    processed_text = preprocess_text(text)
    
    # Convert to sequence and pad
    sequence = tokenizer.texts_to_sequences([processed_text])
    padded_sequence = pad_sequences(sequence, maxlen=max_sequence_length)
    
    # Make a prediction
    prediction = model.predict(padded_sequence)
    
    # Get the index of the highest probability
    predicted_class_index = np.argmax(prediction, axis=1)[0]
    
    # Return the corresponding sentiment label
    return sentiment_labels[predicted_class_index]

# --- Interactive Prediction Loop ---
if __name__ == '__main__':
    print("\nMulti-Class Sentiment Analysis Application")
    print("Enter a sentence to analyze its sentiment (Negative, Neutral, or Positive).")
    print("Type 'exit' to quit.")
    while True:
        user_input = input("\nEnter a sentence: ")
        if user_input.lower() == 'exit':
            break
        
        sentiment = predict_sentiment(user_input)
        print(f"Sentiment: {sentiment}")
