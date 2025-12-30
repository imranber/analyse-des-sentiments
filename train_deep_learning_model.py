import pandas as pd
import re
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, SpatialDropout1D, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.utils import to_categorical # For one-hot encoding
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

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

# --- Load and Preprocess Data ---
print("Loading dataset...")
df = pd.read_csv('airline_sentiment_dataset.csv') # Using the new dataset

print("Applying text preprocessing...")
df['text'] = df['text'].astype(str).apply(preprocess_text)

# --- Tokenization and Padding ---
MAX_NB_WORDS = 10000
MAX_SEQUENCE_LENGTH = 150

tokenizer = Tokenizer(num_words=MAX_NB_WORDS, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~', lower=True)
tokenizer.fit_on_texts(df['text'].values)
sequences = tokenizer.texts_to_sequences(df['text'].values)
X = pad_sequences(sequences, maxlen=MAX_SEQUENCE_LENGTH)
# One-hot encode the labels
y = to_categorical(df['target'].values)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Build the LSTM Model ---
print("Building Bidirectional LSTM model for multi-class classification...")
EMBEDDING_DIM = 100

model = Sequential()
model.add(Embedding(MAX_NB_WORDS, EMBEDDING_DIM, input_length=X.shape[1]))
model.add(SpatialDropout1D(0.2))
model.add(Bidirectional(LSTM(100, dropout=0.2, recurrent_dropout=0.2)))
# Output layer with 3 units and softmax activation
model.add(Dense(3, activation='softmax'))

# Compile with categorical_crossentropy
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
print(model.summary())

# --- Train the Model ---
print("Training the LSTM model (this may take a few minutes)...")
epochs = 10 # Increased epochs slightly for the smaller dataset
batch_size = 32

history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size,
                    validation_split=0.1,
                    callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])

# --- Evaluate the Model ---
print("Evaluating the model on the test set...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=2)
print(f"Multi-class Deep Learning Model Accuracy: {accuracy:.4f}")

# --- Save the Model and Tokenizer ---
print("Saving the multi-class model and tokenizer...")
model.save('lstm_model_multiclass.h5')
joblib.dump(tokenizer, 'tokenizer_multiclass.pkl')
print("Model and tokenizer saved successfully!")