import pandas as pd

# Define the path to the new dataset
DATASET_PATH = 'Tweets.csv'
NEW_DATASET_PATH = 'airline_sentiment_dataset.csv'

def preprocess_airline_data(file_path):
    """
    Loads and preprocesses the Twitter US Airline Sentiment dataset.
    """
    print(f"Loading the dataset from '{file_path}'...")
    df = pd.read_csv(file_path)
    
    # Select only the necessary columns
    df = df[['airline_sentiment', 'text']]
    
    # Map sentiment labels to integers
    sentiment_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    df['target'] = df['airline_sentiment'].map(sentiment_map)
    
    # Drop the original sentiment column
    df = df.drop('airline_sentiment', axis=1)

    print("Dataset preprocessed and ready.")
    return df

if __name__ == '__main__':
    # Perform preprocessing
    processed_df = preprocess_airline_data(DATASET_PATH)
    
    # Save the new dataset
    print(f"Saving the preprocessed dataset to '{NEW_DATASET_PATH}'...")
    processed_df.to_csv(NEW_DATASET_PATH, index=False)
    print("Done!")