import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

def load_and_preprocess_data(filepath):
    """
    Loads and preprocesses the spam dataset.
    """
    try:
        # Try loading with different encodings
        try:
            df = pd.read_csv(filepath, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(filepath, encoding='latin-1')

        # Drop unnecessary columns if they exist
        drop_cols = [col for col in df.columns if 'Unnamed' in col]
        df = df.drop(columns=drop_cols)

        # Rename columns standardly
        if 'v1' in df.columns and 'v2' in df.columns:
            df = df.rename(columns={'v1': 'label', 'v2': 'text'})
        
        # Encode labels: spam=1, ham=0
        df['label'] = df['label'].map({'spam': 1, 'ham': 0})
        
        # Remove missing values
        df = df.dropna()

        return df

    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def get_train_test_data(filepath, max_features=1000):
    """
    Loads data, converts text to TF-IDF features, and returns train/test splits.
    """
    df = load_and_preprocess_data(filepath)
    
    if df is None:
        raise ValueError("Could not load dataframe.")

    X_text = df['text']
    y = df['label'].values

    # TF-IDF Vectorization
    # Limiting features to max_features to keep the custom Decision Tree fast enough for demonstration
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    X = vectorizer.fit_transform(X_text).toarray() # Convert to dense array for easier custom implementation handling

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    return X_train, X_test, y_train, y_test, vectorizer.get_feature_names_out()

if __name__ == "__main__":
    # Test the loading
    try:
        X_train, X_test, y_train, y_test, features = get_train_test_data('spam.csv')
        print("Data loaded successfully.")
        print(f"Training shape: {X_train.shape}")
        print(f"Testing shape: {X_test.shape}")
        print(f"Sample features: {features[:10]}")
    except Exception as e:
        print(e)
