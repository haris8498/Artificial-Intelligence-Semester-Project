
import pandas as pd
import numpy as np
import re
import math
from collections import defaultdict, Counter
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# --- 1. Data Loading and Preprocessing ---

def load_and_preprocess(filepath):
    """Loads the spam dataset and preprocesses text."""
    try:
        # User dataset might have encoding issues, trying latin-1 commonly used for text datasets
        df = pd.read_csv(filepath, encoding='latin-1')
        
        # Keep only relevant columns
        df = df[['v1', 'v2']]
        df.columns = ['label', 'text']
        
        # Encode labels: spam=1, ham=0
        df['label'] = df['label'].map({'spam': 1, 'ham': 0})
        
        # Basic text cleaning
        df['cleaned_text'] = df['text'].apply(clean_text)
        
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def clean_text(text):
    """Converts to lowercase and removes punctuation."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    return text

def tokenize(text):
    return text.split()

# --- 2. Feature Extraction (Bag of Words) ---

class Vocab:
    def __init__(self):
        self.word2idx = {}
        self.idx2word = {}
        self.idx = 0
        
    def add(self, word):
        if word not in self.word2idx:
            self.word2idx[word] = self.idx
            self.idx2word[self.idx] = word
            self.idx += 1
            
    def __len__(self):
        return len(self.word2idx)

def create_bow_matrix(texts, vocab=None):
    """Creates a Bag of Words matrix."""
    if vocab is None:
        vocab = Vocab()
        for text in texts:
            for word in tokenize(text):
                vocab.add(word)
    
    matrix = np.zeros((len(texts), len(vocab)), dtype=int)
    
    for i, text in enumerate(texts):
        for word in tokenize(text):
            if word in vocab.word2idx:
                matrix[i, vocab.word2idx[word]] += 1
                
    return matrix, vocab

# --- 3. Naïve Bayes Implementation (From Scratch) ---

class NaiveBayesScratch:
    def __init__(self):
        self.class_priors = {}
        self.word_conditional_probs = {} # {class_label: {word_idx: prob}}
        self.vocab_size = 0
        self.classes = []

    def fit(self, X, y):
        """
        X: numpy array of shape (n_samples, n_features) - BoW counts
        y: numpy array of labels
        """
        n_samples, n_features = X.shape
        self.vocab_size = n_features
        self.classes = np.unique(y)
        
        # Calculate Priors P(c)
        for c in self.classes:
            self.class_priors[c] = np.sum(y == c) / n_samples
            
        # Calculate Likelihoods P(w|c) with Laplace Smoothing
        self.word_conditional_probs = {}
        for c in self.classes:
            # Select rows belonging to class c
            X_c = X[y == c]
            
            # Total count of all words in class c (for denominator)
            total_words_in_class = np.sum(X_c)
            
            # Count of each word in class c (sum columns)
            word_counts = np.sum(X_c, axis=0)
            
            # Apply Laplace Smoothing: (count + 1) / (total + V)
            self.word_conditional_probs[c] = (word_counts + 1) / (total_words_in_class + self.vocab_size)

    def predict(self, X):
        predictions = []
        for i in range(X.shape[0]):
            predictions.append(self._predict_one(X[i]))
        return np.array(predictions)

    def _predict_one(self, x):
        # Calculate log posterior for each class: log(P(c)) + sum(log(P(w|c)))
        posteriors = {}
        
        for c in self.classes:
            # Start with log prior
            log_posterior = np.log(self.class_priors[c])
            
            # Add log likelihoods for words present in the document
            # x is a vector of counts. We only care where count > 0 for standard formulation,
            # but structurally for BoW it's sum(count * log(prob))
            
            # Optimized vector operation: sum( word_count_in_doc * log(P(word|class)) )
            log_likelihoods = x * np.log(self.word_conditional_probs[c])
            log_posterior += np.sum(log_likelihoods)
            
            posteriors[c] = log_posterior
            
        return max(posteriors, key=posteriors.get)



import matplotlib.pyplot as plt
import seaborn as sns
from fpdf import FPDF
import os

# --- 4. Evaluation Helper ---

def evaluate_model(y_true, y_pred, model_name):
    # ... (existing code, returning metrics) ...
    print(f"\n--- {model_name} Performance ---")
    cm = confusion_matrix(y_true, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    
    return {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1, "Confusion Matrix": cm}

def visualize_results(results_nb, results_dt):
    """Generates plots and saves them for the PDF."""
    sns.set_style("whitegrid")
    
    # 1. Confusion Matrix Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.heatmap(results_nb["Confusion Matrix"], annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title('Naive Bayes (Scratch)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    sns.heatmap(results_dt["Confusion Matrix"], annot=True, fmt='d', cmap='Greens', ax=axes[1])
    axes[1].set_title('Decision Tree')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('confusion_matrices.png', dpi=300)
    print("Saved confusion_matrices.png")
    plt.close() # Close to prevent blocking or double display
    
    # 2. Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    nb_scores = [results_nb[m] for m in metrics]
    dt_scores = [results_dt[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, nb_scores, width, label='Naive Bayes', color='#3498db') # Professional Blue
    rects2 = ax.bar(x + width/2, dt_scores, width, label='Decision Tree', color='#2ecc71') # Professional Green
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='lower right')
    ax.set_ylim(0.8, 1.0) 
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.4f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom')

    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig('metrics_comparison.png', dpi=300)
    print("Saved metrics_comparison.png")
    plt.close()

class PDFReport(FPDF):
    def header(self):
        # Logo or Title Bar
        self.set_fill_color(52, 152, 219) # Blue
        self.rect(0, 0, 210, 20, 'F')
        self.set_font('Arial', 'B', 15)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, 'Naïve Bayes Classifier Project', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.set_text_color(52, 152, 219)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(2)

    def body_text(self, text):
        self.set_font('Arial', '', 11)
        self.set_text_color(50)
        self.multi_cell(0, 6, text)
        self.ln()
        
    def add_image(self, image_path, width=150):
        if os.path.exists(image_path):
            self.image(image_path, x=(210-width)/2, w=width)
            self.ln(5)

def generate_pdf_report(metrics_nb, metrics_dt, output_file="Project_Report.pdf"):
    pdf = PDFReport()
    pdf.add_page()
    
    # Title Section
    pdf.set_font('Arial', 'B', 24)
    pdf.set_text_color(44, 62, 80)
    pdf.cell(0, 20, 'Spam Classification Report', 0, 1, 'C')
    pdf.ln(5)
    
    # Introduction
    pdf.chapter_title('1. Introduction')
    pdf.body_text("This project implements a Naïve Bayes classifier from scratch using Bayes' Theorem to classify SMS messages as 'spam' or 'ham'. The performance is compared against a standard Decision Tree classifier using a dataset of 5,572 messages.")
    
    # Methodology
    pdf.chapter_title('2. Methodology')
    pdf.body_text("Two models were trained and evaluated on 20% of the dataset:")
    pdf.body_text("- Naive Bayes (Scratch): Implemented using multinomial event model with Laplace smoothing.")
    pdf.body_text("- Decision Tree (Sklearn): Used as a baseline for performance comparison.")
    
    # Results Table
    pdf.chapter_title('3. Performance Summary')
    
    # Table Header
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font('Arial', 'B', 10)
    pdf.cell(45, 10, 'Metric', 1, 0, 'C', 1)
    pdf.cell(45, 10, 'Naive Bayes', 1, 0, 'C', 1)
    pdf.cell(45, 10, 'Decision Tree', 1, 0, 'C', 1)
    pdf.cell(45, 10, 'Winner', 1, 1, 'C', 1)
    
    # Table Rows
    pdf.set_font('Arial', '', 10)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
    for metric in metrics:
        nb_val = metrics_nb[metric]
        dt_val = metrics_dt[metric]
        
        if nb_val > dt_val:
            winner = "Naive Bayes"
            pdf.set_text_color(0, 100, 0) # Green for winner
        elif dt_val > nb_val:
            winner = "Decision Tree"
            pdf.set_text_color(0, 100, 0)
        else:
            winner = "Tie"
            pdf.set_text_color(0)
            
        pdf.set_text_color(0) # Reset
        pdf.cell(45, 10, metric, 1)
        pdf.cell(45, 10, f"{nb_val:.4f}", 1, 0, 'C')
        pdf.cell(45, 10, f"{dt_val:.4f}", 1, 0, 'C')
        
        # Highlight winner text
        if winner == "Naive Bayes": pdf.set_text_color(52, 152, 219)
        elif winner == "Decision Tree": pdf.set_text_color(46, 204, 113)
        pdf.cell(45, 10, winner, 1, 1, 'C')
        pdf.set_text_color(0)

    pdf.ln(10)
    
    # Visualizations
    pdf.add_page()
    pdf.chapter_title('4. Visualizations')
    
    pdf.body_text("Confusion Matrix Comparison:")
    pdf.add_image('confusion_matrices.png', width=170)
    
    pdf.body_text("Performance Metrics Comparison:")
    pdf.add_image('metrics_comparison.png', width=160)
    
    # Conclusion
    pdf.chapter_title('5. Conclusion')
    nb_f1 = metrics_nb['F1']
    dt_f1 = metrics_dt['F1']
    
    conclusion = f"The Naive Bayes model achieved an F1 score of {nb_f1:.4f}, while the Decision Tree achieved {dt_f1:.4f}. "
    if nb_f1 > dt_f1:
        conclusion += "The Naive Bayes classifier demonstrates superior performance for this text classification task, particularly in correctly identifying spam messages (Recall)."
    else:
        conclusion += "The Decision Tree classifier demonstrates superior performance for this task."
        
    pdf.body_text(conclusion)
    
    pdf.output(output_file)
    print(f"\nPDF Report generated successfully: {output_file}")


# --- 5. Main Execution ---

if __name__ == "__main__":
    print("Loading data...")
    path = "spam.csv" 
    df = load_and_preprocess(path)
    
    if df is not None:
        print(f"Data loaded. Shape: {df.shape}")
        
        # Split Data
        print("Splitting data...")
        X_text = df['cleaned_text'].values
        y = df['label'].values
        
        X_train_text, X_test_text, y_train, y_test = train_test_split(X_text, y, test_size=0.2, random_state=42)
        
        # Vectorize
        print("Vectorizing (Bag of Words)...")
        # Build vocab on TRAIN only to avoid leakage
        X_train_bow, vocab = create_bow_matrix(X_train_text)
        # Transform TEST using same vocab
        X_test_bow, _ = create_bow_matrix(X_test_text, vocab)
        
        print(f"Vocabulary Size: {len(vocab)}")
        
        # --- Model 1: Naive Bayes (From Scratch) ---
        print("\nTraining Naive Bayes (Scratch)...")
        nb = NaiveBayesScratch()
        nb.fit(X_train_bow, y_train)
        
        print("Predicting Naive Bayes...")
        y_pred_nb = nb.predict(X_test_bow)
        metrics_nb = evaluate_model(y_test, y_pred_nb, "Naive Bayes (Scratch)")
        
        # --- Model 2: Decision Tree (Comparison) ---
        print("\nTraining Decision Tree (Sklearn)...")
        dt = DecisionTreeClassifier(random_state=42)
        dt.fit(X_train_bow, y_train)
        
        print("Predicting Decision Tree...")
        y_pred_dt = dt.predict(X_test_bow)
        metrics_dt = evaluate_model(y_test, y_pred_dt, "Decision Tree")
        
        # --- Comparison Summary ---
        print("\n=== Model Comparison ===")
        print(f"{'Metric':<15} {'Naive Bayes':<15} {'Decision Tree':<15}")
        print("-" * 45)
        for key in ['Accuracy', 'Precision', 'Recall', 'F1']:
            print(f"{key:<15} {metrics_nb[key]:.4f}          {metrics_dt[key]:.4f}")
            
        # --- Visualization & Reporting ---
        print("\nGenerating visual plots...")
        visualize_results(metrics_nb, metrics_dt)
        
        print("\nGenerating PDF Report...")
        generate_pdf_report(metrics_nb, metrics_dt)
            
    else:
        print("Failed to start pipeline.")
