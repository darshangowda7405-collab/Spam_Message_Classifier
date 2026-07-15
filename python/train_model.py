import os
import sys
import pickle
import json
import datetime
import pandas as pd
import numpy as np

# Adjust path to import preprocess module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

# =====================================================================
# USER CONFIGURATION: CHANGE THESE VARIABLES IF YOUR COLUMN NAMES DIFFER
# =====================================================================
# Set manual column names if automatic detection fails:
# e.g., LABEL_COL_OVERRIDE = "label_column_name"
#       TEXT_COL_OVERRIDE = "text_column_name"
LABEL_COL_OVERRIDE = None
TEXT_COL_OVERRIDE = None
# =====================================================================

def main():
    print("=" * 60)
    print(" Spam Message Classifier - Model Training ")
    print("=" * 60)
    
    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset.csv")
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
    
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset file not found at: {dataset_path}")
        print("Please place your CSV dataset inside the 'data/' folder and name it 'dataset.csv'.")
        sys.exit(1)
        
    try:
        # Load dataset
        df = pd.read_csv(dataset_path)
    except pd.errors.EmptyDataError:
        print("ERROR: dataset.csv is empty. Please add data with columns like 'label,message'.")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Failed to read dataset.csv: {e}")
        sys.exit(1)
        
    print(f"Successfully loaded dataset: {dataset_path}")
    print(f"Total initial rows: {len(df)}")
    
    if len(df) == 0:
        print("ERROR: Dataset contains 0 rows of data. Cannot train.")
        sys.exit(1)
        
    # Automatic Column Detection
    label_col = LABEL_COL_OVERRIDE
    text_col = TEXT_COL_OVERRIDE
    
    if label_col is None or text_col is None:
        if len(df.columns) < 2:
            print("ERROR: Dataset must have at least two columns: one for target/label and one for text.")
            print(f"Current columns: {list(df.columns)}")
            sys.exit(1)
            
        # Detect Label Column (typically low cardinality, e.g. ham/spam)
        cardinalities = {col: df[col].nunique() for col in df.columns}
        
        # Detect Text Column (typically contains strings with higher average character length)
        avg_lengths = {}
        for col in df.columns:
            try:
                avg_lengths[col] = df[col].astype(str).str.len().mean()
            except:
                avg_lengths[col] = 0
                
        # Sort columns by cardinality (ascending)
        sorted_by_card = sorted(cardinalities.items(), key=lambda x: x[1])
        
        # The column with the lowest cardinality is likely the label column
        detected_label_col = sorted_by_card[0][0]
        
        # The column with the maximum average string length (excluding the label column) is the text column
        remaining_cols = [col for col in df.columns if col != detected_label_col]
        detected_text_col = max(remaining_cols, key=lambda col: avg_lengths[col])
        
        label_col = label_col or detected_label_col
        text_col = text_col or detected_text_col
        
    print(f"Detected Label Column: '{label_col}'")
    print(f"Detected Text/Message Column: '{text_col}'")
    
    # Preprocessing & Data Cleaning
    # Remove rows with missing target or text
    df = df.dropna(subset=[label_col, text_col])
    
    # Remove duplicates
    initial_len = len(df)
    df = df.drop_duplicates(subset=[text_col])
    print(f"Removed {initial_len - len(df)} duplicate rows. Remaining rows: {len(df)}")
    
    if len(df) == 0:
        print("ERROR: No valid data left after cleaning duplicates and missing values.")
        sys.exit(1)
        
    # Standardize label mapping (ham -> 0, spam -> 1)
    unique_labels = list(df[label_col].unique())
    spam_values = {'spam', '1', 'yes', 'y', 'positive', 'pos', 'true'}
    ham_values = {'ham', '0', 'no', 'n', 'negative', 'neg', 'false'}
    
    spam_label = None
    ham_label = None
    
    for val in unique_labels:
        val_str = str(val).strip().lower()
        if val_str in spam_values:
            spam_label = val
        elif val_str in ham_values:
            ham_label = val
            
    # Fallback to sorting if not recognized
    if spam_label is None or ham_label is None:
        sorted_labels = sorted(unique_labels, key=lambda x: str(x).lower())
        ham_label = sorted_labels[0]
        spam_label = sorted_labels[1] if len(sorted_labels) > 1 else None
        
    print(f"Label Mapping: '{ham_label}' -> HAM (0), '{spam_label}' -> SPAM (1)")
    
    df['target'] = df[label_col].apply(lambda x: 1 if x == spam_label else 0)
    
    # Clean the messages
    print("Preprocessing text data (lowercase, stemming, removing punctuation/stopwords/numbers)...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    
    # Filter out rows that became empty after cleaning
    df = df[df['cleaned_text'].str.strip() != '']
    print(f"Rows with non-empty cleaned text: {len(df)}")
    
    if len(df) == 0:
        print("ERROR: No messages left after text cleaning. Please verify dataset content.")
        sys.exit(1)
        
    # Dataset statistics
    num_spam = int((df['target'] == 1).sum())
    num_ham = int((df['target'] == 0).sum())
    print(f"Dataset stats: HAM = {num_ham} ({num_ham/len(df)*100:.1f}%), SPAM = {num_spam} ({num_spam/len(df)*100:.1f}%)")
    
    # Split training and testing sets
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    from sklearn.pipeline import Pipeline
    
    # Check if dataset has sufficient class diversity and rows
    if len(df) < 10 or df['target'].nunique() < 2:
        print("Dataset is too small or contains only one class. Training on all available data without split.")
        X_train, X_test = df['cleaned_text'], df['cleaned_text']
        y_train, y_test = df['target'], df['target']
        is_split = False
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            df['cleaned_text'], df['target'], test_size=0.2, random_state=42, stratify=df['target']
        )
        is_split = True
        
    # Build pipeline
    # We use CountVectorizer + MultinomialNB
    pipeline = Pipeline([
        ('vectorizer', CountVectorizer()),
        ('classifier', MultinomialNB())
    ])
    
    print("Training Multinomial Naive Bayes model...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    # Confusion matrix values: tn, fp, fn, tp
    if cm.shape == (2, 2):
        tn, fp, fn, tp = map(int, cm.ravel())
    else:
        # edge case if only 1 class is predicted
        tn, fp, fn, tp = int(cm[0][0]), 0, 0, 0
        
    report = classification_report(y_test, y_pred, target_names=['ham', 'spam'], output_dict=True, zero_division=0)
    report_str = classification_report(y_test, y_pred, target_names=['ham', 'spam'], zero_division=0)
    
    print("\n" + "="*50)
    print(" MODEL PERFORMANCE EVALUATION ")
    print("="*50)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(f"                Predicted HAM    Predicted SPAM")
    print(f"Actual HAM       {tn:<16} {fp:<16}")
    print(f"Actual SPAM      {fn:<16} {tp:<16}")
    print("\nClassification Report:\n", report_str)
    print("="*50)
    
    # Save Python Pipeline
    model_pkl_path = os.path.join(model_dir, "model.pkl")
    with open(model_pkl_path, 'wb') as f:
        pickle.dump(pipeline, f)
    print(f"Saved trained pipeline to: {model_pkl_path}")
    
    # Save evaluation statistics to JSON for UI
    evaluation_json_path = os.path.join(model_dir, "evaluation.json")
    evaluation_data = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        },
        "classification_report": report,
        "dataset_stats": {
            "total_rows": len(df),
            "ham_count": num_ham,
            "spam_count": num_spam,
            "is_split_evaluation": is_split,
            "vocabulary_size": len(pipeline.named_steps['vectorizer'].vocabulary_)
        },
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    with open(evaluation_json_path, 'w') as f:
        json.dump(evaluation_data, f, indent=4)
    print(f"Saved evaluation metrics to: {evaluation_json_path}")
    
    print("\nSUCCESS: Training complete. Please run export_model.py next to generate model.json for the web application.")

if __name__ == "__main__":
    main()
