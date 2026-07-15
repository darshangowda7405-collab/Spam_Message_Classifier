import os
import sys
import pickle
import json
import numpy as np

def main():
    print("=" * 60)
    print(" Spam Message Classifier - Model Exporter ")
    print("=" * 60)
    
    model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model")
    pkl_path = os.path.join(model_dir, "model.pkl")
    json_path = os.path.join(model_dir, "model.json")
    
    if not os.path.exists(pkl_path):
        print(f"ERROR: Pickle model not found at: {pkl_path}")
        print("Please train the model first by running: python python/train_model.py")
        sys.exit(1)
        
    print(f"Loading trained pipeline from: {pkl_path}")
    try:
        with open(pkl_path, 'rb') as f:
            pipeline = pickle.load(f)
    except Exception as e:
        print(f"ERROR: Failed to load pickle model: {e}")
        sys.exit(1)
        
    try:
        vectorizer = pipeline.named_steps['vectorizer']
        clf = pipeline.named_steps['classifier']
    except KeyError as e:
        print(f"ERROR: Pipeline components missing: {e}")
        sys.exit(1)
        
    print("Extracting model parameters...")
    
    # 1. Classes
    # Map classes to standard strings
    classes_list = [str(c) for c in clf.classes_]
    # In our training script, index 0 is HAM, index 1 is SPAM
    # Let's ensure the classes display names are ham/spam
    display_classes = ["ham", "spam"]
    
    # 2. Class Log Priors
    # Convert numpy array to list of floats
    class_log_prior = clf.class_log_prior_.tolist()
    
    # 3. Feature Log Probabilities
    # Shape is (n_classes, n_features)
    # Convert numpy array to list of lists of floats
    feature_log_prob = clf.feature_log_prob_.tolist()
    
    # 4. Vocabulary
    # Dict mapping term (str) -> column index (int)
    # Ensure all values are standard python ints (not numpy types)
    vocabulary = {str(word): int(idx) for word, idx in vectorizer.vocabulary_.items()}
    
    # Bundle together
    model_data = {
        "classes": display_classes,
        "class_log_prior": class_log_prior,
        "feature_log_prob": feature_log_prob,
        "vocabulary": vocabulary,
        "exported_at": datetime_str()
    }
    
    print(f"Vocabulary Size: {len(vocabulary)} features")
    print(f"Class priors (log): {class_log_prior}")
    
    print(f"Writing browser-compatible JSON to: {json_path}")
    try:
        with open(json_path, 'w') as f:
            json.dump(model_data, f, indent=4)
        print("SUCCESS: Model exported. The frontend can now run local predictions in the browser!")
    except Exception as e:
        print(f"ERROR: Failed to write JSON model: {e}")
        sys.exit(1)

def datetime_str():
    import datetime
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

if __name__ == "__main__":
    main()
