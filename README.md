# Spam Message Classifier 🚨

A premium, responsive, and completely serverless Machine Learning web application that classifies user-entered text messages as **SPAM** or **HAM** (normal) using the **Multinomial Naive Bayes** algorithm. 

The machine learning model is trained in Python and exported to a compressed parameter JSON format. **All predictions run 100% locally in the browser**, requiring no backend server, no Python deployment, and no external API calls. This enables instant predictions and allows the entire project to be hosted directly on static providers like **GitHub Pages**.

---

## 📂 Project Structure

```
spam-classifier/
├── index.html            # Main glassmorphic interface markup
├── style.css             # Design system (glassmorphic theme variables, light/dark modes)
├── script.js             # Browser prediction engine, identical preprocessor, and UI handlers
├── README.md             # Project documentation (this file)
├── data/
│   └── dataset.csv       # Place your training dataset here
├── model/
│   ├── model.json        # Exported model coefficients (priors and likelihood log values)
│   └── evaluation.json   # Model validation metrics (accuracy, confusion matrix, etc.)
└── python/
    ├── preprocess.py     # Text cleaning & custom suffix-stripping stemming logic
    ├── train_model.py    # Training & evaluation pipeline (produces model.pkl & evaluation.json)
    └── export_model.py   # Serializes model parameters into browser-compatible model.json
```

---

## 📊 Dataset Format

The Python script (`python/train_model.py`) includes **automatic column detection**. It scans the columns in your CSV and assigns:
1. The **label column** (detected by identifying the column with the lowest cardinality/fewer unique values).
2. The **text column** (detected by finding the column with the largest average character length).

The standard format is a CSV file (`data/dataset.csv`) with the columns `label` and `message`:

```csv
label,message
ham,Hey, are you coming for dinner tonight?
spam,WINNER! You have won a 1-week free trip to Hawaii. Call 08000930705 now.
ham,Thanks for sending the document. I will review it.
spam,FREE Entry! Win ₹50,000 cash prizes. Text WIN to 80082.
```

### Column Name Overrides
If your dataset uses different column names (e.g. `Category` and `Text_Content`) and automatic detection is not working, you can manually set the names. Open [python/train_model.py](file:///c:/Users/Darshan/OneDrive/Desktop/Aiex/spam-classifier/python/train_model.py) and change the override variables at the top of the file:
```python
LABEL_COL_OVERRIDE = "Category"
TEXT_COL_OVERRIDE = "Text_Content"
```

---

## ⚙️ How to Train and Export the Model

### 1. Install Prerequisites
Make sure you have Python 3 and the required libraries installed:
```bash
pip install numpy pandas scikit-learn
```

### 2. Place Your Dataset
Copy your CSV file containing spam/ham data to the `data/` folder and name it **`dataset.csv`**:
```bash
# Path target
spam-classifier/data/dataset.csv
```

### 3. Run the Training Pipeline
Execute the training script to process the data and save the model coefficients:
```bash
python python/train_model.py
```
This script will output the validation scores (Accuracy, Precision, Recall, F1 Score) and print a Confusion Matrix and Classification Report. It also generates:
* `model/model.pkl` (serialized Python model pipeline)
* `model/evaluation.json` (performance stats shown on the web page)

### 4. Export for Browser Predictions
Run the exporter to convert the trained weights into JSON parameters:
```bash
python python/export_model.py
```
This generates `model/model.json` (containing the vocabulary indices, class log priors, and feature log probabilities). The web app uses this file to classify messages locally.

---

## 🌐 Running Locally

To view the web application locally, open a terminal in the `spam-classifier/` directory and run a local web server (needed for the browser to fetch JSON assets safely):

**Python 3:**
```bash
python -m http.server 8000
```

**NodeJS (npx):**
```bash
npx serve
```

Open your browser and navigate to **`http://localhost:8000`** to interact with the application.

---

## 🚀 Deploying to GitHub Pages

Since the app runs entirely on static files without any backend server requirements:

1. Create a repository on GitHub.
2. Push your project files (including the trained `model/` folder):
   ```bash
   git init
   git add .
   git commit -m "Initial commit: trained model and UI"
   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   git branch -M main
   git push -u origin main
   ```
3. Go to your repository settings page on GitHub.
4. Select the **Pages** tab on the left-side panel.
5. In the **Build and deployment** section, select **Deploy from a branch** as the source, choose `main` branch, and click **Save**.
6. After a few minutes, your site will be live at `https://YOUR_USERNAME.github.io/YOUR_REPO_NAME/`.

---

## 📸 Screenshots Placeholders

* **Main Interface Dashboard (Dark Mode)**:
  ![Main App Dashboard](https://raw.githubusercontent.com/placeholder-images/spam-classifier-dashboard-dark.png)

* **Prediction Result Card (Spam Warning)**:
  ![Spam Classification Result](https://raw.githubusercontent.com/placeholder-images/spam-classifier-result-spam.png)

* **Prediction Result Card (Ham Confirmation)**:
  ![Ham Classification Result](https://raw.githubusercontent.com/placeholder-images/spam-classifier-result-ham.png)

* **Model Performance Metrics Dashboard**:
  ![Model Stats](https://raw.githubusercontent.com/placeholder-images/spam-classifier-stats.png)

---

Created by **Darshan Gowda M G**
