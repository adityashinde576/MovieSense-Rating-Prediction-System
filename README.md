# 🎬 MovieSense – Rating Prediction System

A simple, end‑to‑end **Movie Rating Prediction System** built using Python and Machine Learning.
This mini‑project simulates a basic **Netflix-style recommendation logic** where we predict whether a user will like a movie based on its **Genre** and **Duration**.

---

## 🚀 Project Overview

CinePredict is a beginner‑friendly ML project demonstrating:

* Data Collection
* Data Preprocessing
* Feature Engineering
* Logistic Regression Training
* Accuracy & Confusion Matrix Evaluation
* Predicting user preference for a new movie

This project is perfect for:

* Students learning ML
* Mini projects
* Portfolio additions
* Understanding classification models

---

## 📁 Folder Structure

```
CinePredict/
│
├── data/
│   └── movies.csv        # optional extended dataset
│
├── src/
│   ├── preprocess.py     # encoding & scaling logic
│   ├── train.py          # model training logic
│   └── predict.py        # new movie prediction
│
├── notebook/
│   └── movie_model.ipynb # complete walkthrough
│
├── README.md             # documentation
└── requirements.txt       # dependencies
```

---

## 🧠 Machine Learning Concept

We convert ratings into:

* **1 → User Likes the movie** (rating ≥ 4)
* **0 → User Does NOT Like the movie**

We use **Logistic Regression**, a classification algorithm perfect for binary outcomes.

---

## 📚 Technologies Used

* Python
* Pandas
* Scikit-learn
* Logistic Regression
* StandardScaler & LabelEncoder

---

## 🛠 Installation

```bash
pip install pandas scikit-learn
```

---

## 🧪 How It Works (Step-by-Step)

### **1️⃣ Data Preparation**

We load 5 simple movies with:

* Genre
* Duration
* UserRating

### **2️⃣ Preprocessing**

* Convert Genre → Numeric using **LabelEncoder**
* Scale Duration using **StandardScaler**

### **3️⃣ Model Training**

We train a **Logistic Regression** model on our features.

### **4️⃣ Evaluation**

We print:

* Accuracy
* Confusion Matrix

### **5️⃣ Deployment Simulation**

Predict if the user will like a new movie (e.g., Action movie, 130 minutes).

---

## 🧾 Full Code (Main Script)

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset
data = {
    'Movie':['Movie1','Movie2','Movie3','Movie4','Movie5'],
    'Genre':['Action','Comedy','Action','Drama','Comedy'],
    'Duration':[120,90,110,150,95],
    'UserRating':[4,2,5,3,2]
}

df = pd.DataFrame(data)

# Encoding
le = LabelEncoder()
df['Genre_encoded'] = le.fit_transform(df['Genre'])

# Scaling	scaler = StandardScaler()
df['Duration_scaled'] = scaler.fit_transform(df[['Duration']])

# Features & Target
X = df[['Genre_encoded', 'Duration_scaled']]
y = df['UserRating'] >= 4

# Model
model = LogisticRegression()
model.fit(X, y)

# Evaluation
y_pred = model.predict(X)
print("Accuracy:", accuracy_score(y, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y, y_pred))

# Prediction
new_movie = pd.DataFrame({
    'Genre_encoded': le.transform(['Action']),
    'Duration_scaled': scaler.transform(pd.DataFrame({'Duration': [130]}))[:, 0]
})

prediction = model.predict(new_movie)
print("User will like the movie:", "YES" if prediction[0] else "NO")
```

---

## 📊 Output Example

```
Accuracy: 0.80
Confusion Matrix:
[[2 1]
 [0 2]]
User will like the movie: YES
```

---

## 🌟 Future Improvements

* Add more movie features (actors, budget, director)
* Use larger datasets
* Implement collaborative filtering
* Build a Flask/FastAPI backend
* Create React UI for full Netflix-style experience

---

## 👨‍💻 Author

Aditya Shinde – Learning ML & AI Development.

---

## 📄 License

This project is free to use for learning and educational purposes.

---
