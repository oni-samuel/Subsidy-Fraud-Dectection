# 💳 Subsidy Fraud Detection

This project provides a robust solution for detecting fraudulent subsidy disbursements using **machine learning**.  
It combines a well-documented notebook for analysis and training, a pre-trained **Random Forest model**, and a **Gradio web app** for real-time fraud detection.

---

## 📂 Project Structure

- **Subsidy.ipynb** → Jupyter Notebook containing:
  - Data exploration & preprocessing  
  - Handling missing values  
  - Feature encoding  
  - Model training & evaluation (Isolation Forest, Random Forest, SVM, XGBoost)  

- **random_forest_model.pkl** → Final trained **Random Forest model** saved with `joblib`.  
  - Achieved near-perfect accuracy  
  - Used by the Gradio app for predictions  

- **encoders.pkl** → Stores the `LabelEncoder` objects for categorical feature transformation.  
  - Ensures consistent preprocessing for new user inputs  

- **app.py** → Python script for the **Gradio web application**.  
  - Provides an intuitive interface for entering data  
  - Returns instant fraud detection predictions  

- **requirements.txt** → Lists all dependencies needed to run this project.  

---

## 🚀 Getting Started

### 🔹 Prerequisites
- Python **3.x** installed  

### 🔹 Step 1: Install Dependencies
Run the following command in your project directory:
```bash
pip install -r requirements.txt
```

### 🔹 Step 2: Run the Application
Start the Gradio web app with:
```bash
python app.py
```

Once running, Gradio will provide a local URL (e.g., `https://osammmy-subsidy.hf.space/?__theme=system&deep_link=uUKUvrXSDGA`).  
Open it in your browser to access the **Subsidy Fraud Detection App**.

---

## 📊 Model Summary

The **Subsidy.ipynb** notebook demonstrates a complete ML pipeline:

### 🛠️ Data Preprocessing
- Created a **`has_wallet`** feature for missing wallet-related entries  
- Used **`-1` sentinel values** for missing numerical fields  
- Encoded categorical features using **LabelEncoder**  

### 🔎 Model Selection
- Tested multiple algorithms:
  - Isolation Forest  
  - Random Forest  
  - Support Vector Machine (SVM)  
  - XGBoost  
- Addressed **class imbalance** with **SMOTE (Synthetic Minority Over-sampling Technique)**  

### 🏆 Final Model
- **Random Forest Classifier** chosen as the final model  
- Delivered **perfect F1-score and accuracy** on the balanced test set  

---

## 🌐 Deployment on Hugging Face

This app is fully deployable on **Hugging Face Spaces** using **Gradio**.  

To deploy:
1. Create a new Hugging Face Space → Select **Gradio** as the SDK.  
2. Upload the following files:
   - `app.py`  
   - `requirements.txt`  
   - `random_forest_model.pkl`  
   - `encoders.pkl`  
3. Restart the Space.  

Once live, you can share the web app publicly!  

---

## 📌 Example Prediction

- **Input**: Age = 32, Income Level = Medium, Subsidy Type = Fuel, Wallet Activity = Active  
- **Output**:  
  ```
  ✅ Not Fraudulent (Fraud Probability = 4.27%)
  ```

---

## 📖 Tech Stack
- **Python** (Pandas, Scikit-learn, Joblib)  
- **Gradio** for the web interface  
- **Imbalanced-learn (SMOTE)** for class balancing  
- **Random Forest Classifier** for fraud detection  

---

## ✨ Future Improvements
- Extend the dataset with more real-world subsidy fraud cases  
- Add explainability using **SHAP** or **LIME**  
- Deploy with an **API backend** for integration with government portals  

---

## 👨‍💻 Author
**Oni Samuel Oluwapelumi**  
- [GitHub](https://github.com/oni-samuel)  
- [LinkedIn](https://www.linkedin.com/in/samuel-oni)  
