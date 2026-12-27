# Feature Scaling and Splitting in Machine Learning

## 📌 Project Overview

Feature Scaling and Feature Splitting are important data preprocessing techniques used to prepare datasets for Machine Learning.

This project uses the **Titanic Dataset** to explore how input features and target variables are separated and how numerical features can be transformed into comparable scales.

The project focuses on two key preprocessing concepts:

- **Feature Splitting:** Separating independent variables (X) from the dependent or target variable (y).
- **Feature Scaling:** Transforming numerical features so that differences in their magnitudes do not unnecessarily influence algorithms.

These steps help establish a structured foundation for building Machine Learning models.

---

## 🎯 Project Objectives

- Understand the importance of feature scaling in Machine Learning.
- Learn how to separate input features (X) and target variables (y).
- Understand the difference between standardization and normalization.
- Explore how numerical feature magnitudes affect ML algorithms.
- Learn how to prepare datasets for model training.
- Understand the importance of applying preprocessing without data leakage.

---

## 📂 Dataset

**Dataset:** `Titanic-Dataset.csv`

The Titanic dataset contains passenger information and survival outcomes.

It provides a practical example for understanding how features and target variables are organized before applying Machine Learning techniques.

### Dataset Features

Examples of available columns include:

- `PassengerId` – Passenger identification number.
- `Pclass` – Passenger class.
- `Name` – Passenger name.
- `Sex` – Passenger gender.
- `Age` – Passenger age.
- `SibSp` – Number of siblings or spouses aboard.
- `Parch` – Number of parents or children aboard.
- `Fare` – Ticket fare.
- `Embarked` – Port of embarkation.
- `Survived` – Survival outcome (target variable).

**Note:** The columns listed above describe the Titanic dataset. The exact features selected for preprocessing depend on the notebook implementation.

---

## 📖 Concepts Covered

### 1. Feature Splitting

Feature splitting means separating the dataset into:

- **X (Independent Variables):** Input features used by a Machine Learning model.
- **y (Dependent Variable):** The target variable that the model is expected to predict.

For example:

```python
X = df.drop('Survived', axis=1)
y = df['Survived']
```

Here:
- `X` contains the input features.
- `y` contains the survival outcome.

This separation is necessary for supervised Machine Learning workflows.

### 2. Feature Scaling

Feature scaling transforms numerical features into comparable numerical ranges.

Consider two features:

| Feature | Example Value |
|---|---:|
| Age | 25 |
| Fare | 50,000 |

Since these features have different numerical magnitudes, certain algorithms may give more influence to features with larger scales.

Scaling helps reduce this imbalance.

### 3. Standardization

Standardization transforms numerical data so that it generally has:

- Mean approximately equal to 0.
- Standard deviation approximately equal to 1.

**Formula:**

\[
Z = \frac{X-\mu}{\sigma}
\]

Where:

- \(X\) = Original feature value.
- \(\mu\) = Mean of the feature.
- \(\sigma\) = Standard deviation.

Scikit-Learn provides `StandardScaler` for this transformation.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
```

Standardization is useful for algorithms that are sensitive to feature scales.

### 4. Normalization (Min-Max Scaling)

Normalization using Min-Max Scaling transforms values into a specified range, commonly between 0 and 1.

**Formula:**

\[
X_{\text{scaled}} =
\frac{X-X_{\min}}{X_{\max}-X_{\min}}
\]

Where:

- \(X\) = Original feature value.
- \(X_{\min}\) = Minimum feature value.
- \(X_{\max}\) = Maximum feature value.

Scikit-Learn provides `MinMaxScaler` for this transformation.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
```

This technique is useful when a model benefits from features having a fixed numerical range.

---

## ⚙️ Project Workflow

The project focuses on the following preprocessing stages:

### Step 1: Data Loading

- Import the required Python libraries.
- Load the Titanic dataset using Pandas.
- Inspect the dataset and understand its structure.

### Step 2: Feature Splitting

- Identify the independent variables.
- Identify the target variable.
- Separate the input features (X) and target (y).

### Step 3: Feature Scaling

- Understand the numerical ranges of selected features.
- Explore standardization.
- Explore normalization.
- Transform numerical features using appropriate scaling techniques.

### Step 4: Data Preparation

- Review the transformed numerical values.
- Understand how scaling changes feature magnitudes.
- Prepare the separated features for subsequent Machine Learning steps.

---

## 🔄 Standardization vs Normalization

| Aspect | Standardization | Normalization |
|---|---|---|
| Technique | Z-score transformation | Min-Max transformation |
| Typical output | Mean ≈ 0, SD ≈ 1 | Usually 0 to 1 |
| Fixed range | No | Yes |
| Scikit-Learn class | `StandardScaler` | `MinMaxScaler` |
| Outlier sensitivity | Can be affected | Highly sensitive to extreme values |

The choice of scaling technique depends on the dataset, feature distributions, and Machine Learning algorithm.

---

## ⚠️ Important: Avoiding Data Leakage

When a dataset is divided into training and testing subsets, the scaler should be fitted only on the training data.

Correct approach:

```python
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

This ensures that information from the test dataset is not used to calculate the scaling parameters.

**Important:** Feature-target separation (X and y) is different from train-test splitting. They are separate preprocessing operations.

---

## 🔍 Key Observations and Learnings

- Feature splitting separates model inputs from the target variable.
- Feature scaling helps bring numerical features to comparable scales.
- Standardization centers data around zero and scales it using standard deviation.
- Min-Max Scaling transforms values into a specified range.
- Distance-based algorithms, such as K-Nearest Neighbors, are sensitive to feature scales.
- Scaling is also important for many gradient-based algorithms and neural networks.
- Tree-based algorithms generally do not require feature scaling.
- Proper preprocessing helps establish a reliable Machine Learning workflow.

---

## 🛠️ Technologies and Libraries Used

- **Python** – Programming language.
- **Pandas** – Dataset loading and manipulation.
- **NumPy** – Numerical operations.
- **Scikit-Learn** – Feature scaling and preprocessing.
- **Jupyter Notebook / Python** – Development environment.

---

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mani787060/Feature-Scaling-and-Splitting.git
```

### 2. Navigate to the Project Directory

```bash
cd Feature-Scaling-and-Splitting
```

### 3. Install Required Libraries

```bash
pip install pandas numpy scikit-learn jupyter
```

### 4. Run the Notebook or Python File

If the project contains a Jupyter Notebook:

```bash
jupyter notebook
```

If using the Python file, run it with:

```bash
python <your-python-filename>.py
```

Make sure `Titanic-Dataset.csv` is available at the file path specified in the code.

---

## 🚀 Future Improvements

Possible extensions to this project include:

- Compare StandardScaler, MinMaxScaler, and RobustScaler.
- Visualize feature distributions before and after scaling.
- Explore the effect of scaling on different ML algorithms.
- Build a complete preprocessing pipeline using Scikit-Learn.
- Compare model performance with and without feature scaling.
- Experiment with different train-test splitting strategies.

---

## 🏁 Conclusion

Feature Scaling and Feature Splitting are fundamental steps in Machine Learning preprocessing.

Separating independent features from the target variable creates a structured dataset for supervised learning, while scaling helps numerical features work on comparable scales.

Understanding these concepts is essential for building reliable Machine Learning workflows and preparing data for effective model training.

---

**Author:** Mani Ratan

**GitHub Repository:** https://github.com/mani787060/Feature-Scaling-and-Splitting
