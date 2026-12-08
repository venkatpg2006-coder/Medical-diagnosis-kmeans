# Medical Diagnosis using K-Means Clustering

An unsupervised machine learning project that clusters patients into risk groups (Low, Medium, High) based on clinical health indicators using a from-scratch K-Means implementation.

## Features
- Custom K-Means implementation using NumPy (no sklearn KMeans)
- 500 patient records with 8 clinical features
- 3 risk clusters: Low Risk, Medium Risk, High Risk
- Multi-panel visualizations: PCA scatter, Glucose vs BMI, Age vs Insulin, Convergence, Elbow Method, Cluster Distribution
- Purity score evaluation against ground truth labels

## Dataset Features

| Feature | Description | Unit |
|---|---|---|
| glucose | Blood glucose level | mg/dL |
| blood_pressure | Diastolic blood pressure | mmHg |
| insulin | Serum insulin | μU/mL |
| bmi | Body mass index | kg/m² |
| age | Patient age | years |
| skin_thickness | Triceps skin fold | mm |
| pregnancies | Number of pregnancies | count |
| dpf | Diabetes pedigree function | score |

## Results
- K = 3 clusters
- Purity Score: ~89%
- WCSS converges within ~15 iterations

## Setup

Install dependencies:
```
pip install -r requirements.txt
```

Generate the dataset:
```
python generate_dataset.py
```

Run the analysis:
```
python medical_diagnosis.py
```

## Project Structure
```
medical-diagnosis-kmeans/
├── kmeans.py               # From-scratch KMeans (NumPy only)
├── medical_diagnosis.py    # Main analysis + visualizations
├── generate_dataset.py     # Synthetic dataset generator
├── medical_dataset.csv     # Pre-generated dataset (500 records)
├── requirements.txt
└── README.md
```

## Tech Stack
- Python, NumPy, Pandas, Matplotlib, Scikit-learn (PCA + preprocessing only)
- Custom K-Means from scratch

![Results](results.png)
