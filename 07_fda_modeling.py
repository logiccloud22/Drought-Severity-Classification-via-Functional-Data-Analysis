import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import skfda
from skfda.representation.grid import FDataGrid
from skfda.representation.basis import BSplineBasis
from skfda.preprocessing.dim_reduction import FPCA

# =========================================================
# 1. Data Preparation (USDM 6-Class Standard)
# =========================================================
def load_and_prep_usdm_data(filepath):
    df = pd.read_csv(filepath)
    
    # USDM bins and numeric labels
    bins = [-1, 0, 1, 2, 3, 4, 5]
    labels_numeric = [0, 1, 2, 3, 4, 5] 
    
    # Target variable binning
    y = pd.cut(df['score'], bins=bins, labels=labels_numeric).astype(int).values
    X_scalar = df[['SQ_pca']].values
    
    # Extract 90-day timeseries columns
    t2m_cols = [f'T2M_{i}' for i in range(1, 91)]
    ws50_cols = [f'WS50_{i}' for i in range(1, 91)]
    prectot_cols = [f'PRECTOT_{i}' for i in range(1, 91)]
    
    grid_points = np.arange(1, 91)
    
    # Convert to functional data objects
    fd_t2m = FDataGrid(data_matrix=df[t2m_cols].values, grid_points=grid_points)
    fd_ws50 = FDataGrid(data_matrix=df[ws50_cols].values, grid_points=grid_points)
    fd_prectot = FDataGrid(data_matrix=df[prectot_cols].values, grid_points=grid_points)
    
    return y, X_scalar, fd_t2m, fd_ws50, fd_prectot

print("Loading data...")
y_train, sq_train, t2m_train, ws50_train, prec_train = load_and_prep_usdm_data("fda_train.csv")
y_val, sq_val, t2m_val, ws50_val, prec_val = load_and_prep_usdm_data("fda_val.csv")
y_test, sq_test, t2m_test, ws50_test, prec_test = load_and_prep_usdm_data("fda_test.csv")

# =========================================================
# 2. Basis Expansion (B-Splines)
# =========================================================
print("Applying B-Spline Expansion...")
n_basis = 15
basis = BSplineBasis(n_basis=n_basis, domain_range=(1, 90))

# Convert to basis coefficients
t2m_train_bs = t2m_train.to_basis(basis).coefficients
t2m_test_bs = t2m_test.to_basis(basis).coefficients

ws50_train_bs = ws50_train.to_basis(basis).coefficients
ws50_test_bs = ws50_test.to_basis(basis).coefficients

prec_train_bs = prec_train.to_basis(basis).coefficients
prec_test_bs = prec_test.to_basis(basis).coefficients

# Combine all features (Scalar + Temp + Wind + Precip)
X_train_base = np.hstack([sq_train, t2m_train_bs, ws50_train_bs, prec_train_bs])
X_test_base = np.hstack([sq_test, t2m_test_bs, ws50_test_bs, prec_test_bs])

# Standardize features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_base)
X_test_sc = scaler.transform(X_test_base)

# =========================================================
# Method 1: FPCA (Filtering-based)
# =========================================================
print("Training FPCA...")
n_components = 5
fpca = FPCA(n_components=n_components)

t2m_train_pca = fpca.fit_transform(t2m_train.to_basis(basis))
t2m_test_pca = fpca.transform(t2m_test.to_basis(basis))

prec_train_pca = fpca.fit_transform(prec_train.to_basis(basis))
prec_test_pca = fpca.transform(prec_test.to_basis(basis))

X_train_fpca = np.hstack([sq_train, t2m_train_pca, prec_train_pca])
X_test_fpca = np.hstack([sq_test, t2m_test_pca, prec_test_pca])

model_fpca = LogisticRegression(class_weight='balanced', max_iter=2000)
model_fpca.fit(X_train_fpca, y_train)

# =========================================================
# Method 2: GFLM
# =========================================================
print("Training GFLM...")
model_gflm = LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000)
model_gflm.fit(X_train_sc, y_train)

# =========================================================
# Method 3: SDR (Sliced Inverse Regression)
# =========================================================
print("Training SDR (SIR)...")
def multiclass_sir_projection(X, y, n_components=5):
    classes = np.unique(y)
    mu = np.mean(X, axis=0)
    # Add small constant to diagonal to prevent singular matrix
    cov_X = np.cov(X, rowvar=False) + np.eye(X.shape[1]) * 1e-5
    inv_cov_X = np.linalg.inv(cov_X)
    
    cov_slice = np.zeros_like(cov_X)
    for c in classes:
        Xc = X[y == c]
        if len(Xc) > 0:
            pc = len(Xc) / len(y)
            muc = np.mean(Xc, axis=0)
            diff = muc - mu
            cov_slice += pc * np.outer(diff, diff)
            
    mat = inv_cov_X @ cov_slice
    eigenvalues, eigenvectors = np.linalg.eigh(mat)
    idx = np.argsort(eigenvalues)[::-1]
    
    return eigenvectors[:, idx[:n_components]]

# Extract Effective Dimension Reduction (EDR) directions
sir_proj_matrix = multiclass_sir_projection(X_train_sc, y_train, n_components=5)

X_train_sir = X_train_sc @ sir_proj_matrix
X_test_sir = X_test_sc @ sir_proj_matrix

model_sir = LogisticRegression(class_weight='balanced', max_iter=2000)
model_sir.fit(X_train_sir, y_train)

# =========================================================
# Evaluation
# =========================================================
def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')
    print(f"[{name}] Test Accuracy: {acc:.4f} | Test Macro F1: {f1:.4f}")

print("\n--- Final Evaluation ---")
evaluate("FPCA", model_fpca, X_test_fpca, y_test)
evaluate("GFLM", model_gflm, X_test_sc, y_test)
evaluate("SDR (SIR)", model_sir, X_test_sir, y_test)

# =========================================================
# Visualization: Confusion Matrices
# =========================================================
print("Generating Confusion Matrices...")
def plot_confusion_matrices(models, X_tests, y_test, names):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    usdm_labels = ['None', 'D0', 'D1', 'D2', 'D3', 'D4']
    
    for i, (name, model, X_test) in enumerate(zip(names, models, X_tests)):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4, 5])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                    xticklabels=usdm_labels, yticklabels=usdm_labels, 
                    ax=axes[i], cbar=False, square=True, 
                    annot_kws={"size": 12})
        
        axes[i].set_title(f"({chr(97+i)}) {name} Confusion Matrix", fontsize=14)
        axes[i].set_xlabel("Predicted Class", fontsize=12)
        axes[i].set_ylabel("True Class", fontsize=12)

    plt.tight_layout()
    plt.show()

models_list = [model_fpca, model_gflm, model_sir]
X_test_list = [X_test_fpca, X_test_sc, X_test_sir]
model_names = ["FPCA", "GFLM", "SDR (SIR)"]

plot_confusion_matrices(models_list, X_test_list, y_test, model_names)