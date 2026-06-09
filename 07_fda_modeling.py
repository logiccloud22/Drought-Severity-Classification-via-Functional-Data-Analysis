import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import skfda
from skfda.representation.grid import FDataGrid
from skfda.representation.basis import BSplineBasis
from skfda.preprocessing.dim_reduction import FPCA

# =========================================================
# 1. Data Preparation (USDM 6-Class Standard with PRECTOT)
# =========================================================
def load_and_prep_usdm_data(filepath, sample_size=100000):
    print(f"Reading {filepath}...")
    df = pd.read_csv(filepath)
    
    # Subsample to prevent out-of-memory errors during testing
    # Set sample_size=None when you are ready to run the full dataset
    if sample_size and len(df) > sample_size:
        df = df.sample(sample_size, random_state=42)
    
    # Define USDM bins and corresponding numeric labels
    bins = [-1, 0, 1, 2, 3, 4, 5]
    labels_numeric = [0, 1, 2, 3, 4, 5] 
    
    y = pd.cut(df['score'], bins=bins, labels=labels_numeric).astype(int).values
    X_scalar = df[['SQ_pca']].values
    
    # Extract the 90-day time series columns for each variable
    t2m_cols = [f'T2M_{i}' for i in range(1, 91)]
    ws50_cols = [f'WS50_{i}' for i in range(1, 91)]
    prectot_cols = [f'PRECTOT_{i}' for i in range(1, 91)]
    
    grid_points = np.arange(1, 91)
    
    # Convert matrix data into skfda FDataGrid objects
    fd_t2m = FDataGrid(data_matrix=df[t2m_cols].values, grid_points=grid_points)
    fd_ws50 = FDataGrid(data_matrix=df[ws50_cols].values, grid_points=grid_points)
    fd_prectot = FDataGrid(data_matrix=df[prectot_cols].values, grid_points=grid_points)
    
    return y, X_scalar, fd_t2m, fd_ws50, fd_prectot

# Load datasets (adjust sample_size based on your hardware capacity)
y_train, sq_train, t2m_train, ws50_train, prec_train = load_and_prep_usdm_data("fda_train.csv", sample_size=150000)
y_val, sq_val, t2m_val, ws50_val, prec_val = load_and_prep_usdm_data("fda_val.csv", sample_size=30000)
y_test, sq_test, t2m_test, ws50_test, prec_test = load_and_prep_usdm_data("fda_test.csv", sample_size=30000)

# =========================================================
# 2. Basis Expansion (B-Splines)
# =========================================================
print("\nApplying B-Spline Expansion...")
n_basis = 15
basis = BSplineBasis(n_basis=n_basis, domain_range=(1, 90))

t2m_train_bs = t2m_train.to_basis(basis).coefficients
t2m_test_bs = t2m_test.to_basis(basis).coefficients

ws50_train_bs = ws50_train.to_basis(basis).coefficients
ws50_test_bs = ws50_test.to_basis(basis).coefficients

prec_train_bs = prec_train.to_basis(basis).coefficients
prec_test_bs = prec_test.to_basis(basis).coefficients

# Concatenate all features (Scalar Baseline + Temp + Wind + Precipitation)
X_train_base = np.hstack([sq_train, t2m_train_bs, ws50_train_bs, prec_train_bs])
X_test_base = np.hstack([sq_test, t2m_test_bs, ws50_test_bs, prec_test_bs])

# Standardize the features
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_base)
X_test_sc = scaler.transform(X_test_base)

# =========================================================
# Method 1: FPCA (Unsupervised Dimension Reduction)
# =========================================================
print("\nTraining Method 1: FPCA...")
n_components = 5
fpca = FPCA(n_components=n_components)

t2m_train_pca = fpca.fit_transform(t2m_train.to_basis(basis))
t2m_test_pca = fpca.transform(t2m_test.to_basis(basis))

prec_train_pca = fpca.fit_transform(prec_train.to_basis(basis))
prec_test_pca = fpca.transform(prec_test.to_basis(basis))

X_train_fpca = np.hstack([sq_train, t2m_train_pca, prec_train_pca])
X_test_fpca = np.hstack([sq_test, t2m_test_pca, prec_test_pca])

model_fpca = LogisticRegression(class_weight='balanced', max_iter=2000, n_jobs=-1)
model_fpca.fit(X_train_fpca, y_train)

# =========================================================
# Method 2: GFLM (Global Weight Learning)
# =========================================================
print("Training Method 2: GFLM...")
model_gflm = LogisticRegression(C=0.1, class_weight='balanced', max_iter=2000, n_jobs=-1)
model_gflm.fit(X_train_sc, y_train)

# =========================================================
# Method 3: SDR (Supervised Sliced Inverse Regression)
# =========================================================
print("Training Method 3: SDR (SIR)...")
def multiclass_sir_projection(X, y, n_components=5):
    classes = np.unique(y)
    mu = np.mean(X, axis=0)
    
    # Add a small constant to the diagonal to prevent a singular matrix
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

sir_proj_matrix = multiclass_sir_projection(X_train_sc, y_train, n_components=5)

X_train_sir = X_train_sc @ sir_proj_matrix
X_test_sir = X_test_sc @ sir_proj_matrix

model_sir = LogisticRegression(class_weight='balanced', max_iter=2000, n_jobs=-1)
model_sir.fit(X_train_sir, y_train)

# =========================================================
# Save Models via Joblib
# =========================================================
print("\nSaving Models to disk...")
os.makedirs("saved_models", exist_ok=True)
joblib.dump(model_fpca, 'saved_models/model_fpca.pkl')
joblib.dump(model_gflm, 'saved_models/model_gflm.pkl')
joblib.dump(model_sir, 'saved_models/model_sir.pkl')
joblib.dump(sir_proj_matrix, 'saved_models/sir_projection_matrix.pkl') # Save the projection matrix
print("Models saved successfully in 'saved_models/' directory.")

# =========================================================
# Evaluation Metrics
# =========================================================
def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro')
    print(f"[{name}] Test Accuracy: {acc:.4f} | Test Macro F1: {f1:.4f}")

print("\n--- Final Evaluation on Test Set ---")
evaluate("FPCA", model_fpca, X_test_fpca, y_test)
evaluate("GFLM", model_gflm, X_test_sc, y_test)
evaluate("SDR (SIR)", model_sir, X_test_sir, y_test)

# =========================================================
# Visualization 1: Confusion Matrix Heatmaps (1x3 Layout)
# =========================================================
print("\nGenerating Confusion Matrices Plot...")
fig_cm, axes_cm = plt.subplots(1, 3, figsize=(20, 6))
usdm_labels = ['None', 'D0', 'D1', 'D2', 'D3', 'D4']

models_list = [model_fpca, model_gflm, model_sir]
X_test_list = [X_test_fpca, X_test_sc, X_test_sir]
model_names = ["FPCA", "GFLM", "SDR (SIR)"]

for i, (name, model, X_test) in enumerate(zip(model_names, models_list, X_test_list)):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2, 3, 4, 5])
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=usdm_labels, yticklabels=usdm_labels, 
                ax=axes_cm[i], cbar=False, square=True, 
                annot_kws={"size": 12})
    
    axes_cm[i].set_title(f"({chr(97+i)}) {name} Confusion Matrix", fontsize=14)
    axes_cm[i].set_xlabel("Predicted Class", fontsize=12)
    axes_cm[i].set_ylabel("True Class", fontsize=12)

plt.tight_layout()
plt.show() # Close this plot to continue to the introspection plots

# =========================================================
# Visualization 2: Model Introspection Plots (3 Separate Plots)
# =========================================================
print("Generating Model Introspection Plots (Separated)...")

# ---------------------------------------------------------
# Plot 1 (FPCA): Top 3 Modes of Variation for Temperature
# ---------------------------------------------------------
fig1, ax1 = plt.subplots(figsize=(8, 6))
eigenfunctions = fpca.components_[:3]
eigenfunctions.plot(axes=ax1, linewidth=2.5)

ax1.set_title("FPCA: Top 3 Eigenfunctions of T2M_MAX", fontsize=14)
ax1.set_xlabel("Days (1=Past 90th day, 90=Today)", fontsize=12)
ax1.set_ylabel("Variation Amplitude", fontsize=12)
ax1.legend(['PC 1 (Mean Shift)', 'PC 2 (Trend Shift)', 'PC 3 (Local Variation)'])
ax1.axhline(0, color='black', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Plot 2 (GFLM): T2M_MAX Weight Functions Beta(t) for D4 vs None
# ---------------------------------------------------------
fig2, ax2 = plt.subplots(figsize=(12, 7))

usdm_labels = ['None', 'D0', 'D1', 'D2', 'D3', 'D4']
usdm_colors = ['mediumseagreen', 'gold', 'sandybrown', 'darkorange', 'crimson', 'darkred']

n_basis = 15 

for i in range(6):
    coef_i_t2m = model_gflm.coef_[i, 1 : 1+n_basis] 
    beta_i_fd = skfda.FDataBasis(basis, coef_i_t2m.reshape(1, -1))
    beta_i_fd.plot(axes=ax2, color=usdm_colors[i], linewidth=2.5, label=f'Weight for {usdm_labels[i]}')

ax2.set_title("GFLM: T2M_MAX Weight Functions $\\beta(t)$ for All Classes", fontsize=14)
ax2.set_xlabel("Days (1=Past 90th day, 90=Today)", fontsize=12)
ax2.set_ylabel("Beta Weight", fontsize=12)
ax2.legend()
ax2.axhline(0, color='black', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Plot 3 (SDR): 1st Effective Dimension Reduction (EDR) Direction
# ---------------------------------------------------------
fig3, ax3 = plt.subplots(figsize=(8, 6))

edr_1 = sir_proj_matrix[:, 0]
edr1_t2m = edr_1[1 : 1+n_basis]
edr1_prec = edr_1[1+(2*n_basis) : 1+(3*n_basis)]

edr1_t2m_fd = skfda.FDataBasis(basis, edr1_t2m.reshape(1, -1))
edr1_prec_fd = skfda.FDataBasis(basis, edr1_prec.reshape(1, -1))

edr1_t2m_fd.plot(axes=ax3, color='crimson', linewidth=2.5, label='T2M_MAX EDR Projection')
edr1_prec_fd.plot(axes=ax3, color='dodgerblue', linewidth=2.5, label='PRECTOT EDR Projection')

ax3.set_title("SDR: 1st Effective Dimension Direction", fontsize=14)
ax3.set_xlabel("Days (1=Past 90th day, 90=Today)", fontsize=12)
ax3.set_ylabel("Projection Weight", fontsize=12)
ax3.legend()
ax3.axhline(0, color='black', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

print("All processes completed successfully!")