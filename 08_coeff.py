import joblib

# ==========================================
# 1. Load the saved GFLM model
# ==========================================
model_gflm = joblib.load('saved_models/model_gflm.pkl')

# Check coefficient matrix shape (Expected: 6 classes, 46 features)
all_coefs = model_gflm.coef_
print(f"Coef Matrix Shape (Classes, Features): {all_coefs.shape}")

# ==========================================
# 2. Extract coefficients for a specific class
# ==========================================
n_basis = 15

# Target class: D4 (Exceptional Drought), index 5
class_idx = 5

print("\n--- Equation Coefficients for D4 (Exceptional) ---")

# (A) Intercept (\alpha_c)
alpha_D4 = model_gflm.intercept_[class_idx]
print(f"Intercept (Alpha): {alpha_D4:.4f}")

# (B) Scalar coefficient for SQ_pca (index 0, \gamma_c)
gamma_D4 = all_coefs[class_idx, 0]
print(f"Scalar Coef (Gamma): {gamma_D4:.4f}")

# (C) 15 B-Spline coefficients for T2M_MAX (indices 1-15, \hat{w}_{1cj})
w_t2m_D4 = all_coefs[class_idx, 1 : 1+n_basis]
print(f"T2M_MAX Basis Coefs:\n{w_t2m_D4}")

# (D) 15 B-Spline coefficients for WS50M (indices 16-30, \hat{w}_{2cj})
w_ws50m_D4 = all_coefs[class_idx, 1+n_basis : 1+(2*n_basis)]
print(f"WS50M Basis Coefs:\n{w_ws50m_D4}")

# (E) 15 B-Spline coefficients for PRECTOT (indices 31-45, \hat{w}_{3cj})
w_prec_D4 = all_coefs[class_idx, 1+(2*n_basis) : 1+(3*n_basis)]
print(f"PRECTOT Basis Coefs:\n{w_prec_D4}")