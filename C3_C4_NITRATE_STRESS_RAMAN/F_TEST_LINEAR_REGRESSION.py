
# ---------- F-TEST ------------------

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ********* RAW DATA & GROUP MEDIANS *********
data_map = [
    ("1d DPT +N", chem1_11.iloc[:, 0].values, np.asarray(yafad_d1_df_n)), 
    ("2d DPT +N", chem2_11.iloc[:, 0].values, np.asarray(yafad_d2_df_n)),
    ("3d DPT +N", chem3_11.iloc[:, 0].values, np.asarray(yafad_d3_df_n)),
    ("1d DPT -N", chem4_11.iloc[:, 0].values, np.asarray(yanad_d1_df_n)),
    ("2d DPT -N", chem5_11.iloc[:, 0].values, np.asarray(yanad_d2_df_n)),
    ("3d DPT -N", chem6_11.iloc[:, 0].values, np.asarray(yanad_d3_df_n)),
]

r_medians = []
c_medians = []

for label, chem, raman in data_map:
    raman_arr = raman.flatten() if raman.ndim > 1 else raman
    chem_arr = np.asarray(chem)
    r_medians.append(np.median(raman_arr))
    c_medians.append(np.median(chem_arr))

X = np.array(r_medians)
y = np.array(c_medians)

#  ********** FIT STATSMODELS **************
X_with_intercept = sm.add_constant(X)
model = sm.OLS(y, X_with_intercept)
results = model.fit()

# ********* EXTRACT RESULTS *********************
r2 = results.rsquared
f_stat = results.fvalue
p_value = results.f_pvalue         # F-test p-value
rmse = np.sqrt(results.mse_resid) 

# *********  PRINT SUMMARY & RESULTS  *********
print("--- F-Test Results (Statsmodels) ---")
print(f"Total Samples (n): {int(results.nobs)}")
print(f"Model R²:          {r2:.4f}")
print(f"Model RMSE:        {rmse:.4f}")
print(f"F-Statistic:       {f_stat:.4f}")
print(f"P-Value:           {p_value:.4f}")
print(f"Significance:      {'SIGNIFICANT' if p_value < 0.05 else 'NOT SIGNIFICANT'}")
print("\n" + "="*50 + "\n")
print(results.summary())
