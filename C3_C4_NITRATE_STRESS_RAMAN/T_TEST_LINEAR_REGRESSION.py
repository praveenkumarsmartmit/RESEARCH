# ---------- T-TEST ------------------

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ********  RAW DATA & GROUP MEDIANS ********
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
    raman_np = np.asarray(raman)
    raman_arr = raman_np.flatten() if raman_np.ndim > 1 else raman_np
    chem_np = np.asarray(chem)
    chem_arr = chem_np.flatten() if chem_np.ndim > 1 else chem_np
    
    r_medians.append(np.median(raman_arr))
    c_medians.append(np.median(chem_arr))

X = np.array(r_medians)
y = np.array(c_medians)

#  ********** FIT STATSMODELS **************
X_with_intercept = sm.add_constant(X)
model = sm.OLS(y, X_with_intercept)
results = model.fit()

# ********* EXTRACT RESULTS *********************
slope_coef = results.params[1]
slope_stderr = results.bse[1]
slope_t_stat = results.tvalues[1]
slope_p_value = results.pvalues[1]  #  t-test p-value for the slope

r2 = results.rsquared
rmse = np.sqrt(results.mse_resid) 

# *********  PRINT SUMMARY & RESULTS  *********
print("--- Slope Coefficient T-Test Results (Statsmodels) ---")
print(f"Total Samples (n):      {int(results.nobs)}")
print(f"Model R²:               {r2:.4f}")
print(f"Model RMSE:             {rmse:.4f}")
print(f"Slope Coefficient (β₁): {slope_coef:.4f}")
print(f"Slope Standard Error:   {slope_stderr:.4f}")
print(f"Slope t-Statistic:      {slope_t_stat:.4f}")
print(f"Slope P-Value:          {slope_p_value:.4f}")
print(f"Significance:           {'SIGNIFICANT' if slope_p_value < 0.05 else 'NOT SIGNIFICANT'}")
print("\n" + "="*50 + "\n")
print(results.summary())
