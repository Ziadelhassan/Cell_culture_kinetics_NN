import os

from sklearn.model_selection import GridSearchCV, KFold
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import pandas as pd
import src.functions as sf
from src.constants import EPOCHS, Param_Grid, n_Folds_Optimal, n_folds_one_factor, Random_Seed, Valid_Frac
import random
import numpy as np
import torch
from src.classes import FullyConnectedNeuralNetwork

report_fit = sf.make_fit_progress()

# Load and split the dataset.
x, y, _, targets = sf.load_dataset()
x_train, x_test, y_train, y_test = sf.split_dataset(x, y)

# Rank the grid-search configurations using an internal validation split
df_grid = sf.run_grid_search(x_train, y_train, x_test, y_test, targets, epochs=EPOCHS,on_fit_complete=report_fit,)
optimal_params, df_grid_summary = sf.get_optimal_hyperparameters(df_grid)
print("\nTop five grid-search configurations")
print(df_grid_summary.head(5).to_string(index=False))
print("\nOptimal hyperparameters")
print(optimal_params)

# Evaluate the winning configuration with four-fold cross-validation.
print("\nRunning four-fold cross-validation...")
df_folds, df_cv_summary, df_losses = sf.run_cross_validation(x_train, y_train, targets, optimal_params,n_splits=n_Folds_Optimal,epochs=EPOCHS,verbose=False,on_fit_complete=report_fit,)

sf.save_results(df_folds, "02_table_4_fold_metrics.csv")
sf.save_results(df_cv_summary, "03_table_4_fold_summary.csv")
sf.save_results(df_losses, "04_table_4_fold_losses.csv")
sf.plot_cv_losses(df_losses)

print("\nFour-fold summary")
print(df_cv_summary.to_string(index=False,float_format="%.4g"))

# Run the three-fold baseline once and reuse it in each comparison.
print("\nRunning the three-fold baseline...")
_, df_baseline, _ = sf.run_cross_validation(
    x_train, y_train, targets, optimal_params,
    n_splits=n_folds_one_factor,
    epochs=EPOCHS,
    verbose=False,
    on_fit_complete=report_fit,)
sf.save_results(df_baseline, "05_table_3_fold_baseline.csv", float_format="%.4g")

# Change one hyperparameter at a time.
comparisons = sf.comparison_values(optimal_params)

for table_number, (parameter, values) in enumerate(comparisons.items(), start=6):
    baseline_value = optimal_params[parameter]
    results = []

    print(f"\nComparing {parameter}...", flush=True)

    for value in values:
        if value == baseline_value:
            summary = df_baseline
        else:
            params = optimal_params.copy()
            params[parameter] = value

            _, summary, _ = sf.run_cross_validation(
                x_train, y_train, targets, params,
                n_splits=n_folds_one_factor,
                epochs=EPOCHS,
                verbose=False,
                on_fit_complete=report_fit,
            )

        results.append(summary.assign(**{parameter: str(value)}))

    df_comparison = pd.concat(results, ignore_index=True)
    df_comparison.insert(0, parameter, df_comparison.pop(parameter))

    filename = f"{table_number:02d}_table_{parameter}_3_fold.csv"
    sf.save_results(df_comparison, filename, float_format="%.4g")
    sf.print_comparison(parameter, df_comparison, values, baseline_value, targets)

#test the combined one factor at a time configuration using 4 fold cv
combined_params=optimal_params.copy()
combined_params["learning_rate"]=0.03
combined_params["batch_size"]=512
print("\nRunning four fold CV for the combined one factor at a time configuration...")
df_combined_folds, df_combined_summary, df_combined_losses = sf.run_cross_validation(x_train, y_train, targets, combined_params, n_splits=4,epochs=EPOCHS,verbose=False,on_fit_complete=report_fit,)
sf.save_results(df_combined_folds, "13_table_combined_ofat_4_fold_metrics.csv")
sf.save_results(df_combined_summary, "14_table_combined_ofat_4_fold_summary.csv")
sf.save_results(df_combined_losses, "15_table_combined_ofat_4_fold_losses.csv")
print("\nCombined OFAT four-fold summary")
print(df_combined_summary.to_string(index=False, float_format=lambda value: f"{value:.4g}"))

# Polynomial model pipeline
model = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(include_bias=False),
    LinearRegression()
)

# Set to test degree 1 to 8
param_grid = dict(polynomialfeatures__degree=[i for i in range(1, 9)])

# Build a scoring dictionary: overall average + each individual target
scoring = {"overall": sf.make_overall_nrmse_scorer()}
for i, name in enumerate(targets):
    scoring[name] = sf.make_target_scorer(i)

model_gscv = GridSearchCV(
    model,
    param_grid=param_grid,
    cv=KFold(n_splits=4, shuffle=True, random_state=Random_Seed),
    scoring=scoring,
    refit="overall",  #Picks the best degree based on the overall average NRMSE
    return_train_score=True
)

model_gscv.fit(x_train, y_train)
#display the selected polynomial degree
print("\nBest polynomial degree:")
print(model_gscv.best_params_)
print("\nBest overall polynomial CV NRMSE:")
print(-model_gscv.best_score_)
#get the individual fold results for the selected degree
best_index = model_gscv.best_index_
cv_results = model_gscv.cv_results_
print("\nPolynomial model four fold CV results")
for target in targets:
    fold_scores = []
    for fold in range(4):
        score = -cv_results[f"split{fold}_test_{target}"][best_index]
        fold_scores.append(score)
    print(f"{target}: "f"NRMSE = {sum(fold_scores) / 4:.4f}")
df_poly = pd.DataFrame(model_gscv.cv_results_)

# View test scores for each target
columns_view = (
    ["rank_test_overall", "param_polynomialfeatures__degree", "mean_test_overall", "std_test_overall"]
    + [f"mean_test_{name}" for name in targets]
)
filename = f"11_table_poly_results.csv"
sf.save_results(df_poly, filename, float_format="%.4g")

# Create another table with summary results
summary_cols = ["param_polynomialfeatures__degree"]

# Add mean and std for 'overall' and each of the 3 targets (excludes split0, split1, etc.)
metric_names = ["overall"] + list(targets)
for name in metric_names:
    summary_cols.extend([f"mean_test_{name}", f"std_test_{name}"])

df_summary = df_poly.loc[:, summary_cols].copy()

# Flip negative NRMSE back to positive NRMSE for readability (leave std positive)
mean_cols = [f"mean_test_{name}" for name in metric_names]
df_summary[mean_cols] = -df_summary[mean_cols]

filename = f"12_table_poly_summary.csv"
sf.save_results(df_summary, filename, float_format="%.4g")

# Plot the RMSE of the polynomial models
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
FIG_WIDTH = 18.0 / 2.54
FIG_HEIGHT = 14.0 / 2.54

fontsize_title = 12
fontsize_xy_label = 11
fontsize_ticks = 10
fontsize_legend = 10

plot_n = 9
degrees = df_poly.loc[:, "param_polynomialfeatures__degree"].to_numpy()

fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=200, layout="constrained")
axes = axes.flatten()

series_to_plot = ["overall"] + list(targets)

for idx, name in enumerate(series_to_plot):
    ax = axes[idx]
    nrmse_train = -df_poly.loc[:, f"mean_train_{name}"].to_numpy()
    nrmse_valid = -df_poly.loc[:, f"mean_test_{name}"].to_numpy()
    color = COLORS[idx % len(COLORS)]

    # Split "Specific Growth Rate [d^-1]" into title="Specific Growth Rate" and unit="[d^-1]"
    if name == "overall":
        title = "Overall (Combined)"
        ylabel = "NRMSE"
    elif "[" in str(name):
        title, unit = str(name).split("[", 1)
        title = title.strip()
        ylabel = f"NRMSE [{unit}"
    else:
        title = str(name)
        ylabel = "NRMSE"

    ax.plot(degrees[:plot_n], nrmse_train[:plot_n], label="Train", color=color, linestyle="-", marker="o", markersize=4)
    ax.plot(degrees[:plot_n], nrmse_valid[:plot_n], label="Valid", color=color, linestyle="--", marker="s", markersize=4)

    ax.set_title(title, fontsize=fontsize_title, fontweight="bold")
    ax.set_xlabel("Polynomial Degree", fontsize=fontsize_xy_label)
    ax.set_ylabel(ylabel, fontsize=fontsize_xy_label)
    ax.tick_params(axis="both", which="major", labelsize=fontsize_ticks)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=fontsize_legend)
os.makedirs(sf.Figures_Path, exist_ok=True)
fig.savefig(os.path.join(sf.Figures_Path, "figure_02_validation_curve_poly.png"))
plt.close(fig)

#evaluate untouched test set
print("\nRunning final test-set evaluation...")
random.seed(Random_Seed)
np.random.seed(Random_Seed)
torch.manual_seed(Random_Seed)
#Train the selected neural network using all dev data
final_nn = FullyConnectedNeuralNetwork(epochs=EPOCHS,valid_frac=Valid_Frac,random_state=Random_Seed,**optimal_params)
final_nn.fit(x_train, y_train)
y_pred_nn=final_nn.predict(x_test)
nn_test_metrics=pd.DataFrame(sf.calculate_metrics(y_test, y_pred_nn, targets))
nn_test_metrics.insert(0, "model", "Neural Network")
y_pred_poly = model_gscv.best_estimator_.predict(x_test)
poly_test_metrics = pd.DataFrame(sf.calculate_metrics(y_test, y_pred_poly, targets))
poly_test_metrics.insert(0, "model", "Polynomial Regression")

#results:
df_test_comparison = pd.concat([nn_test_metrics, poly_test_metrics],ignore_index=True)
sf.save_results(df_test_comparison, "16_table_final_test_comparison.csv")
print("\nFinal holdout test set comparison")
print(df_test_comparison.to_string(index=False, float_format="%.4g"))