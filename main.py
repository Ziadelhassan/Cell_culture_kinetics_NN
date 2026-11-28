import os

from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import pandas as pd
import src.functions as sf
from src.constants import EPOCHS, Param_Grid, n_Folds_Optimal, n_folds_one_factor

# 1. Load and split the dataset
report_fit = sf.make_fit_progress()
x, y, _, targets = sf.load_dataset()
x_train, x_test, y_train, y_test = sf.split_dataset(x, y)

# 2. Select hyperparameters using the tuning holdout
df_grid = sf.run_grid_search(
    x_train, y_train, x_test, y_test, targets,
    epochs=EPOCHS,
    on_fit_complete=report_fit,)
optimal_params, df_grid_summary = sf.get_optimal_hyperparameters(df_grid)

print("\nTop five grid-search configurations")
print(df_grid_summary.head(5).to_string(index=False))
print("\nOptimal hyperparameters")
print(optimal_params)

# 3. Evaluate the selected configuration with four-fold cross-validation
print("\nRunning four-fold cross-validation...")
df_folds, df_cv_summary, df_losses = sf.run_cross_validation(
    x_train, y_train, targets, optimal_params,
    n_splits=n_Folds_Optimal,
    epochs=EPOCHS,
    verbose=False,
    on_fit_complete=report_fit,)

sf.save_results(df_folds, "02_table_4_fold_metrics.csv")
sf.save_results(df_cv_summary, "03_table_4_fold_summary.csv")
sf.save_results(df_losses, "04_table_4_fold_losses.csv")
sf.plot_cv_losses(df_losses)

print("\nFour-fold summary")
print(df_cv_summary.to_string(index=False, float_format=lambda value: f"{value:.4g}"))

# 4. Run the one-factor-at-a-time comparisons
# Evaluate the three-fold baseline once and reuse it in each comparison.
print("\nRunning the three-fold baseline...")
_, df_baseline, _ = sf.run_cross_validation(
    x_train, y_train, targets, optimal_params,
    n_splits=n_folds_one_factor,
    epochs=EPOCHS,
    verbose=False,
    on_fit_complete=report_fit,)
sf.save_results(df_baseline, "05_table_3_fold_baseline.csv", float_format="%.4g")

sf.run_one_factor_comparisons(
    x_train, y_train,targets,optimal_params,df_baseline,
    n_splits=n_folds_one_factor,epochs=EPOCHS,on_fit_complete=report_fit,)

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

# Create the polynomial model pipeline and optimize the hyperparameters
print("\nRunning polynomial regression grid search...", flush=True)
df_poly, df_summary = sf.run_polynomial_grid_search(
    x_train, y_train, targets,
    n_splits=n_Folds_Optimal,
    on_fit_complete=report_fit
)
sf.save_results(df_poly, "11_table_poly_results.csv", float_format="%.4g")
sf.save_results(df_summary, "12_table_poly_summary.csv", float_format="%.4g")
sf.plot_poly_validation_curves(df_poly, targets,"figure_02_validation_curve_poly.png")
print()
# 5. Compare with polynomial regression
model = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(include_bias=False),
    LinearRegression())

# Set to test degree 1 to 8
param_grid = dict(polynomialfeatures__degree=[i for i in range(1, 9)])

# Build a scoring dictionary: overall average + each individual target
scoring = {"overall": "neg_root_mean_squared_error"}
for i, name in enumerate(targets):
    scoring[name] = sf.make_target_scorer(i)

model_gscv = GridSearchCV(
    model,
    param_grid=param_grid,
    cv=4,
    scoring=scoring,
    refit="overall",  # Picks the best degree based on the overall average RMSE
    return_train_score=True)

model_gscv.fit(x_train, y_train)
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

# Flip negative RMSE back to positive RMSE for readability (leave std positive)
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
    rmse_train = -df_poly.loc[:, f"mean_train_{name}"].to_numpy()
    rmse_valid = -df_poly.loc[:, f"mean_test_{name}"].to_numpy()
    color = COLORS[idx % len(COLORS)]

    # Split "Specific Growth Rate [d^-1]" into title="Specific Growth Rate" and unit="[d^-1]"
    if name == "overall":
        title = "Overall (Combined)"
        ylabel = "RMSE"
    elif "[" in str(name):
        title, unit = str(name).split("[", 1)
        title = title.strip()
        ylabel = f"RMSE [{unit}"
    else:
        title = str(name)
        ylabel = "RMSE"

    ax.plot(degrees[:plot_n], rmse_train[:plot_n], label="Train", color=color, linestyle="-", marker="o", markersize=4)
    ax.plot(degrees[:plot_n], rmse_valid[:plot_n], label="Valid", color=color, linestyle="--", marker="s", markersize=4)

    ax.set_title(title, fontsize=fontsize_title, fontweight="bold")
    ax.set_xlabel("Polynomial Degree", fontsize=fontsize_xy_label)
    ax.set_ylabel(ylabel, fontsize=fontsize_xy_label)
    ax.tick_params(axis="both", which="major", labelsize=fontsize_ticks)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=fontsize_legend)
fig.savefig(os.path.join("figures", "figure_1_validation_curve_poly.png"))
plt.close(fig)