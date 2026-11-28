import os

import pandas as pd
import src.functions as sf
from src.constants import EPOCHS, Param_Grid, n_Folds_Optimal, n_folds_one_factor

report_fit = sf.make_fit_progress()

# Load and split the dataset.
x, y, _, targets = sf.load_dataset()
x_train, x_test, y_train, y_test = sf.split_dataset(x, y)

# Rank the grid-search configurations on the tuning holdout.
df_grid = sf.run_grid_search(
    x_train, y_train, x_test, y_test, targets,
    epochs=EPOCHS,
    on_fit_complete=report_fit,)
optimal_params, df_grid_summary = sf.get_optimal_hyperparameters(df_grid)
print("\nTop five grid-search configurations")
print(df_grid_summary.head(5).to_string(index=False))
print("\nOptimal hyperparameters")
print(optimal_params)

# Evaluate the winning configuration with four-fold cross-validation.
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