import src.functions as sf  # This allows you to access functions from functions.py using sf.function_name()
from src.constants import *

x, y, features, targets = sf.load_dataset()

print("Input shape:", x.shape)
print("Target shape:", y.shape)
print("Features:", list(features))
print("Targets:", list(targets))

x_train, x_test, y_train, y_test = sf.split_dataset(x, y)

print("Training input shape:", x_train.shape)
print("Testing input shape:", x_test.shape)

# Baseline grid search
df_grid = sf.run_grid_search(x_train, y_train, x_test, y_test, targets,epochs=400)

# Select optimal hyperparameters
optimal_params, df_summary = sf.get_optimal_hyperparameters(df_grid)

print("\nGrid search summary:")
print(df_summary)

print("\nOptimal hyperparameters:")
print(optimal_params)

df_folds, df_cv_summary, df_losses = sf.run_cross_validation(x_train,y_train,targets,optimal_params,n_splits=4,epochs=400)

print("\nCross-validation results for each fold:")
print(df_folds)

print("\nCross-validation mean and standard deviation:")
print(df_cv_summary)

sf.plot_cv_losses(df_losses)

