import random
import os
import torch
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from itertools import count
from math import prod
from matplotlib.ticker import MultipleLocator

from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split, ParameterGrid, KFold, GridSearchCV
from .classes import FullyConnectedNeuralNetwork
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from .constants import (Dataset_Path,Random_Seed,Test_Size,Tables_Path,Param_Grid,EPOCHS,n_Folds_Optimal,n_folds_one_factor,Valid_Frac,
    Figures_Path, Figure_width, Figure_height, Fontsize_xy_label, Fontsize_ticks, Fontsize_legend, Fontsize_title, poly_max_degree)

# ---------------------------------------------------------
# Progress bar
# ---------------------------------------------------------
def progress_bar(c_iter, n_iters, n_updates=1000, length_bar=20):
    update_every = max(1, round(n_iters / n_updates))
    if c_iter % update_every == 0:
        progress = c_iter / n_iters
        length_fill = round(length_bar * progress)
        length_void = length_bar - length_fill
        sys.stdout.write(f"\r{progress:6.0%} [" + length_fill * "=" + length_void * " " + "]")
        sys.stdout.flush()


def make_fit_progress():
    n_grid_fits = prod(len(values) for values in Param_Grid.values())

    # Three alternative activations and four alternatives per other parameter.
    n_alternatives = 3 + 4 * 4
    n_three_fold_fits = n_folds_one_factor * (1 + n_alternatives)

    # Polynomial model: one fit per degree per fold, plus the final refit.
    n_poly_fits = poly_max_degree * n_Folds_Optimal + 1

    total_fits = n_grid_fits + n_Folds_Optimal + n_three_fold_fits + n_poly_fits
    fit_counter = count(start=1)

    def report_fit():
        progress_bar(next(fit_counter), total_fits)

    return report_fit


# ---------------------------------------------------------
# Dataset loading and preparation
# ---------------------------------------------------------
def load_dataset():
    df=pd.read_csv(Dataset_Path)
    features=df.columns[3:]
    targets=df.columns[:3]

    x=df.loc[:,features].to_numpy()
    y=df.loc[:,targets].to_numpy()
    return x,y,features,targets


def split_dataset(x, y):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=Test_Size, random_state=Random_Seed)
    return x_train, x_test, y_train, y_test

# ---------------------------------------------------------
# Performance metrics and saving results
# ---------------------------------------------------------
def calculate_metrics(y_actual, y_pred, targets):
    # Calculate the interquartile range (IQR)
    iqr = np.quantile(y_actual, q=0.75, axis=0) - np.quantile(y_actual, q=0.25, axis=0)
    records=[]

    #calculate metrics for each target
    for j, target in enumerate(targets):
        rmse = np.sqrt(np.mean((y_actual[:, j] - y_pred[:, j])**2))
        nrmse=rmse/iqr[j]
        records.append({"target": target, "RMSE": rmse, "NRMSE": nrmse})

    return records


def save_results(df, filename, float_format=None):
    os.makedirs(Tables_Path, exist_ok=True)
    filepath = os.path.join(Tables_Path, filename)
    df.to_csv(filepath, index=False, float_format=float_format)
    return filepath

# ---------------------------------------------------------
# Neural network grid search
# ---------------------------------------------------------
def run_grid_search(x_train, y_train, x_test, y_test, targets,param_grid=Param_Grid, epochs=EPOCHS, on_fit_complete=None):
    # Split the training data into grid-search training and validation sets.
    x_search_train, x_search_valid, y_search_train, y_search_valid = train_test_split(x_train, y_train, test_size=0.2, random_state=Random_Seed)
    grid=list(ParameterGrid(param_grid))
    n_iters=len(grid)
    param_keys=list(param_grid.keys())
    records=[]

    print(f"Starting baseline grid search ({n_iters} combinations)...")
    for c_iter, hyperparameters in enumerate(grid, start=1):

        # set random seeds
        random.seed(Random_Seed)
        np.random.seed(Random_Seed)
        torch.manual_seed(Random_Seed)

        # Create and train model
        model = FullyConnectedNeuralNetwork(epochs=epochs, valid_frac=Valid_Frac, random_state=Random_Seed, **hyperparameters)
        model.fit(x_search_train, y_search_train)
        y_pred = model.predict(x_search_valid)

        # Calculate performance metrics.
        metrics = calculate_metrics(y_search_valid, y_pred, targets)

        # Store results
        for m in metrics:
            row = {k: hyperparameters[k] for k in param_keys}
            row.update(m)
            records.append(row)
        # Save results after each combination.
        df_export = pd.DataFrame(records)
        save_results(df_export, "01_table_grid_search.csv")
        if on_fit_complete is None:
            progress_bar(c_iter, n_iters)
        else:
            on_fit_complete()
    print()
    return df_export


def get_optimal_hyperparameters(df_grid):
    df_summary = df_grid.groupby(list(Param_Grid.keys()), as_index=False)["NRMSE"].mean()

    #sorting from lowest to highest NRMSE:
    df_summary = df_summary.sort_values("NRMSE", ascending=True)

    #lowest NRMSE combo:
    best_row = df_summary.iloc[0]

    #optimal hyperparameters:
    optimal_params ={"hidden_layers": best_row["hidden_layers"], "activation": best_row["activation"], "learning_rate": float(best_row["learning_rate"]),"batch_size": int(best_row["batch_size"]),"weight_decay": float(best_row["weight_decay"])}

    #make hidden_layers back into a tuple
    for layers in Param_Grid["hidden_layers"]:
        if str(layers) == str(optimal_params["hidden_layers"]):
            optimal_params["hidden_layers"] = layers
            break
    return optimal_params, df_summary

# ---------------------------------------------------------
# Neural network cross-validation
# ---------------------------------------------------------
def run_cross_validation(
    x, y, targets, hyperparameters,
    n_splits=n_Folds_Optimal,
    epochs=EPOCHS,
    verbose=True,
    on_fit_complete=None,
):
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=Random_Seed)

    fold_records = []
    loss_records = []

    if verbose:
        print(f"Starting cross validation ({n_splits} folds)...")

    # Train and evaluate one model per fold.
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(x), start=1):
        random.seed(Random_Seed + fold_idx)
        np.random.seed(Random_Seed + fold_idx)
        torch.manual_seed(Random_Seed + fold_idx)

        model = FullyConnectedNeuralNetwork(
            epochs=epochs,
            valid_frac=Valid_Frac,
            verbose=False,
            random_state=Random_Seed,
            **hyperparameters,
        )
        model.fit(x[train_idx], y[train_idx])
        y_pred_fold = model.predict(x[val_idx])

        metrics = calculate_metrics(y[val_idx], y_pred_fold, targets)
        for metric in metrics:
            fold_records.append({"fold": fold_idx, **metric})

        for loss in model.loss_history:
            loss_records.append({"fold": fold_idx, **loss})

        # Advance the overall progress bar once per completed fold.
        if on_fit_complete is not None:
            on_fit_complete()

        if verbose:
            print(f"Completed fold {fold_idx}/{n_splits}")

    df_folds = pd.DataFrame(fold_records)
    df_losses = pd.DataFrame(loss_records)

    df_summary = df_folds.groupby("target", as_index=False).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        NRMSE_mean=("NRMSE", "mean"),
        NRMSE_std=("NRMSE", "std"),
    )

    return df_folds, df_summary, df_losses

# ---------------------------------------------------------
# Cross-validation loss plot
# ---------------------------------------------------------
def plot_cv_losses(df_losses):
    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(Figure_width, Figure_height), dpi=200, layout="constrained")

    for fold_idx in range(1,5):
        #subplot
        row=(fold_idx-1)//2
        col=(fold_idx-1)%2
        #Select data for this current fold
        df_fold = df_losses[df_losses["fold"] == fold_idx]
        ax[row,col].plot(df_fold["epoch"], df_fold["loss_train"], label="Training loss")
        ax[row, col].plot(df_fold["epoch"],df_fold["loss_valid"],label="Validation loss",linestyle="--")
        ax[row, col].set_title(f"Fold {fold_idx}", fontsize=Fontsize_title)
        ax[row, col].set_xlabel("Epoch", fontsize=Fontsize_xy_label)
        ax[row, col].set_ylabel("Loss (MSE)", fontsize=Fontsize_xy_label)
        ax[row, col].tick_params(axis="both", which="major", labelsize=Fontsize_ticks)
        ax[row, col].legend(fontsize=Fontsize_legend)

    os.makedirs(Figures_Path, exist_ok=True)
    fig.savefig(os.path.join(Figures_Path, "figure_01_fold_convergence.png"))
    plt.close(fig)


# ---------------------------------------------------------
# One-factor-at-a-time comparisons
# ---------------------------------------------------------
def comparison_values(optimal_params):
    # Ordered lists with enough values on each side of the grid-search options.
    candidates = {
        "hidden_layers": [
            (2,), (4,), (8,), (16, 8), (32, 16, 8),
            (64, 32, 16), (128, 64, 32),],
        "learning_rate": [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.02, 0.03],
        "batch_size": [64, 128, 256, 512, 1024, 2048],
        "weight_decay": [0.0, 0.001, 0.01, 0.03, 0.1], }

    comparisons = {"activation": ["sigmoid", "tanh", "relu", "leakyrelu"]}

    for name, values in candidates.items():
        baseline_value = optimal_params[name]

        if name == "weight_decay" and baseline_value == 0.0:
            comparisons[name] = values
        else:
            position = values.index(baseline_value)
            comparisons[name] = values[position - 2:position + 3]

    return comparisons


def print_comparison(parameter, results, values, baseline_value, targets):
    target_labels = {
        target: target.split(" [", 1)[0].removeprefix("Specific ")
        for target in targets
    }

    display = results.assign(
        target=results["target"].map(target_labels),
        NRMSE=results["NRMSE_mean"].map("{:.4f}".format)
        + " ± "
        + results["NRMSE_std"].map("{:.4f}".format),
    )

    table = display.pivot(
        index=parameter, columns="target", values="NRMSE",
    ).reindex(
        index=[str(value) for value in values],
        columns=list(target_labels.values()),
    )

    overall_mean = results.groupby(parameter)["NRMSE_mean"].mean()
    table["Overall mean NRMSE"] = overall_mean.reindex(table.index).map(
        "{:.4f}".format)

    table.index = [
        f"{value} (baseline)" if value == str(baseline_value) else value
        for value in table.index
    ]
    table.index.name = parameter
    table.columns.name = None

    print(f"\n{parameter} | {n_folds_one_factor}-fold mean NRMSE ± SD")
    print(table.to_string())

#Runs all one-factor comparisons from main.py.
def run_one_factor_comparisons(x_train, y_train, targets,optimal_params, df_baseline,*,n_splits,epochs,on_fit_complete=None):
    comparisons = comparison_values(optimal_params)
    for table_number, (parameter, values) in enumerate(
        comparisons.items(),start=6,):
        baseline_value = optimal_params[parameter]
        results = []
        print(f"\nComparing {parameter}...", flush=True)

        for value in values:
            if value == baseline_value:
                summary = df_baseline
            else:
                params = optimal_params.copy()
                params[parameter] = value
                _, summary, _ = run_cross_validation( x_train,y_train,targets,params,n_splits=n_splits,
                    epochs=epochs,
                    verbose=False,
                    on_fit_complete=on_fit_complete,
                )
            results.append(summary.assign(**{parameter: str(value)}))
        df_comparison = pd.concat(results,ignore_index=True,)
        df_comparison.insert(0,parameter,df_comparison.pop(parameter))
        filename=(f"{table_number:02d}_table_{parameter}_3_fold.csv")

        save_results( df_comparison, filename, float_format="%.4g")
        print_comparison(parameter,df_comparison,values,baseline_value,targets)


# ---------------------------------------------------------
# Polynomial regression scoring functions
# ---------------------------------------------------------
def make_target_scorer(col_idx):
    def scorer(estimator, X, y):
        y_true = np.asarray(y)[:, col_idx]
        y_pred = np.asarray(estimator.predict(X))[:, col_idx]
        rmse=np.sqrt(mean_squared_error(y_true, y_pred))
        iqr=np.quantile(y_true, 0.75)-np.quantile(y_true,0.25)
        return -(rmse/iqr)# Negative NRMSE to match sklearn convention
    return scorer

#Calculates the average NRMSE across all targets.
def make_overall_nrmse_scorer():
    def scorer(estimator, X, y):
        y_true = np.asarray(y)
        y_pred = np.asarray(estimator.predict(X))

        rmse=np.sqrt(np.mean((y_true-y_pred)**2, axis=0))
        iqr=np.quantile(y_true,0.75,axis=0)-np.quantile(y_true,0.25,axis=0)
        nrmse=rmse/iqr
        return -np.mean(nrmse)
    return scorer

#Runs polynomial regression grid search from main.py.
def run_polynomial_grid_search(
    x_train,
    y_train,
    targets,
    n_splits,
    max_degree=poly_max_degree,
    on_fit_complete=None,
):

    #Create the polynomial regression pipeline.
    model = make_pipeline(StandardScaler(),PolynomialFeatures(include_bias=False),LinearRegression())

    #Test polynomial degrees from 1 to max_degree.
    param_grid = {"polynomialfeatures__degree": list(range(1, max_degree + 1))}

    #Calculate NRMSE for the overall model and each target.
    scoring = {"overall": make_overall_nrmse_scorer()}

    for i, name in enumerate(targets):
        scoring[name] = make_target_scorer(i)

    #Track progress once per completed CV fold.
    last_target = list(targets)[-1]
    last_scorer = scoring[last_target]

    def tracked_last_scorer(estimator, X, y):
        if on_fit_complete is not None:
            on_fit_complete()

        return last_scorer(estimator, X, y)

    scoring[last_target] = tracked_last_scorer

    #Use the same shuffled KFold approach as the neural network CV.
    kfold = KFold( n_splits=n_splits,shuffle=True,random_state=Random_Seed)
    model_gscv = GridSearchCV(model, param_grid=param_grid,cv=kfold,scoring=scoring,refit="overall",return_train_score=True)
    model_gscv.fit(x_train, y_train)

    #Account for the final refit performed by GridSearchCV.
    if on_fit_complete is not None:
        on_fit_complete()

    df_poly = pd.DataFrame(model_gscv.cv_results_)

    metric_names = ["overall"] + list(targets)
    summary_cols = ["param_polynomialfeatures__degree"]
    for name in metric_names:
        summary_cols.extend([f"mean_test_{name}",f"std_test_{name}"])

    df_summary = df_poly.loc[:, summary_cols].copy()

    #Convert negative NRMSE scores back to positive NRMSE.
    mean_cols = [f"mean_test_{name}"for name in metric_names]

    df_summary[mean_cols] = -df_summary[mean_cols]
    return df_poly, df_summary

#polynomial regression validation plots.
def plot_poly_validation_curves(
    df_poly,targets,filename,plot_n=poly_max_degree + 1):

    #Plot training and validation NRMSE across polynomial degrees.
    colors = ["tab:blue","tab:orange","tab:green","tab:red"]

    degrees = df_poly.loc[:,"param_polynomialfeatures__degree"].to_numpy()
    fig, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(Figure_width, Figure_height),
        dpi=200,
        layout="constrained",
    )
    axes = axes.flatten()
    series_to_plot = ["overall"] + list(targets)
    for idx, name in enumerate(series_to_plot):
        ax = axes[idx]
        rmse_train = -df_poly.loc[:,f"mean_train_{name}"].to_numpy()
        rmse_valid = -df_poly.loc[:,f"mean_test_{name}"].to_numpy()
        color = colors[idx % len(colors)]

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

        ax.plot(
            degrees[:plot_n],
            rmse_train[:plot_n],
            label="Train",
            color=color,
            linestyle="-",
            marker="o",
            markersize=4)

        ax.plot(
            degrees[:plot_n],
            rmse_valid[:plot_n],
            label="Valid",
            color=color,
            linestyle="--",
            marker="s",
            markersize=4)

        ax.set_title(title,fontsize=Fontsize_title,fontweight="bold")
        ax.set_xlabel("Polynomial Degree",fontsize=Fontsize_xy_label)
        ax.set_ylabel(ylabel,fontsize=Fontsize_xy_label)
        ax.tick_params(axis="both",which="major", labelsize=Fontsize_ticks)
        ax.xaxis.set_major_locator(MultipleLocator(1))

        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="best",fontsize=Fontsize_legend)

    os.makedirs(Figures_Path, exist_ok=True)
    fig.savefig(os.path.join(Figures_Path, filename))

    plt.close(fig)







