# =======================================================================
# FUNCTIONS
# Define reusable helper functions in this file.
# =======================================================================
import random
import os
import torch
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.model_selection import ParameterGrid
from .constants import Dataset_Path, Random_Seed, Test_Size, Tables_Path, Param_Grid, EPOCHS, n_Folds_Optimal, Figures_Path, Figure_width, Figure_height, Fontsize_xy_label, Fontsize_ticks, Fontsize_legend, Fontsize_title
from .classes import FullyConnectedNeuralNetwork
from sklearn.model_selection import KFold #found reference for this to do 4 fold cv. instead of shuffling 'manually'



#progress bar
def progress_bar(c_iter, n_iters, n_updates=1000, length_bar=20):
    update_every = max(1, round(n_iters / n_updates))
    if c_iter % update_every == 0:
        progress = c_iter / n_iters
        length_fill = round(length_bar * progress)
        length_void = length_bar - length_fill
        sys.stdout.write(f"\r{progress:6.0%} [" + length_fill * "=" + length_void * " " + "]")

#load dataset
def load_dataset():
    df=pd.read_csv(Dataset_Path)
    features=df.columns[3:]
    targets=df.columns[:3]

    x=df.loc[:,features].to_numpy()
    y=df.loc[:,targets].to_numpy()
    return x,y,features,targets

#data splitting
def split_dataset(x, y):
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=Test_Size, random_state=Random_Seed)
    return x_train, x_test, y_train, y_test

#calc RMSE and NRMSE
def calculate_metrics(y_actual, y_pred, targets):
    # Calculate the interquartile range (IQR)
    iqr = np.quantile(y_actual, q=0.75, axis=0) - np.quantile(y_actual, q=0.25, axis=0)
    records=[]
    #calc metrics for each target
    for j, target in enumerate(targets):
        rmse = np.sqrt(np.mean((y_actual[:, j] - y_pred[:, j])**2))
        nrmse=rmse/iqr[j]
        records.append({"target": target, "RMSE": rmse, "NRMSE": nrmse})

    return records
# Save dataframe to CSV
def save_results(df, filename):
    os.makedirs(Tables_Path, exist_ok=True)
    filepath = os.path.join(Tables_Path, filename)
    df.to_csv(filepath, index=False)
    return filepath

#baseline hyperparameter grid search
def run_grid_search(x_train, y_train, x_test, y_test, targets, param_grid=Param_Grid, epochs=EPOCHS):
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
        model = FullyConnectedNeuralNetwork(epochs=epochs, verbose=False, random_state=Random_Seed, **hyperparameters)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        #Calc performance metrics
        metrics = calculate_metrics(y_test, y_pred, targets)

        #Store results
        for m in metrics:
            row = {k: hyperparameters[k] for k in param_keys}
            row.update(m)
            records.append(row)
        #Save results after each combination
        df_export = pd.DataFrame(records)
        save_results(df_export, "table_grid_search.csv")
        progress_bar(c_iter, n_iters)
    print()
    return df_export

#find optimal hyperparameters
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

#cross_validation (4-fold)
def run_cross_validation(x, y, targets, hyperparameters, n_splits=n_Folds_Optimal, epochs=EPOCHS):
    #KFold object
    kfold=KFold(n_splits=n_splits, shuffle=True, random_state=Random_Seed)

    #store
    fold_records=[]
    loss_records=[]
    print(f"Starting cross validation ({n_splits} folds)...")

    #train and evaluate one model for each fold
    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(x), start=1):

        random.seed(Random_Seed + fold_idx)
        np.random.seed(Random_Seed + fold_idx)
        torch.manual_seed(Random_Seed + fold_idx)
        # create and train model
        model = FullyConnectedNeuralNetwork(epochs=epochs, verbose=False, random_state=Random_Seed, **hyperparameters)
        model.fit(x[train_idx], y[train_idx])
        y_pred_fold = model.predict(x[val_idx])

        #calc performance metrics:
        metrics = calculate_metrics(y[val_idx], y_pred_fold, targets)

        for m in metrics:
            row={"fold": fold_idx}
            row.update(m)
            fold_records.append(row)

        for loss in model.loss_history:
            row={"fold": fold_idx}
            row.update(loss)
            loss_records.append(row)

        print(f"Completed fold {fold_idx}/{n_splits}")

    #Results into dataframes
    df_folds=pd.DataFrame(fold_records)
    df_losses= pd.DataFrame(loss_records)

#mean and standard deviation RMSE and NRMSE across CV folds
    df_summary=df_folds.groupby("target")[["RMSE", "NRMSE"]].agg(["mean", "std"])
    return df_folds, df_summary, df_losses
#Plot 2x2 4-fold cross-validation loss curves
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

    os.makedirs("figures", exist_ok=True)
    fig.savefig(os.path.join("figures", "figure_4_fold_convergence.png"))
    plt.close(fig)


