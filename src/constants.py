# =======================================================================
# CONSTANTS
# Define constant values that do not change throughout your program.
# =======================================================================

#random seed
Random_Seed=0

#model settings
Test_Size=0.2
EPOCHS=400
Valid_Frac=0.1

#cross validation settings
n_Folds_Optimal=4
n_folds_one_factor=3

#files path
Tables_Path="tables"
Figures_Path="figures"

# dataset
Dataset_Path="datasets/dataset_cell_growth_7factor.csv"

#hyperparameter search
Param_Grid={"hidden_layers": [(8,),(16,8),(32,16,8)], "activation": ["sigmoid","tanh","relu","leakyrelu"], "learning_rate":[0.001,0.01], "batch_size":[256,512], "weight_decay":[0.0,0.01]}

# Figure constants
Figure_width = 14.39 / 2.54
Figure_height = 12.09 / 2.54
Fontsize_xy_label = 12
Fontsize_ticks = 10
Fontsize_legend = 9
Fontsize_title = 11

#One step at a time grid


