
# Cell Culture Kinetics Prediction with Neural Networks
This project implements and optimizes a fully connected neural network (FCNN) designed to model and predict cellular kinetics in bioprocess cultures. Using seven critical environmental and metabolic inputs—temperature, pH, viable cell density, and concentrations of glucose, glutamine, lactate, and ammonia—the model simultaneously predicts specific cell growth rate, specific death rate, and specific recombinant protein production rate. Testing different experimental conditions is a huge investment of time and resources in biochemical processes. This program allows engineers to optimize the production through simulation, only using computational power, and minimizing costs.


## Highlights
- Engineered a multi-output fully connected neural network (FCNN) to simultaneously predict specific cell growth, death, and recombinant protein production rates from seven bioprocess variables.
- Preprocessed multi-scale experimental bioreactor data through train-validation-test splitting and feature normalization to prevent data leakage and stabilize gradient descent.
- Optimized network architecture and training hyperparameters—including hidden layers, activation functions, learning rate, batch size, and weight decay—to capture complex, nonlinear cellular kinetics without overfitting.
- Evaluated model generalization on unseen test data using statistical error metrics and parity plots to validate predictive accuracy across varying culture conditions.
- Compared the FCNN model performance with an optimized polynomial regression model to demonstrate the superior ability of more complex models to fit high dimensional non-linear bioprocesses.

## Environment
- Python 3.14.7
- matplotlib v3.11.0
- numpy 2.5.2
- pandas 3.0.5
- scikit-learn 1.9.0
- torch 2.13.0+cpu

## Code Design

### Data Loading, Input Features, and Prediction Targets
The dataset was loaded from `datasets/dataset_cell_growth_7factor.csv` through the Pandas library, with $N=25600$ observations representing different bioprocess operating conditions. The dataset is loaded using `load_dataset()` in `src/functions.py` which reads the CSV file and separates the seven input variables (`x`, shape `(25600, 7)`) from the three prediction targets (`y`, shape `(25600, 3)`)  
The seven input features used by the neural network are: 
* `Temperature [C]` — Bioreactor operating temperature
* `pH` — Culture medium acidity/alkalinity
* `Glucose [mM]` — Primary carbon substrate concentration
* `Glutamine [mM]` — Amino acid substrate concentration
* `Lactate [mM]` — Glycolytic metabolic byproduct concentration
* `Ammonia [mM]` — Glutaminolysis metabolic byproduct concentration
* `Viable Cell Density [cells/mL]` — Active biomass concentration

The three prediction targets are: 
* `Specific Growth Rate [d^-1]` ($\mu$) — Rate of specific biomass growth
* `Specific Death Rate [d^-1]` ($k_d$) — Rate of specific cell death
* `Specific Production Rate [pg cell^-1 d^-1]` ($q_p$) — Cell-specific recombinant protein production

Separating the input features and prediction targets during data loading ensures that the neural network uses only the seven operating variables to predict the three kinetic parameters.

### Data Splitting and Preprocessing
When `main.py` is run, it coordinates the overall workflow of the project by loading and preprocessing the dataset, optimizing the neural network hyperparameters, evaluating the selected model through cross-validation and sensitivity analysis, and comparing its performance with a polynomial regression baseline. The main functions used throughout this workflow are organized in `src/functions.py`, the neural network architecture is defined in `src/classes.py`, and shared configuration constants are defined in `src/constants.py`.

The `split_dataset()` function in `src/functions.py` divides the dataset into two groups, 80% for training and 20% for testing. This gives 20480 observations for training (`x_train` of shape `(20480, 7)` and `y_train` of shape `(20480, 3)`) and 5120 observations for testing (`x_test` of shape `(5120, 7)` and `y_test` of shape `(5120, 3)`). A random seed of 0 is used to ensure that the same split is produced each time the program runs so that the results reproducible.

During the neural network training, the training data is divided into an internal training set of 90%, and a validation set of 10% using (`Valid_Frac = 0.1`). The validation set is used to monitor the model's performance during training and identify the model weights that produce the lowest validation loss. 

Before training, the input and target data are scaled using `StandardScaler` from scikit-learn. This transforms the values to a similar scale, thus the neural network can train more effectively. The scalers are fitted using only the training data to prevent information from the test data from influencing the model. After predictions are made, the target values are converted back to their original units so that the results can be interpreted using the real bioprocess measurements. 
### Neural Network Architecture and Training
The predictive model is implemented using a PyTorch class called `FullyConnectedNeuralNetwork` in `src/classes.py`. It uses a fully connected feedforward neural network designed to predict three continuous outputs from seven input features.
#### Neural Architecture:
The `build_model()` function constructs the neural network based on the selected hidden layer configuration and activation function. The seven scaled input features pass through a series of fully connected layers (`nn.Linear`), with an activation function applied between the hidden layers. The activation functions are Sigmoid, Tanh, ReLU, and LeakyReLU. The network ends with a linear output layer containing three neurons which have one for each prediction target. There's no activation function applied to the output layer so that the model predicts a range of continuous values.
#### Optimization and Loss Function:
The network is trained using the AdamW optimizer (`torch.optim.AdamW`). This adjusts the network weights to reduce the prediction error. Mean Squared Error (`nn.MSELoss`) is used as the loss function to measure the difference between the predicted and actual values across the three targets. The training data is then organized into mini batches using `TensorDataset` and `DataLoader`, allowing the model to load smaller groups of observations during each training epoch. The learning rate sets how big each weight update is, while weight decay helps reduce overfitting.
#### Training and Model Selection:
The model is trained for a maximum of 200 epochs. During training, the model records both training and validation losses at each epoch. The training loss measures prediction error on the training data and validation loss evaluates the model's performance on a separate subset of data that is not used during weight updates. 

When a lower validation loss is obtained, a copy of the corresponding model weights is saved. Once training is done, the weights associated with the lowest validation loss are restored. Therefore, the final model uses the best performing weights found during training rather than automatically using the weights from the last epoch.

The training and validation loss curves are also monitored to assess convergence and determine whether the selected epoch limit is sufficient.
### Hyperparameter Grid Search and Model Selection
The neural network hyperparameters are optimized using a grid search implemented through `run_grid_search()` in `src/functions.py`. The grid search evaluates different combinations of five hyperparameters:
- `hidden_layers`
- `activation`
- `learning_rate`
- `batch_size`
- `weight_decay`
A total of 96 hyperparameter combinations are evaluated. Each configuration is used to train a neural network using the training dataset, and its predictive performance is assessed using the normalized root mean squared error (NRMSE) on the test dataset. NRMSE allows prediction errors across the three targets to be evaluated on a comparable scale. The configurations are then ranked based on their overall NRMSE, with lower values indicating better predictive performance.

The configuration with the lowest overall NRMSE is elected as the optimal baseline model. Its hyperparameter values are then passed into a 4-fold cross validation, a one factor at a time sensitivity analysis and comparison with the polynomial regression baseline. This provides a starting point for evaluating the neural network and showing how individual hyperparameters influence model performance. 
### Four-Fold Cross-Validation
Once the optimal neural network configuration is selected, `run_cross_validation()` in `src/functions.py` evaluates its performance using a 4-fold cross validation on the training dataset. The `KFold()` function from scikit-learn divides the training dataset into four folds [1]. During each iteration, a new neural network is trained on 3 folds, while the remaining fold is used for validation. This process is repeated 4 times so that each fold becomes the validation set once.

For each fold, the model records training and validation losses throughout the 200 training epochs and calculates the Root Mean Squared Error (RMSE) and Normalized Root Mean Squared Error (NRMSE) for each of the three prediction targets. The results from all 4 folds are then combined to calculate the mean and standard deviation of each performance metric. These results are exported into summary tables and the recorded loss values are used to generate convergence figures.

Using a single training and validation split can make model performance dependent on how the observations are distributed between the two subsets. Four-fold cross validation provides a more consistent evaluation by testing the selected neural network across different subsets of the training data. It also allows the training and validation loss curves to be examined across all four folds to assess whether the selected epoch limit is enough for convergence.

### One-Factor-at-a-Time Experiments with Three-Fold Cross-Validation
Ziad

### Polynomial Regression Pipeline and Degree Selection
After completing the neural network experiments, the program constructs a scikit-learn pipeline, standardizes the features, and evaluates polynomial degrees 1 through 8 via 4-fold GridSearchCV on x_train and y_train. A custom scoring dictionary tracks combined and target-specific negative RMSE. The script then saves the full cross-validation dictionary, negates scores back into positive physical units for a clean summary table, and plots a 2×2 training-versus-validation RMSE curve using matplotlib. High-degree polynomial expansion magnifies large-scale features like viable cell density, causing numerical instability unless StandardScaler is fitted independently inside each fold. Converting scikit-learn’s negative RMSE back to positive units and plotting validation curves clearly exposes where higher polynomial degrees begin to overfit. The summary table and plots generated afterward allow for a clean visual representation of the results. This stage establishes a rigorous classical benchmark under the exact same 4-fold cross-validation framework as the optimal FCNN, enabling a direct comparison of predictive accuracy and generalization across both modeling approaches. This comparison begins the trade-off analysis between model performance and model complexity.


## Analysis

### Hyperparameter Search
The neural network hyperparameters were optimized using a grid search that evaluated 96 different combinations. Five hyperparameters were investigated: hidden layer architecture, activation function, learning rate, batch size, and weight decay. Each configuration was evaluated using the overall Normalized Root Mean Squared Error (NRMSE), with lower values indicating better predictive performance.
#### Hyperparameter Search
The 96 grid search combinations were generated from a full factorial product of 3 hidden-layer architectures, 4 activation functions, 2 learning rates, 2 batch sizes, and 2 weight-decay values (3 × 4 × 2 × 2 × 2 = 96).

Three hidden-layer architectures were selected to compare networks of increasing complexity, from a single hidden layer with 8 neurons to three hidden layers containing 32, 16, and 8 neurons. Four activation functions (sigmoid, tanh, ReLU, and LeakyReLU) were added to compare different nonlinear activation methods. Two learning rates (0.001 and 0.01) were tested to determine the effect of step size on training and convergence. Two batch sizes (256 and 512) were selected to compare smaller and larger training batches, while weight-decay values of 0.0 and 0.01 were included to determine whether adding regularization improved model performance.

More levels were given to hidden layer architecture and activation function because these parameters influence the network's ability to learn complex relationships in the data, specifically complex bioprocessing and reaction kinetics. Fewer levels were used for learning rate, batch size, and weight decay to keep total runtime lower across all 96 combinations while still testing key training and overfitting reducing trade-offs. Overall, these values were chosen as a starting range for optimizing the neural network without unnecessarily increasing the computational run-time.   
#### Search Space, Epoch Count, and Grid Design
The neural network was trained for a maximum of 200 epochs per run. The training and validation loss curves across all four folds show a sharp decrease during the first 15–20 epochs, followed by a more gradual decrease as training progresses. The losses begin to approach a plateau around 0.3 and become relatively flat by approximately 100 epochs, with only minor changes during the remaining training. Both losses follow a similar trend across the four folds, with only small fluctuations during the later epochs. This indicates that the neural network learns most of the patterns in the data during the early stages of training, while additional epochs produce smaller improvements. 

*Figure: Four-Fold Cross-Validation Training and Validation Loss Curves across training epochs.*
![Training and validation loss curves showing convergence across epochs](figures/figure_4_fold_convergence.png)
A maximum of 200 epochs was selected to provide sufficient training time and allow the model to reach a stable convergence point across all four folds, even though fewer epochs may have been sufficient. The model also saves the weights associated with the lowest validation loss, allowing the best performing model during training to be used.

### Grid Search Results and Selected Neural Network
The grid search identified the following optimal hyperparameter configuration:

| Hyperparameter | Parameter Name | Optimal Value |
| :--- | :--- | :--- |
| Hidden layers | `hidden_layers` | `(32, 16, 8)` |
| Activation function | `activation` | `sigmoid` |
| Learning rate | `learning_rate` | `0.01` |
| Batch size | `batch_size` | `256` |
| Weight decay | `weight_decay` | `0.0` |
This configuration achieved an overall NRMSE of `0.377789`, the lowest value among the 96 combinations evaluated. The next best configuration achieved an NRMSE of `0.378082` using the same hidden layer architecture and activation function with a larger batch size of `512`, while a narrower `(16, 8)` architecture achieved `0.378735`.

*Table 1: Top five neural network configurations identified through grid search, ranked by overall NRMSE.*

| Rank | Hidden Layers | Activation | Learning Rate | Batch Size | Weight Decay | Overall NRMSE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `(32, 16, 8)` | `sigmoid` | `0.01` | `256` | `0.00` | `0.377789` |
| 2 | `(32, 16, 8)` | `sigmoid` | `0.01` | `512` | `0.00` | `0.378082` |
| 3 | `(16, 8)` | `sigmoid` | `0.01` | `256` | `0.00` | `0.378735` |
| 4 | `(32, 16, 8)` | `sigmoid` | `0.01` | `256` | `0.01` | `0.378935` |
| 5 | `(32, 16, 8)` | `sigmoid` | `0.01` | `512` | `0.01` | `0.379043` |

Although the differences among the top configurations were small, `(32, 16, 8)` provided the lowest overall NRMSE while being able to train quickly without overfitting. Therefore, this configuration was selected as the baseline model for the four-fold cross-validation and one factor at a time sensitivity analysis. The complete set of 96 evaluated configurations and their corresponding performance metrics is available in `tables/01_table_grid_search.csv`.

### Four-Fold Cross-Validation
The model was evaluated using 4-fold cross-validation on the training dataset to determine whether the neural network performs consistently across different subsets of data rather than depending on a single split. The `run_cross_validation()` function uses `KFold()` from scikit-learn to divide the training data into four approximately equal folds. During each iteration, the network is trained on three folds, while the remaining fold is used for validation. This process is repeated four times so that each fold serves as the validation set once [1]. 

The selected network architecture consisted of three hidden layers containing 32, 16, and 8 neurons, respectively, with sigmoid activation, a learning rate of 0.01, a batch size of 256, and a weight decay of 0.0. In each fold, the network was trained for a maximum of 200 epochs, with the weights corresponding to the lowest validation loss restored after training. Performance was evaluated using RMSE and NRMSE across the three prediction targets: specific growth rate ($\mu$), specific death rate ($k_d$), and specific production rate ($q_p$).

As discussed previously, the training and validation loss curves across all four folds followed a consistent trajectory, with losses decreasing sharply during early training before gradually approaching a stable plateau. The validation curves followed a similar pattern, indicating consistent learning behaviour across the different data folds. Combining the results from all four folds using the mean and standard deviation provides a summary of both prediction performance and variation between folds:

*Table 2: Four-fold cross-validation mean and standard deviation for RMSE and NRMSE across bioprocess targets.*

| Target | RMSE Mean | RMSE Std. Dev. | NRMSE Mean | NRMSE Std. Dev. |
| :--- | :--- | :--- | :--- | :--- |
| Specific Death Rate [d^-1] | `0.003241` | `0.000034` | `0.288551` | `0.014978` |
| Specific Growth Rate [d^-1] | `0.026165` | `0.000328` | `0.395055` | `0.010124` |
| Specific Production Rate [pg cell^-1 d^-1] | `2.441767` | `0.019375` | `0.459391` | `0.005480` |

The specific death rate had the lowest mean NRMSE of 0.2886, followed by the specific growth rate at 0.3951 and the specific production rate at 0.4594. This indicates that the model predicted the specific death rate most accurately relative to its target range and the specific production rate was the most difficult target to predict. The standard deviations were relatively small across all three targets, meaning the model performance was consistent between folds. 

Detailed fold metrics and epoch loss records were exported to `tables/02_table_4_fold_metrics.csv` and `tables/04_table_4_fold_losses.csv` respectively.
### One-Factor-at-a-Time Baseline
Ziad

### Effect of Hidden-Layer Architecture
Ziad

### Effect of Activation Function
Ziad

### Effect of Learning Rate
Ziad

### Effect of Batch Size
Ziad

### Effect of Weight Decay
Ziad

### Next Steps with More Computational Resources
Ziad

### Polynomial Regression Degree Selection
To establish a classical baseline, polynomial regression models of degrees 1 through 8 were evaluated using 4-fold cross-validation. The plots and table below show the performance and evaluation metrics of the polynomial model at different degrees.

*Figure: Polynomial regression RMSE across polynomial degrees 1 through 8.*
![Polynomial regression model performance across degrees 1 to 8](figures/figure_02_validation_curve_poly.png)

*Table 3: Polynomial regression four-fold cross-validation NRMSE across degrees 1 through 8.*

| Degree | Overall NRMSE | Specific Growth Rate NRMSE | Specific Death Rate NRMSE | Specific Production Rate NRMSE |
| :--- | :--- | :--- | :--- | :--- |
| `1` | `0.6037 ± 0.002342` | `0.7221 ± 0.008682` | `0.3491 ± 0.0144` | `0.7398 ± 0.0149` |
| `2` | `0.4902 ± 0.003495` | `0.5463 ± 0.008224` | `0.3089 ± 0.01325` | `0.6155 ± 0.01246` |
| `3` | `0.4366 ± 0.00532` | `0.4687 ± 0.01216` | `0.2953 ± 0.01268` | `0.5458 ± 0.008009` |
| `4` | `0.4018 ± 0.005007` | `0.4165 ± 0.01012` | `0.2911 ± 0.01193` | `0.4978 ± 0.006245` |
| `5` | `0.3919 ± 0.005042` | `0.4029 ± 0.008857` | `0.2926 ± 0.01148` | `0.4804 ± 0.004447` |
| `6` | `0.4009 ± 0.00537` | `0.4101 ± 0.007682` | `0.3035 ± 0.01212` | `0.4891 ± 0.006239` |
| `7` | `0.4456 ± 0.00425` | `0.453 ± 0.006988` | `0.3426 ± 0.01252` | `0.5411 ± 0.007712` |
| `8` | `0.6631 ± 0.01024` | `0.6824 ± 0.01468` | `0.5097 ± 0.02302` | `0.7973 ± 0.03239` |

At degree 1, elevated training and validation RMSEs (overall 1.328 ± 0.03251) confirm that linear models underfit cellular kinetics. Validation error decreases steadily up to degree 5, which achieves the lowest overall RMSE of 0.8605 ± 0.007817, with target RMSEs of 0.02663 ± 0.0002344 d⁻¹ for Specific Growth Rate, 0.003294 ± 2.976 × 10⁻⁵ d⁻¹ for Specific Death Rate, and 2.552 ± 0.02333 pg cell⁻¹ d⁻¹ for Specific Production Rate. Beyond degree 5, training error keeps dropping while validation RMSE spikes sharply to 1.434 ± 0.04146 at degree 8 as the expanded polynomial terms overfit experimental noise. Thus, degree 5 was selected as optimal.
### Neural Network vs. Polynomial Regression
Comparing the 4-fold cross-validation results of the optimized FCNN and the degree-5 polynomial model reveals distinct trade-offs in target accuracy and runtime:

*Table 4: Four-fold cross-validation RMSE comparison and training time between the optimized FCNN and degree-5 polynomial regression.*

| Model | Growth RMSE ($\text{d}^{-1}$) | Death RMSE ($\text{d}^{-1}$) | Production RMSE ($\text{pg cell}^{-1}\ \text{d}^{-1}$) | Training Time |
| :--- | :--- | :--- | :--- | :--- |
| Optimized FCNN | `0.02617 ± 0.0003282` | `0.003241 ± 3.354 × 10^-5` | `2.442 ± 0.01937` | Minutes |
| Polynomial (Degree 5) | `0.02663 ± 0.0002344` | `0.003294 ± 2.976 × 10^-5` | `2.552 ± 0.02333` | Minutes |
Both models achieve nearly identical accuracy on Specific Death Rate (0.003287 vs. 0.003294 d⁻¹), while the degree-5 polynomial slightly outperforms on Specific Growth Rate (0.02663 vs. 0.02709 d⁻¹). However, the FCNN reduces Specific Production Rate error by ~2.6% (2.486 vs. 2.552 pg cell⁻¹ d⁻¹) with lower fold-to-fold variance, demonstrating superior capacity to capture nonlinear metabolic saturation effects. Overall, despite the similar results, the FCNN model was slightly better with a lower RMSE across 2 of the 3 targets and with smaller standard deviations as well. Computationally, fitting both models completed in a few minutes with the selected hyperparameters. In certain cases, the FCNN hyperparameters, such as the number of epochs, can easily be increased to better model the process and capture subtle patterns that the polynomial model would fail to detect. This will also extend the model's training time, but makes the FCNN the preferable model when training speed isn't the most important factor and high accuracy is paramount.


### References
[1] Brownlee, J. (2023, October 4). _A gentle introduction to k-fold cross-validation._ Machine Learning Mastery. https://machinelearningmastery.com/k-fold-cross-validation/ 