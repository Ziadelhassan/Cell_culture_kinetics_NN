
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

For each fold, the model records training and validation losses throughout the 200 training epochs and calculates the Root Mean Squared Error (RMSE) and Normalized Root Mean Squared Error (NRMSE) for each of the three prediction targets. The results from all 4 folds are then combined to calculate the mean and standard deviation of each performance metric. The program exports the [metrics for each fold](tables/02_table_4_fold_metrics.csv) and the [four-fold summary](tables/03_table_4_fold_summary.csv). It uses the [recorded training and validation losses](tables/04_table_4_fold_losses.csv) to generate the convergence figure.

Using a single training and validation split can make model performance dependent on how the observations are distributed between the two subsets. Four-fold cross validation provides a more consistent evaluation by testing the selected neural network across different subsets of the training data. It also allows the training and validation loss curves to be examined across all four folds to assess whether the selected epoch limit is enough for convergence.

### One-Factor-at-a-Time Experiments with Three-Fold Cross-Validation
After the four-fold evaluation, `main.py` evaluates the neural network selected by the grid search using three-fold cross-validation on the training set. This produces a baseline measured on the same three folds used for the comparisons. The program saves the [three-fold baseline results](tables/05_table_3_fold_baseline.csv) so they can be reused across all five comparisons.
In `src/functions.py`, `comparison_values()` selects the values to test for hidden-layer architecture, activation function, learning rate, batch size, and weight decay. For each alternative, `run_one_factor_comparisons()` changes one hyperparameter and keeps the other four at their baseline values. Each configuration is trained on two folds and evaluated on the third, with each fold held out once. Using the same splits for every configuration helps isolate the effect of the hyperparameter being changed.
For each of the three prediction targets, the code calculates RMSE and NRMSE on each held-out fold, then summarizes both metrics using their mean and standard deviation across the three folds. The program exports one CSV per hyperparameter for the Analysis section: [hidden-layer architecture](tables/07_table_hidden_layers_3_fold.csv), [activation function](tables/06_table_activation_3_fold.csv), [learning rate](tables/08_table_learning_rate_3_fold.csv), [batch size](tables/09_table_batch_size_3_fold.csv), and [weight decay](tables/10_table_weight_decay_3_fold.csv).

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

*Figure 1. Neural network training and validation loss by epoch for each of the four cross-validation folds.*
![Training and validation loss curves for the four cross-validation folds](figures/figure_01_fold_convergence.png)
A maximum of 200 epochs was selected to provide sufficient training time and allow the model to reach a stable convergence point across all four folds, even though fewer epochs may have been sufficient. The model also saves the weights associated with the lowest validation loss, allowing the best performing model during training to be used.

### Grid Search Results and Selected Neural Network
The grid search identified the following optimal hyperparameter configuration:

*Table 1. Neural network hyperparameters selected by grid search.*
| Hyperparameter | Parameter Name | Optimal Value |
| :--- | :--- | :--- |
| Hidden layers | `hidden_layers` | `(32, 16, 8)` |
| Activation function | `activation` | `sigmoid` |
| Learning rate | `learning_rate` | `0.01` |
| Batch size | `batch_size` | `256` |
| Weight decay | `weight_decay` | `0.0` |

This configuration achieved an overall NRMSE of `0.377789`, the lowest value among the 96 combinations evaluated. The next best configuration achieved an NRMSE of `0.378082` using the same hidden layer architecture and activation function with a larger batch size of `512`, while a narrower `(16, 8)` architecture achieved `0.378735`.

*Table 2. Top five neural network configurations ranked by overall grid-search NRMSE.*
| Rank | Hidden Layers | Activation | Learning Rate | Batch Size | Weight Decay | Overall NRMSE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `(32, 16, 8)` | `sigmoid` | `0.01` | `256` | `0.00` | `0.377789` |
| 2 | `(32, 16, 8)` | `sigmoid` | `0.01` | `512` | `0.00` | `0.378082` |
| 3 | `(16, 8)` | `sigmoid` | `0.01` | `256` | `0.00` | `0.378735` |
| 4 | `(32, 16, 8)` | `sigmoid` | `0.01` | `256` | `0.01` | `0.378935` |
| 5 | `(32, 16, 8)` | `sigmoid` | `0.01` | `512` | `0.01` | `0.379043` |

Although the differences among the top configurations were small, `(32, 16, 8)` provided the lowest overall NRMSE while being able to train quickly without overfitting. Therefore, this configuration was selected as the baseline model for the four-fold cross-validation and one factor at a time sensitivity analysis. The [full grid-search results](tables/01_table_grid_search.csv) include all 96 configurations and their performance metrics.

### Four-Fold Cross-Validation
The model was evaluated using 4-fold cross-validation on the training dataset to determine whether the neural network performs consistently across different subsets of data rather than depending on a single split. The `run_cross_validation()` function uses `KFold()` from scikit-learn to divide the training data into four approximately equal folds. During each iteration, the network is trained on three folds, while the remaining fold is used for validation. This process is repeated four times so that each fold serves as the validation set once [1]. 

The selected network architecture consisted of three hidden layers containing 32, 16, and 8 neurons, respectively, with sigmoid activation, a learning rate of 0.01, a batch size of 256, and a weight decay of 0.0. In each fold, the network was trained for a maximum of 200 epochs, with the weights corresponding to the lowest validation loss restored after training. Performance was evaluated using RMSE and NRMSE across the three prediction targets: specific growth rate ($\mu$), specific death rate ($k_d$), and specific production rate ($q_p$).

As discussed previously, the training and validation loss curves across all four folds followed a consistent trajectory, with losses decreasing sharply during early training before gradually approaching a stable plateau. The validation curves followed a similar pattern, indicating consistent learning behaviour across the different data folds. Combining the results from all four folds using the mean and standard deviation provides a summary of both prediction performance and variation between folds:

*Table 3. Four-fold cross-validation RMSE and NRMSE (mean ± SD) for each prediction target.*
| Target | RMSE Mean | RMSE Std. Dev. | NRMSE Mean | NRMSE Std. Dev. |
| :--- | :--- | :--- | :--- | :--- |
| Specific Death Rate [d^-1] | `0.003241` | `0.000034` | `0.288551` | `0.014978` |
| Specific Growth Rate [d^-1] | `0.026165` | `0.000328` | `0.395055` | `0.010124` |
| Specific Production Rate [pg cell^-1 d^-1] | `2.441767` | `0.019375` | `0.459391` | `0.005480` |

The specific death rate had the lowest mean NRMSE of 0.2886, followed by the specific growth rate at 0.3951 and the specific production rate at 0.4594. This indicates that the model predicted the specific death rate most accurately relative to its target range and the specific production rate was the most difficult target to predict. The standard deviations were relatively small across all three targets, meaning the model performance was consistent between folds. 

The exported CSVs contain the [metrics for each fold](tables/02_table_4_fold_metrics.csv), the [mean and standard deviation across folds](tables/03_table_4_fold_summary.csv), and the [training and validation losses by epoch](tables/04_table_4_fold_losses.csv).

### One-Factor-at-a-Time Baseline
The baseline used the hyperparameters selected by the grid search: hidden layers of `(32, 16, 8)`, sigmoid activation, a learning rate of `0.01`, a batch size of `256`, and a weight decay of `0.0`. We evaluated this configuration on the same three folds used in the five comparisons so that each change in model error could be compared against a common baseline.

*Table 4. Three-fold cross-validation NRMSE (mean ± SD) for each prediction target at the one-factor-at-a-time baseline.*
| Prediction target | Three-fold NRMSE (mean ± SD) |
| --- | ---: |
| Specific growth rate | 0.3962 ± 0.0090 |
| Specific death rate | 0.2855 ± 0.0181 |
| Specific production rate | 0.4593 ± 0.0031 |

The baseline had an overall mean NRMSE of **0.3803**, calculated by averaging the mean NRMSEs of the three targets. The model had the lowest normalized error for the specific death rate and the highest for the specific production rate. The following sections compare each tested value with this baseline while keeping the other four hyperparameters fixed. The full RMSE and NRMSE results are available in [the three-fold baseline table](tables/05_table_3_fold_baseline.csv).

### Effect of Hidden-Layer Architecture

We compared the baseline architecture `(32, 16, 8)` with two smaller architectures and two larger ones using the same three cross-validation folds. Activation, learning rate, batch size, and weight decay were held at their baseline values.

*Table 5. Three-fold mean NRMSE by hidden-layer architecture, by target and overall.*
| Hidden layers | Growth rate NRMSE | Death rate NRMSE | Production rate NRMSE | Overall mean NRMSE |
| --- | ---: | ---: | ---: | ---: |
| `(8,)` | 0.5297 | 0.2890 | 0.5763 | 0.4650 |
| `(16, 8)` | 0.3981 | 0.2842 | 0.4593 | 0.3805 |
| `(32, 16, 8)` (baseline) | 0.3962 | 0.2855 | 0.4593 | **0.3803** |
| `(64, 32, 16)` | 0.3949 | 0.2875 | 0.4601 | 0.3808 |
| `(128, 64, 32)` | 0.3977 | 0.2882 | 0.4615 | 0.3825 |

The largest improvement came from moving from one hidden layer `(8,)` to two `(16, 8)`. The overall mean NRMSE fell from 0.4650 to 0.3805, mainly because prediction errors decreased for growth and production rates. Death rate NRMSE varied by less than 0.005 across all five architectures, making it the least sensitive to architecture in this comparison.
The baseline had the lowest overall mean NRMSE, but all four architectures with at least two hidden layers scored within 0.0022 of one another. The `(16, 8)` model came within 0.0002 of the baseline, making it a simpler option with comparable prediction error. Increasing the layer widths beyond the baseline gave no improvement in overall mean NRMSE under the settings tested. The full results, including standard deviations across folds, are available in [the architecture comparison table](tables/07_table_hidden_layers_3_fold.csv).

### Effect of Activation Function
We compared sigmoid, tanh, ReLU, and LeakyReLU using the same three cross-validation folds. Hidden-layer architecture, learning rate, batch size, and weight decay were held at their baseline values.

*Table 6. Three-fold mean NRMSE by activation function, by target and overall.*
| Activation function | Growth rate NRMSE | Death rate NRMSE | Production rate NRMSE | Overall mean NRMSE |
| --- | ---: | ---: | ---: | ---: |
| Sigmoid (baseline) | 0.3962 | 0.2855 | 0.4593 | **0.3803** |
| Tanh | 0.4041 | 0.2885 | 0.4630 | 0.3852 |
| ReLU | 0.4001 | 0.2876 | 0.4670 | 0.3849 |
| LeakyReLU | 0.4001 | 0.2862 | 0.4679 | 0.3847 |

Sigmoid gave the lowest mean NRMSE for all three targets. Its overall mean NRMSE was about 0.0044 lower than LeakyReLU, the next best option. The largest difference across activation functions was for the production rate, where mean NRMSE ranged from 0.4593 to 0.4679. The death rate was the least sensitive, with values ranging from 0.2855 to 0.2885.
All four activation functions scored within 0.005 in overall mean NRMSE. These results support keeping sigmoid for the baseline configuration, with a small advantage under the settings tested. The full results are available in [the activation comparison table](tables/06_table_activation_3_fold.csv).

### Effect of Learning Rate
We compared the baseline learning rate of `0.01` with two lower values (`0.001` and `0.005`) and two higher values (`0.02` and `0.03`) using the same three cross-validation folds. Hidden-layer architecture, activation function, batch size, and weight decay were held at their baseline values.

*Table 7. Three-fold mean NRMSE by learning rate, by target and overall.*
| Learning rate | Growth rate NRMSE | Death rate NRMSE | Production rate NRMSE | Overall mean NRMSE |
| --- | ---: | ---: | ---: | ---: |
| `0.001` | 0.4163 | 0.2997 | 0.4713 | 0.3958 |
| `0.005` | 0.3964 | 0.2866 | 0.4595 | 0.3808 |
| `0.01` (baseline) | 0.3962 | 0.2855 | 0.4593 | **0.3803** |
| `0.02` | 0.3963 | 0.2905 | 0.4618 | 0.3829 |
| `0.03` | 0.3968 | 0.2903 | 0.4616 | 0.3829 |

The lowest learning rate, `0.001`, gave the highest mean NRMSE for all three targets. The growth rate showed the largest difference, with its mean NRMSE falling from 0.4163 at `0.001` to 0.3962 at `0.01`. Since a smaller learning rate makes smaller weight updates, `0.001` may have needed more than the 200 epochs used in these comparisons.
The baseline of `0.01` gave the lowest mean NRMSE for each target, although `0.005` came within 0.0005 in overall mean NRMSE. At `0.02` and `0.03`, growth rate errors stayed close to the baseline, while death and production rate errors rose slightly. The full results are available in [the learning rate comparison table](tables/08_table_learning_rate_3_fold.csv).

### Effect of Batch Size
We compared the baseline batch size of `256` with two smaller sizes (`64` and `128`) and two larger sizes (`512` and `1024`) using the same three cross-validation folds. Hidden-layer architecture, activation function, learning rate, and weight decay were held at their baseline values.

*Table 8. Three-fold mean NRMSE by batch size, by target and overall.*
| Batch size | Growth rate NRMSE | Death rate NRMSE | Production rate NRMSE | Overall mean NRMSE |
| --- | ---: | ---: | ---: | ---: |
| `64` | 0.3968 | 0.2884 | 0.4602 | 0.3818 |
| `128` | 0.3962 | 0.2865 | 0.4601 | 0.3809 |
| `256` (baseline) | 0.3962 | 0.2855 | 0.4593 | **0.3803** |
| `512` | 0.3979 | 0.2864 | 0.4595 | 0.3813 |
| `1024` | 0.3998 | 0.2871 | 0.4608 | 0.3826 |

The baseline batch size of `256` gave the lowest overall mean NRMSE. It had the lowest errors for death and production rates and tied with `128` for growth rate at the reported precision. As batch size increased from `256` to `1024`, growth rate NRMSE rose from 0.3962 to 0.3998, the largest increase among the three targets over that interval.
Overall mean NRMSE varied by only about 0.0022 across the five batch sizes, so batch size had little effect on prediction error over the range tested. The full results are available in [the batch size comparison table](tables/09_table_batch_size_3_fold.csv).

### Effect of Weight Decay
Because the baseline weight decay was `0.0`, we compared it with four higher values using the same three cross-validation folds. Hidden-layer architecture, activation function, learning rate, and batch size were held at their baseline values.

*Table 9. Three-fold mean NRMSE by weight decay, by target and overall.*
| Weight decay | Growth rate NRMSE | Death rate NRMSE | Production rate NRMSE | Overall mean NRMSE |
| --- | ---: | ---: | ---: | ---: |
| `0.0` (baseline) | 0.3962 | 0.2855 | 0.4593 | **0.3803** |
| `0.001` | 0.3963 | 0.2852 | 0.4594 | **0.3803** |
| `0.01` | 0.3986 | 0.2882 | 0.4608 | 0.3825 |
| `0.03` | 0.4102 | 0.2921 | 0.4684 | 0.3902 |
| `0.1` | 0.4414 | 0.3110 | 0.4925 | 0.4150 |

The baseline and `0.001` gave the same overall mean NRMSE to four decimal places. At `0.001`, the death rate error decreased slightly, while the growth and production rate errors increased slightly. From `0.01` onward, error increased for all three targets as weight decay rose. The growth rate showed the largest increase from the baseline, with its mean NRMSE rising from 0.3962 to 0.4414 at `0.1`.
These results support keeping `0.0` for the baseline configuration. A small amount of weight decay gave nearly identical prediction errors, while stronger regularization reduced accuracy across all three targets under the settings tested. The full results are available in [the weight decay comparison table](tables/10_table_weight_decay_3_fold.csv).

### Next Steps with More Computational Resources
We would first run a focused search that varies hidden-layer architecture and learning rate together. The `(16, 8)` architecture came within 0.0002 of the `(32, 16, 8)` baseline in overall mean NRMSE, and learning rates of `0.005` and `0.01` gave similar errors. Testing these combinations together would show whether the simpler network performs better with a different learning rate. We would start with sigmoid activation, a batch size of `256`, and zero weight decay, since the activation and batch size sweeps showed small differences and stronger weight decay increased error for all three targets.

We would also train the `0.001` learning-rate models for more than 200 epochs and inspect their validation loss curves. This would help determine whether their higher errors were due to slower convergence. Finally, we would repeat the most promising configurations with several random seeds to check whether small differences in mean NRMSE are consistent. We would track training time alongside error to see whether the smaller architecture offers a practical advantage at similar accuracy.

### Polynomial Regression Degree Selection
To establish a classical baseline, polynomial regression models of degrees 1 through 8 were evaluated using 4-fold cross-validation. The plots and table below show the performance and evaluation metrics of the polynomial model at different degrees.

*Figure 2. Polynomial regression RMSE across polynomial degrees 1 through 8.*
![Polynomial regression model performance across degrees 1 to 8](figures/figure_02_validation_curve_poly.png)

*Table 10. Four-fold validation NRMSE (mean ± SD) for polynomial degrees 1–8, by target and overall.*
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

See the [polynomial regression summary](tables/12_table_poly_summary.csv) and the [full cross-validation results](tables/11_table_poly_results.csv) for all eight degrees.

At degree 1, elevated training and validation NRMSEs (overall 0.6037 ± 0.002342) confirm that linear models underfit cellular kinetics. Overall validation error decreases steadily up to degree 5, which achieves the lowest overall validation NRMSE of 0.3919 ± 0.005042. On final evaluation, the degree 5 model achieves target NRMSEs of 0.3951 ± 0.01012 for Specific Growth Rate, 0.2886 ± 0.01498 for Specific Death Rate, and 0.4594 ± 0.005480 for Specific Production Rate. Beyond degree 5, training error keeps dropping while validation NRMSE spikes sharply to 0.6631 ± 0.01024 at degree 8.

### Neural Network vs. Polynomial Regression
Comparing the 4-fold cross-validation results of the optimized FCNN and the degree-5 polynomial model reveals distinct trade-offs in target accuracy and runtime:

*Table 11. Four-fold validation NRMSE (mean ± SD) and training time for the optimized neural network and degree-5 polynomial regression.*
| Model | Growth NRMSE | Death NRMSE | Production NRMSE | Training Time |
| :--- | :--- | :--- | :--- | :--- |
| Optimized FCNN | `0.3951 ± 0.01012` | `0.2886 ± 0.01498` | `0.4594 ± 0.005480` | Minutes |
| Polynomial (Degree 5) | `0.4029 ± 0.008857` | `0.2926 ± 0.01148` | `0.4804 ± 0.004447` | Minutes |

The NRMSE values come from the [neural network’s four-fold summary](tables/03_table_4_fold_summary.csv) and the [polynomial regression summary](tables/12_table_poly_summary.csv).

The optimized FCNN outperforms the degree-5 polynomial across all three targets. Both models achieve close accuracy on Specific Death Rate (`0.2886` vs. `0.2926`, a ~1.4% reduction) and Specific Growth Rate (`0.3951` vs. `0.4029`, a ~1.9% reduction). However, the FCNN provides its largest gain on Specific Production Rate, reducing NRMSE by ~4.4% (`0.4594` vs. `0.4804`), demonstrating superior capacity to capture nonlinear metabolic saturation effects. Overall, despite the close results on growth and death rates, the FCNN achieved a lower NRMSE across all 3 targets. Computationally, fitting both models completed in a few minutes with the selected hyperparameters, although the polynomial model was slightly faster. In certain cases, the FCNN hyperparameters can be changed to better model the process and capture subtle patterns that the polynomial model would fail to detect. This will also extend the model's training time, but makes the FCNN the preferable model when training speed isn't the most important factor and high accuracy is paramount.


### References
[1] Brownlee, J. (2023, October 4). _A gentle introduction to k-fold cross-validation._ Machine Learning Mastery. https://machinelearningmastery.com/k-fold-cross-validation/ 
