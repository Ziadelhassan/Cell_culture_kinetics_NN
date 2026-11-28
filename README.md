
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
* `Glutamine [mM]` — Primary amino acid/nitrogen substrate concentration
* `Lactate [mM]` — Glycolytic metabolic byproduct concentration
* `Ammonia [mM]` — Glutaminolysis metabolic byproduct concentration
* `Viable Cell Density [cells/mL]` — Active biomass concentration

The three prediction targets are: 
* `Specific Growth Rate [d^-1]` ($\mu$) — Rate of specific biomass growth
* `Specific Death Rate [d^-1]` ($k_d$) — Rate of specific cell death
* `Specific Production Rate [pg cell^-1 d^-1]` ($q_p$) — Cell-specific recombinant proteins production

The dataset was separated into input features (x) and prediction targets (y) based on the column arrangement. The first three columns were assigned to y, while the remaining seven columns were assigned to x. The neural network could then use the seven input variables to predict the three target values.

### Data Splitting and Preprocessing
The `split_dataset()` function in `src/functions.py` divides the dataset into two groups, 80% for training and 20% for testing. This gives 20480 observations for training (`x_train`, `y_train`, shape `(20480, 7)`) and 5120 observations for testing (`x_test`, `y_test`, shape `(5120, 7)`). In order to prevent data leakage, a random seed of 0 is used so that the same split is produced each time the program runs.

'run_cross_validation()' uses K-Fold cross validation on the test set [1]. Four folds are used to evaluate the selected neural network, while three folds are used for the One-Factor-At-A-Time (OFAT) hyperparameter comparisons. The same four-fold cross-validation approach is also used when evaluating the polynomial regression model.

During the neural network training, the training data is divided into an internal training set of 90%, and a validation set of 10% using (`Valid_Frac = 0.1`). The validation set is used to monitor the model's performance during training and identify the model weights that produce the lowest validation loss. 

Before training, the input and target data are scaled using `StandardScaler` from Scikit-learn. This transforms the values to a similar scale, thus the neural network can train more effectively. The scalers are fitted using only the training data to prevent information from the test data from influencing the model. After predictions are made, the target values are converted back to their original units so that the results can be interpreted using the real bioprocess measurements. 
### Neural Network Architecture and Training
The predictive model is implemented using a PyTorch class called `FullyConnectedNeuralNetwork` in `src/classes.py`. It uses a fully connected feedforward neural network designed to predict three continuous outputs from seven input features.
#### Neural Architecture:
The `build_model()` function constructs the neural network based on the selected hidden layer configuration and activation function. The seven scaled input features pass through a series of fully connected layers (`nn.Linear`), with an activation function applied between the hidden layers. The activation functions are Sigmoid, Tanh, ReLU, and LeakyReLU. The network ends with a linear output layer containing three neurons which have one for each prediction target. There's no activation function applied to the output layer so that the model predicts a range of continuous values.
#### Optimization and Loss Function:
The network is trained using the AdamW optimizer (`torch.optim.AdamW`). This adjusts the network weights to reduce the prediction error. Mean Squared Error (`nn.MSELoss`) is used as the loss function to measure the difference between the predicted and actual values across the three targets. The training data is then organized into mini batches using `TensorDataset` and `DataLoader`, allowing the model to load smaller groups of observations during each training epoch. The learning rate sets how big each weight update is, while weight decay helps reduce overfitting.
#### Training and Model Selection:
During training, the model records both training and validation losses at each epoch. The training loss measures prediction error on the training data and validation loss measures how well the model performs on new data it hasn't been trained on yet. Validation is done without updating the network weights, and whenever a lower validation loss is obtained, a copy of its weights is saved. Once training is done, the weights with the lowest validation loss are loaded back into the model. Therefore, the model uses the best performing weights found during training rather than automatically using weights from the last epoch.  

### Hyperparameter Grid Search and Model Selection
Hannah

### Four-Fold Cross-Validation
Hannah

### One-Factor-at-a-Time Experiments with Three-Fold Cross-Validation
Ziad

### Polynomial Regression Pipeline and Degree Selection
After completing the neural network experiments, the program constructs a scikit-learn pipeline, standardizes the features, and evaluates polynomial degrees 1 through 8 via 4-fold GridSearchCV on x_train and y_train. A custom scoring dictionary tracks combined and target-specific negative RMSE. The script then saves the full cross-validation dictionary, negates scores back into positive physical units for a clean summary table, and plots a 2×2 training-versus-validation RMSE curve using matplotlib. High-degree polynomial expansion magnifies large-scale features like viable cell density, causing numerical instability unless StandardScaler is fitted independently inside each fold. Converting scikit-learn’s negative RMSE back to positive units and plotting validation curves clearly exposes where higher polynomial degrees begin to overfit. The summary table and plots generated afterward allow for a clean visual representation of the results. This stage establishes a rigorous classical benchmark under the exact same 4-fold cross-validation framework as the optimal FCNN, enabling a direct comparison of predictive accuracy and generalization across both modeling approaches. This comparison begins the trade-off analysis between model performance and model complexity.


## Analysis

### Hyperparameter Search
Hannah

### Grid Search Results and Selected Neural Network
Hannah

### Four-Fold Cross-Validation
Hannah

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


At degree 1, elevated training and validation RMSEs (overall 1.328 ± 0.03251) confirm that linear models underfit cellular kinetics. Validation error decreases steadily up to degree 5, which achieves the lowest overall RMSE of 0.8605 ± 0.007817, with target RMSEs of 0.02663 ± 0.0002344 d⁻¹ for Specific Growth Rate, 0.003294 ± 2.976 × 10⁻⁵ d⁻¹ for Specific Death Rate, and 2.552 ± 0.02333 pg cell⁻¹ d⁻¹ for Specific Production Rate. Beyond degree 5, training error keeps dropping while validation RMSE spikes sharply to 1.434 ± 0.04146 at degree 8 as the expanded polynomial terms overfit experimental noise. Thus, degree 5 was selected as optimal.
### Neural Network vs. Polynomial Regression
Comparing the 4-fold cross-validation results of the optimized FCNN and the degree-5 polynomial model reveals distinct trade-offs in target accuracy and runtime:

Both models achieve nearly identical accuracy on Specific Death Rate (0.003287 vs. 0.003294 d⁻¹), while the degree-5 polynomial slightly outperforms on Specific Growth Rate (0.02663 vs. 0.02709 d⁻¹). However, the FCNN reduces Specific Production Rate error by ~2.6% (2.486 vs. 2.552 pg cell⁻¹ d⁻¹) with lower fold-to-fold variance, demonstrating superior capacity to capture nonlinear metabolic saturation effects. Overall, despite the similar results, the FCNN model was slightly better with a lower RMSE across 2 of the 3 targets and with smaller standard deviations as well. Computationally, fitting both models completed in a few minutes with the selected hyperparameters. In certain cases, the FCNN hyperparameters, such as the number of epochs, can easily be increased to better model the process and capture subtle patterns that the polynomial model would fail to detect. This will also extend the model's training time, but makes the FCNN the preferable model when training speed isn't the most important factor and high accuracy is paramount.


### References
[1] 