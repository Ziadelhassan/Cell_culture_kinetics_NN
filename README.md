# Cell Culture Kinetics Prediction with Neural Networks
This project implements and optimizes a fully connected neural network (FCNN) designed to model and predict cellular kinetics in bioprocess cultures.
Using seven critical environmental and metabolic inputs—temperature, pH, viable cell density, and concentrations of glucose, glutamine, lactate, and ammonia—the model simultaneously predicts specific cell growth rate, specific death rate, and specific recombinant protein production rate.
Testing different experimental conditions is a huge investment of time and resources in biochemical processes. This program allows engineers to optimize the production through simulation, only using computational power, and minimizing costs.

## Highlights
• Engineered a multi-output fully connected neural network (FCNN) to simultaneously predict specific cell growth, death, and recombinant protein production rates from seven bioprocess variables.
• Preprocessed multi-scale experimental bioreactor data through train-validation-test splitting and feature normalization to prevent data leakage and stabilize gradient descent.
• Optimized network architecture and training hyperparameters—including hidden layers, activation functions, learning rate, batch size, and weight decay—to capture complex, nonlinear cellular kinetics without overfitting.
• Evaluated model generalization on unseen test data using statistical error metrics and parity plots to validate predictive accuracy across varying culture conditions.
• Compared the FCNN model performance with an optimized polynomial regression model to demonstrate the superior ability of more complex models to fit high dimensional non-linear bioprocesses.

## Environment
* Python 3.14.7
* matplotlib v3.11.0
* numpy 2.5.2
* pandas 3.0.5
* scikit-learn 1.9.0
* torch 2.13.0+cpu


## Code Design

### Data Loading, Input Features, and Prediction Targets
Hannah

### Data Splitting and Preprocessing
Hannah

### Neural Network Architecture and Training
Hannah

### Hyperparameter Grid Search and Model Selection
Hannah

### Four-Fold Cross-Validation
Hannah

### One-Factor-at-a-Time Experiments with Three-Fold Cross-Validation
Ziad

### Polynomial Regression Pipeline and Degree Selection
After completing the neural network experiments, the program constructs a scikit-learn pipeline, standardizes the features, and evaluates polynomial degrees 1 through 8 via 4-fold GridSearchCV on x_train and y_train. A custom scoring dictionary tracks combined and target-specific negative RMSE. The script then saves the full cross-validation dictionary, negates scores back into positive physical units for a clean summary table, and plots a 2×2 training-versus-validation RMSE curve using matplotlib.
High-degree polynomial expansion magnifies large-scale features like viable cell density, causing numerical instability unless StandardScaler is fitted independently inside each fold. Converting scikit-learn’s negative RMSE back to positive units and plotting validation curves clearly exposes where higher polynomial degrees begin to overfit. The summary table and plots generated afterward allow for a clean visual representation of the results.
This stage establishes a rigorous classical benchmark under the exact same 4-fold cross-validation framework as the optimal FCNN, enabling a direct comparison of predictive accuracy and generalization across both modeling approaches. This comparison begins the trade-off analysis between model performance and model complexity.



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
To establish a classical baseline, polynomial regression models of degrees 1 through 8 were evaluated using 4-fold cross-validation (12_table_poly_summary.csv and figure_02_validation_curve_poly.png).
The plots and table below show the performance and evaluation metrics of the polynomial model at different degrees.

![Polynomial Regression Validation Curves](figures/figure_02_validation_curve_poly.png)

| Degree | Overall RMSE | Specific Growth Rate RMSE ($\text{d}^{-1}$) | Specific Death Rate RMSE ($\text{d}^{-1}$) | Specific Production Rate RMSE ($\text{pg cell}^{-1} \text{d}^{-1}$) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | $1.328 \pm 0.03251$ | $0.04782 \pm 0.000801$ | $0.003921 \pm 4.547 \times 10^{-5}$ | $3.932 \pm 0.09671$ |
| 2 | $1.104 \pm 0.02805$ | $0.03617 \pm 0.0004854$ | $0.003470 \pm 2.272 \times 10^{-5}$ | $3.271 \pm 0.08375$ |
| 3 | $0.9774 \pm 0.02152$ | $0.03106 \pm 0.0002751$ | $0.003317 \pm 2.138 \times 10^{-5}$ | $2.898 \pm 0.06433$ |
| 4 | $0.8916 \pm 0.01743$ | $0.02758 \pm 0.0002858$ | $0.003272 \pm 2.483 \times 10^{-5}$ | $2.644 \pm 0.05215$ |
| **5** | **$0.8605 \pm 0.007817$** | **$0.02663 \pm 0.0002344$** | **$0.003294 \pm 2.976 \times 10^{-5}$** | **$2.552 \pm 0.02333$** |
| 6 | $0.8768 \pm 0.004317$ | $0.02703 \pm 0.0002846$ | $0.003412 \pm 3.226 \times 10^{-5}$ | $2.600 \pm 0.01289$ |
| 7 | $0.9728 \pm 0.01168$ | $0.02986 \pm 0.0003599$ | $0.003832 \pm 6.271 \times 10^{-5}$ | $2.885 \pm 0.03489$ |
| 8 | $1.434 \pm 0.04146$ | $0.04541 \pm 0.0005489$ | $0.005801 \pm 0.0002585$ | $4.252 \pm 0.1240$ |

At degree 1, elevated training and validation RMSEs (overall \(1.328 \pm 0.03251\)) confirm that linear models underfit cellular kinetics.
Validation error decreases steadily up to degree 5, which achieves the lowest overall RMSE of \(0.8605 \pm 0.007817\), with target RMSEs of \(0.02663 \pm 0.0002344\) \(d^{-1}\) for Specific Growth Rate, \(0.003294 \pm 2.976 \times 10^{-5}\) \(d^{-1}\) for Specific Death Rate, and \(2.552 \pm 0.02333\) \(pg \cdot cell^{-1} \cdot d^{-1}\) for Specific Production Rate.
Beyond degree 5, training error keeps dropping while validation RMSE spikes sharply to \(1.434 \pm 0.04146\) at degree 8 as the expanded polynomial terms overfit experimental noise. Thus, degree 5 was selected as optimal.

### Neural Network vs. Polynomial Regression
Comparing the 4-fold cross-validation results of the optimized FCNN and the degree-5 polynomial model reveals distinct trade-offs in target accuracy and runtime:

| Model | Growth RMSE ($\text{d}^{-1}$) | Death RMSE ($\text{d}^{-1}$) | Production RMSE ($\text{pg cell}^{-1} \text{d}^{-1}$) | Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **Optimized FCNN** | $0.02709 \pm 0.0002669$ | **$0.003287 \pm 2.612 \times 10^{-5}$** | **$2.486 \pm 0.01694$** | Minutes |
| **Polynomial (Degree 5)** | **$0.02663 \pm 0.0002344$** | $0.003294 \pm 2.976 \times 10^{-5}$ | $2.552 \pm 0.02333$ | Minutes |

Both models achieve nearly identical accuracy on Specific Death Rate (\(0.003287\) vs. \(0.003294\) \(d^{-1}\)), while the degree-5 polynomial slightly outperforms on Specific Growth Rate (\(0.02663\) vs. \(0.02709\) \(d^{-1}\)).
However, the FCNN reduces Specific Production Rate error by ~2.6% (\(2.486\) vs. \(2.552\) \(pg \cdot cell^{-1} \cdot d^{-1}\)) with lower fold-to-fold variance, demonstrating superior capacity to capture nonlinear metabolic saturation effects.
Overall, despite the similar results, the FCNN model was slightly better with a lower RMSE across 2 of the 3 targets and with smaller standard deviations as well.
Computationally, fitting both models completed in a few minutes with the selected hyperparameters.
In certain cases, the FCNN hyperparameters, such as the number of epochs, can easily be increased to better model the process and capture subtle patterns that the polynomial model would fail to detect.
This will also extend the model's training time, but makes the FCNN the preferable model when training speed isn't the most important factor and high accuracy is paramount. 