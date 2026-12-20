# MLP validation summary

The test set was not used to choose these hyperparameters.

Rows: 399,996. Train 239,997, validation 79,999, test 80,000 (held out). QUICK_CHECK=False. Device: cuda.

Baseline: lr=0.001, optimizer=adam, n_layers=2, n_neurons=128, dropout=0.2, activation=relu.

## One-factor validation Macro F1

- **Learning rate.** Best on this slice: `0.001` (validation Macro F1 0.6904). 0.001 -> 0.6904; 0.01 -> 0.6833; 0.0001 -> 0.6256.
- **Optimizer.** Best on this slice: `adam` (validation Macro F1 0.6904). adam -> 0.6904; sgd -> 0.1050.
- **Hidden layers.** Best on this slice: `3` (validation Macro F1 0.6929). 3 -> 0.6929; 2 -> 0.6904; 1 -> 0.6742.
- **Neurons per hidden layer.** Best on this slice: `512` (validation Macro F1 0.7057). 512 -> 0.7057; 256 -> 0.6995; 128 -> 0.6904; 64 -> 0.6663.
- **Dropout.** Best on this slice: `0.0` (validation Macro F1 0.6936). 0.0 -> 0.6936; 0.2 -> 0.6904; 0.3 -> 0.6803; 0.5 -> 0.6620.
- **Activation.** Best on this slice: `relu` (validation Macro F1 0.6904). relu -> 0.6904; leaky_relu -> 0.6885; tanh -> 0.6835.

## MLP selected for the attention comparison

`best of each factor` with lr=0.001, optimizer=adam, layers=3, neurons=512, dropout=0.0, activation=relu.
Restored epoch 15. Train Macro F1 0.7277. Validation Macro F1 0.7123.
