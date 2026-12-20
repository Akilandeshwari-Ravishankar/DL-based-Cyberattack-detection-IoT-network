# Attention comparison

Question: does self-attention in front of the optimized MLP improve 8-class detection by using relationships between the 39 traffic features?

Selection metric: validation Macro F1. The test set was read only after this choice.

## Validation

          model  attention_blocks  val_macro_f1  val_balanced_accuracy  val_mcc  val_accuracy  val_macro_precision  val_macro_recall  train_macro_f1      gap  best_epoch  best_val_loss  f1_Web-based  f1_Reconnaissance  f1_Brute Force  f1_Spoofing
Attention + MLP                 2      0.722130               0.704263 0.772026      0.869473             0.762347          0.704263        0.727557 0.005427          10       0.307088      0.500645           0.511270        0.606766     0.854885
   Standard MLP                 0      0.712256               0.699383 0.766743      0.866548             0.736168          0.699383        0.727708 0.015452          15       0.332194      0.506658           0.521739        0.594989     0.770000
Attention + MLP                 1      0.709806               0.692496 0.767103      0.866773             0.741984          0.692496        0.720872 0.011067          15       0.314275      0.494237           0.517207        0.598431     0.770224

Selected: Attention + MLP with 2 attention block(s).

## Test, selected architecture

- accuracy: 0.8684
- balanced_accuracy: 0.7009
- macro_precision: 0.7577
- macro_recall: 0.7009
- macro_f1: 0.7178
- mcc: 0.7701

## Test, standard MLP

- accuracy: 0.8662
- balanced_accuracy: 0.6969
- macro_precision: 0.7333
- macro_recall: 0.6969
- macro_f1: 0.7094
- mcc: 0.7661

Test Macro F1 changed by +0.0084 relative to the standard MLP.

## Per-class test F1

         class   mlp_f1  selected_f1  difference
        BENIGN 0.712290     0.719428    0.007138
          DDoS 0.934503     0.934206   -0.000296
           DoS 0.665230     0.650187   -0.015043
Reconnaissance 0.516878     0.514159   -0.002719
     Web-based 0.512883     0.505038   -0.007845
   Brute Force 0.565558     0.567737    0.002179
      Spoofing 0.770061     0.854585    0.084524
         Mirai 0.998173     0.997125   -0.001048
