# 2D-3D Registration

`dataset` contains scripts to generate the dataset from NIFTI images.

`registration` contains a first attempt at directly regressing Euler angles from 3D volume and 2D xray projection. We did not manage to get interesting results thus this direction was abandoned.

`registration_iterative` contains a model using multiple iterations, and xray projections to register. This direction was more promising therefore we continued with this strategy.

In the `registration_iterative` folder, we can find the following files:

1. `model.py` which contains the baseline model (more details in our report).
2. `model_deeper.py` contains the model with the convolutional feature extractor
3. `train_model.ipynb` contains the training code for the baseline model
4. `train_model_deeper.ipynb` contains the training code for the model with the feature extractor 
5. `dataset.py` contains the definition for the PyTorch Dataset (used for training, evaluation and testing)

The notebooks showing the results for the total occlusions and movements applications of our registration model can be found in the `registration_iterative` folder, in the files `total_blockage.ipynb` and `movement.ipynb`.
