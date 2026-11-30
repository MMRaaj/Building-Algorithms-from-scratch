# Building Algorithms from Scratch

Machine learning algorithms implemented from scratch in NumPy — no scikit-learn. Each notebook builds the algorithm from first principles, runs it on a real dataset, and reports the result.

## Algorithms

| Notebook | Algorithm | Dataset | Result |
| --- | --- | --- | --- |
| `Linear Regression.ipynb` | Linear regression with polynomial, radial-basis, and Bayesian (regularised) models | `crash.txt` — NHTSA crash-test dummy data (time in ms vs. head acceleration) | Best regularised model: α = 0.003126 |
| `Logistic Regression using Iris dataset.ipynb` | Multiclass (softmax) logistic regression, optimised with SciPy | Iris — 150 flowers, 4 features, 3 species | **98.67% test accuracy** |
| `Naive Bayes using MNIST dataset.ipynb` | Bernoulli Naive Bayes (Dirichlet prior) + Gaussian Naive Bayes with ROC curve | MNIST — 60,000 train / 10,000 test images, 28×28 pixels | **66.91% test accuracy** (Bernoulli) |
| `K-Nearest neighbor algorithm using MNIST dataset.ipynb` | K-Nearest Neighbours with Euclidean distance, k = 1, 3, 5, 7, 9, 5-fold cross-validation | MNIST, digits 1, 2 and 7 | Best k = 3, **93.33% test accuracy** |
| `K-Means clustering using MNIST dataset.ipynb` | K-Means clustering with random, K-means++, and known-label initialisation | MNIST test set — 10,000 images | Random init converged in 50 iterations |
| `Hidden Markov Model.ipynb` | Forward–backward algorithm, MAP estimate of hidden state | Simulated "occasionally dishonest casino" — 1,000 die rolls | Model tracks fair/loaded switches |

## How each one works

### Linear Regression
Fits linear models with the normal equations (`w = (XᵀX)⁻¹Xᵀy`). Three variants: polynomial basis (degrees 1–20), radial basis functions (L = 5, 10, 15, 20, 25), and a Bayesian model with a prior (β = 0.0025, α searched over 10⁻⁸ to 10⁰). Train/test split is even rows vs. odd rows. Train vs. test RMS error is plotted for each model to show overfitting.

### Logistic Regression
One-hot encodes the three Iris species, adds a bias term, and splits 75 train / 75 test (25 of each species in each set). A Gaussian prior (α = 0.003126) is added to the objective, which is minimised with `scipy.optimize.minimize`. Test points are classified by the highest softmax probability.

### Naive Bayes
Loads the MNIST byte files, strips the headers, and reshapes the images to 60,000 × 784 (train) and 10,000 × 784 (test). The Bernoulli model binarises pixels to {0, 1} and estimates class-conditional probabilities with a uniform Dirichlet prior. The Gaussian model distinguishes digit 5 from all other digits and plots an ROC curve over varying thresholds.

### K-Nearest Neighbours
Implements brute-force nearest-neighbour search with 784-dimensional Euclidean distance. 5-fold cross-validation on 600 examples (200 each of digits 1, 2, 7) picks the best k; the chosen model is then tested on 150 held-out examples and correctly/incorrectly classified examples are plotted.

### K-Means Clustering
Implements the assignment step, mean-update step, and iteration to convergence, printing progress as it goes. Compares three initialisations for k = 10: ten random points, K-means++, and one real example from each true digit class. Cluster centres are visualised as 28 × 28 images.

### Hidden Markov Model
Simulates a casino that is usually fair (each die face equally likely) but sometimes switches to a loaded die (rolls a 6 half the time). Given only the observed rolls, the forward algorithm estimates P(loaded) at each step, and the backward pass refines it into the full posterior. Both estimates are plotted against the true hidden state.

## How to run

```bash
pip install numpy matplotlib scipy
```

Then open any notebook in Jupyter or Google Colab and run the cells top to bottom.

**Note on data:** the datasets (`crash.txt`, `iris.data`, and the MNIST `.ubyte` files) are not included in this repo — download them from their original sources (MNIST from [yann.lecun.com](https://yann.lecun.com/exdb/mnist/)) and place them in the same folder as the notebook. Some notebooks also contain a hardcoded Windows working-directory path from when they were first written; if a cell fails with a "file not found" error, run it from the folder containing the data files instead.

## Tech

Python · NumPy · Matplotlib · SciPy
