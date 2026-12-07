# cml — C Machine Learning Library

A from-scratch machine learning library written in C11.

```
CML
├── Memory        → allocates memory safely (Phase 0)
├── Error         → standardizes failures & logging (Phase 1)
├── Math          → numerical foundation & tolerances (Phase 2)
├── Vector        → vector engine & linear algebra (Phase 2)
├── Matrix        → 2D numerical data structures (Phase 3)
├── Statistics    → descriptive & inferential statistics (Phase 4)
├── Preprocessing → scaling, imputation, outlier detection (Phase 4)
├── Dataset       → datasets, shuffling, train/test splitting (Phase 4)
├── Regression    → closed-form simple linear regression (Phase 5)
├── Loss          → regression cost functions (Phase 6)
├── Classification → binary label and dataset validation (Phase 7)
├── Activation    → scalar and vector sigmoid, softmax (Phase 7)
├── Network       → dense inference and backpropagation (Phases 8–9)
├── Optimizer     → mini-batches, adaptive updates, early stopping (Phase 10)
├── Models        → metrics and versioned persistence (Phase 11)
├── Neighbors     → K-nearest neighbors and K-means (Phase 12)
└── ...
```

---

## Build & Test

```sh
# Build default target
make

# Run all test suites
make test

# Run specific test suites
make test-memory
make test-error
make test-vector
make test-matrix
make test-statistics
make test-preprocessing
make test-dataset
make test-linear-regression
make test-loss
make test-optimizer
make test-classification
make test-activation
make test-logistic
make test-network
make test-backpropagation
make test-advanced-optimizers
make test-models
make test-neighbors

# Run example programs
make example
make example-vector
make example-matrix
make example-analysis
make example-csv-analysis
make example-linear-regression
make example-housing-regression
make example-housing-prediction ROW=3
make example-xor
make example-model-workflow

# Run with AddressSanitizer & UndefinedBehaviorSanitizer
make sanitize

# Run matrix and training benchmarks
make benchmark
```

---

## Analyze a CSV

Run `make example-csv-analysis` to build the example and analyze the bundled
[housing data](examples/housing.csv) with an 80/20 train/test split and seed 48.
To pass your own CSV, split ratios, and seed, run the executable from the repo
root. The optional validation ratio goes before the seed.

```sh
./build/csv_analysis_example examples/housing.csv 0.8 0.2 48
./build/csv_analysis_example examples/housing.csv 0.6 0.2 0.2 48
```

The sample contains 5,000 synthetic houses with 14 numeric features. `Size (sqft)`
is above-grade living area, and `Basement (sqft)` is finished basement area.
Bathrooms count half baths as `0.5`. Condition runs from `1` (poor) to `5`
(excellent), and update age measures years since construction or the last major
renovation. Central AC, fireplace, and pool use `0` for absent and `1` for present.
The target is synthetic price in US dollars.

Use unquoted column names in the header and complete rows of finite numbers.
Put the target in the last column. The ratios must add up to 1, with at least
one row in each requested split. The example reports descriptive statistics for
the raw columns and the row count and target mean of each split. The same file,
ratios, and seed reproduce the same split.

## Fit a house price model

Run `make example-housing-regression` to fit multiple linear regression on 80%
of the housing data with seed 48. It reports MAE, RMSE, and R² on the held-out
20% and prints one prediction alongside its known price.

To predict a house from [the sample prediction CSV](examples/houses_to_predict.csv),
pass its row number. Row `1` is the first house after the header. The sample has
10 rows, and the Make target defaults to row `1`.

```sh
make example-housing-prediction ROW=3
```

To choose a different prediction file, split, or seed, run the example directly.
The prediction CSV uses the training feature headers in the same order and
contains only feature values. Each run fits the model on the training CSV.

```sh
./build/housing_regression_example examples/housing.csv 0.8 0.2 48 \
  --predict-row examples/houses_to_predict.csv 3
```

You can also pass the feature values directly in CSV header order.

```sh
./build/housing_regression_example examples/housing.csv 0.8 0.2 48 \
  2050 3 12 2.5 7200 2 2 350 180 4 5 1 1 0
```

For `housing.csv`, the inputs are living area, bedrooms, age, bathrooms, lot
area, stories, garage spaces, finished basement area, deck area, condition,
update age, central AC, fireplace, and pool. The model learns from the synthetic
prices in the CSV.

## Build and link the library

Make produces `build/libcml.a`. Include `<cml.h>` and link it with the C math
library. CMake can build and install the same library on POSIX systems.

```sh
cc -std=c11 -Iinclude my_program.c build/libcml.a -lm -o my_program
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake
ctest --test-dir build/cmake --output-on-failure
```

Available phase guides are
[0](docs/PHASE_0.md), [1](docs/PHASE_1.md), [2](docs/PHASE_2.md),
[3](docs/PHASE_3.md), [4](docs/PHASE_4.md), [5](docs/PHASE_5.md),
[6](docs/PHASE_6.md), [7](docs/PHASE_7.md), [8](docs/PHASE_8.md),
[9](docs/PHASE_9.md), [10](docs/PHASE_10.md), [11](docs/PHASE_11.md), and
[12](docs/PHASE_12.md). [Project roadmap](docs/GUIDE2ML.md)

---

## Phase 12 · Performance and Advanced Algorithms

The native matrix kernel uses cache blocking. For larger finite inputs,
optional OpenBLAS or Apple Accelerate builds use CBLAS. K-nearest neighbors
copies its training data, and K-means uses seeded initialization and
deterministic cluster assignment. [Phase 12 guide](docs/PHASE_12.md)

```sh
# Apple Accelerate on macOS
make BUILD_DIR=build/accelerate BLAS=accelerate benchmark

# OpenBLAS available through pkg-config
OPENBLAS_NUM_THREADS=1 make BUILD_DIR=build/openblas BLAS=openblas benchmark
```

Use `-DCML_BLAS=accelerate` or `-DCML_BLAS=openblas` for CMake. The
training benchmark accepts `--stress` to include one million samples.

---

## Phase 11 · Evaluation and Persistence

Use regression metrics, binary and multiclass reports, ROC-AUC, stratified
splitting, k-fold splits, and partial-batch iteration. Save and reload linear,
binary logistic, multiclass, and dense network models in a versioned binary
format. The workflow example fits preprocessing on the training set, chooses
its threshold on validation data, and checks that reloaded predictions match on
held-out data. [Phase 11 guide](docs/PHASE_11.md)

---

## Phase 10 · Advanced Training

Select SGD, classical momentum, AdaGrad, RMSProp, or Adam. Training supports
mini-batches, seeded shuffling, learning-rate schedules, validation stopping,
clipping, epoch history, and a best-model checkpoint callback.
[Phase 10 guide](docs/PHASE_10.md)

---

## Phase 9 · Backpropagation

Train dense networks with mean squared error, sigmoid binary cross-entropy,
or softmax categorical cross-entropy. The central-difference checker verifies
the analytical derivatives. Run `make example-xor` to see a two-layer network
learn the four XOR cases. [Phase 9 guide](docs/PHASE_9.md)

---

## Phase 8 · Dense Networks

Compose dense layers with identity, ReLU, sigmoid, tanh, or softmax. Network
weights are initialized from a seed. Single-sample and batch predictions use
the same forward pass. [Phase 8 guide](docs/PHASE_8.md)

---

## Phase 7 · Classification Foundation and Sigmoid

Binary targets live in `CMLDataset.y` as exact `0.0` and `1.0` values. The
classification validators borrow the data and can report both class counts.
Imbalanced and single-class datasets are valid at this stage. An empty or
inconsistent shape returns `CML_ERROR_INVALID_DIMENSION`. Missing storage or
a finite label outside the encoding returns `CML_ERROR_INVALID_ARGUMENT`.
NaN and infinity in labels or features return `CML_ERROR_NUMERICAL`.
Unaddressable dimensions return `CML_ERROR_OVERFLOW`.
[Classification API](include/cml/classification.h)

The sigmoid computes $1/(1+e^{-z})$ for nonnegative logits and
$e^z/(1+e^z)$ for negative logits, so the exponential always receives a
nonpositive argument for real inputs. The scalar and vector forms propagate
NaN and map negative and positive infinity to `0.0` and `1.0`. The vector
form can write to an equal-size output or update the input in place.
[Activation API](include/cml/activation.h)

### Logistic regression and evaluation

The binary classifier owns its weights and bias, stored in a single parameter
vector. Creation initializes zero parameters and a threshold of `0.5`. A
successful fit or parameter installation makes it ready to predict. The model
supports threshold changes, cloning, batch prediction, class weighting, and L1
and L2 penalties. Binary metrics provide a confusion matrix and six rates. ROC
evaluation groups tied scores and reports AUC and the best F1 threshold.

Multiclass classification supports one-vs-rest and joint softmax training with
integer class indices. [Phase 7 guide](docs/PHASE_7.md)

---

## Phase 6 · Loss Functions and Gradients

For $m$ samples, define the residual $r_i = x_i^T w + b - y_i$.
The mean squared error is $J = \frac{1}{m}\sum_i r_i^2$.
Its weight and intercept derivatives are
$\nabla_w J = \frac{2}{m}X^T r$ and
$\frac{\partial J}{\partial b} = \frac{2}{m}\sum_i r_i$.

`cml_linear_regression_mse_gradient` takes a parameter vector ordered as
weights followed by intercept and writes the gradient in the same order. It
accepts any positive number of feature columns. Use `cml_vector_norm_l2` to
measure the gradient magnitude. The loss API provides SSE, MSE, RMSE, and MAE
for paired vectors. [Loss API](include/cml/loss.h)

Loss and gradient calls preserve their outputs on failure. They return
`CML_ERROR_INVALID_ARGUMENT` for null pointers, `CML_ERROR_INVALID_DIMENSION`
for empty or incompatible shapes, and `CML_ERROR_NUMERICAL` for non-finite
inputs or overflow in the calculation. Gradient dimensions that exceed the
addressable size return `CML_ERROR_OVERFLOW`. Scratch allocation failures
return `CML_ERROR_OUT_OF_MEMORY`.

The optimizer supports generic objectives, reproducible full-batch, stochastic,
and mini-batch training, momentum, learning-rate schedules, gradient clipping,
and early stopping. A training observer receives epoch metrics and candidate
parameters. The central-difference checker verifies analytical gradients.
[Optimizer types](include/cml/optimizer.h)

---

## Phase 5 · Simple Linear Regression

Fit a model with `cml_linear_regression_fit` using an `N × D` feature
matrix and a target vector of length `N`. Multiple features use Householder
QR and require a full-rank design. The model owns its
coefficients and borrows the training data for the duration of the fit.
Use `cml_linear_regression_predict` with a one-element feature vector after a
successful fit. A constant feature yields a zero slope and the target mean.
A failed refit preserves the previous coefficients.

`make example-linear-regression` fits `y = 2x + 1` and predicts `21` for the
unseen input `10`. [Public API](include/cml/linear_regression.h)

---

## Phase 4 · Statistics & Data Processing

Comprises three integrated modules:
1. **Statistics** ([`include/cml/statistics.h`](include/cml/statistics.h), [`src/statistics.c`](src/statistics.c))
2. **Preprocessing** ([`include/cml/preprocessing.h`](include/cml/preprocessing.h), [`src/preprocessing.c`](src/preprocessing.c))
3. **Dataset** ([`include/cml/dataset.h`](include/cml/dataset.h), [`src/dataset.c`](src/dataset.c))

### Key Capabilities

1. **Descriptive Statistics:**
   - Vector metrics: `cml_stat_sum`, `cml_stat_mean`, `cml_stat_median`, `cml_stat_min`, `cml_stat_max`, `cml_stat_range`.
   - Numerically stable variance and standard deviation using Welford's algorithm (`cml_stat_variance`, `cml_stat_stddev`).
   - Order statistics: `cml_stat_percentile`, `cml_stat_quantile`, `cml_stat_quartiles` ($Q_1, Q_2, Q_3$), `cml_stat_iqr`.
   - Column-wise matrix statistics: `cml_stat_matrix_col_means`, `cml_stat_matrix_col_medians`, `cml_stat_matrix_col_stddev`, `cml_stat_matrix_col_iqr`.

2. **Covariance & Pearson Correlation:**
   - Sample and population covariance between vectors (`cml_stat_covariance`).
   - Pearson correlation coefficient $r \in [-1, 1]$ (`cml_stat_correlation`).
   - Pairwise covariance and correlation matrices for datasets (`cml_stat_covariance_matrix`, `cml_stat_correlation_matrix`).

3. **Data Quality & Missing Value Imputation:**
   - Detection: `cml_prep_count_nan`, `cml_prep_count_inf`, `cml_prep_count_nonfinite`, `cml_prep_is_finite`.
   - Imputation strategies: constant replacement, mean imputation, median imputation, and removal of invalid rows.

4. **Outlier Detection & Handling:**
   - Interquartile Range (IQR) method: $[Q_1 - k \cdot IQR, Q_3 + k \cdot IQR]$.
   - Z-score method: $|z| > \text{threshold}$.
   - Handling: Winsorization (`cml_prep_winsorize`), median replacement (`cml_prep_outliers_replace_median`).

5. **Feature Scalers (Data Leakage Prevention):**
   - Implements strict `fit` and `transform` interfaces.
   - `CMLMinMaxScaler`: maps features to $[a, b]$, handles constant features.
   - `CMLStandardScaler`: transforms to zero mean and unit variance ($z = (x - \mu) / \sigma$).
   - `CMLRobustScaler`: centers by median and scales by IQR.
   - Inverse transformation support for all scalers.
   - `CMLPipeline`: sequential chaining of imputation, clipping, and scaling.

6. **Dataset Architecture & Splitting:**
   - `CMLDataset`: encapsulates feature matrix $X$ and target vector $y$ with metadata.
   - Reproducible Fisher-Yates shuffling (`cml_dataset_shuffle`) with explicit 64-bit seed.
   - Disjoint train/validation/test splitting (`cml_dataset_split`) preserving feature-target alignment.
   - CSV dataset loader (`cml_dataset_from_csv`) and exporter (`cml_dataset_to_csv`).

---

## Phase 3 · Matrix Engine

Declared in [`include/cml/matrix.h`](include/cml/matrix.h), implemented in [`src/matrix.c`](src/matrix.c).

### `CMLMatrix` Structure

```c
typedef struct CMLMatrix {
    double *data;     /* contiguous dynamically allocated row-major array */
    size_t rows;      /* number of rows */
    size_t cols;      /* number of columns */
    size_t capacity;  /* allocated buffer capacity in elements */
} CMLMatrix;
```

**Memory Layout:**
Contiguous row-major storage. Element at row $r$ and column $c$ is indexed linearly via:
$$\text{index} = r \times \text{cols} + c$$

---

## Phase 2 · Vector Engine

Declared in [`include/cml/vector.h`](include/cml/vector.h) and [`include/cml/math.h`](include/cml/math.h), implemented in [`src/vector.c`](src/vector.c) and [`src/math.c`](src/math.c).

### `CMLVector` Structure

```c
typedef struct CMLVector {
    double *data;     /* contiguous dynamically allocated array */
    size_t size;      /* number of active elements */
    size_t capacity;  /* allocated buffer capacity */
} CMLVector;
```

---

## Phase 1 · Error & Logging Module

Declared in [`include/cml/error.h`](include/cml/error.h), implemented in [`src/error.c`](src/error.c).
- Standardized `CMLStatus` error codes.
- `cml_status_string()` for human-readable error descriptions.
- `cml_log()` printf-style variadic logger with severity levels (`DEBUG`, `INFO`, `WARN`, `ERROR`, `FATAL`).
- Runtime log level filtering (`cml_log_set_level()`).
- File logging & mirroring (`cml_log_set_file()`, `cml_log_close_file()`).

---

## Phase 0 · Memory Module

Declared in [`include/cml/memory.h`](include/cml/memory.h), implemented in [`src/memory.c`](src/memory.c).
- `cml_malloc`, `cml_calloc`, `cml_realloc`, `cml_free`, `cml_mem_copy`.
- Safe failure handling and multiplication overflow protection.
