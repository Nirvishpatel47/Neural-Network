# Generated Using AI / You may use a different datasets available as needed.

from sklearn.datasets import (
    make_moons,
    make_circles,
    make_blobs,
    make_classification,
    make_regression,
    make_gaussian_quantiles,
    load_iris,
    load_wine,
    load_breast_cancer,
    load_digits,
    load_diabetes,
)


class Dataset:
    # Ordered from simplest to most complicated across basic, synthetic, and real-world sets.
    ORDER = [
        # 1. Basic logic and arithmetic
        "and",
        "or",
        "nand",
        "xor",
        "xnor",
        "majority_3",
        "parity_3",
        "polynomial",
        "quadratic_3",
        # 2. Synthetic classification
        "blobs",
        "moons",
        "circles",
        "gaussian",
        "classification",
        # 3. Synthetic regression
        "regression",
        # 4. Real-world classification
        "iris",
        "wine",
        "breast_cancer",
        "digits",
        # 5. Real-world regression
        "diabetes",
    ]

    BASIC = {
        "and": ([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 0, 0, 1]),
        "or": ([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 1]),
        "nand": ([[0, 0], [0, 1], [1, 0], [1, 1]], [1, 1, 1, 0]),
        "xor": ([[0, 0], [0, 1], [1, 0], [1, 1]], [0, 1, 1, 0]),
        "xnor": ([[0, 0], [0, 1], [1, 0], [1, 1]], [1, 0, 0, 1]),
        "majority_3": (
            [
                [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
            ],
            [0, 0, 0, 1, 0, 1, 1, 1],
        ),
        "parity_3": (
            [
                [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
                [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1],
            ],
            [0, 1, 1, 0, 1, 0, 0, 1],
        ),
        "polynomial": (
            [[1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 8]],
            [5, 13, 25, 41, 61, 85, 113],
        ),
        "quadratic_3": (
            [[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7], [6, 7, 8]],
            [14, 29, 50, 77, 110, 149],
        ),
    }

    REAL = {
        "iris": load_iris,
        "wine": load_wine,
        "breast_cancer": load_breast_cancer,
        "digits": load_digits,
        "diabetes": load_diabetes,
    }

    SYNTHETIC = {
        "blobs": make_blobs,
        "moons": make_moons,
        "circles": make_circles,
        "gaussian": make_gaussian_quantiles,
        "classification": make_classification,
        "regression": make_regression,
    }

    CATALOG = {
        "and": {
            "task": "classification",
            "difficulty": "simple",
            "purpose": "Learn the logical AND truth table for two binary inputs.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
            },
            "targets": {
                "0": "False / inactive output (x1 and x2 are not both 1).",
                "1": "True / active output (both x1 and x2 equal 1).",
            },
            "expected_output": "Predict whether both inputs are 1 (class 1) or not (class 0).",
            "tests": "Basic forward/backward pass convergence and linearly separable binary classification.",
        },
        "or": {
            "task": "classification",
            "difficulty": "simple",
            "purpose": "Learn the logical OR truth table for two binary inputs.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
            },
            "targets": {
                "0": "False / inactive output (both x1 and x2 equal 0).",
                "1": "True / active output (at least one of x1 or x2 equals 1).",
            },
            "expected_output": "Predict whether at least one input is 1 (class 1) or both are 0 (class 0).",
            "tests": "Basic learning dynamics and linearly separable binary classification.",
        },
        "nand": {
            "task": "classification",
            "difficulty": "simple",
            "purpose": "Learn the logical NAND (NOT-AND) truth table for two binary inputs.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
            },
            "targets": {
                "0": "False / inactive output (only occurs when both x1 and x2 equal 1).",
                "1": "True / active output (occurs whenever x1 and x2 are not both 1).",
            },
            "expected_output": "Predict class 0 only when both inputs are 1, and class 1 otherwise.",
            "tests": "Negative weights/bias learning on a linearly separable logic gate.",
        },
        "xor": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Learn the logical XOR (exclusive OR) truth table for two binary inputs.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
            },
            "targets": {
                "0": "False / same-bit output (x1 and x2 are equal: both 0 or both 1).",
                "1": "True / different-bit output (x1 and x2 differ: (0, 1) or (1, 0)).",
            },
            "expected_output": "Predict class 1 when the two inputs differ and class 0 when they match.",
            "tests": "Whether the network has at least one hidden layer and non-linearity to solve a non-linearly separable problem.",
        },
        "xnor": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Learn the logical XNOR (equivalence) truth table for two binary inputs.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
            },
            "targets": {
                "0": "False / different-bit output (x1 and x2 differ).",
                "1": "True / same-bit output (x1 and x2 are equal).",
            },
            "expected_output": "Predict class 1 when both inputs match and class 0 when they differ.",
            "tests": "Hidden-layer feature combination and non-linear decision boundaries.",
        },
        "majority_3": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Determine whether more than half of three binary inputs are 1.",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
                "x3": "Third binary input bit (0 or 1).",
            },
            "targets": {
                "0": "Fewer than two 1s in the input triple (sum of inputs is 0 or 1).",
                "1": "Majority of 1s in the input triple (sum of inputs is 2 or 3).",
            },
            "expected_output": "Predict class 1 when at least two of the three inputs are 1, and class 0 otherwise.",
            "tests": "Summing/thresholding across three inputs and learning a monotonic decision rule.",
        },
        "parity_3": {
            "task": "classification",
            "difficulty": "hard",
            "purpose": "Compute 3-bit odd parity (XOR across three binary inputs).",
            "inputs": {
                "x1": "First binary input bit (0 or 1).",
                "x2": "Second binary input bit (0 or 1).",
                "x3": "Third binary input bit (0 or 1).",
            },
            "targets": {
                "0": "Even number of 1s in the input triple (0 or 2 ones).",
                "1": "Odd number of 1s in the input triple (1 or 3 ones).",
            },
            "expected_output": "Predict class 1 when an odd number of inputs equal 1, and class 0 when an even number equal 1.",
            "tests": "Deep/multi-unit non-linear representation capacity where every single bit flips the parity label.",
        },
        "polynomial": {
            "task": "regression",
            "difficulty": "medium",
            "purpose": "Fit a quadratic polynomial mapping two sequential integers to a continuous number (y = x1^2 + x2^2).",
            "inputs": {
                "x1": "First integer feature in the sequence.",
                "x2": "Second integer feature in the sequence (x1 + 1 in the sample set).",
            },
            "targets": {
                "continuous value": "Exact quadratic target value (5, 13, 25, 41, 61, 85, 113) equal to x1^2 + x2^2.",
            },
            "expected_output": "Estimate the continuous numerical output for given (x1, x2) inputs.",
            "tests": "Continuous regression output, non-linear curve approximation, and extrapolation across larger input scales.",
        },
        "quadratic_3": {
            "task": "regression",
            "difficulty": "medium",
            "purpose": "Fit a three-variable quadratic sum mapping three sequential integers to a continuous target (y = x1^2 + x2^2 + x3^2).",
            "inputs": {
                "x1": "First integer feature.",
                "x2": "Second integer feature.",
                "x3": "Third integer feature.",
            },
            "targets": {
                "continuous value": "Exact sum of squares target (14, 29, 50, 77, 110, 149) equal to x1^2 + x2^2 + x3^2.",
            },
            "expected_output": "Estimate the continuous numerical target value from three input features.",
            "tests": "Multi-input regression, non-linear activation smoothness, and gradient scaling on larger target magnitudes.",
        },
        "blobs": {
            "task": "classification",
            "difficulty": "simple",
            "purpose": "Separate isotropic Gaussian point clusters in 2D space.",
            "inputs": {
                "x1": "Horizontal coordinate in 2D feature space.",
                "x2": "Vertical coordinate in 2D feature space.",
            },
            "targets": {
                "0..k-1": "Integer cluster/class label assigned to each generated blob (0, 1, ... depending on centers).",
            },
            "expected_output": "Predict which cluster/class label a 2D point belongs to.",
            "tests": "Cluster separation, multi-sample batch training, and basic multi-class or binary decision boundaries.",
        },
        "moons": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Separate two interleaving crescent-shaped clusters in 2D space.",
            "inputs": {
                "x1": "Horizontal coordinate in 2D space.",
                "x2": "Vertical coordinate in 2D space.",
            },
            "targets": {
                "0": "First crescent-shaped group.",
                "1": "Second crescent-shaped group.",
            },
            "expected_output": "Predict which crescent group (0 or 1) a 2D point belongs to.",
            "tests": "Curved, non-linear decision boundary learning and robustness to noise.",
        },
        "circles": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Separate an inner circle of points from an outer ring around it in 2D space.",
            "inputs": {
                "x1": "Horizontal coordinate in 2D space.",
                "x2": "Vertical coordinate in 2D space.",
            },
            "targets": {
                "0": "Outer ring class.",
                "1": "Inner circle class.",
            },
            "expected_output": "Predict whether a point lies in the outer ring (0) or inner circle (1).",
            "tests": "Radial/circular non-linear boundary formation that a single linear hyperplane cannot solve.",
        },
        "gaussian": {
            "task": "classification",
            "difficulty": "hard",
            "purpose": "Classify points by concentric Gaussian quantiles (radial distance shells from the origin).",
            "inputs": {
                "x1..xn": "Continuous features sampled from a standard normal distribution (2D by default).",
            },
            "targets": {
                "0..n_classes-1": "Quantile shell index ordered by squared norm from the origin (3 classes by default).",
            },
            "expected_output": "Predict which radial quantile shell/class a point belongs to.",
            "tests": "Multi-boundary radial partitioning and hidden-unit capacity across nested regions.",
        },
        "classification": {
            "task": "classification",
            "difficulty": "hard",
            "purpose": "Classify synthetic tabular samples with informative, redundant, and noise features.",
            "inputs": {
                "f1..fn": "Synthetic numerical features (20 features by default), mixing informative signals, redundant combinations, and random noise.",
            },
            "targets": {
                "0..n_classes-1": "Discrete class label assigned to each sample (binary 0/1 by default).",
            },
            "expected_output": "Predict the discrete class label from the feature vector.",
            "tests": "Signal-vs.-noise filtering, weight regularization, and generalization across higher-dimensional synthetic features.",
        },
        "regression": {
            "task": "regression",
            "difficulty": "medium",
            "purpose": "Predict a continuous target from a linear combination of synthetic features plus optional noise.",
            "inputs": {
                "f1..fn": "Continuous numerical input features (100 features by default in scikit-learn).",
            },
            "targets": {
                "continuous value": "Real-valued regression target computed from underlying feature weights and noise.",
            },
            "expected_output": "Estimate the continuous numerical target value for each input sample.",
            "tests": "Regression loss minimization (such as MSE), learning rate stability, and handling noisy continuous targets.",
        },
        "iris": {
            "task": "classification",
            "difficulty": "simple",
            "purpose": "Classify iris flowers into three species using four botanical measurements.",
            "inputs": {
                "sepal length (cm)": "Length of the outer flower sepal in centimeters.",
                "sepal width (cm)": "Width of the outer flower sepal in centimeters.",
                "petal length (cm)": "Length of the inner flower petal in centimeters.",
                "petal width (cm)": "Width of the inner flower petal in centimeters.",
            },
            "targets": {
                "0": "Iris setosa.",
                "1": "Iris versicolor.",
                "2": "Iris virginica.",
            },
            "expected_output": "Predict which of the three iris species (0, 1, or 2) a flower belongs to.",
            "tests": "Real-world tabular multi-class classification and clean decision boundary generalization.",
        },
        "wine": {
            "task": "classification",
            "difficulty": "medium",
            "purpose": "Classify wines grown in the same Italian region into three cultivars from 13 chemical analyses.",
            "inputs": {
                "alcohol": "Alcohol content measure.",
                "malic_acid": "Malic acid concentration.",
                "ash": "Ash content.",
                "alcalinity_of_ash": "Alcalinity of ash.",
                "magnesium": "Magnesium level.",
                "total_phenols": "Total phenols concentration.",
                "flavanoids": "Flavanoids concentration.",
                "nonflavanoid_phenols": "Nonflavanoid phenols concentration.",
                "proanthocyanins": "Proanthocyanins level.",
                "color_intensity": "Color intensity measure.",
                "hue": "Hue value.",
                "od280/od315_of_diluted_wines": "Optical density ratio OD280/OD315 of diluted wines.",
                "proline": "Proline amino acid level.",
            },
            "targets": {
                "0": "Cultivar class 0.",
                "1": "Cultivar class 1.",
                "2": "Cultivar class 2.",
            },
            "expected_output": "Predict which of the three wine cultivar classes (0, 1, or 2) a sample comes from.",
            "tests": "Multi-class classification across 13 real-world features with differing numerical scales (such as proline vs. hue).",
        },
        "breast_cancer": {
            "task": "classification",
            "difficulty": "hard",
            "purpose": "Classify digitized fine-needle aspirate breast mass measurements as malignant or benign.",
            "inputs": {
                "mean_* (10 features)": "Mean radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension.",
                "error_* (10 features)": "Standard error of each of the 10 cell nucleus measurements.",
                "worst_* (10 features)": "Largest ('worst') mean value of each of the 10 cell nucleus measurements.",
            },
            "targets": {
                "0": "Malignant (cancerous) diagnosis.",
                "1": "Benign (non-cancerous) diagnosis.",
            },
            "expected_output": "Predict whether a sample is malignant (0) or benign (1) from the 30 cell features.",
            "tests": "Higher-dimensional (30 features) binary classification, correlated features, and avoiding overfitting.",
        },
        "digits": {
            "task": "classification",
            "difficulty": "very hard",
            "purpose": "Recognize handwritten digits (0 through 9) from low-resolution 8x8 grayscale images.",
            "inputs": {
                "pixel_0..pixel_63": "64 grayscale intensity values (0 to 16) flattened from an 8x8 image grid.",
            },
            "targets": {
                "0": "Handwritten digit 0.",
                "1": "Handwritten digit 1.",
                "2": "Handwritten digit 2.",
                "3": "Handwritten digit 3.",
                "4": "Handwritten digit 4.",
                "5": "Handwritten digit 5.",
                "6": "Handwritten digit 6.",
                "7": "Handwritten digit 7.",
                "8": "Handwritten digit 8.",
                "9": "Handwritten digit 9.",
            },
            "expected_output": "Recognize which digit (0 through 9) is shown in the 8x8 pixel input.",
            "tests": "10-class recognition, spatial pixel pattern learning, and multi-layer representation capacity.",
        },
        "diabetes": {
            "task": "regression",
            "difficulty": "very hard",
            "purpose": "Predict quantitative diabetes disease progression one year after baseline from 10 patient features.",
            "inputs": {
                "age": "Patient age feature.",
                "sex": "Patient sex feature.",
                "bmi": "Body mass index feature.",
                "bp": "Average blood pressure feature.",
                "s1 (tc)": "Total serum cholesterol measurement.",
                "s2 (ldl)": "Low-density lipoproteins measurement.",
                "s3 (hdl)": "High-density lipoproteins measurement.",
                "s4 (tch)": "Total cholesterol to HDL ratio.",
                "s5 (ltg)": "Log of serum triglycerides level.",
                "s6 (glu)": "Blood sugar level.",
            },
            "targets": {
                "continuous value": "Quantitative measure of disease progression one year after baseline (roughly 25 to 346 in scikit-learn).",
            },
            "expected_output": "Estimate the continuous disease-progression score for each patient.",
            "tests": "Real-world noisy regression, correlated medical biomarkers, and preventing overfitting on 442 samples.",
        },
    }

    def __init__(self, name, samples=500, noise=0.0, random_state=42, **kwargs):
        self.name = name.lower()
        self.samples = samples
        self.noise = noise
        self.random_state = random_state
        self.x = None
        self.y = None
        self.task = None
        self.load(**kwargs)

    # Load data from BASIC, REAL, or SYNTHETIC and normalize shapes.
    def load(self, **kwargs):
        if self.name in self.BASIC:
            self.x, self.y = self.BASIC[self.name]
            self.task = "regression" if self.name in {"polynomial", "quadratic_3"} else "classification"
        elif self.name in self.REAL:
            data = self.REAL[self.name]()
            self.x = data.data.tolist()
            self.y = data.target.tolist()
            self.task = "regression" if self.name == "diabetes" else "classification"
        elif self.name in self.SYNTHETIC:
            params = {"n_samples": self.samples, "random_state": self.random_state, **kwargs}
            if self.name in {"moons", "circles", "regression"}:
                params["noise"] = self.noise
            self.x, self.y = self.SYNTHETIC[self.name](**params)
            self.task = "regression" if self.name == "regression" else "classification"
        else:
            raise ValueError(f"Unknown dataset: {self.name}")
        self._normalize()

    # Keep x and y as consistent 2D lists of floats.
    def _normalize(self):
        if hasattr(self.x, "tolist"):
            self.x = self.x.tolist()
        if hasattr(self.y, "tolist"):
            self.y = self.y.tolist()
        self.x = [[float(v) for v in row] for row in self.x]
        self.y = [[float(v) for v in (row if isinstance(row, list) else [row])] for row in self.y]

    # Print structural summary of the loaded dataset.
    def info(self):
        print(f"Dataset: {self.name}")
        print(f"Task: {self.task}")
        print(f"Samples: {len(self.x)}")
        print(f"Input features: {len(self.x[0])}")
        print(f"Output features: {len(self.y[0])}")

    # Print full problem documentation, feature meanings, target meanings, and model expectations.
    def describe(self):
        meta = self.CATALOG[self.name]
        print(f"Dataset: {self.name}")
        print(f"Task type: {meta['task']}")
        print(f"Difficulty: {meta['difficulty']}")
        print(f"Purpose: {meta['purpose']}")
        print("Inputs (X) - provided to the neural network:")
        for feat, desc in meta["inputs"].items():
            print(f"  - {feat}: {desc}")
        print("Targets (Y) - ground-truth answers during training/evaluation:")
        for val, meaning in meta["targets"].items():
            print(f"  - {val}: {meaning}")
        print(f"Expected output: {meta['expected_output']}")
        print("Note: Y contains the known target labels/values; your neural network generates its own predictions.")
        print(f"What it tests: {meta['tests']}")

    # Return feature and target lists (x, y).
    def get(self):
        return self.x, self.y