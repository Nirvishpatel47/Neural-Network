
from pathlib import Path

folders = [
    "core",
    "functions",
    "training",
    "architecture",
    "analysis",
    "datasets"
]

files = [
    "main.py",
    "core/network.py",
    "core/layer.py",
    "functions/activations.py",
    "functions/losses.py",
    "functions/optimizers.py",
    "training/trainer.py",
    "training/evaluator.py",
    "architecture/manager.py",
    "architecture/pruning.py",
    "architecture/growth.py",
    "analysis/metrics.py",
    "analysis/neuron_analysis.py",
    "datasets/datasets.py"
]

root = Path("NeuralNetwork")

for folder in folders:
    (root / folder).mkdir(parents=True, exist_ok=True)

for file in files:
    path = root / file
    path.touch(exist_ok=True)

print("Project structure created!")
