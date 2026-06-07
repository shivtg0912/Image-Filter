"""Setup script for Multi-Style Image Translation System."""

from setuptools import setup, find_packages

setup(
    name="image-filter",
    version="1.0.0",
    description="Multi-style image-to-image translation (Sketch & Watercolor)",
    author="Image Filter Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0",
        "torchvision>=0.15",
        "opencv-python-headless>=4.8",
        "numpy>=1.24",
        "Pillow>=10.0",
        "scikit-learn>=1.3",
        "pyyaml>=6.0",
        "tqdm>=4.65",
        "tensorboard>=2.14",
        "onnx>=1.14",
        "onnxruntime>=1.16",
        "matplotlib>=3.7",
    ],
    entry_points={
        "console_scripts": [
            "train-style=training.train:main",
            "generate-targets=data.target_generation.generate_targets:main",
            "predict-style=inference.predict:main",
            "export-onnx=scripts.export_onnx:main",
        ],
    },
)
