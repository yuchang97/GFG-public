from setuptools import setup, find_packages

setup(
    name="gfg",
    version="1.0.0",
    description="GFG: Gene Flow Graph for RNA Velocity Estimation",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=1.10.0",
        "scanpy>=1.9.0",
        "scvelo>=0.2.4",
        "anndata>=0.8.0",
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
    ],
)
