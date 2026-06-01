from setuptools import setup, find_packages

setup(
    name="data_analysis",
    version="0.1.0",
    description="Data exploration and preprocessing utilities for pandas dataframes.",
    packages=find_packages(include=["data_analysis", "data_analysis.*"]),
    install_requires=[
        "numpy>=1.21",
        "pandas>=1.3",
        "plotly>=5.0",
        "scipy>=1.7",
        "scikit-learn>=1.0",
    ],
    python_requires=">=3.9",
)
