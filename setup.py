from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", "r") as f:
    requirements = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="rag-pipeline",
    version="1.0.0",
    author="Farman",
    description="Production-grade RAG pipeline built with LangGraph, hybrid retrieval, and multi-provider LLM support.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/farman/rag-pipeline",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    entry_points={
        "console_scripts": [
            "rag-serve=api.main:app",
        ],
    },
)
