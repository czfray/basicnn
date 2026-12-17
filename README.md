# Ray's Number Vision 🔢

A handwritten digit recognition neural network built from scratch in **Java**, without using any machine learning libraries.

This project was inspired by [3Blue1Brown's neural network series](https://www.3blue1brown.com/topics/neural-networks), which helped me understand the fundamentals of neural networks and how they learn.

## Features

- Recognizes handwritten digits from 0 to 9
- Fully customizable neural network structure
- Forward propagation and backpropagation implemented from scratch
- Mini-batch gradient descent
- Save and load trained models
- Train and test using the MNIST dataset
- Interactive command-line interface

## Getting Started

Run `Main.java` to start the program.

The following menu will appear:

```text
Ray's Number Vision
===========================
0. Exit
1. Load a model
2. Train a model
3. Test the model
4. Test a preset image
===========================
>
```

You can train a new model, load an existing one, evaluate its performance, or test individual handwritten digits.

## Dataset

This project uses the [MNIST handwritten digit dataset](https://yann.lecun.com/exdb/mnist/).

Place the dataset files in the `mnist` directory:

```text
mnist/
├── train-images-idx3-ubyte
├── train-labels-idx1-ubyte
├── t10k-images-idx3-ubyte
└── t10k-labels-idx1-ubyte
```

## Technologies

- Java
- MNIST Dataset
- No external machine learning libraries

## About

This is a personal learning project based on what I learned from **3Blue1Brown's *Neural Networks* video series**.

I wanted to go beyond watching the explanations and actually implement a working neural network myself to better understand the mathematics and programming behind machine learning.