import numpy as np
from nn import NeuralNetwork

def verify_example1():
    
    print("Verifying Example 1")
    print("-" * 50)
    
    network_structure = [1, 2, 1]
    lambda_reg = 0.0
    
    Theta1 = np.array([
        [0.40, 0.10],
        [0.30, 0.20]
    ])
    Theta2 = np.array([
        [0.70, 0.50, 0.60]
    ])
    weights = [Theta1, Theta2]
    
    X = np.array([[0.13], [0.42]])
    Y = np.array([[0.90], [0.23]])
    
    nn = NeuralNetwork(network_structure, lambda_reg, initial_weights=weights)
    
    print("\nForward Pass & Cost")
    nn.cost_func(X, Y, debug=True)
    
    print("\nBackpropagation")
    nn.back_prop(X, Y, debug=True)


def verify_example2():
    
    print("\nVerifying Example 2")
    print("-" * 50)
    
    network_structure = [2, 4, 3, 2]
    lambda_reg = 0.25
    
    Theta1 = np.array([
        [0.42, 0.15, 0.40],
        [0.72, 0.10, 0.54],
        [0.01, 0.19, 0.42],
        [0.30, 0.35, 0.68]
    ])
    Theta2 = np.array([
        [0.21, 0.67, 0.14, 0.96, 0.87],
        [0.87, 0.42, 0.20, 0.32, 0.89],
        [0.03, 0.56, 0.80, 0.69, 0.09]
    ])
    Theta3 = np.array([
        [0.04, 0.87, 0.42, 0.53],
        [0.17, 0.10, 0.95, 0.69]
    ])
    weights = [Theta1, Theta2, Theta3]
    
    X = np.array([
        [0.32, 0.68],
        [0.83, 0.02]
    ])
    Y = np.array([
        [0.75, 0.98],
        [0.75, 0.28]
    ])
    
    nn = NeuralNetwork(network_structure, lambda_reg, initial_weights=weights)
    
    print("\nForward Pass & Cost")
    nn.cost_func(X, Y, debug=True)
    
    print("\nBackpropagation")
    nn.back_prop(X, Y, debug=True)


if __name__ == "__main__":
    verify_example1()
    verify_example2()