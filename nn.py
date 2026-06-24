import numpy as np

class NeuralNetwork:
    def __init__(self, network_structure, reg_lambda, initial_weights=None):
        self.network_structure = network_structure
        self.lambda_reg = reg_lambda
        if initial_weights is not None:
            self.weights = initial_weights
        else:
            self.weights = self.init_weights()

    def init_weights(self):
        weights = []

        for i in range(len(self.network_structure) - 1):
            ROWS = self.network_structure[i + 1]
            COLS = self.network_structure[i] + 1  # +1 for bias
            Theta = np.random.uniform(-1, 1, (ROWS, COLS))
            weights.append(Theta)
        return weights

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def forward_pass(self, X, debug=False):
        a = np.array(X)
        all_a = []
        all_z = []

        for i, theta in enumerate(self.weights):
            a = np.insert(a, 0, 1)  # add bias
            all_a.append(a)
            if debug:
                print(f"a{i + 1}: {a}")  
            z = np.dot(theta, a)
            all_z.append(z)
            if debug:
                print(f"z{i + 2}: {z}")
            a = self.sigmoid(z)
        all_a.append(a)
        if debug:
            print(f"    f(x): {a}")
        return all_a, all_z

    def cost_func(self, X, y, debug=False):
        n = len(X)
        total_cost = 0

        for i in range(n):
            all_a, _ = self.forward_pass(X[i], debug=debug)
            prediction = np.clip(all_a[-1], 1e-15, 1 - 1e-15)
            target = y[i]
            cost = -np.sum(target * np.log(prediction) + (1 - target) * np.log(1 - prediction))
            total_cost += cost
            if debug:
                print(f"Predicted output for instance {i+1}: {prediction}")
                print(f"Expected output for instance {i+1}: {target}")
                print(f"Cost J with instance {i+1}: {cost:.4f}")
                print()
        total_cost /= n
        reg_sum = sum(np.sum(np.square(theta[:, 1:])) for theta in self.weights)
        reg_term = (self.lambda_reg / (2 * n)) * reg_sum
        total_cost += reg_term
        if debug:
            print(f"Final regularized cost J: {total_cost:.4f}")
        return total_cost

    def gradient(self, x, y, debug=False):
        forward_a, forward_z = self.forward_pass(x)
        delta = forward_a[-1] - y
        gradients = []

        for w in self.weights:
            gradients.append(np.zeros_like(w))
        all_deltas = [] 

        for layer in reversed(range(len(self.network_structure) - 1)):
            gradients[layer] = np.outer(delta, forward_a[layer])
            all_deltas.insert(0, (layer + 2, delta.copy()))
            if layer > 0:
                layer_weights = self.weights[layer][:, 1:]
                propagated_delta = np.dot(layer_weights.T, delta)
                current_activation = forward_a[layer][1:]
                activation_derivative = self.sigmoid_derivative(current_activation)
                delta = propagated_delta * activation_derivative

        if debug:
            for layer_no, d in all_deltas:
                print(f"delta{layer_no}: {d}")
            print()
            for layer in reversed(range(len(self.network_structure) - 1)):
                print(f"        Gradients of Theta{layer + 1} based on current instance:")
                print(f"        {gradients[layer]}")
                print()
        return gradients
    
    def back_prop(self, X, Y, debug=False):
        n = len(X)
        total_gradients = []

        for w in self.weights:
            total_gradients.append(np.zeros_like(w))

        for i in range(n):
            # get gradients for this instance
            instance_gradients = self.gradient(X[i], Y[i], debug=debug)
            if debug:
                print(f"    Gradients of each Theta based on training instance {i + 1}:")
                for layer, grad in enumerate(instance_gradients):
                    print(f"        Theta{layer + 1}:")
                    print(f"        {grad}")
                print()
            for layer in range(len(self.weights)):
                total_gradients[layer] += instance_gradients[layer]
        for layer in range(len(self.weights)):
            total_gradients[layer] /= n
            reg = (self.lambda_reg / n) * self.weights[layer]
            reg[:, 0] = 0
            total_gradients[layer] += reg
        if debug:
            print("    The entire training set has been processed. Computing the average (regularized) gradients:")
            print()
            for layer, grad in enumerate(total_gradients):
                print(f"        Final regularized gradients of Theta{layer + 1}:")
                print(f"        {grad}")
                print()
        return total_gradients

    def train(self, X, Y, alpha, iterations):
        for _ in range(iterations):
            gradients = self.back_prop(X, Y)
            for layer in range(len(self.weights)):
                self.weights[layer] -= alpha * gradients[layer]