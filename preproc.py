import numpy as np
import pandas as pd

from nn import NeuralNetwork
def normalize(data):
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)  
    std[std == 0] = 1
    normalized_data = (data - mean) / std
    return normalized_data, mean, std

def proc_wdbc(filepath):
    df = pd.read_csv(filepath)
    X = df.iloc[:, :-1].values  
    Y = df.iloc[:, -1].values   
    return X, Y.reshape(-1, 1)

def proc_loan(filepath):
    df = pd.read_csv(filepath)
    cats = [c for c in df.columns if 'cat' in c]
    nums = [c for c in df.columns if 'num' in c]
    df[cats] = df[cats].astype(str)
    cat_encoded = pd.get_dummies(df[cats], dtype=float)
    num_data = df[nums]
    X = pd.concat([num_data, cat_encoded], axis=1).values
    Y = df.iloc[:, -1].values

    return X, Y.reshape(-1, 1)

def proc_raisin(filepath):
    df = pd.read_csv(filepath)
    X = df.iloc[:, :-1].values
    Y = df.iloc[:, -1].values
    return X, Y.reshape(-1, 1)

def proc_titanic(filepath):
    df = pd.read_csv(filepath)
    cats = [c for c in df.columns if 'cat' in c]
    nums = [c for c in df.columns if 'num' in c]
    df[cats] = df[cats].astype(str) 
    cat_encoded = pd.get_dummies(df[cats], dtype=float)
    num_data = df[nums]
    X = pd.concat([num_data, cat_encoded], axis=1).values
    Y = df['label'].values  #label is first column in this datas et 
    return X, Y.reshape(-1, 1)


def cross_validate(X, Y, network_structure, lambda_reg, alpha, iterations, k=5): 
    #i have resued my code from prev assignment for this section. 
    
    y = np.array(Y).flatten()

    #each fold to have the same class distribution
    unique_labels = np.unique(y)
    index_map = {}
    for label in unique_labels:
        indices = np.where(y == label)[0]
        np.random.shuffle(indices)
        index_map[label] = indices
    #actual folds
    folds = [[] for _ in range(k)]
    for label, indices in index_map.items():
        chunks = np.array_split(indices, k)
        for i in range(k):
            folds[i].extend(chunks[i]) #

    accuracies = []
    f1_scores = []
    
    for i in range(k): 
        test_indices = folds[i]
        train_indices = []
        for j in range(k):
            if j != i:
                train_indices.extend(folds[j])
        
        X_train, X_test = X[train_indices], X[test_indices]
        Y_train, Y_test = Y[train_indices], Y[test_indices]
        X_train_norm, mean, std = normalize(X_train)
        X_test_norm = (X_test - mean) / std
        
        nn = NeuralNetwork(network_structure, lambda_reg)
        nn.train(X_train_norm, Y_train, alpha, iterations)
        
        accuracy, f1 = evaluate(nn, X_test_norm, Y_test)
        accuracies.append(accuracy)
        f1_scores.append(f1)
    
    avg_accuracy = np.mean(accuracies)
    avg_f1 = np.mean(f1_scores)
    print(f"Average: Accuracy={avg_accuracy:.4f}, F1={avg_f1:.4f}")
    return avg_accuracy, avg_f1

def evaluate(nn, X_test, Y_test):
    correct = 0
    tp, fp, fn = 0, 0, 0

    for i in range(len(X_test)):
        all_a, _ = nn.forward_pass(X_test[i])
        prediction = all_a[-1]
        predicted_label = (prediction >= 0.5).astype(int)
        actual_label = Y_test[i].astype(int)
        if np.array_equal(predicted_label, actual_label):
            correct += 1
        if predicted_label == 1 and actual_label == 1:
            tp += 1
        elif predicted_label == 1 and actual_label == 0:
            fp += 1
        elif predicted_label == 0 and actual_label == 1:
            fn += 1
    accuracy = correct / len(X_test)
    
    # f1score
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return accuracy, f1