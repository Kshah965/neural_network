import numpy as np
import matplotlib.pyplot as plt
from nn import NeuralNetwork
from preproc import proc_titanic, proc_wdbc, proc_loan, normalize,cross_validate, proc_raisin


def run_experiments(X, Y, dataset): 
    print(f"Experiments on {dataset}")

    network_architectures = [
    [X.shape[1], 2, 1],        
    [X.shape[1], 4, 1],         
    [X.shape[1], 8, 1],        
    [X.shape[1], 16, 1],        
    [X.shape[1], 32, 1],        
    [X.shape[1], 4, 4, 1],      
    [X.shape[1], 8, 8, 1],      
    [X.shape[1], 16, 16, 1],    
    [X.shape[1], 4, 4, 4, 1],   
    [X.shape[1], 8, 8, 8, 1], 
]
    
    lambdas = [0.0, 0.1, 0.2, 0.5]
    alpha = 0.1 #tuned this by running multiple values and seeing what gave me best result
    iterations = 2000 #stopping criteria
    
    results = []
    
    for arch in network_architectures:
        for lam in lambdas:
            print(f"\nArchitecture: {arch}, Lambda: {lam}")
            acc, f1 = cross_validate(X, Y, arch, lam, alpha, iterations)
            results.append({
                'architecture': arch,
                'lambda': lam,
                'accuracy': acc,
                'f1': f1
            })
    
    # print results table
    print(f"\n{'='*50}")
    print(f"Results Table for {dataset}")
    print(f"{'='*50}")
    print("Architecture      Lambda      Accuracy         F1")
    print("-" * 50)
    for r in results:
        print(f"{str(r['architecture']):<30} {r['lambda']} {r['accuracy']:.4f} {r['f1']:.4f}")
    
    return results


def learning_curve(X, Y, best_arch, best_lambda, dataset, alpha=0.1, iterations=2000):
    
    print(f"Learning Curve for {dataset}")
    y = np.array(Y).flatten()
    unique_labels = np.unique(y)
    index_map = {}
    for label in unique_labels:
        indices = np.where(y == label)[0]
        np.random.shuffle(indices)
        index_map[label] = indices
    
    folds = [[] for _ in range(5)]
    for label, indices in index_map.items():
        chunks = np.array_split(indices, 5)
        for i in range(5):
            folds[i].extend(chunks[i])
    
    test_indices = folds[0]
    train_indices = []
    for i in range(1, 5):
        train_indices.extend(folds[i])
    
    X_train, X_test = X[train_indices], X[test_indices]
    Y_train, Y_test = Y[train_indices], Y[test_indices]
    
    X_train_norm, mean, std = normalize(X_train)
    X_test_norm = (X_test - mean) / std
    
    # train with increasing number of samples
    sample_sizes = list(range(5, len(X_train), 5))
    costs = []
    
    for size in sample_sizes:
        X_subset = X_train_norm[:size]
        Y_subset = Y_train[:size]
        
        nn = NeuralNetwork(best_arch, best_lambda)
        nn.train(X_subset, Y_subset, alpha, iterations)
        
        cost = nn.cost_func(X_test_norm, Y_test)
        costs.append(cost)
        print(f"  Samples: {size}, Test Cost J: {cost:.4f}")
    
    # plot
    plt.figure()
    plt.plot(sample_sizes, costs)
    plt.xlabel("Number of Training Samples")
    plt.ylabel("Cost J on Test Set")
    plt.title(f"Learning Curve - {dataset}")
    plt.savefig(f"learning_curve_{dataset}.png")
    plt.show()
    print("Learning curve saved!")


if __name__ == "__main__":
    print("Loading datasets...")
    X_wdbc, Y_wdbc = proc_wdbc("datasets/wdbc.csv")
    X_loan, Y_loan = proc_loan("datasets/loan.csv")
    X_raisin, Y_raisin = proc_raisin("datasets/raisin.csv")
    X_titanic, Y_titanic = proc_titanic("datasets/titanic.csv")
    
    
    #run experiments uncomment this to run to get the resukts table 
    #wdbc_results = run_experiments(X_wdbc, Y_wdbc, "WDBC")
    #loan_results = run_experiments(X_loan, Y_loan, "Loan")
    #raisin_results = run_experiments(X_raisin, Y_raisin, "Raisin")
    #titanic_results = run_experiments(X_titanic, Y_titanic, "Titanic")
    
    # I updated these after running the experiments 

    #best_wdbc_arch = [30, 2, 1]
    #best_loan_arch = [21, 2, 1]
    #best_raisin_arch = [7, 4, 1]
    #best_titanic_arch = [9, 32, 1]
    
    # learning curves uncomment these to generte the learnign curves. 
    #learning_curve(X_wdbc, Y_wdbc, best_wdbc_arch, 0.2, "WDBC")
    #learning_curve(X_loan, Y_loan, best_loan_arch, 0.1, "Loan")
    #learning_curve(X_raisin, Y_raisin, best_raisin_arch, 0.1, "Raisin")
    #learning_curve(X_titanic, Y_titanic, best_titanic_arch, 0.1, "Titanic")