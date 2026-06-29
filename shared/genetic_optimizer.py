"""
Genetic Algorithm Optimizer
Optimizes agent routing thresholds and fusion weights for the Multi-Agent GNN system.
Uses the DEAP library. Can run locally on CPU.
"""

import random
import numpy as np
from deap import base, creator, tools, algorithms

# We want to optimize 4 parameters:
# 1. Vision Agent trust weight (float 0.0 to 1.0)
# 2. Text Agent trust weight (float 0.0 to 1.0)
# 3. GNN debate conflict threshold (float 0.1 to 0.9)
# 4. GNN message-passing dropout (float 0.0 to 0.5)

NDIM = 4

def evaluate_individual(individual):
    """
    Fitness function: Evaluates accuracy and latency trade-off.
    In the real run, this evaluates validation set AUC.
    For local CPU tests, we simulate a fitness score.
    """
    vision_w, text_w, threshold, dropout = individual
    
    # Constraints: weights should sum close to 1.0
    weight_penalty = abs(1.0 - (vision_w + text_w))
    
    # Simulated fitness formula
    # We want high accuracy (vision & text weights balanced) and low threshold (strict conflict checks)
    simulated_auc = 0.85 * (1.0 - weight_penalty) + 0.05 * (1.0 - threshold) - 0.02 * dropout
    
    # DEAP requires returning a tuple
    return (simulated_auc,)

def run_genetic_optimization(num_generations=5, population_size=10):
    """Sets up and executes the evolutionary search loop."""
    print("[GA] Initializing Genetic Algorithm framework...")
    
    # Clear any existing classes to prevent duplicate errors
    if hasattr(creator, "FitnessMax"):
        del creator.FitnessMax
    if hasattr(creator, "Individual"):
        del creator.Individual
        
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    
    # Attribute generators (random weights and thresholds)
    toolbox.register("attr_float", random.random)
    toolbox.register("individual", tools.initCycle, creator.Individual,
                     (toolbox.attr_float, toolbox.attr_float, toolbox.attr_float, toolbox.attr_float), n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate", evaluate_individual)
    toolbox.register("mate", tools.cxBlend, alpha=0.5)
    toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=0.2, indpb=0.2)
    toolbox.register("select", tools.selTournament, tournsize=3)

    # Instantiate population
    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)
    
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    print(f"[GA] Running search for {num_generations} generations with population of {population_size}...")
    algorithms.eaSimple(pop, toolbox, cxpb=0.5, mutpb=0.2, ngen=num_generations, 
                        stats=stats, halloffame=hof, verbose=True)

    best_ind = hof[0]
    print("\n[GA] Optimal Parameters Found:")
    print(f"  - Vision Weight:      {best_ind[0]:.4f}")
    print(f"  - Text Weight:        {best_ind[1]:.4f}")
    print(f"  - Conflict Threshold: {best_ind[2]:.4f}")
    print(f"  - GNN Dropout:        {best_ind[3]:.4f}")
    print(f"  - Predicted Max AUC:  {best_ind.fitness.values[0]:.4f}")
    
    return best_ind

if __name__ == "__main__":
    run_genetic_optimization()
