from ga.ga import GeneticAlgorithm

def run_process(start, end, n_candidates, n_generations, chain, site=None):
    ga = GeneticAlgorithm(start, end, n_candidates, n_generations, chain, site=site)
    population = ga.evolve()
    return population



