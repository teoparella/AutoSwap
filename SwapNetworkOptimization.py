import networkx as nx
import numpy as np
from copy import deepcopy
import random
import matplotlib.pyplot as plt

def Compute_Distance_Matrix(Graph:nx.Graph) -> np.ndarray:
    """
    Computes the distance matrix for a given graph.
    This function calculates the shortest path lengths between all pairs of nodes in the graph
    and returns them in a matrix form.
    Parameters:
    Graph (networkx.Graph): The input graph for which the distance matrix is to be computed.
    Returns:
    numpy.ndarray: A 2D array representing the distance matrix of the graph.
    """
    distance_matrix = dict(nx.all_pairs_shortest_path_length(Graph))
    distance_matrix_array = np.zeros((len(distance_matrix), len(distance_matrix)), dtype=int)
    for i, row in distance_matrix.items():
        for j, value in row.items():
            distance_matrix_array[i, j] = int(value)
    return distance_matrix_array


def labeled_adjacency_matrix(graph: nx.Graph) -> np.ndarray:
    """
    Generate a labeled adjacency matrix for a given graph.
    Parameters:
    graph (networkx.Graph): The input graph for which the adjacency matrix is to be generated.
    Returns:
    numpy.ndarray: A 2D numpy array representing the adjacency matrix of the graph, 
                   where each element (i, j) is 1 if there is an edge between node i and node j, 
                   and 0 otherwise. The nodes are sorted by their labels.
    Description:
    This function creates an adjacency matrix for the input graph, with nodes sorted by their labels.
    The adjacency matrix is a square matrix used to represent a finite graph, with matrix elements 
    indicating the presence (1) or absence (0) of edges between nodes.
    """
    
    # Get the sorted list of node labels
    labels = sorted(graph.nodes())
    # Create an empty adjacency matrix
    adj_matrix = np.zeros((len(labels), len(labels)), dtype=int)
    # Fill the adjacency matrix based on the connectivity of nodes
    for i, label_i in enumerate(labels):
        for j, label_j in enumerate(labels):
            if graph.has_edge(label_i, label_j):
                adj_matrix[i, j] = 1
    return adj_matrix


def Cost(distance_m:np.ndarray, Hist_m:np.ndarray) -> float:
    """
    Calculate the total cost based on the distance matrix and history matrix.
    This function computes the total cost by summing the product of corresponding 
    elements in the distance matrix and histogram matrix for all unique pairs (i, j).
    Args:
        distance_m (list of list of float): A 2D list representing the distance matrix.
        Hist_m (list of list of float): A 2D list representing the history matrix. Element [i,j] contains if i and j have already been nearest neighbours (0), or still not (1).
    Returns:
        float: The total cost calculated as the sum of the products of corresponding 
               elements in the distance and histogram matrices.
    """
    TotalCost=0
    for i in range(len(distance_m[0])):
        for j in range(i + 1, len(distance_m[0])):
            TotalCost+= Hist_m[i,j]*distance_m[i,j]
    return TotalCost

    
def index_of_min_value(lst:list) -> int:
    """
    Returns the index of the minimum value in the given list.
    Parameters:
    lst (list): A list of comparable elements.
    Returns:
    int: The index of the minimum value in the list. If the list is empty, returns None.
    """
    
    if not lst:
        return None  # Return None if the list is empty
    min_value = min(lst)
    return lst.index(min_value)



def Graph_Morphing_Kswaps_explicit(Graph:nx.graph, current_labeling:list, SwapHist:list, Prob_Remove=0.3,Kswaps=2):

    """
    Morphs a given graph by performing a series of K-swap operations on its nodes.
    Parameters:
    -----------
    Graph : nx.Graph
        The graph to be morphed. It should be redefined at each optimization step, relative to the canonical graph.
    current_labeling : list
        Initial labeling of the graph. This should be redefined at each optimization step, relative to the canonical labeling.
    SwapHist : list
        List of swap layers. Each layer is a list of swaps [i, j] where i and j are not repeated in the same layer. They are defined relative to current_labeling.
    Prob_Remove : float, optional
        Probability of removing a swap from the current layer. Default is 0.3.
    Kswaps : int, optional
        Maximum circuit depth for the swap gates (maximum number of times a single qubit can be swapped). Default is 2.
    Returns:
    --------
    SwapHist : list
        Edited morphing of the initial SwapHist.
    Graph_Final : nx.Graph
        The morphed graph with the final labeling.
    new_labeling : list
        The new labeling of the graph with respect to the current_labeling input.
    Description:
    ------------
    This function performs a series of K-swap operations on the nodes of a given graph. It randomly selects a layer to edit and either removes a swap from that layer or adds a new swap between two connected nodes that have not been swapped in the current layer. The function then computes the new labeling of the graph according to the morphed SwapHist and returns the edited SwapHist, the morphed graph, and the new labeling.
    """

    Layer_To_Edit = random.randint(0, Kswaps-1) # Choose which layer to morph
    
    SwappedNodes=[item for sublist in SwapHist[Layer_To_Edit] for item in sublist]  #List of nodes that have been already swapped in the current layer
    UnswappedNodes = [node for node in range(len(Graph.nodes())) if node not in SwappedNodes] #List of nodes that have not been swapped in the current layer
    random.shuffle(UnswappedNodes)

    mapping = {new_label: old_label for new_label, old_label in enumerate(current_labeling)} #Relabel the graph with current labeling
    Graph_Relabelled = nx.relabel_nodes(Graph, mapping)
    adj_matrix = labeled_adjacency_matrix(Graph_Relabelled)
    
    if (random.random() < Prob_Remove and SwapHist[Layer_To_Edit] != [] and len(UnswappedNodes) >= 2) or len(UnswappedNodes) < 2 : #Remove Condition: Probability accepted + be an element to remove. Or that all elements in the layer have been swapped
        delete_Item = random.choice(SwapHist[Layer_To_Edit]) # Choose which swap to remove from the layer
        SwapHist[Layer_To_Edit].remove(delete_Item)          #Remove the swap from the layer
            
            
    else: #Add a swap
        looping=True
        i=0
        j=1
        
        for i in range(len(UnswappedNodes)-1): #Loop on unswapped nodes to find a pair that is connected in the graph. Then swap them and break.
            for j in range(i,len(UnswappedNodes)):
                if adj_matrix[UnswappedNodes[i]][UnswappedNodes[j]] == 1:
                    SwapHist[Layer_To_Edit].append([UnswappedNodes[i],UnswappedNodes[j]])
                    looping=False
                    break
            if looping==False:
                break
            
            
    new_labeling= current_labeling.copy() #Compute the new_labeling acording to morphed SwapHist, and relative to current_labeling
    
    for subswaplayer in SwapHist:  
        for swap in subswaplayer:
            index1=current_labeling.index(swap[0])
            index2=current_labeling.index(swap[1])
            value1=new_labeling[index1]
            value2=new_labeling[index2]
            new_labeling[index1]=value2
            new_labeling[index2]=value1 
    
    mappingf = {new_label: old_label for new_label, old_label in enumerate(new_labeling)} #Relabel the graph with final labeling, with respect to the initial labeling
    Graph_Final = nx.relabel_nodes(Graph, mappingf)
    # adj_matrix = labeled_adjacency_matrix(Graph_Final)
    
    return deepcopy(SwapHist), deepcopy(Graph_Final), deepcopy(new_labeling)  #Return a edited morphing of the initial SwapHist, and the associated new_labeling to respect to current_labeling input




class SimulatedAnnealing_Kswaps:
    """
    SimulatedAnnealing_Kswaps is a class that implements the Simulated Annealing optimization algorithm
    with K-swap operations for graph morphing. This algorithm is used to find an optimal or near-optimal 
    solution by iteratively improving a candidate solution with respect to a given measure of quality.
    Attributes:
        graph (networkx.Graph): The graph to be morphed. This remains fixed during the annealing process.
        init_labeling (list): Initial labeling of the graph nodes. Defaults to a sequential labeling.
        InteractionHistroyMatrix (numpy.ndarray): Matrix that keeps track of the interactions between nodes.
        Niter (int): Number of annealing iterations.
        Temperature (float): Initial temperature for the annealing process.
        Niter_ZeroTemp (int): Number of iterations with zero temperature for final convergence.
        Swap_Hist (list): History of swaps performed during the annealing process.
        prob_remove_Swap (float): Probability of removing a swap during the annealing process.
        Kswaps (int): Maximum number of swaps per node.
        Nnodes (int): Number of nodes in the graph.
        distance_matrix (numpy.ndarray): Distance matrix of the graph.
        DeltaTemperature (float): Temperature decay rate.
        iteration (int): Current iteration number.
        New_InteractionHistroyMatrix (numpy.ndarray): Updated interaction history matrix.
        curr_solution (networkx.Graph): Current solution graph.
        curr_Cost (float): Cost of the current solution.
        initial_Cost (float): Initial cost of the solution.
        best_solution (networkx.Graph): Best solution graph found so far.
        min_Cost (float): Minimum cost found so far.
        Best_labeling (list): Best labeling of the graph nodes found so far.
        Best_distances (numpy.ndarray): Distance matrix of the best solution.
        best_swap (list): Best swap history found so far.
        Cost_list (list): List of costs for each iteration.
        solution_history (list): List of solutions for each iteration.
    Methods:
        __init__(self, graph, init_labeling=None, InteractionHistroyMatrix=None, Niter=100, Temperature=100, Niter_ZeroTemp=0, Swap_Hist=None, prob_remove_Swap=0.3, Kswaps=2):
            Initializes the SimulatedAnnealing_Kswaps object with the given parameters.
        Cost(self, distance_m, Hist_m):
            Computes the cost of a given solution based on the distance matrix and interaction history matrix.
        acceptance_probability(self, candidate_Cost):
            Computes the acceptance probability of a candidate solution based on its cost.
        accept(self, candidate, new_labeling, NewSwapHistoryy):
            Accepts or rejects a candidate solution based on the acceptance probability.
        anneal(self):
            Performs the annealing process with K-swap operations to optimize the graph.
        plotLearning(self):
            Plots the learning curve of the annealing process, showing the cost at each iteration.
    """

    
    def __init__(self, graph, init_labeling=None ,InteractionHistroyMatrix=None, Niter=100 ,Temperature=100, Niter_ZeroTemp=0, Swap_Hist=None, prob_remove_Swap=0.3,Kswaps=2,ExponentCost=2):
        
        self.graph = graph #graph to morph. This is FIXED along the annealing
        if init_labeling==None: #Initial labeling of the graph.
            self.init_labeling=[i for i in range(len(graph.nodes()))]
        else:
            self.init_labeling=init_labeling
        
        
        self.Niter = Niter #Number of annealing iterations
        self.Nnodes=len(graph) 
        self.prob_remove_Swap=prob_remove_Swap #Probability of removing a swap along the annealing
        self.distance_matrix = Compute_Distance_Matrix(self.graph) #Distance matrix of the graph
        self.Temperature = Temperature
        self.DeltaTemperature=Temperature/(Niter-Niter_ZeroTemp) #Temperature decay
        self.niter_ZeroTemp = Niter_ZeroTemp #For final convergence
        self.iteration = 1
        self.Kswaps=Kswaps #Max amount of swaps per node
        self.ExponentCost=ExponentCost
        
        if InteractionHistroyMatrix is None: #The interaction matrix keeps track of the already interacted nodes
            Builder_InteractionMatrix=np.ones((self.Nnodes, self.Nnodes), dtype=int)
            np.fill_diagonal(Builder_InteractionMatrix, 0)
            AdjMatrix = labeled_adjacency_matrix(graph) #np.array(nx.adjacency_matrix(graph).todense())
            HistroyMatrix = Builder_InteractionMatrix-AdjMatrix
            HistroyMatrix[HistroyMatrix < 0] = 0
            self.InteractionHistroyMatrix = HistroyMatrix 
        else: 
            self.InteractionHistroyMatrix =InteractionHistroyMatrix
        
        self.New_InteractionHistroyMatrix = None
        
        if Swap_Hist is None: #This keeps track of the swaps along the annealing
            self.Swap_Hist=[[] for i in range(Kswaps)]
        else:
            self.Swap_Hist=Swap_Hist
            
        #Current data
        self.curr_solution = graph
        self.curr_Cost = self.Cost(self.distance_matrix,self.InteractionHistroyMatrix)
        
        #Init data
        self.initial_Cost = self.Cost(self.distance_matrix,self.InteractionHistroyMatrix)
        
        #Best data
        self.best_solution = graph
        self.min_Cost = self.Cost(self.distance_matrix,self.InteractionHistroyMatrix) 
        self.Best_labeling= [i for i in range(len(graph.nodes()))]
        self.Best_distances=None
        self.best_swap= []
        self.New_InteractionHistroyMatrix=deepcopy(self.InteractionHistroyMatrix)  
        
        #History
        self.Cost_list = [self.curr_Cost]
        self.solution_history = [self.curr_solution]
        
        
        
    def Cost(self, distance_m, Hist_m):
        TotalCost=0
        for i in range(self.Nnodes-1):
            for j in range(i + 1, self.Nnodes):
                TotalCost+= Hist_m[i,j]*(distance_m[i,j]**self.ExponentCost)
        return TotalCost
    
    def acceptance_probability(self, candidate_Cost):
        deltaCost = candidate_Cost - self.curr_Cost
        if deltaCost < 0: ##<= ??
            return 1
        else:
            return np.exp(-deltaCost / self.Temperature)
        # return min(np.exp(-(candidate_Cost - self.curr_Cost) / self.Temperature),1)
    
    
    def accept(self, candidate, new_labeling, NewSwapHistoryy):
        
        NewAdjMatrix = labeled_adjacency_matrix(candidate)
        NewHistroyMatrix = self.InteractionHistroyMatrix-NewAdjMatrix
        NewHistroyMatrix[NewHistroyMatrix < 0] = 0
        NewDistanceMatrix=Compute_Distance_Matrix(candidate)
        candidate_Cost = self.Cost(NewDistanceMatrix,NewHistroyMatrix)
        
        if random.random() <= self.acceptance_probability(candidate_Cost):  #If accepted
            self.curr_Cost = candidate_Cost
            self.curr_solution = candidate.copy()
            self.distance_matrix = NewDistanceMatrix
            self.Swap_Hist = NewSwapHistoryy.copy()
            
        if candidate_Cost < self.min_Cost: #IF best solution so far
            self.New_InteractionHistroyMatrix=NewHistroyMatrix
            self.min_Cost = candidate_Cost
            self.best_solution = deepcopy(candidate)
            self.Best_distances= NewDistanceMatrix
            self.best_swap= deepcopy(NewSwapHistoryy)
            self.Best_labeling=new_labeling
            
                
    def anneal(self):
        '''
        Annealing process with 2-opt
        described here: https://en.wikipedia.org/wiki/2-opt
        '''
        while self.iteration < self.Niter:
            
            NewSwapHistory, candidate, new_labeling= Graph_Morphing_Kswaps_explicit(self.graph, self.init_labeling, self.Swap_Hist, Prob_Remove=0.3,Kswaps=self.Kswaps) #Morph Here
            self.accept(candidate.copy(),new_labeling.copy(), NewSwapHistory.copy()) #Acceptance step
            
            self.Temperature = max(0.000001,self.Temperature-self.DeltaTemperature) #Update Annealing progress
            self.iteration += 1
            self.Cost_list.append(self.curr_Cost)
            self.solution_history.append(self.curr_solution)
            

    def plotLearning(self):
        plt.plot([i for i in range(len(self.Cost_list))], self.Cost_list,marker='x')
        line_init = plt.axhline(y=self.initial_Cost, color='r', linestyle='--')
        line_min = plt.axhline(y=self.min_Cost, color='g', linestyle='--')
        plt.legend([line_init, line_min], ['Initial weight = {}'.format(self.initial_Cost), 'Optimized weight = {}'.format(self.min_Cost)])
        plt.ylabel('Weight')
        plt.xlabel('Iteration')
        plt.show()
    
        
def NN_FullOptimization_Kswaps(graph,Iterations=20,Annealings_Per_Step=5, Niter=1000, Temperature=10, Niter_ZeroTemp=10, prob_remove_Swap=0.3, Verbose=True, PlotVerbose=False, Kswaps=2,ExponentCost=2):
    
    """
    Perform a full optimization on a given graph using K-swap simulated annealing.
    This function iteratively applies simulated annealing to optimize the given graph.
    The optimization process involves multiple iterations and annealing steps per iteration.
    The best solution from each iteration is selected based on the minimum cost.
    Parameters:
    -----------
    graph : networkx.Graph
        The initial graph to be optimized.
    Iterations : int, optional
        The number of iterations for the optimization process. Default is 20.
    Annealings_Per_Step : int, optional
        The number of annealing steps per iteration. Default is 5.
    Niter : int, optional
        The number of iterations for the simulated annealing process. Default is 1000.
    Temperature : float, optional
        The initial temperature for the simulated annealing process. Default is 20.
    Niter_ZeroTemp : int, optional
        The number of iterations at zero temperature for the simulated annealing process. Default is 10.
    prob_remove_Swap : float, optional
        The probability of removing a swap during the annealing process. Default is 0.3.
    Verbose : bool, optional
        If True, prints detailed information about the optimization process. Default is True.
    PlotVerbose : bool, optional
        If True, plots the graph at each iteration. Default is False.
    Kswaps : int, optional
        The number of swaps to perform in each annealing step. Default is 2.
    ExponentCost : int, optional
        The exponent used in the cost calculation. Default is 2.
    Returns:
    --------
    Costs_Hist : list
        A list of costs at each iteration.
    InteractionHistroyMatrixHistory : list
        A list of interaction history matrices at each iteration.
    Annealer_History : list
        A list of annealer objects used in each iteration.
    ConvergedGraphsList : list
        A list of graphs at each iteration.
    ConvergedLabelingsList : list
        A list of labelings at each iteration.
    """
    
    if Verbose==True:
        print('---------  Executing graph NN_FullOptimization_Kswaps up to {} iterations, {} Annealings per step.  ---------'.format(Iterations,Annealings_Per_Step))
        print(' ')
        
    if PlotVerbose ==True:
        plt.figure(figsize=(3, 2))
        nx.draw(graph, pos=nx.spring_layout(graph, seed=1),with_labels=True, node_color='lightblue')
        print('Init graph:')
        plt.show()
    
    ConvergedGraphsList=[graph]
    ConvergedLabelingsList=[[i for i in range(len(graph.nodes()))]]
    Costs_Hist=[]
    # InteractionHistroyMatrix=None
    Nnodes=len(graph.nodes)
    Builder_InteractionMatrix=np.ones((Nnodes,Nnodes), dtype=int)
    np.fill_diagonal(Builder_InteractionMatrix, 0)
    AdjMatrix = labeled_adjacency_matrix(graph) #np.array(nx.adjacency_matrix(graph).todense())
    HistroyMatrix = Builder_InteractionMatrix-AdjMatrix
    HistroyMatrix[HistroyMatrix < 0] = 0
    InteractionHistroyMatrix = HistroyMatrix 
    InteractionHistroyMatrixHistory=[InteractionHistroyMatrix]
    Annealer_History=[]

    for i in range(Iterations):
        Annealer_List=[]
        for k in range(Annealings_Per_Step):
            
            Annealer_Obj = SimulatedAnnealing_Kswaps(graph=graph, 
                                                     init_labeling=ConvergedLabelingsList[-1],
                                                     InteractionHistroyMatrix=InteractionHistroyMatrix, 
                                                     Niter=Niter,
                                                     Temperature=Temperature, 
                                                     Niter_ZeroTemp=Niter_ZeroTemp, 
                                                     Swap_Hist=None,
                                                     prob_remove_Swap=prob_remove_Swap,
                                                     Kswaps=Kswaps,
                                                     ExponentCost=ExponentCost)
            Annealer_Obj.anneal()
            
            if i==0 and k==0:
                Costs_Hist.append(Annealer_Obj.initial_Cost)
                
            Annealer_List.append(Annealer_Obj)
        
        Costs_List=[Annealer_Obj.min_Cost for Annealer_Obj in Annealer_List]
        best_index=index_of_min_value(Costs_List)
        
        ConvergedGraphsList.append(deepcopy(Annealer_List[best_index].best_solution))
        InteractionHistroyMatrix=Annealer_List[best_index].New_InteractionHistroyMatrix #self.New_InteractionHistroyMatrix=NewHistroyMatrix
        if InteractionHistroyMatrix is None:
            InteractionHistroyMatrix=np.zeros((graph.number_of_nodes(), graph.number_of_nodes()), dtype=int)

        InteractionHistroyMatrixHistory.append(deepcopy(InteractionHistroyMatrix))
        Costs_Hist.append(deepcopy(Annealer_List[best_index].min_Cost))
        Annealer_History.append(deepcopy(Annealer_List[best_index]))
        ConvergedLabelingsList.append(deepcopy(Annealer_List[best_index].Best_labeling))
        # graph = Annealer_List[best_index].best_solution
        
        if Verbose==True:
            print('-> End of iteration {}. Current Cost = {}'.format(i+1, Annealer_List[best_index].min_Cost))
            
        if PlotVerbose ==True:
            plt.figure(figsize=(3, 2))
            nx.draw(Annealer_List[best_index].best_solution, pos=nx.spring_layout(Annealer_List[best_index].best_solution, seed=1),with_labels=True, node_color='lightblue')
            print('Swappings: {}'.format(Annealer_List[best_index].best_swap))
            print('Current graph:')
            plt.show()

        # self.New_InteractionHistroyMatrix=NewHistroyMatrix    
        # self.min_Cost = candidate_Cost
        #     self.best_solution = deepcopy(candidate)
        #     self.Best_distances= NewDistanceMatrix
        #     self.best_swap= deepcopy(NewSwapHistoryy)
        #     self.Best_labeling=new_labeling
        if Annealer_List[best_index].min_Cost == 0:
            break
        
    return Costs_Hist, InteractionHistroyMatrixHistory, Annealer_History, ConvergedGraphsList, ConvergedLabelingsList

