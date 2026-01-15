from importlib.machinery import SourceFileLoader
import os
import SwapNetworkOptimization as SNO
import tequila as tq
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt


def Ordered_Cnot_Layer(graph):
    """
    Generates an ordered sequence of CNOT gates and their corresponding layers from a given graph.
    This function takes a graph as input and computes the adjacency matrix. It then extracts the upper 
    triangular part of the adjacency matrix to determine the CNOT gates. The CNOT gates are ordered in 
    such a way that no two gates in the same layer act on the same qubit. The function returns the 
    ordered sequence of CNOT gates and the layers.
    Args:
        graph (networkx.Graph): The input graph representing the qubits and their connections.
    Returns:
        tuple: A tuple containing:
            - Cnot_Sequence (list of list of int): A list of CNOT gates represented as pairs of qubits.
            - layers (list of list of list of int): A list of layers, where each layer is a list of CNOT gates.
    """
    
    adj_matrix = np.array(nx.adjacency_matrix(graph).todense())
    adj_matrix = np.triu(adj_matrix)
    Cnots=[[i, j] for i in range(adj_matrix.shape[0]) for j in range(adj_matrix.shape[1]) if adj_matrix[i, j] == 1]

    layers = []
    while Cnots:
        layer = []
        remaining_cnots = []
        used_qubits = set()
        for cnot in Cnots:
            if cnot[0] not in used_qubits and cnot[1] not in used_qubits:
                layer.append(cnot)
                used_qubits.update(cnot)
            else:
                remaining_cnots.append(cnot)
        layers.append(layer)
        Cnots = remaining_cnots
    Cnot_Sequence = [cnot for layer in layers for cnot in layer]
    
    return Cnot_Sequence, layers


class HEA_Swap_Factory():
    """
    Swap_Factory is a class designed to optimize and construct quantum circuits with enhanced swap strategies for qubit connectivity. 
    It leverages simulated annealing to optimize swap operations on a given graph representing qubit connectivity, and builds hardware-efficient ansatz (HEA) circuits with variable depth and entangling layers.
    Attributes:
        graph (networkx.Graph): The input graph representing qubit connectivity.
        Iterations (int): Number of maximum annealing optimization iterations.
        Annealings_Per_Step (int): Number of different annealing runs per optimization step.
        Niter (int): Number of iterations for each annealing run.
        Temperature (float): Initial temperature for simulated annealing.
        Niter_ZeroTemp (int): Number of final iterations at zero temperature.
        prob_remove_Swap (float): Probability to remove a swap during optimization.
        Kswaps (int): Maximum swapdepth allowed.
        Costs_Hist (list): History of cost values during optimization.
        InteractionHistroyMatrixHistory (list): History of interaction matrices.
        Annealer_History (list): History of annealer objects.
        ConvergedGraphsList (list): List of graphs after each optimization step.
        ConvergedLabelingsList (list): List of qubit labelings after each step.
        circuit (tq.QCircuit): The constructed quantum circuit.
        Cnot_Sequence (list): Sequence of CNOT gates for entangling layers.
        layers (list): Layered structure of entangling gates.
    Methods:
        __init__(self, graph, Iterations=20, Annealings_Per_Step=5, Niter=1000, Temperature=20, Niter_ZeroTemp=10, prob_remove_Swap=0.3, Verbose=True, PlotVerbose=False, Kswaps=2):
            Initializes the Swap_Factory with the given parameters and graph.
        connectivity(self):
            Plots the initial connectivity graph using networkx and matplotlib.
        Swap_Optimization(self, Verbose=True, PlotVerbose=False):
            Runs the swap optimization procedure using simulated annealing, updating the internal state with the best found swap sequences and costs.
        Build_HEA_Graph_Kswaps_Varying_Depth(self, Depth, Apply_Swaps=True, entangling_layer='CNOT', SingleQubitRotations='Ry', RepeatEntanglingLayers=1):
            Constructs a hardware-efficient ansatz (HEA) quantum circuit with the optimized swap layers, variable depth, and customizable entangling and single-qubit rotation gates.
    """

    def __init__(self,graph,Iterations=20,Annealings_Per_Step=5, Niter=1000, Temperature=20, Niter_ZeroTemp=10, prob_remove_Swap=0.3, Verbose=True, PlotVerbose=False, Kswaps=2):
        
        self.graph = graph
        self.Iterations = Iterations
        self.Annealings_Per_Step = Annealings_Per_Step
        self.Niter = Niter
        self.Temperature = Temperature
        self.Niter_ZeroTemp = Niter_ZeroTemp
        self.prob_remove_Swap = prob_remove_Swap
        self.Kswaps = Kswaps
        self.Costs_Hist =None
        self.InteractionHistroyMatrixHistory= None
        self.Annealer_History=None
        self.ConvergedGraphsList=None
        self.ConvergedLabelingsList=None
        self.circuit=None
        self.Cnot_Sequence,self.layers= Ordered_Cnot_Layer(graph=graph)

    def connectivity(self):
        plt.figure(figsize=(3, 2))
        nx.draw(self.graph, pos=nx.spring_layout(self.graph, seed=1),with_labels=True, node_color='lightblue')
        print('Init graph:')
        plt.show()

    def Swap_Optimization(self,Verbose=True, PlotVerbose=False):
        print('---------  Executing graph NN_FullOptimization_Kswaps up to {} iterations, {} Annealings per step.  ---------'.format(self.Iterations,self.Annealings_Per_Step))
        print(' ')
        ConvergedGraphsList=[self.graph]
        ConvergedLabelingsList=[[i for i in range(len(self.graph.nodes()))]]
        Costs_Hist=[]
        InteractionHistroyMatrix=None
        InteractionHistroyMatrixHistory=[]
        Annealer_History=[]
        for i in range(self.Iterations):
            Annealer_List=[]
            for k in range(self.Annealings_Per_Step):

                Annealer_Obj = SNO.SimulatedAnnealing_Kswaps(graph=self.graph, 
                                                         init_labeling=ConvergedLabelingsList[-1],
                                                     InteractionHistroyMatrix=InteractionHistroyMatrix, 
                                                     Niter=self.Niter,
                                                     Temperature=self.Temperature, 
                                                     Niter_ZeroTemp=self.Niter_ZeroTemp, 
                                                     Swap_Hist=None,
                                                     prob_remove_Swap=self.prob_remove_Swap,
                                                     Kswaps=self.Kswaps)
            Annealer_Obj.anneal()

            if i==0 and k==0:
                Costs_Hist.append(Annealer_Obj.initial_Cost)
                
            Annealer_List.append(Annealer_Obj)
        
            Costs_List=[Annealer_Obj.min_Cost for Annealer_Obj in Annealer_List]
            best_index=SNO.index_of_min_value(Costs_List)
            
            ConvergedGraphsList.append(Annealer_List[best_index].best_solution)
            InteractionHistroyMatrix=Annealer_List[best_index].New_InteractionHistroyMatrix
            if InteractionHistroyMatrix is None:
                InteractionHistroyMatrix=np.zeros((10, 10), dtype=int)
                
            InteractionHistroyMatrixHistory.append(InteractionHistroyMatrix)
            Costs_Hist.append(Annealer_List[best_index].min_Cost)
            Annealer_History.append(Annealer_List[best_index])
            ConvergedLabelingsList.append(Annealer_List[best_index].Best_labeling)
            
            if Verbose==True:
                print('-> End of iteration {}. Current Cost = {}'.format(i+1, Annealer_List[best_index].min_Cost))
                
            if PlotVerbose ==True:
                plt.figure(figsize=(3, 2))
                nx.draw(Annealer_List[best_index].best_solution, pos=nx.spring_layout(Annealer_List[best_index].best_solution, seed=1),with_labels=True, node_color='lightblue')
                print('Swappings: {}'.format(Annealer_List[best_index].best_swap))
                print('Current graph:')
                plt.show()
            
            if Annealer_List[best_index].min_Cost == 0:
                break
            
        self.Costs_Hist =Costs_Hist
        self.InteractionHistroyMatrixHistory= InteractionHistroyMatrixHistory 
        self.Annealer_History=Annealer_History
        self.ConvergedGraphsList=ConvergedGraphsList
        self.ConvergedLabelingsList=ConvergedLabelingsList

    

    def Build_HEA_Graph_Kswaps_Varying_Depth(self, Depth, Apply_Swaps=True, entangling_layer='CNOT',SingleQubitRotations='Ry',RepeatEntanglingLayers=1):
        if self.Annealer_History is None:
            raise ValueError("No annealer history found. Please run Swap_Optimization first.")

        Optimized_Swaps=[a.best_swap for a in self.Annealer_History]
        Curr_Qubit_Ordering = [i for i in range(self.graph.number_of_nodes())].copy()
        Labeling_Sequence = [[Curr_Qubit_Ordering.copy()]]
        
        for Swaplayer in Optimized_Swaps:
            SubSwapLayer_Labeling=[]
            for SubSwapLayer in Swaplayer:
                Current_Swaplayer_Ordering=Curr_Qubit_Ordering.copy()
                for swap in SubSwapLayer:
                    Index1=Curr_Qubit_Ordering.index(swap[0])
                    Index2=Curr_Qubit_Ordering.index(swap[1])
                    Curr_Qubit_Ordering[Index1]=swap[1]
                    Curr_Qubit_Ordering[Index2]=swap[0]
                SubSwapLayer_Labeling.append(Curr_Qubit_Ordering.copy())
            Labeling_Sequence.append(SubSwapLayer_Labeling.copy())
            
        U = tq.QCircuit()

        gate_index=0
        
        for layer in range(Depth):
            
            for abc in range(RepeatEntanglingLayers):
            
                for q in range(len(self.graph.nodes)): 
                    if SingleQubitRotations== 'Ry' or SingleQubitRotations== 'RyRz':
                        U += tq.gates.Ry(angle=(0, f'angle{gate_index}'), target=q)
                        gate_index+=1
                    if SingleQubitRotations== 'RyRz':
                        U += tq.gates.Rz(angle=(0, f'angle{gate_index}'), target=q)
                        gate_index+=1
                
                for lay in range(len(self.layers)): 
                    for Entangling_Gate in self.layers[lay]:   
                        if entangling_layer == 'CNOT':
                            U += tq.gates.CNOT(control=Entangling_Gate[0], target=Entangling_Gate[1])
                        elif entangling_layer == 'GIVENS':
                            U += tq.gates.Givens(Entangling_Gate[0],Entangling_Gate[1],angle=(0, f'angle{gate_index}'))
                            gate_index+=1
                        elif entangling_layer == 'CRy':
                            U += tq.gates.CRy(control=Entangling_Gate[0], target=Entangling_Gate[1],angle=(0, f'angle{gate_index}'))
                            gate_index+=1
                    
            
            CurrentLabeling=self.ConvergedLabelingsList[layer%len(Optimized_Swaps)]
            
            if Apply_Swaps==True:
                for swaplayer in range(len(Optimized_Swaps[layer%len(Optimized_Swaps)])):
                    for swaps in Optimized_Swaps[layer%len(Optimized_Swaps)][swaplayer]:
                        Index1=CurrentLabeling.index(swaps[0])
                        Index2=CurrentLabeling.index(swaps[1])
                        U += tq.gates.SWAP(Index1, Index2)
                        
                        
                        
        for q in range(len(self.graph.nodes)):
            if SingleQubitRotations== 'Ry' or SingleQubitRotations== 'RyRz':
                U += tq.gates.Ry(angle=(0, f'angle{gate_index}'), target=q)
                gate_index+=1
            if SingleQubitRotations== 'RyRz':
                U += tq.gates.Rz(angle=(0, f'angle{gate_index}'), target=q)
                gate_index+=1
                
        for lay in range(len(self.layers)): 
            for Entangling_Gate in self.layers[lay]:   
                gate_index+=1
                if entangling_layer == 'CNOT':
                    U += tq.gates.CNOT(control=Entangling_Gate[0], target=Entangling_Gate[1])
                elif entangling_layer == 'GIVENS':
                    U += tq.gates.Givens(Entangling_Gate[0],Entangling_Gate[1],angle=(0, f'angle{gate_index}'))  
                    gate_index+=1
                elif entangling_layer == 'CRy':
                    U += tq.gates.CRy(control=Entangling_Gate[0], target=Entangling_Gate[1],angle=(0, f'angle{gate_index}'))
                    gate_index+=1
            
        self.circuit= U 




def Single_Excitation_Gate(qubits=[0,1,2,3], angle=tq.Variable('a')) -> tq.QCircuit:
    """
    Constructs a quantum circuit implementing a single excitation gate on four qubits.
    This function creates a circuit that applies a sequence of Hadamard, CNOT, and Ry gates
    to the specified qubits, parameterized by the given rotation angle. The gate sequence is
    designed to simulate a single excitation operation. 
    Adapted from "Local, Expressive, Quantum-Number-Preserving VQE Ans¨atze for Fermionic Systems, page 18, (2021)".
    Args:
        qubits (list[int], optional): List of four orderd qubit indices to apply the gate on.
            Defaults to [0, 1, 2, 3], where 0,1 belong to the same spin orbital, and 2,3 belong to the same other spin orbital.
        angle (tq.Variable, optional): Rotation angle for the gate. Defaults to tq.Variable('a').
    Returns:
        tq.QCircuit: The constructed quantum circuit implementing the single excitation gate.
    """

    simple_circuit = tq.QCircuit()
    simple_circuit += tq.gates.H(target=qubits[0])+tq.gates.H(target=qubits[1])
    simple_circuit += tq.gates.CNOT(target=qubits[2], control=qubits[0])+tq.gates.CNOT(target=qubits[3], control=qubits[1])
    simple_circuit += tq.gates.Ry(target=qubits[0], angle=angle/2)+tq.gates.Ry(target=qubits[1], angle=angle/2)+tq.gates.Ry(target=qubits[2], angle=angle/2)+tq.gates.Ry(target=qubits[3], angle=angle/2)
    simple_circuit += tq.gates.CNOT(target=qubits[2], control=qubits[0])+tq.gates.CNOT(target=qubits[3], control=qubits[1])
    simple_circuit += tq.gates.H(target=qubits[0])+tq.gates.H(target=qubits[1])
    return simple_circuit

def Double_Excitation_Gate(qubits=[0,1,2,3], angle=tq.Variable('a'))-> tq.QCircuit:
    """
    Creates a double excitation gate for a set of four qubits with a specified rotation angle.
    This function constructs a QubitExcitation gate using the provided qubit indices and excitation angle.
    The gate is commonly used in quantum chemistry and variational quantum algorithms to simulate double
    excitation processes.
    Args:
        qubits (list[int], optional): List of four orderd qubit indices to apply the gate on.
            Defaults to [0, 1, 2, 3], where 0,1 belong to the same spin orbital, and 2,3 belong to the same other spin orbital.
        angle (tq.Variable, optional): Rotation angle for the gate. Defaults to tq.Variable('a').
    Returns:
        tq.QCircuit: The constructed quantum circuit implementing the single excitation gate.
    """
    simple_circuit = tq.QCircuit()
    simple_circuit += tq.gates.QubitExcitation(angle=angle, target=[qubits[0],qubits[2],qubits[1],qubits[3]])
    return simple_circuit

def Entangling_Gate(qubits=[0,1,2,3],rotations=2,indexation='',angle=True) -> tq.QCircuit:
    """
    Constructs an entangling gate circuit using single and double excitation gates.
    Depending on the value of `rotations`, the function builds a quantum circuit with varying levels of excitation gates:
    - If `rotations` is 1, applies a single excitation gate to the specified qubits.
    - If `rotations` is 2, applies a double excitation gate followed by a single excitation gate.
    - If `rotations` is 3, applies a single excitation gate, a double excitation gate, and another single excitation gate (with SWAP implemented inside).
    Parameters:
        qubits (list, optional): List of qubit indices to apply the gates on. Default is [0, 1, 2, 3],where 0,1 belong to the same spin orbital, and 2,3 belong to the same other spin orbital.
        rotations (int, optional): Number of excitation gates to apply (1, 2, or 3). Default is 2.
        indexation (str, optional): String used to index the variable names for gate angles. Default is ''.
        angle (bool or float, optional): If True, uses a symbolic variable for the angle; otherwise, uses the provided value. Default is True.
    Returns:
        simple_circuit: A Tequila quantum circuit object composed of the specified excitation gates.
    """
    if rotations==1:
        if angle == True:
            angle=tq.Variable(indexation+'_a1')
        simple_circuit = Single_Excitation_Gate(qubits=qubits, angle=angle)

    if rotations==2:
        simple_circuit = Double_Excitation_Gate(qubits=qubits, angle=tq.Variable(indexation+'_a1'))
        simple_circuit += Single_Excitation_Gate(qubits=qubits, angle=tq.Variable(indexation+'_a2'))

    if rotations==3:
        simple_circuit = Single_Excitation_Gate(qubits=qubits, angle=tq.Variable(indexation+'_a1'))
        simple_circuit += Double_Excitation_Gate(qubits=qubits, angle=tq.Variable(indexation+'_a2'))
        simple_circuit += Single_Excitation_Gate(qubits=qubits, angle=tq.Variable(indexation+'_a3')) 

    return simple_circuit

def Molecular_Orbital_FermionicSwap(qubits) -> tq.QCircuit:
    """
    Constructs a quantum circuit implementing a sequence of SWAP and CZ gates 
    to simulate fermionic swap operations on molecular orbitals.
    Args:
        qubits (list or array-like): A list of qubit indices to apply the gates on. 
            The list should contain at least four qubit indices [0,1,2,3], where 0,1 belong to the same spin orbital, and 2,3 belong to the same other spin orbital.
    Returns:
        tq.QCircuit: A Tequila quantum circuit object representing the fermionic swap sequence.
    """

    U=tq.QCircuit()
    U+=tq.gates.SWAP(qubits[1],qubits[2])+tq.gates.CZ(qubits[1],qubits[2])
    U+=tq.gates.SWAP(qubits[0],qubits[1])+tq.gates.CZ(qubits[0],qubits[1])
    U+=tq.gates.SWAP(qubits[2],qubits[3])+tq.gates.CZ(qubits[2],qubits[3])
    U+=tq.gates.SWAP(qubits[1],qubits[2])+tq.gates.CZ(qubits[1],qubits[2])
    return U



class Molecular_Swap_Factory():
    """
    Molecular_Swap_Factory is a class designed to optimize and construct quantum circuits for molecular systems with enhanced swap strategies for qubit connectivity. 
    It leverages simulated annealing to optimize swap operations on a given graph representing qubit connectivity, and builds single and double excitation circuits with variable depth and entangling layers.
    Attributes:
        graph (networkx.Graph): The input graph representing connectivity at the molecular orbital level.
        Iterations (int): Number of maximum annealing optimization iterations.
        Annealings_Per_Step (int): Number of different annealing runs per optimization step.
        Niter (int): Number of iterations for each annealing run.
        Temperature (float): Initial temperature for simulated annealing.
        Niter_ZeroTemp (int): Number of final iterations at zero temperature.
        prob_remove_Swap (float): Probability to remove a swap during optimization.
        Kswaps (int): Maximum swapdepth allowed.
        Costs_Hist (list): History of cost values during optimization.
        InteractionHistroyMatrixHistory (list): History of interaction matrices.
        Annealer_History (list): History of annealer objects.
        ConvergedGraphsList (list): List of graphs after each optimization step.
        ConvergedLabelingsList (list): List of qubit labelings after each step.
        circuit (tq.QCircuit): The constructed quantum circuit.
        Cnot_Sequence (list): Sequence of CNOT gates for entangling layers.
        layers (list): Layered structure of entangling gates.
    Methods:
        __init__(self, graph, Iterations=20, Annealings_Per_Step=5, Niter=1000, Temperature=20, Niter_ZeroTemp=10, prob_remove_Swap=0.3, Verbose=True, PlotVerbose=False, Kswaps=2):
            Initializes the Swap_Factory with the given parameters and graph.
        connectivity(self):
            Plots the initial connectivity graph at the molecular orbital level, using networkx and matplotlib.
        Swap_Optimization(self, Verbose=True, PlotVerbose=False):
            Runs the swap optimization procedure using simulated annealing, updating the internal state with the best found swap sequences and costs.
        Build_HEA_Graph_Kswaps_Varying_Depth(self, Depth, Apply_Swaps=True, entangling_layer='CNOT', SingleQubitRotations='Ry', RepeatEntanglingLayers=1):
            Constructs a hardware-efficient ansatz (HEA) quantum circuit with the optimized swap layers, variable depth, and customizable entangling and single-qubit rotation gates.
    """

    def __init__(self,graph,Iterations=20,Annealings_Per_Step=5, Niter=1000, Temperature=20, Niter_ZeroTemp=10, prob_remove_Swap=0.3, Verbose=True, PlotVerbose=False, Kswaps=2):
        
        self.graph = graph
        self.Iterations = Iterations
        self.Annealings_Per_Step = Annealings_Per_Step
        self.Niter = Niter
        self.Temperature = Temperature
        self.Niter_ZeroTemp = Niter_ZeroTemp
        self.prob_remove_Swap = prob_remove_Swap
        self.Kswaps = Kswaps
        self.Costs_Hist =None
        self.InteractionHistroyMatrixHistory= None
        self.Annealer_History=None
        self.ConvergedGraphsList=None
        self.ConvergedLabelingsList=None
        self.circuit=None
        self.Cnot_Sequence,self.layers= Ordered_Cnot_Layer(graph=graph)

    def connectivity(self):
        plt.figure(figsize=(3, 2))
        nx.draw(self.graph, pos=nx.spring_layout(self.graph, seed=1),with_labels=True, node_color='lightblue')
        print('Init graph:')
        plt.show()

    def Swap_Optimization(self,Verbose=True, PlotVerbose=False):
        print('---------  Executing graph NN_FullOptimization_Kswaps up to {} iterations, {} Annealings per step.  ---------'.format(self.Iterations,self.Annealings_Per_Step))
        print(' ')
        ConvergedGraphsList=[self.graph]
        ConvergedLabelingsList=[[i for i in range(len(self.graph.nodes()))]]
        Costs_Hist=[]
        InteractionHistroyMatrix=None
        InteractionHistroyMatrixHistory=[]
        Annealer_History=[]
        for i in range(self.Iterations):
            Annealer_List=[]
            for k in range(self.Annealings_Per_Step):

                Annealer_Obj = SNO.SimulatedAnnealing_Kswaps(graph=self.graph, 
                                                         init_labeling=ConvergedLabelingsList[-1],
                                                     InteractionHistroyMatrix=InteractionHistroyMatrix, 
                                                     Niter=self.Niter,
                                                     Temperature=self.Temperature, 
                                                     Niter_ZeroTemp=self.Niter_ZeroTemp, 
                                                     Swap_Hist=None,
                                                     prob_remove_Swap=self.prob_remove_Swap,
                                                     Kswaps=self.Kswaps)
            Annealer_Obj.anneal()

            if i==0 and k==0:
                Costs_Hist.append(Annealer_Obj.initial_Cost)
                
            Annealer_List.append(Annealer_Obj)
        
            Costs_List=[Annealer_Obj.min_Cost for Annealer_Obj in Annealer_List]
            best_index=SNO.index_of_min_value(Costs_List)
            
            ConvergedGraphsList.append(Annealer_List[best_index].best_solution)
            InteractionHistroyMatrix=Annealer_List[best_index].New_InteractionHistroyMatrix
            if InteractionHistroyMatrix is None:
                InteractionHistroyMatrix=np.zeros((10, 10), dtype=int)
                
            InteractionHistroyMatrixHistory.append(InteractionHistroyMatrix)
            Costs_Hist.append(Annealer_List[best_index].min_Cost)
            Annealer_History.append(Annealer_List[best_index])
            ConvergedLabelingsList.append(Annealer_List[best_index].Best_labeling)
            
            if Verbose==True:
                print('-> End of iteration {}. Current Cost = {}'.format(i+1, Annealer_List[best_index].min_Cost))
                
            if PlotVerbose ==True:
                plt.figure(figsize=(3, 2))
                nx.draw(Annealer_List[best_index].best_solution, pos=nx.spring_layout(Annealer_List[best_index].best_solution, seed=1),with_labels=True, node_color='lightblue')
                print('Swappings: {}'.format(Annealer_List[best_index].best_swap))
                print('Current graph:')
                plt.show()
            
            if Annealer_List[best_index].min_Cost == 0:
                break
            
        self.Costs_Hist =Costs_Hist
        self.InteractionHistroyMatrixHistory= InteractionHistroyMatrixHistory 
        self.Annealer_History=Annealer_History
        self.ConvergedGraphsList=ConvergedGraphsList
        self.ConvergedLabelingsList=ConvergedLabelingsList

    
    def Build_SwapEnhancedAnsatz_Graph_Kswaps_Varying_Depth_Qchem(self, Depth, Apply_Swaps=True,HF_State=True,Occuppied_HF_Orbitals=[None]):

        if self.Annealer_History is None:
            raise ValueError("No annealer history found. Please run Swap_Optimization first.")

        Optimized_Swaps=[a.best_swap for a in self.Annealer_History]
        Curr_Qubit_Ordering = [i for i in range(self.graph.number_of_nodes())].copy()
        Labeling_Sequence = [[Curr_Qubit_Ordering.copy()]]
        
        for Swaplayer in Optimized_Swaps:
            SubSwapLayer_Labeling=[]
            for SubSwapLayer in Swaplayer:
                Current_Swaplayer_Ordering=Curr_Qubit_Ordering.copy()
                for swap in SubSwapLayer:
                    Index1=Curr_Qubit_Ordering.index(swap[0])
                    Index2=Curr_Qubit_Ordering.index(swap[1])
                    Curr_Qubit_Ordering[Index1]=swap[1]
                    Curr_Qubit_Ordering[Index2]=swap[0]
                SubSwapLayer_Labeling.append(Curr_Qubit_Ordering.copy())
            Labeling_Sequence.append(SubSwapLayer_Labeling.copy())
            
        U = tq.QCircuit()

        gate_index=0

        if HF_State == True:
            for occ_orb in Occuppied_HF_Orbitals:
                U += tq.gates.X(target=2*occ_orb)
                U += tq.gates.X(target=2*occ_orb+1)
                
        for layer in range(Depth):
            for lay in range(len(self.layers)):
                for Ent_Gate in self.layers[lay]:  
                    U+= Entangling_Gate(qubits=[2*Ent_Gate[0],2*Ent_Gate[0]+1,2*Ent_Gate[1],2*Ent_Gate[1]+1],rotations=2,indexation='l{}_g{}'.format(lay, gate_index))
                    gate_index+=1
                
            CurrentLabeling=self.ConvergedLabelingsList[layer%len(Optimized_Swaps)]
            
            if Apply_Swaps==True:
                for swaplayer in range(len(Optimized_Swaps[layer%len(Optimized_Swaps)])):
                    for swaps in Optimized_Swaps[layer%len(Optimized_Swaps)][swaplayer]:
                        Index1=CurrentLabeling.index(swaps[0])
                        Index2=CurrentLabeling.index(swaps[1])
                        U += Molecular_Orbital_FermionicSwap(qubits=[2*Index1,2*Index1+1, 2*Index2,2*Index2+1])
                        
                
        for layer in range(Depth):
            for lay in range(len(self.layers)): 
                for Ent_Gate in self.layers[lay]:   
                    U+= Entangling_Gate(qubits=[2*Ent_Gate[0],2*Ent_Gate[0]+1,2*Ent_Gate[1],2*Ent_Gate[1]+1],rotations=2,indexation='l{}_g{}'.format(lay, gate_index))
                    gate_index+=1
                
            CurrentLabeling=self.ConvergedLabelingsList[layer%len(Optimized_Swaps)]
            
        self.circuit= U 