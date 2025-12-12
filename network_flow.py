"""
network_flow.py
Problem 1: Hospital Emergency Resource Allocation (Network Flow)

Real Problem: Allocate emergency medical resources (ambulances, doctors, supplies)
from multiple hospitals to multiple emergency sites during a disaster.

Reduction: Bipartite matching with capacities → Maximum Flow Problem
"""

from collections import deque


class MaxFlowSolver:
    """Implementation of Edmonds-Karp algorithm (BFS-based Ford-Fulkerson)"""
    
    def __init__(self, n):
        """
        Initialize flow network with n nodes
        
        Args:
            n: Number of nodes in the network
        """
        self.n = n
        self.graph = [[0] * n for _ in range(n)]
    
    def add_edge(self, u, v, capacity):
        """
        Add directed edge with given capacity
        
        Args:
            u: Source node
            v: Destination node
            capacity: Edge capacity
        """
        self.graph[u][v] += capacity
    
    def bfs(self, source, sink, parent):
        """
        BFS to find augmenting path from source to sink
        
        Args:
            source: Source node
            sink: Sink node
            parent: Parent array to store path
            
        Returns:
            True if path exists, False otherwise
        """
        visited = [False] * self.n
        queue = deque([source])
        visited[source] = True
        
        while queue:
            u = queue.popleft()
            
            for v in range(self.n):
                if not visited[v] and self.graph[u][v] > 0:
                    visited[v] = True
                    parent[v] = u
                    queue.append(v)
                    if v == sink:
                        return True
        return False
    
    def max_flow(self, source, sink):
        """
        Compute maximum flow using Edmonds-Karp algorithm
        Time Complexity: O(VE²) where V is vertices and E is edges
        
        Args:
            source: Source node
            sink: Sink node
            
        Returns:
            Maximum flow value
        """
        parent = [-1] * self.n
        max_flow_value = 0
        iterations = 0
        
        while self.bfs(source, sink, parent):
            iterations += 1
            
            # Find minimum capacity along the path
            path_flow = float('inf')
            s = sink
            while s != source:
                path_flow = min(path_flow, self.graph[parent[s]][s])
                s = parent[s]
            
            # Update residual capacities
            v = sink
            while v != source:
                u = parent[v]
                self.graph[u][v] -= path_flow
                self.graph[v][u] += path_flow
                v = parent[v]
            
            max_flow_value += path_flow
        
        return max_flow_value, iterations


class HospitalResourceAllocator:
    """
    Hospital Emergency Resource Allocation System
    
    Components:
    - Hospitals (supply nodes) with limited resources
    - Emergency sites (demand nodes) needing resources
    - Transportation routes with capacity limits
    
    Network Flow Construction:
    - Source (s) → Hospitals (H_i) with edge capacity = hospital supply
    - Hospitals (H_i) → Emergency Sites (E_j) with edge capacity = route capacity
    - Emergency Sites (E_j) → Sink (t) with edge capacity = site demand
    """
    
    def __init__(self, hospitals, emergency_sites, routes):
        """
        Initialize the resource allocation problem
        
        Args:
            hospitals: list of (hospital_id, capacity) tuples
            emergency_sites: list of (site_id, demand) tuples
            routes: list of (hospital_id, site_id, route_capacity) tuples
        """
        self.hospitals = hospitals
        self.emergency_sites = emergency_sites
        self.routes = routes
        
        # Build node mapping
        self.h_count = len(hospitals)
        self.s_count = len(emergency_sites)
        self.total_nodes = 2 + self.h_count + self.s_count  # source + hospitals + sites + sink
        
        self.source = 0
        self.sink = self.total_nodes - 1
        self.h_offset = 1
        self.s_offset = 1 + self.h_count
    
    def solve(self):
        """
        Solve the resource allocation problem using max flow
        
        Returns:
            tuple: (max_flow_value, iterations, total_supply, total_demand)
        """
        solver = MaxFlowSolver(self.total_nodes)
        
        # Source to hospitals (supply capacity)
        total_supply = 0
        for i, (h_id, capacity) in enumerate(self.hospitals):
            solver.add_edge(self.source, self.h_offset + i, capacity)
            total_supply += capacity
        
        # Hospitals to emergency sites (route capacity)
        for h_id, s_id, route_cap in self.routes:
            h_idx = self.h_offset + h_id
            s_idx = self.s_offset + s_id
            solver.add_edge(h_idx, s_idx, route_cap)
        
        # Emergency sites to sink (demand)
        total_demand = 0
        for i, (s_id, demand) in enumerate(self.emergency_sites):
            solver.add_edge(self.s_offset + i, self.sink, demand)
            total_demand += demand
        
        max_flow_value, iterations = solver.max_flow(self.source, self.sink)
        
        return {
            'max_flow': max_flow_value,
            'iterations': iterations,
            'total_supply': total_supply,
            'total_demand': total_demand,
            'satisfied_demand_ratio': max_flow_value / total_demand if total_demand > 0 else 0,
            'nodes': self.total_nodes,
            'edges': len(self.routes) + self.h_count + self.s_count
        }
    
    def get_problem_size(self):
        """Get problem size metrics"""
        return {
            'hospitals': self.h_count,
            'emergency_sites': self.s_count,
            'routes': len(self.routes),
            'total_nodes': self.total_nodes,
            'total_edges': len(self.routes) + self.h_count + self.s_count
        }