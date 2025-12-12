"""
np_complete.py
Problem 2: Course Scheduling with Constraints (NP-Complete)

Real Problem: Schedule university courses to time slots considering:
- Room capacity constraints
- Professor availability
- Student conflicts (students taking multiple courses)
- Prerequisite chains

Reduction: Course Scheduling → Graph Coloring (known NP-Complete problem)
- Nodes = courses
- Edges = conflicts (courses that cannot be scheduled simultaneously)
- Colors = time slots

Graph Coloring is NP-Complete (reduction from 3-SAT)
"""

from collections import defaultdict


class CourseScheduler:
    """
    Course Scheduling System using Graph Coloring
    
    NP-Completeness Proof:
    1. Graph Coloring is known to be NP-Complete
    2. Course Scheduling ≤_p Graph Coloring (polynomial reduction)
    3. Therefore, Course Scheduling is NP-Complete
    
    Since exact solution is intractable for large instances,
    we implement greedy heuristics that run in polynomial time
    """
    
    def __init__(self, courses, conflicts, time_slots):
        """
        Initialize course scheduling problem
        
        Args:
            courses: list of course IDs
            conflicts: list of (course1, course2) tuples representing conflicts
            time_slots: number of available time slots
        """
        self.courses = courses
        self.conflicts = conflicts
        self.time_slots = time_slots
        self.n = len(courses)
        
        # Build conflict graph (adjacency list)
        self.conflict_graph = defaultdict(set)
        for c1, c2 in conflicts:
            self.conflict_graph[c1].add(c2)
            self.conflict_graph[c2].add(c1)
    
    def greedy_coloring(self):
        """
        Greedy graph coloring heuristic (Largest Degree First)
        Time Complexity: O(V²) where V is number of courses
        
        Algorithm:
        1. Sort vertices by degree (most constrained first)
        2. For each vertex, assign smallest available color
        
        Returns:
            tuple: (color_assignment dict, status message, stats dict)
        """
        color_assignment = {}
        iterations = 0
        
        # Sort by degree (most constrained first)
        degree = [(len(self.conflict_graph[c]), c) for c in self.courses]
        degree.sort(reverse=True)
        
        for _, course in degree:
            iterations += 1
            
            # Find colors used by neighbors
            used_colors = set()
            for neighbor in self.conflict_graph[course]:
                if neighbor in color_assignment:
                    used_colors.add(color_assignment[neighbor])
            
            # Assign smallest available color
            color_found = False
            for color in range(self.time_slots):
                if color not in used_colors:
                    color_assignment[course] = color
                    color_found = True
                    break
            
            if not color_found:
                # No color available - scheduling conflict!
                return None, f"Cannot schedule course {course}", {
                    'success': False,
                    'colors_used': 0,
                    'iterations': iterations,
                    'courses_scheduled': len(color_assignment)
                }
        
        colors_used = len(set(color_assignment.values()))
        return color_assignment, "Success", {
            'success': True,
            'colors_used': colors_used,
            'iterations': iterations,
            'courses_scheduled': len(color_assignment)
        }
    
    def dsatur_coloring(self):
        """
        DSATUR (Degree of Saturation) algorithm
        Time Complexity: O(V²) where V is number of courses
        
        More sophisticated than basic greedy:
        1. Color vertex with highest saturation degree (most different colors in neighborhood)
        2. Tie-breaking by vertex degree
        3. Generally produces better colorings than simple greedy
        
        Returns:
            tuple: (color_assignment dict, status message, stats dict)
        """
        color_assignment = {}
        uncolored = set(self.courses)
        iterations = 0
        
        # Color first vertex (highest degree)
        first = max(self.courses, key=lambda c: len(self.conflict_graph[c]))
        color_assignment[first] = 0
        uncolored.remove(first)
        iterations += 1
        
        while uncolored:
            iterations += 1
            
            # Compute saturation degree for each uncolored vertex
            max_sat = -1
            max_degree = -1
            next_vertex = None
            
            for v in uncolored:
                # Saturation: number of different colors in neighborhood
                neighbor_colors = set()
                for neighbor in self.conflict_graph[v]:
                    if neighbor in color_assignment:
                        neighbor_colors.add(color_assignment[neighbor])
                
                sat_degree = len(neighbor_colors)
                vertex_degree = len(self.conflict_graph[v])
                
                # Tie-breaking: saturation degree first, then vertex degree
                if (sat_degree > max_sat or 
                    (sat_degree == max_sat and vertex_degree > max_degree)):
                    max_sat = sat_degree
                    max_degree = vertex_degree
                    next_vertex = v
            
            # Color the selected vertex
            used_colors = set()
            for neighbor in self.conflict_graph[next_vertex]:
                if neighbor in color_assignment:
                    used_colors.add(color_assignment[neighbor])
            
            color_found = False
            for color in range(self.time_slots):
                if color not in used_colors:
                    color_assignment[next_vertex] = color
                    color_found = True
                    break
            
            if not color_found:
                return None, f"Cannot schedule course {next_vertex}", {
                    'success': False,
                    'colors_used': 0,
                    'iterations': iterations,
                    'courses_scheduled': len(color_assignment)
                }
            
            uncolored.remove(next_vertex)
        
        colors_used = len(set(color_assignment.values()))
        return color_assignment, "Success", {
            'success': True,
            'colors_used': colors_used,
            'iterations': iterations,
            'courses_scheduled': len(color_assignment)
        }
    
    def get_problem_size(self):
        """Get problem size metrics"""
        return {
            'courses': self.n,
            'conflicts': len(self.conflicts),
            'time_slots': self.time_slots,
            'avg_degree': sum(len(self.conflict_graph[c]) for c in self.courses) / self.n if self.n > 0 else 0,
            'max_degree': max(len(self.conflict_graph[c]) for c in self.courses) if self.courses else 0
        }
    
    def verify_solution(self, color_assignment):
        """
        Verify that a coloring is valid (no adjacent vertices have same color)
        
        Args:
            color_assignment: dict mapping courses to colors
            
        Returns:
            tuple: (is_valid bool, list of conflicts if any)
        """
        if color_assignment is None:
            return False, ["No solution provided"]
        
        conflicts_found = []
        for c1, c2 in self.conflicts:
            if c1 in color_assignment and c2 in color_assignment:
                if color_assignment[c1] == color_assignment[c2]:
                    conflicts_found.append((c1, c2, color_assignment[c1]))
        
        return len(conflicts_found) == 0, conflicts_found