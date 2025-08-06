import heapq
from typing import List, Tuple, Dict, Optional
from core.flood_system import RoadGraph

class RouteOptimizer:
    def __init__(self, graph: RoadGraph):
        self.graph = graph
    
    def dijkstra(self, start: str, end: str) -> Optional[Tuple[List[str], float]]:
        distances = {node_id: float('inf') for node_id in self.graph.nodes}
        distances[start] = 0
        previous = {}
        unvisited = [(0, start)]
        
        while unvisited:
            current_distance, current = heapq.heappop(unvisited)
            
            if current == end:
                path = []
                while current in previous:
                    path.append(current)
                    current = previous[current]
                path.append(start)
                return path[::-1], distances[end]
            
            if current_distance > distances[current]:
                continue
            
            for edge in self.graph.adjacency.get(current, []):
                if edge.is_flooded:
                    continue
                
                travel_time = edge.distance / max(edge.traffic_speed, 1.0)
                flood_penalty = self.graph.nodes[edge.to_node].flood_risk * 100
                cost = travel_time + flood_penalty
                
                new_distance = distances[current] + cost
                
                if new_distance < distances[edge.to_node]:
                    distances[edge.to_node] = new_distance
                    previous[edge.to_node] = current
                    heapq.heappush(unvisited, (new_distance, edge.to_node))
        
        return None
    
    def a_star(self, start: str, end: str) -> Optional[Tuple[List[str], float]]:
        """A* 알고리즘 구현"""
        
        def heuristic(node_id: str) -> float:
            node = self.graph.nodes[node_id]
            end_node = self.graph.nodes[end]
            return self.graph.calculate_distance(node.x, node.y, end_node.x, end_node.y) / 50.0
        
        open_set = [(0, start)]
        came_from = {}
        g_score = {node_id: float('inf') for node_id in self.graph.nodes}
        g_score[start] = 0
        f_score = {node_id: float('inf') for node_id in self.graph.nodes}
        f_score[start] = heuristic(start)
        
        while open_set:
            current_f, current = heapq.heappop(open_set)
            
            if current == end:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                return path[::-1], g_score[end]
            
            for edge in self.graph.adjacency.get(current, []):
                if edge.is_flooded:
                    continue
                
                travel_time = edge.distance / max(edge.traffic_speed, 1.0)
                flood_penalty = self.graph.nodes[edge.to_node].flood_risk * 100
                tentative_g = g_score[current] + travel_time + flood_penalty
                
                if tentative_g < g_score[edge.to_node]:
                    came_from[edge.to_node] = current
                    g_score[edge.to_node] = tentative_g
                    f_score[edge.to_node] = tentative_g + heuristic(edge.to_node)
                    heapq.heappush(open_set, (f_score[edge.to_node], edge.to_node))
        
        return None
    
    def find_multiple_routes(self, start: str, end: str, k: int = 3) -> List[Tuple[List[str], float]]:
        """K개의 대안 경로 탐색"""
        routes = []
        
        # 첫 번째 최적 경로
        route = self.dijkstra(start, end)
        if route:
            routes.append(route)
        
        # 대안 경로 탐색 (간선 제거 방식)
        for i in range(k-1):
            if not routes:
                break
                
            # 이전 경로의 간선들을 임시로 제거
            removed_edges = []
            last_path = routes[-1][0]
            
            for j in range(len(last_path)-1):
                from_node = last_path[j]
                to_node = last_path[j+1]
                
                # 해당 간선 찾아서 임시 제거
                edges_to_remove = []
                for edge in self.graph.adjacency.get(from_node, []):
                    if edge.to_node == to_node:
                        edges_to_remove.append(edge)
                
                for edge in edges_to_remove:
                    self.graph.adjacency[from_node].remove(edge)
                    removed_edges.append((from_node, edge))
            
            # 대안 경로 탐색
            alt_route = self.dijkstra(start, end)
            if alt_route and alt_route not in routes:
                routes.append(alt_route)
            
            # 제거한 간선들 복원
            for from_node, edge in removed_edges:
                self.graph.adjacency[from_node].append(edge)
        
        return routes