import polars as pl
import numpy as np
from datetime import datetime
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import math

@dataclass
class RoadNode:
    id: str
    name: str
    x: float
    y: float
    flood_risk: float = 0.0

@dataclass
class RoadEdge:
    from_node: str
    to_node: str
    distance: float
    traffic_speed: float = 50.0
    is_flooded: bool = False

class RoadGraph:
    def __init__(self):
        self.nodes: Dict[str, RoadNode] = {}
        self.edges: List[RoadEdge] = []
        self.adjacency: Dict[str, List[RoadEdge]] = {}
    
    def add_node(self, node: RoadNode):
        self.nodes[node.id] = node
        if node.id not in self.adjacency:
            self.adjacency[node.id] = []
    
    def add_edge(self, edge: RoadEdge):
        self.edges.append(edge)
        if edge.from_node not in self.adjacency:
            self.adjacency[edge.from_node] = []
        self.adjacency[edge.from_node].append(edge)
    
    def calculate_distance(self, x1: float, y1: float, x2: float, y2: float) -> float:
        return math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

class WaterFloodSystem:
    def __init__(self):
        self.graph = RoadGraph()
        
    def load_road_data(self):
        try:
            road_df = pl.read_csv("data/서울시 자동차 전용도로 위치정보 (좌표계_ GRS80).csv", 
                                 encoding="euc-kr")
            print(f"도로 데이터 로드 완료: {len(road_df)} 개 레코드")
            
            for row in road_df.iter_rows(named=True):
                x = float(row.get('X좌표', 0))
                y = float(row.get('Y좌표', 0))
                road_id = str(row.get('순번', ''))
                road_name = str(row.get('자동차전용도로명_한글', ''))
                
                node = RoadNode(id=road_id, name=road_name, x=x, y=y)
                self.graph.add_node(node)
            
            return True
        except Exception as e:
            print(f"도로 데이터 로드 실패: {e}")
            return False
    
    def load_flood_history(self):
        try:
            flood_df = pl.read_csv("data/서울시설공단_자동차전용도로 침수 기록_20250529.csv")
            print(f"침수 이력 데이터 로드 완료: {len(flood_df)} 개 레코드")
            
            flood_locations = set()
            for row in flood_df.iter_rows(named=True):
                location = str(row.get('침수구간', ''))
                flood_locations.add(location)
            
            # 기본 위험도 설정
            for node in self.graph.nodes.values():
                has_flood_history = any(loc in node.name for loc in flood_locations)
                node.flood_risk = 0.3 if has_flood_history else 0.1
            
            return True
        except Exception as e:
            print(f"침수 이력 로드 실패: {e}")
            return False
    
    def load_traffic_data(self):
        try:
            traffic_df = pl.read_csv("data/승용차통행속도(시간대별)_20250806174701.csv")
            print(f"교통 데이터 로드 완료: {len(traffic_df)} 개 레코드")
            return True
        except Exception as e:
            print(f"교통 데이터 로드 실패: {e}")
            return False
    
    def build_graph_connections(self):
        nodes_list = list(self.graph.nodes.values())
        
        for i, node1 in enumerate(nodes_list):
            for j, node2 in enumerate(nodes_list[i+1:], i+1):
                distance = self.graph.calculate_distance(node1.x, node1.y, node2.x, node2.y)
                
                if distance < 10000:
                    edge1 = RoadEdge(node1.id, node2.id, distance, 50.0)
                    edge2 = RoadEdge(node2.id, node1.id, distance, 50.0)
                    self.graph.add_edge(edge1)
                    self.graph.add_edge(edge2)
        
        print(f"그래프 연결 완료: {len(self.graph.edges)} 개 간선")
    
    def update_flood_risks(self, predictor, temperature: float, rainfall: float, date_str: str, use_ai: bool = True):
        """AI 예측기를 사용하여 위험도 업데이트"""
        for node in self.graph.nodes.values():
            if use_ai:
                result = predictor.predict_ensemble(temperature, rainfall, date_str, node.name)
                node.flood_risk = result['ensemble_risk']
            else:
                # 기본 로직
                base_risk = 0.3 if node.flood_risk > 0.2 else 0.1
                weather_factor = min(rainfall / 100.0, 1.0)
                node.flood_risk = min(base_risk + weather_factor * 0.6, 1.0)
        
        # 간선 침수 상태 업데이트
        for edge in self.graph.edges:
            if self.graph.nodes[edge.to_node].flood_risk > 0.7:
                edge.is_flooded = True
            else:
                edge.is_flooded = False

    def find_safe_route(self, start_node_id: str, end_node_id: str):
        """안전한 경로 탐색"""
        from routing.optimizer import RouteOptimizer
        optimizer = RouteOptimizer(self.graph)
        return optimizer.dijkstra(start_node_id, end_node_id)
