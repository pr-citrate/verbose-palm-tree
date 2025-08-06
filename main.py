import   polars as pl
import numpy as np
from datetime import datetime
import heapq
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

class FloodPredictionModel:
    def __init__(self):
        self.threshold = 0.7
        self.lstm_model = None
        self.cnn_model = None
        self.transformer_model = None
        self.ensemble_weights = [0.4, 0.3, 0.3]
        self.scaler = None
        self._build_models()
    
    def _build_models(self):
        import torch
        import torch.nn as nn
        from sklearn.preprocessing import StandardScaler
        
        class FloodLSTM(nn.Module):
            def __init__(self, input_size=6, hidden_size=64, num_layers=2):
                super(FloodLSTM, self).__init__()
                self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.2)
                self.fc = nn.Sequential(
                    nn.Linear(hidden_size, 32),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(32, 16),
                    nn.ReLU(),
                    nn.Linear(16, 1),
                    nn.Sigmoid()
                )
                
            def forward(self, x):
                lstm_out, _ = self.lstm(x)
                return self.fc(lstm_out[:, -1, :])
        
        class FloodCNN(nn.Module):
            def __init__(self, input_size=6):
                super(FloodCNN, self).__init__()
                self.conv1d = nn.Sequential(
                    nn.Conv1d(1, 32, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.Conv1d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(1)
                )
                self.fc = nn.Sequential(
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(32, 1),
                    nn.Sigmoid()
                )
                
            def forward(self, x):
                x = x.transpose(1, 2)  # (batch, seq, features) -> (batch, features, seq)
                conv_out = self.conv1d(x)
                conv_out = conv_out.squeeze(-1)
                return self.fc(conv_out)
        
        class FloodTransformer(nn.Module):
            def __init__(self, input_size=6, d_model=64, nhead=4, num_layers=2):
                super(FloodTransformer, self).__init__()
                self.input_projection = nn.Linear(input_size, d_model)
                self.pos_encoding = nn.Parameter(torch.randn(100, d_model))
                
                encoder_layer = nn.TransformerEncoderLayer(
                    d_model=d_model, nhead=nhead, dropout=0.1, batch_first=True
                )
                self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
                
                self.fc = nn.Sequential(
                    nn.Linear(d_model, 32),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(32, 1),
                    nn.Sigmoid()
                )
                
            def forward(self, x):
                seq_len = x.size(1)
                x = self.input_projection(x)
                x = x + self.pos_encoding[:seq_len].unsqueeze(0)
                
                transformer_out = self.transformer(x)
                return self.fc(transformer_out[:, -1, :])
        
        self.lstm_model = FloodLSTM()
        self.cnn_model = FloodCNN()
        self.transformer_model = FloodTransformer()
        self.scaler = StandardScaler()
        self._train_models()
    
    def _generate_training_data(self):
        import torch
        
        n_samples = 2000
        data = []
        labels = []
        
        for _ in range(n_samples):
            temp = np.random.normal(15, 10)
            rainfall = np.random.exponential(8)
            humidity = np.random.normal(65, 25)
            wind = np.random.exponential(4)
            history = np.random.choice([0, 1], p=[0.7, 0.3])
            hour = np.random.randint(0, 24)
            
            features = [temp, rainfall, humidity, wind, history, hour]
            
            # 더 복잡한 물리 기반 로직
            risk = 0.05
            
            # 강수량 영향 (비선형)
            if rainfall > 10:
                risk += min((rainfall / 30) ** 1.5, 0.7)
            
            # 기온 영향 (극한 온도)
            if temp < -5 or temp > 35:
                risk += 0.25
            elif temp < 0:
                risk += 0.15
            
            # 습도와 강수량 상호작용
            if humidity > 80 and rainfall > 15:
                risk += 0.2
            
            # 풍속 영향 (배수 효과)
            risk -= min(wind / 20, 0.1)
            
            # 과거 이력
            if history:
                risk += 0.35
            
            # 시간대별 배수 효율
            if 2 <= hour <= 6:  # 새벽 (배수 효율 낮음)
                risk += 0.15
            elif 6 <= hour <= 9 or 17 <= hour <= 20:  # 출퇴근
                risk += 0.1
            
            risk = min(max(risk, 0.0), 1.0)
            
            data.append(features)
            labels.append([risk])
        
        return torch.FloatTensor(data), torch.FloatTensor(labels)
    
    def _train_models(self):
        import torch
        import torch.nn as nn
        import torch.optim as optim
        
        X, y = self._generate_training_data()
        X_scaled = self.scaler.fit_transform(X.numpy())
        X_scaled = torch.FloatTensor(X_scaled).unsqueeze(1)
        
        models = [
            ("LSTM", self.lstm_model),
            ("CNN", self.cnn_model), 
            ("Transformer", self.transformer_model)
        ]
        
        print("🧠 고급 AI 모델 앙상블 학습 시작...")
        
        for name, model in models:
            print(f"\n{name} 모델 학습 중...")
            model.train()
            optimizer = optim.Adam(model.parameters(), lr=0.001)
            criterion = nn.MSELoss()
            
            for epoch in range(30):
                optimizer.zero_grad()
                outputs = model(X_scaled)
                loss = criterion(outputs, y)
                loss.backward()
                optimizer.step()
                
                if epoch % 10 == 0:
                    print(f"  Epoch {epoch}, Loss: {loss.item():.4f}")
            
            model.eval()
            print(f"  {name} 학습 완료!")
        
        print("🎯 앙상블 모델 준비 완료!")
    
    def predict_flood_risk(self, weather_intensity: float, historical_flood: bool) -> float:
        base_risk = 0.3 if historical_flood else 0.1
        weather_factor = min(weather_intensity / 100.0, 1.0)
        return min(base_risk + weather_factor * 0.6, 1.0)
    
    def predict_with_ai(self, temperature: float, rainfall: float, date_str: str, location: str) -> float:
        try:
            import torch
            
            hour = datetime.now().hour
            humidity = 70.0 + np.random.normal(0, 10)
            wind = 5.0 + np.random.normal(0, 2)
            history = 1.0 if any(keyword in location for keyword in ["침수", "교", "간선", "대로"]) else 0.0
            
            features = np.array([[temperature, rainfall, humidity, wind, history, hour]])
            features_scaled = self.scaler.transform(features)
            features_tensor = torch.FloatTensor(features_scaled).unsqueeze(1)
            
            predictions = []
            with torch.no_grad():
                # LSTM 예측
                lstm_pred = self.lstm_model(features_tensor).item()
                predictions.append(lstm_pred)
                
                # CNN 예측
                cnn_pred = self.cnn_model(features_tensor).item()
                predictions.append(cnn_pred)
                
                # Transformer 예측
                transformer_pred = self.transformer_model(features_tensor).item()
                predictions.append(transformer_pred)
            
            # 앙상블 예측
            ensemble_pred = sum(w * p for w, p in zip(self.ensemble_weights, predictions))
            
            return min(max(ensemble_pred, 0.0), 1.0)
            
        except Exception as e:
            print(f"AI 예측 오류, 기본 모델 사용: {e}")
            return self.predict_flood_risk(rainfall, "침수" in location)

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

class WaterFloodSystem:
    def __init__(self):
        self.graph = RoadGraph()
        self.flood_model = FloodPredictionModel()
        self.route_optimizer = RouteOptimizer(self.graph)
        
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
            
            for node in self.graph.nodes.values():
                has_flood_history = any(loc in node.name for loc in flood_locations)
                node.flood_risk = self.flood_model.predict_flood_risk(30.0, has_flood_history)
            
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
    
    def find_safe_route(self, start_node_id: str, end_node_id: str) -> Optional[Tuple[List[str], float]]:
        return self.route_optimizer.dijkstra(start_node_id, end_node_id)
    
    def update_real_time_conditions(self, weather_intensity: float = 20.0, use_ai: bool = False, 
                                     temperature: float = 25.0, rainfall: float = 0.0, date_str: str = ""):
        for node in self.graph.nodes.values():
            if use_ai and date_str:
                node.flood_risk = self.flood_model.predict_with_ai(temperature, rainfall, date_str, node.name)
            else:
                has_history = node.flood_risk > 0.3
                node.flood_risk = self.flood_model.predict_flood_risk(weather_intensity, has_history)
        
        for edge in self.graph.edges:
            if self.graph.nodes[edge.to_node].flood_risk > 0.7:
                edge.is_flooded = True
            else:
                edge.is_flooded = False

def get_user_input():
    print("\n=== 실시간 조건 입력 ===")
    
    date_str = input("날짜 (YYYY-MM-DD 형식): ").strip()
    if not date_str:
        date_str = datetime.now().strftime("%Y-%m-%d")
        print(f"기본값 사용: {date_str}")
    
    try:
        temperature = float(input("현재 기온 (°C): "))
    except ValueError:
        temperature = 25.0
        print(f"기본값 사용: {temperature}°C")
    
    try:
        rainfall = float(input("예상 강수량 (mm): "))
    except ValueError:
        rainfall = 0.0
        print(f"기본값 사용: {rainfall}mm")
    
    use_ai = input("AI 모델 사용? (y/n): ").lower().startswith('y')
    
    return date_str, temperature, rainfall, use_ai

def interactive_route_finder(system):
    print("\n=== 경로 탐색 ===")
    print("사용 가능한 노드:")
    
    nodes_list = list(system.graph.nodes.items())[:10]
    for i, (node_id, node) in enumerate(nodes_list):
        print(f"{i+1}. ID: {node_id}, 이름: {node.name[:30]}, 위험도: {node.flood_risk:.3f}")
    
    try:
        start_idx = int(input("출발점 번호: ")) - 1
        end_idx = int(input("도착점 번호: ")) - 1
        
        start_id = nodes_list[start_idx][0]
        end_id = nodes_list[end_idx][0]
        
        print(f"\n경로 탐색: {start_id} -> {end_id}")
        route = system.find_safe_route(start_id, end_id)
        
        if route:
            path, cost = route
            print(f"✅ 안전 경로 발견!")
            print(f"경유 노드 수: {len(path)}")
            print(f"총 비용: {cost:.2f}")
            
            print("\n경로 상세:")
            for i, node_id in enumerate(path):
                node = system.graph.nodes[node_id]
                print(f"{i+1}. {node.name[:40]} (위험도: {node.flood_risk:.3f})")
        else:
            print("❌ 안전한 경로를 찾을 수 없습니다")
            
    except (ValueError, IndexError):
        print("잘못된 입력입니다")

def main():
    print("서울시 자동차전용도로 침수 예측 및 우회경로 시스템 시작")
    
    system = WaterFloodSystem()
    
    print("1. 도로 데이터 로딩...")
    if not system.load_road_data():
        return
    
    print("2. 침수 이력 로딩...")
    if not system.load_flood_history():
        return
    
    print("3. 교통 데이터 로딩...")
    system.load_traffic_data()
    
    print("4. 도로 그래프 구축...")
    system.build_graph_connections()
    
    # 테스트용 기본값
    date_str = datetime.now().strftime("%Y-%m-%d")
    temperature = 32.0
    rainfall = 45.0
    use_ai = True
    
    print(f"\n=== 테스트 조건 ===")
    print(f"날짜: {date_str}")
    print(f"기온: {temperature}°C")
    print(f"강수량: {rainfall}mm")
    print(f"AI 모델: {'사용' if use_ai else '미사용'}")
    
    print("\n5. AI 기반 실시간 조건 업데이트...")
    system.update_real_time_conditions(
        weather_intensity=rainfall, 
        use_ai=use_ai,
        temperature=temperature,
        rainfall=rainfall,
        date_str=date_str
    )
    
    print(f"\n✅ 시스템 준비 완료! (날짜: {date_str})")
    print(f"총 {len(system.graph.nodes)} 개 노드, {len(system.graph.edges)} 개 간선")
    print(f"AI 모델 사용: {'예' if use_ai else '아니오'}")
    
    high_risk_nodes = [node for node in system.graph.nodes.values() if node.flood_risk > 0.7]
    print(f"고위험 지역: {len(high_risk_nodes)} 개")
    
    if high_risk_nodes:
        print("고위험 지역 목록:")
        for node in high_risk_nodes[:5]:
            print(f"- {node.name[:50]} (위험도: {node.flood_risk:.3f})")
    
    # 자동 경로 테스트
    if len(system.graph.nodes) >= 2:
        node_ids = list(system.graph.nodes.keys())
        start_id, end_id = node_ids[0], node_ids[10] if len(node_ids) > 10 else node_ids[1]
        
        print(f"\n=== 경로 탐색 테스트 ===")
        print(f"출발: {system.graph.nodes[start_id].name}")
        print(f"도착: {system.graph.nodes[end_id].name}")
        
        route = system.find_safe_route(start_id, end_id)
        
        if route:
            path, cost = route
            print(f"✅ 안전 경로 발견!")
            print(f"경유 노드 수: {len(path)}")
            print(f"총 비용: {cost:.2f}")
            
            print("\n경로 상세:")
            for i, node_id in enumerate(path[:5]):  # 처음 5개만 표시
                node = system.graph.nodes[node_id]
                print(f"{i+1}. {node.name[:40]} (위험도: {node.flood_risk:.3f})")
            if len(path) > 5:
                print(f"... 및 {len(path)-5}개 추가 노드")
        else:
            print("❌ 안전한 경로를 찾을 수 없습니다")
    
    print(f"\n🎯 AI 예측 정확도 테스트")
    test_locations = ["동부간선도로", "올림픽대로", "일반도로"]
    for location in test_locations:
        ai_risk = system.flood_model.predict_with_ai(temperature, rainfall, date_str, location)
        basic_risk = system.flood_model.predict_flood_risk(rainfall, "침수" in location)
        print(f"{location}: AI={ai_risk:.3f}, 기본={basic_risk:.3f}")

if __name__ == "__main__":
    main()