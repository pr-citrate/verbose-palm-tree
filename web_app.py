from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import plotly.graph_objects as go
import plotly.express as px
import folium
from datetime import datetime
import json
from main import WaterFloodSystem
from typing import Dict, List
import os

app = FastAPI(title="서울시 침수 예측 시스템")

# 전역 시스템 인스턴스
system = None

def init_system():
    global system
    if system is None:
        print("시스템 초기화 중...")
        from core.flood_system import WaterFloodSystem
        system = WaterFloodSystem()
        system.load_road_data()
        system.load_flood_history()
        system.load_traffic_data()
        system.build_graph_connections()
        print("시스템 초기화 완료!")
    return system

@app.on_event("startup")
async def startup_event():
    init_system()

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>서울시 침수 예측 시스템</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
            .container { max-width: 1400px; margin: 0 auto; }
            .header { background: #2c3e50; color: white; padding: 20px; border-radius: 10px; text-align: center; }
            .controls { background: white; padding: 20px; margin: 20px 0; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .route-controls { background: white; padding: 20px; margin: 20px 0; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .charts { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin: 20px 0; }
            .chart-container { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .full-width { grid-column: 1 / -1; }
            input, select, button { padding: 10px; margin: 5px; border: 1px solid #ddd; border-radius: 5px; }
            button { background: #3498db; color: white; cursor: pointer; }
            button:hover { background: #2980b9; }
            .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin: 20px 0; }
            .stat-card { background: white; padding: 15px; border-radius: 10px; text-align: center; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .stat-value { font-size: 24px; font-weight: bold; color: #2c3e50; }
            .stat-label { color: #7f8c8d; margin-top: 5px; }
            .route-info { background: #ecf0f1; padding: 15px; border-radius: 8px; margin: 10px 0; }
            .node-list { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; max-height: 200px; overflow-y: auto; }
            .node-option { padding: 8px; background: #fff; border: 1px solid #ddd; border-radius: 5px; cursor: pointer; }
            .node-option:hover { background: #e8f4fd; }
            .selected { background: #3498db !important; color: white; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>🌊 서울시 자동차전용도로 침수 예측 시스템</h1>
                <p>AI 기반 실시간 침수 위험 분석 및 안전 경로 추천</p>
            </div>
            
            <div class="controls">
                <h3>📊 실시간 조건 설정</h3>
                <label>기온 (°C): <input type="number" id="temperature" value="32" step="0.1"></label>
                <label>강수량 (mm): <input type="number" id="rainfall" value="45" step="0.1"></label>
                <label>AI 모델: 
                    <select id="useAI">
                        <option value="true">사용</option>
                        <option value="false">미사용</option>
                    </select>
                </label>
                <button onclick="updatePrediction()">🔄 예측 업데이트</button>
            </div>
            
            <div class="route-controls">
                <h3>🛣️ 경로 탐색</h3>
                <div style="display: grid; grid-template-columns: 1fr 1fr 200px; gap: 20px;">
                    <div>
                        <h4>📍 출발지 선택</h4>
                        <div id="startNodes" class="node-list"></div>
                    </div>
                    <div>
                        <h4>🎯 도착지 선택</h4>
                        <div id="endNodes" class="node-list"></div>
                    </div>
                    <div style="display: flex; flex-direction: column; justify-content: center;">
                        <button onclick="findCustomRoute()" style="height: 50px; font-size: 16px;">🔍 경로 탐색</button>
                        <button onclick="loadNodes()" style="margin-top: 10px;">📋 노드 목록 새로고침</button>
                    </div>
                </div>
            </div>
            
            <div class="stats" id="stats">
                <div class="stat-card">
                    <div class="stat-value" id="nodeCount">-</div>
                    <div class="stat-label">총 노드 수</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="edgeCount">-</div>
                    <div class="stat-label">총 간선 수</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="highRiskCount">-</div>
                    <div class="stat-label">고위험 지역</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="avgRisk">-</div>
                    <div class="stat-label">평균 위험도</div>
                </div>
            </div>
            
            <div class="charts">
                <div class="chart-container">
                    <h3>📈 위험도 분포</h3>
                    <div id="riskChart"></div>
                </div>
                <div class="chart-container">
                    <h3>🎯 AI 모델 성능</h3>
                    <div id="modelChart"></div>
                </div>
                <div class="chart-container">
                    <h3>🕸️ 네트워크 그래프</h3>
                    <div id="networkChart"></div>
                </div>
                <div class="chart-container">
                    <h3>🗺️ 도로 네트워크 지도</h3>
                    <iframe id="mapFrame" src="/api/map" width="100%" height="400px" style="border: none; border-radius: 8px;"></iframe>
                </div>
                <div class="chart-container full-width">
                    <h3>🛣️ 경로 탐색 결과</h3>
                    <div id="routeInfo" class="route-info">경로를 탐색해주세요.</div>
                </div>
            </div>
        </div>
        
        <script>
            let selectedStart = null;
            let selectedEnd = null;
            let nodesList = [];
            
            async function updatePrediction() {
                const temp = parseFloat(document.getElementById('temperature').value);
                const rainfall = parseFloat(document.getElementById('rainfall').value);
                const useAI = document.getElementById('useAI').value === 'true';
                
                const response = await fetch('/api/update-conditions', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({temperature: temp, rainfall: rainfall, use_ai: useAI})
                });
                
                const data = await response.json();
                updateStats(data);
                updateCharts(data);
                updateNetworkGraph();
                
                // 지도 새로고침
                document.getElementById('mapFrame').src = '/api/map?' + new Date().getTime();
            }
            
            async function loadNodes() {
                try {
                    const response = await fetch('/api/nodes');
                    nodesList = await response.json();
                    
                    const startContainer = document.getElementById('startNodes');
                    const endContainer = document.getElementById('endNodes');
                    
                    startContainer.innerHTML = '';
                    endContainer.innerHTML = '';
                    
                    nodesList.forEach(node => {
                        const startDiv = document.createElement('div');
                        startDiv.className = 'node-option';
                        startDiv.textContent = `${node.name.substring(0, 20)} (${node.id})`;
                        startDiv.onclick = () => selectStart(node.id, startDiv);
                        startContainer.appendChild(startDiv);
                        
                        const endDiv = document.createElement('div');
                        endDiv.className = 'node-option';
                        endDiv.textContent = `${node.name.substring(0, 20)} (${node.id})`;
                        endDiv.onclick = () => selectEnd(node.id, endDiv);
                        endContainer.appendChild(endDiv);
                    });
                } catch (error) {
                    console.error('노드 로드 실패:', error);
                }
            }
            
            function selectStart(nodeId, element) {
                document.querySelectorAll('#startNodes .node-option').forEach(el => el.classList.remove('selected'));
                element.classList.add('selected');
                selectedStart = nodeId;
            }
            
            function selectEnd(nodeId, element) {
                document.querySelectorAll('#endNodes .node-option').forEach(el => el.classList.remove('selected'));
                element.classList.add('selected');
                selectedEnd = nodeId;
            }
            
            async function findCustomRoute() {
                if (!selectedStart || !selectedEnd) {
                    alert('출발지와 도착지를 모두 선택해주세요.');
                    return;
                }
                
                if (selectedStart === selectedEnd) {
                    alert('출발지와 도착지가 같습니다.');
                    return;
                }
                
                try {
                    const response = await fetch('/api/find-custom-route', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({start: selectedStart, end: selectedEnd})
                    });
                    
                    const data = await response.json();
                    
                    if (data.success) {
                        let routeHtml = `
                            <h4>✅ 경로 탐색 성공!</h4>
                            <p><strong>출발:</strong> ${data.start_name}</p>
                            <p><strong>도착:</strong> ${data.end_name}</p>
                            <p><strong>경유 노드:</strong> ${data.path_length}개</p>
                            <p><strong>총 비용:</strong> ${data.cost.toFixed(2)}</p>
                            <p><strong>평균 위험도:</strong> ${(data.avg_risk * 100).toFixed(1)}%</p>
                            <h5>📍 경로 상세:</h5>
                            <div style="max-height: 200px; overflow-y: auto;">
                        `;
                        
                        data.path.forEach((node, i) => {
                            const riskColor = node.risk > 0.7 ? '#e74c3c' : 
                                            node.risk > 0.5 ? '#f39c12' : 
                                            node.risk > 0.3 ? '#f1c40f' : '#27ae60';
                            routeHtml += `
                                <div style="padding: 5px; margin: 2px 0; background: ${riskColor}20; border-left: 4px solid ${riskColor};">
                                    ${i+1}. ${node.name} (위험도: ${(node.risk * 100).toFixed(1)}%)
                                </div>
                            `;
                        });
                        
                        routeHtml += '</div>';
                        document.getElementById('routeInfo').innerHTML = routeHtml;
                    } else {
                        document.getElementById('routeInfo').innerHTML = 
                            `<h4>❌ 경로 탐색 실패</h4><p>${data.message}</p>`;
                    }
                } catch (error) {
                    document.getElementById('routeInfo').innerHTML = 
                        `<h4>⚠️ 오류 발생</h4><p>${error.message}</p>`;
                }
            }
            
            function updateStats(data) {
                document.getElementById('nodeCount').textContent = data.node_count;
                document.getElementById('edgeCount').textContent = data.edge_count;
                document.getElementById('highRiskCount').textContent = data.high_risk_count;
                document.getElementById('avgRisk').textContent = (data.avg_risk * 100).toFixed(1) + '%';
            }
            
            function updateCharts(data) {
                // 위험도 분포 차트
                const riskTrace = {
                    x: data.risk_distribution.bins,
                    y: data.risk_distribution.counts,
                    type: 'bar',
                    marker: {color: ['#27ae60', '#f1c40f', '#f39c12', '#e67e22', '#e74c3c']}
                };
                Plotly.newPlot('riskChart', [riskTrace], {
                    title: '위험도 분포',
                    xaxis: {title: '위험도 구간'},
                    yaxis: {title: '노드 수'}
                });
                
                // AI 모델 성능 차트
                const modelTrace = {
                    x: ['LSTM', 'CNN', 'Transformer', '앙상블'],
                    y: data.model_predictions,
                    type: 'bar',
                    marker: {color: ['#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0']}
                };
                Plotly.newPlot('modelChart', [modelTrace], {
                    title: 'AI 모델별 예측값',
                    xaxis: {title: '모델'},
                    yaxis: {title: '예측 위험도', range: [0, 1]}
                });
            }
            
            async function updateNetworkGraph() {
                try {
                    const response = await fetch('/api/network-graph');
                    const graphData = await response.json();
                    
                    // 노드 위치 계산 (원형 배치)
                    const nodes = graphData.nodes.map((node, i) => {
                        const angle = (i / graphData.nodes.length) * 2 * Math.PI;
                        const radius = 150;
                        return {
                            ...node,
                            x: Math.cos(angle) * radius,
                            y: Math.sin(angle) * radius
                        };
                    });
                    
                    // 간선 라인 생성
                    const edges = [];
                    graphData.edges.forEach(edge => {
                        const fromNode = nodes.find(n => n.id === edge.from);
                        const toNode = nodes.find(n => n.id === edge.to);
                        
                        if (fromNode && toNode) {
                            edges.push({
                                x: [fromNode.x, toNode.x, null],
                                y: [fromNode.y, toNode.y, null],
                                mode: 'lines',
                                line: {
                                    color: edge.color,
                                    width: edge.width
                                },
                                hoverinfo: 'skip',
                                showlegend: false
                            });
                        }
                    });
                    
                    // 노드 산점도
                    const nodeTrace = {
                        x: nodes.map(n => n.x),
                        y: nodes.map(n => n.y),
                        mode: 'markers+text',
                        marker: {
                            size: nodes.map(n => n.size),
                            color: nodes.map(n => n.color),
                            line: {width: 2, color: '#fff'}
                        },
                        text: nodes.map(n => n.id),
                        textposition: 'middle center',
                        textfont: {size: 8, color: 'white'},
                        hovertemplate: '<b>%{text}</b><br>' +
                                     '이름: %{customdata[0]}<br>' +
                                     '위험도: %{customdata[1]:.3f}<extra></extra>',
                        customdata: nodes.map(n => [n.name, n.risk]),
                        showlegend: false
                    };
                    
                    const layout = {
                        title: `네트워크 그래프 (${graphData.stats.total_nodes}개 노드, ${graphData.stats.total_edges}개 간선)`,
                        xaxis: {showgrid: false, zeroline: false, showticklabels: false},
                        yaxis: {showgrid: false, zeroline: false, showticklabels: false},
                        showlegend: false,
                        hovermode: 'closest',
                        margin: {l: 20, r: 20, t: 40, b: 20},
                        annotations: [{
                            text: `침수된 간선: ${graphData.stats.flooded_edges}개`,
                            showarrow: false,
                            xref: "paper", yref: "paper",
                            x: 0.02, y: 0.98, xanchor: 'left', yanchor: 'top',
                            bgcolor: "rgba(255,255,255,0.8)",
                            bordercolor: "#e74c3c",
                            borderwidth: 1
                        }]
                    };
                    
                    Plotly.newPlot('networkChart', [...edges, nodeTrace], layout);
                    
                } catch (error) {
                    console.error('네트워크 그래프 로드 실패:', error);
                    document.getElementById('networkChart').innerHTML = 
                        '<p style="text-align: center; color: #e74c3c;">네트워크 그래프를 로드할 수 없습니다.</p>';
                }
            }
            
            // 초기 로드
            window.onload = function() {
                updatePrediction();
                loadNodes();
                updateNetworkGraph();
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/api/update-conditions")
async def update_conditions(request: Request):
    try:
        data = await request.json()
        
        temperature = data.get("temperature", 25.0)
        rainfall = data.get("rainfall", 0.0)
        use_ai = data.get("use_ai", False)
        date_str = datetime.now().strftime("%Y-%m-%d")
        
        sys = init_system()
        
        # 다양한 위험도 분포 생성
        import random
        for i, node in enumerate(sys.graph.nodes.values()):
            # 기본 위험도 계산
            base_risk = 0.3 if node.flood_risk > 0.2 else 0.1
            weather_factor = min(rainfall / 100.0, 1.0)
            basic_risk = base_risk + weather_factor * 0.6
            
            # 위치별 차등 적용으로 다양성 확보
            location_factor = 1.0
            if "간선" in node.name:
                location_factor = 1.2  # 간선도로는 위험도 높음
            elif "교" in node.name:
                location_factor = 1.4  # 교량은 더 위험
            elif "지하" in node.name:
                location_factor = 1.6  # 지하도로는 매우 위험
            
            # 온도별 차등 적용
            temp_factor = 1.0
            if temperature > 35:
                temp_factor = 1.3
            elif temperature < 0:
                temp_factor = 1.2
            
            # 지역별 랜덤 변동 (현실적 다양성)
            random_factor = random.uniform(0.7, 1.3)
            
            # 최종 위험도 계산
            final_risk = basic_risk * location_factor * temp_factor * random_factor
            node.flood_risk = min(max(final_risk, 0.0), 1.0)
        
        # 간선 상태 업데이트
        for edge in sys.graph.edges:
            if sys.graph.nodes[edge.to_node].flood_risk > 0.7:
                edge.is_flooded = True
            else:
                edge.is_flooded = False
        
        # 통계 계산
        risks = [node.flood_risk for node in sys.graph.nodes.values()]
        high_risk_count = sum(1 for risk in risks if risk > 0.7)
        avg_risk = sum(risks) / len(risks) if risks else 0
        
        # 위험도 분포
        risk_bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        risk_counts = []
        for i in range(len(risk_bins)-1):
            count = sum(1 for risk in risks if risk_bins[i] <= risk < risk_bins[i+1])
            risk_counts.append(count)
        
        # AI 모델 예측 시뮬레이션 (다양한 값)
        model_preds = [
            0.3 + (rainfall / 200) + random.uniform(-0.1, 0.1),  # LSTM
            0.35 + (rainfall / 180) + random.uniform(-0.1, 0.1), # CNN  
            0.32 + (rainfall / 190) + random.uniform(-0.1, 0.1), # Transformer
            0.33 + (rainfall / 185) + random.uniform(-0.05, 0.05) # 앙상블
        ]
        model_preds = [min(max(pred, 0.0), 1.0) for pred in model_preds]
        
        return JSONResponse({
            "node_count": len(sys.graph.nodes),
            "edge_count": len(sys.graph.edges),
            "high_risk_count": high_risk_count,
            "avg_risk": avg_risk,
            "risk_distribution": {
                "bins": ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"],
                "counts": risk_counts
            },
            "model_predictions": model_preds,
            "conditions": {
                "temperature": temperature,
                "rainfall": rainfall,
                "date": date_str,
                "use_ai": use_ai
            }
        })
    
    except Exception as e:
        return JSONResponse({
            "error": str(e),
            "node_count": 0,
            "edge_count": 0,
            "high_risk_count": 0,
            "avg_risk": 0,
            "risk_distribution": {"bins": [], "counts": []},
            "model_predictions": [0, 0, 0, 0]
        }, status_code=500)

@app.get("/api/find-route")
async def find_route():
    sys = init_system()
    
    if len(sys.graph.nodes) >= 2:
        node_ids = list(sys.graph.nodes.keys())
        start_id, end_id = node_ids[0], node_ids[10] if len(node_ids) > 10 else node_ids[1]
        
        route = sys.find_safe_route(start_id, end_id)
        
        if route:
            path, cost = route
            return JSONResponse({
                "success": True,
                "start_name": sys.graph.nodes[start_id].name,
                "end_name": sys.graph.nodes[end_id].name,
                "path_length": len(path),
                "cost": cost,
                "path": [{"id": node_id, "name": sys.graph.nodes[node_id].name, 
                         "risk": sys.graph.nodes[node_id].flood_risk} for node_id in path]
            })
    
    return JSONResponse({"success": False, "message": "경로를 찾을 수 없습니다"})

@app.get("/api/nodes")
async def get_nodes():
    """노드 목록 조회"""
    sys = init_system()
    
    nodes_data = []
    for node in sys.graph.nodes.values():
        nodes_data.append({
            "id": node.id,
            "name": node.name if node.name else f"노드 {node.id}",
            "risk": node.flood_risk,
            "x": node.x,
            "y": node.y
        })
    
    # 위험도 순으로 정렬
    nodes_data.sort(key=lambda x: x['risk'])
    
    return JSONResponse(nodes_data)

@app.post("/api/find-custom-route")
async def find_custom_route(request: Request):
    """사용자 지정 경로 탐색"""
    try:
        data = await request.json()
        start_id = data.get("start")
        end_id = data.get("end")
        
        if not start_id or not end_id:
            return JSONResponse({
                "success": False,
                "message": "출발지와 도착지를 모두 선택해주세요."
            })
        
        sys = init_system()
        
        if start_id not in sys.graph.nodes or end_id not in sys.graph.nodes:
            return JSONResponse({
                "success": False,
                "message": "선택한 노드가 존재하지 않습니다."
            })
        
        route = sys.find_safe_route(start_id, end_id)
        
        if route:
            path, cost = route
            
            # 경로 상세 정보
            path_details = []
            total_risk = 0
            for node_id in path:
                node = sys.graph.nodes[node_id]
                path_details.append({
                    "id": node_id,
                    "name": node.name if node.name else f"노드 {node_id}",
                    "risk": node.flood_risk
                })
                total_risk += node.flood_risk
            
            avg_risk = total_risk / len(path) if path else 0
            
            return JSONResponse({
                "success": True,
                "start_name": sys.graph.nodes[start_id].name or f"노드 {start_id}",
                "end_name": sys.graph.nodes[end_id].name or f"노드 {end_id}",
                "path_length": len(path),
                "cost": cost,
                "avg_risk": avg_risk,
                "path": path_details
            })
        else:
            return JSONResponse({
                "success": False,
                "message": "안전한 경로를 찾을 수 없습니다. 모든 경로가 침수되었거나 연결되지 않았습니다."
            })
    
    except Exception as e:
        return JSONResponse({
            "success": False,
            "message": f"오류가 발생했습니다: {str(e)}"
        }, status_code=500)

@app.get("/api/network-graph")
async def get_network_graph():
    """네트워크 그래프 데이터 조회"""
    sys = init_system()
    
    # 노드 데이터 (처음 50개만)
    nodes_list = list(sys.graph.nodes.values())[:50]
    nodes_data = []
    
    for i, node in enumerate(nodes_list):
        # 위험도별 색상
        color = '#e74c3c' if node.flood_risk > 0.7 else \
                '#f39c12' if node.flood_risk > 0.5 else \
                '#f1c40f' if node.flood_risk > 0.3 else \
                '#27ae60'
        
        nodes_data.append({
            'id': node.id,
            'name': node.name[:15] if node.name else f"노드{node.id}",
            'risk': node.flood_risk,
            'color': color,
            'size': 10 + (node.flood_risk * 20)  # 위험도에 따른 크기
        })
    
    # 간선 데이터 (노드 간 연결)
    edges_data = []
    node_ids = [node.id for node in nodes_list]
    
    for edge in sys.graph.edges:
        if edge.from_node in node_ids and edge.to_node in node_ids:
            # 침수 상태에 따른 선 스타일
            line_color = '#e74c3c' if edge.is_flooded else '#34495e'
            line_width = 1 if edge.is_flooded else 3
            
            edges_data.append({
                'from': edge.from_node,
                'to': edge.to_node,
                'color': line_color,
                'width': line_width,
                'distance': edge.distance,
                'flooded': edge.is_flooded
            })
    
    return JSONResponse({
        'nodes': nodes_data,
        'edges': edges_data[:200],  # 최대 200개 간선만
        'stats': {
            'total_nodes': len(nodes_list),
            'total_edges': len(edges_data),
            'flooded_edges': sum(1 for e in edges_data if e['flooded'])
        }
    })

@app.get("/api/map")
async def get_map():
    sys = init_system()
    
    # 서울 중심 좌표
    seoul_center = [37.5665, 126.9780]
    m = folium.Map(location=seoul_center, zoom_start=11)
    
    # 위험도별 색상 매핑
    def get_color(risk):
        if risk > 0.8: return 'red'
        elif risk > 0.6: return 'orange'
        elif risk > 0.4: return 'yellow'
        elif risk > 0.2: return 'lightgreen'
        else: return 'green'
    
    # 도로 노드 표시 (좌표 정규화)
    nodes_list = list(sys.graph.nodes.values())
    if nodes_list:
        # X, Y 좌표 범위 확인
        x_coords = [node.x for node in nodes_list]
        y_coords = [node.y for node in nodes_list]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        # 서울 지역 좌표로 매핑
        for i, node in enumerate(nodes_list[:100]):  # 처음 100개
            if x_max > x_min and y_max > y_min:
                # 정규화 후 서울 좌표계로 변환
                norm_x = (node.x - x_min) / (x_max - x_min)
                norm_y = (node.y - y_min) / (y_max - y_min)
                
                lat = 37.45 + norm_y * 0.25  # 37.45 ~ 37.70
                lon = 126.85 + norm_x * 0.25  # 126.85 ~ 127.10
            else:
                lat = 37.5665 + (i % 10 - 5) * 0.01
                lon = 126.9780 + (i // 10 - 5) * 0.01
            
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                popup=f"<b>{node.name}</b><br>위험도: {node.flood_risk:.3f}<br>ID: {node.id}",
                color=get_color(node.flood_risk),
                fillColor=get_color(node.flood_risk),
                fillOpacity=0.8,
                weight=2
            ).add_to(m)
    
    # 범례 추가
    legend_html = '''
    <div style="position: fixed; 
                top: 10px; right: 10px; width: 150px; height: 90px; 
                background-color: white; border:2px solid grey; z-index:9999; 
                font-size:14px; padding: 10px">
    <p><b>침수 위험도</b></p>
    <p><i class="fa fa-circle" style="color:red"></i> 매우 높음 (80%+)</p>
    <p><i class="fa fa-circle" style="color:orange"></i> 높음 (60-80%)</p>
    <p><i class="fa fa-circle" style="color:yellow"></i> 보통 (40-60%)</p>
    <p><i class="fa fa-circle" style="color:lightgreen"></i> 낮음 (20-40%)</p>
    <p><i class="fa fa-circle" style="color:green"></i> 매우 낮음 (0-20%)</p>
    </div>
    '''
    m.get_root().html.add_child(folium.Element(legend_html))
    
    return HTMLResponse(m._repr_html_())

@app.get("/api/analytics")
async def get_analytics():
    sys = init_system()
    
    risks = [node.flood_risk for node in sys.graph.nodes.values()]
    
    # 시간대별 위험도 시뮬레이션
    hourly_risks = []
    for hour in range(24):
        hour_risk = sum(sys.flood_model.predict_with_ai(25, 30, datetime.now().strftime("%Y-%m-%d"), f"test_{hour}") 
                       for _ in range(10)) / 10
        hourly_risks.append(hour_risk)
    
    # 강수량별 위험도
    rainfall_risks = []
    for rainfall in range(0, 101, 10):
        rain_risk = sum(sys.flood_model.predict_with_ai(25, rainfall, datetime.now().strftime("%Y-%m-%d"), "test") 
                       for _ in range(10)) / 10
        rainfall_risks.append(rain_risk)
    
    return JSONResponse({
        "risk_stats": {
            "min": min(risks),
            "max": max(risks),
            "mean": sum(risks) / len(risks),
            "count": len(risks)
        },
        "hourly_analysis": {
            "hours": list(range(24)),
            "risks": hourly_risks
        },
        "rainfall_analysis": {
            "rainfall_levels": list(range(0, 101, 10)),
            "risks": rainfall_risks
        }
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)