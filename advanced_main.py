from core.flood_system import WaterFloodSystem
from models.ml_models import AdvancedFloodPredictor
from analytics.statistics import StatisticalAnalyzer
from routing.optimizer import RouteOptimizer
from datetime import datetime
import numpy as np

def main():
    print("🌊 서울시 고급 AI 침수 예측 시스템")
    print("=" * 50)
    
    # 시스템 초기화
    print("\n1️⃣  시스템 초기화...")
    flood_system = WaterFloodSystem()
    
    if not flood_system.load_road_data():
        return
    if not flood_system.load_flood_history():
        return
    flood_system.load_traffic_data()
    flood_system.build_graph_connections()
    
    # AI 모델 초기화 및 학습
    print("\n2️⃣  AI 모델 앙상블 학습...")
    ai_predictor = AdvancedFloodPredictor()
    ai_predictor.train_all_models()
    
    # 통계 분석
    print("\n3️⃣  고급 통계 분석 수행...")
    analyzer = StatisticalAnalyzer()
    
    # 훈련 데이터 생성
    X, y = ai_predictor.generate_training_data(n_samples=2000)
    feature_names = ['온도', '강수량', '습도', '풍속', '과거이력', '시간']
    
    # 상관관계 분석
    correlations = analyzer.correlation_analysis(X, y, feature_names)
    print("\n📊 상관관계 분석 결과:")
    for feature, stats in correlations.items():
        print(f"  {feature}: r={stats['correlation']:.3f}, p={stats['p_value']:.4f} ({stats['significance']})")
    
    # 가설 검정
    high_risk_group = y[y > 0.5]
    low_risk_group = y[y <= 0.5]
    
    if len(high_risk_group) > 0 and len(low_risk_group) > 0:
        hypothesis_result = analyzer.hypothesis_testing(
            high_risk_group, low_risk_group, "고위험 vs 저위험 그룹 비교"
        )
        print(f"\n🔬 가설검정: {hypothesis_result['test_type']}")
        print(f"  p-value: {hypothesis_result['p_value']:.6f}")
        print(f"  유의함: {'예' if hypothesis_result['is_significant'] else '아니오'}")
        print(f"  효과크기: {hypothesis_result['effect_size']:.3f}")
    
    # 고급 통계 분석
    advanced_stats = analyzer.advanced_statistical_tests(X, y, feature_names)
    if 'regression_analysis' in advanced_stats:
        print(f"\n📈 회귀분석 R²: {advanced_stats['regression_analysis']['r_squared']:.4f}")
    
    # 모델 성능 분석
    model_performance = analyzer.model_performance_analysis(ai_predictor.metrics)
    print(f"\n🏆 최고 성능 모델:")
    for metric, data in model_performance.items():
        if metric in ['r2', 'auroc', 'f1_score']:
            print(f"  {metric.upper()}: {data['best_model']} ({data['best_value']:.4f})")
    
    # 경로 최적화 테스트
    print("\n4️⃣  경로 최적화 테스트...")
    route_optimizer = RouteOptimizer(flood_system.graph)
    
    # 테스트 조건
    date_str = datetime.now().strftime("%Y-%m-%d")
    temperature = 35.0  # 고온
    rainfall = 60.0     # 집중호우
    
    print(f"테스트 조건: {temperature}°C, {rainfall}mm")
    
    # AI로 위험도 업데이트
    flood_system.update_flood_risks(ai_predictor, temperature, rainfall, date_str, use_ai=True)
    
    # 다중 경로 탐색
    if len(flood_system.graph.nodes) >= 2:
        node_ids = list(flood_system.graph.nodes.keys())
        start_id, end_id = node_ids[0], node_ids[15] if len(node_ids) > 15 else node_ids[1]
        
        print(f"\n🛣️  다중 경로 탐색: {start_id} -> {end_id}")
        
        # Dijkstra vs A* 비교
        dijkstra_route = route_optimizer.dijkstra(start_id, end_id)
        astar_route = route_optimizer.a_star(start_id, end_id)
        
        if dijkstra_route:
            print(f"  Dijkstra: {len(dijkstra_route[0])} 노드, 비용 {dijkstra_route[1]:.2f}")
        if astar_route:
            print(f"  A*: {len(astar_route[0])} 노드, 비용 {astar_route[1]:.2f}")
        
        # 대안 경로들
        multiple_routes = route_optimizer.find_multiple_routes(start_id, end_id, k=3)
        print(f"  🔀 발견된 대안 경로: {len(multiple_routes)}개")
        
        for i, (path, cost) in enumerate(multiple_routes):
            avg_risk = np.mean([flood_system.graph.nodes[node_id].flood_risk for node_id in path])
            print(f"    경로 {i+1}: {len(path)} 노드, 비용 {cost:.2f}, 평균위험도 {avg_risk:.3f}")
    
    # 최종 시스템 통계
    print(f"\n📈 최종 시스템 현황:")
    risks = [node.flood_risk for node in flood_system.graph.nodes.values()]
    high_risk_count = sum(1 for risk in risks if risk > 0.7)
    
    print(f"  총 노드: {len(flood_system.graph.nodes)}")
    print(f"  총 간선: {len(flood_system.graph.edges)}")
    print(f"  고위험 지역: {high_risk_count}개")
    print(f"  평균 위험도: {np.mean(risks):.3f}")
    print(f"  위험도 표준편차: {np.std(risks):.3f}")
    
    # 통계 보고서 출력
    print("\n" + analyzer.generate_report())
    
    print("🎯 시스템 준비 완료! 웹 서버를 시작하려면 'uv run python web_app.py'를 실행하세요.")

if __name__ == "__main__":
    main()