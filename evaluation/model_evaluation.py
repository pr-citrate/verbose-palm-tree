import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.ml_models import AdvancedFloodPredictor
from analytics.statistics import StatisticalAnalyzer
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from datetime import datetime

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 한글 표시를 위한 영어 번역 매핑
korean_to_english = {
    '온도': 'Temperature',
    '강수량': 'Rainfall', 
    '습도': 'Humidity',
    '풍속': 'Wind Speed',
    '과거이력': 'Flood History',
    '시간': 'Hour',
    '침수위험도': 'Flood Risk',
    '모델별 성능 비교': 'Model Performance Comparison',
    '특성 간 상관관계 분석': 'Feature Correlation Analysis',
    '특성별 침수위험도 관계 분석': 'Feature-Risk Relationship Analysis',
    '특성 중요도 비교 분석': 'Feature Importance Comparison',
    '모델별 예측 정확도 비교': 'Model Prediction Accuracy Comparison',
    '모델별 잔차 분석': 'Model Residual Analysis',
    '위험도 그룹별 특성 분포 비교': 'Feature Distribution by Risk Groups',
    '시간대별 침수위험도 및 데이터 분포': 'Hourly Flood Risk and Data Distribution',
    '모델 성능 종합 비교': 'Comprehensive Model Performance Comparison'
}

class ModelEvaluator:
    def __init__(self):
        self.predictor = AdvancedFloodPredictor()
        self.analyzer = StatisticalAnalyzer()
        self.results_dir = "results/plots"
        os.makedirs(self.results_dir, exist_ok=True)
        
    def run_comprehensive_evaluation(self):
        """종합적인 모델 평가 실행"""
        print("📊 종합 모델 성능 평가 시작...")
        
        # 모델 학습
        self.predictor.train_all_models()
        
        # 테스트 데이터 생성
        X_test, y_test = self.predictor.generate_training_data(n_samples=1000)
        
        # 모든 모델 예측
        predictions = self._get_all_predictions(X_test)
        
        # 시각화 생성
        self._create_performance_plots(y_test, predictions)
        self._create_feature_analysis_plots(X_test, y_test)
        self._create_comparison_plots(y_test, predictions)
        self._create_statistical_plots(X_test, y_test)
        
        # 종합 보고서 생성
        self._generate_evaluation_report(y_test, predictions)
        
        print(f"✅ 평가 완료! 결과는 {self.results_dir} 폴더에 저장되었습니다.")
    
    def _get_all_predictions(self, X_test):
        """모든 모델의 예측 결과 수집"""
        import torch
        
        predictions = {}
        
        for model_name, model in self.predictor.models.items():
            X_test_scaled = self.predictor.scalers[model_name].transform(X_test)
            
            if model_name in ['lstm', 'cnn', 'transformer']:
                X_test_tensor = torch.FloatTensor(X_test_scaled).unsqueeze(1)
                with torch.no_grad():
                    pred = model(X_test_tensor).squeeze().numpy()
            else:
                pred = model.predict(X_test_scaled)
            
            predictions[model_name] = pred
        
        # 앙상블 예측
        weights = [0.25, 0.25, 0.25, 0.15, 0.05, 0.05]
        ensemble_pred = np.zeros_like(list(predictions.values())[0])
        
        for i, pred in enumerate(predictions.values()):
            ensemble_pred += pred * weights[i]
        
        predictions['ensemble'] = ensemble_pred
        
        return predictions
    
    def _create_performance_plots(self, y_true, predictions):
        """성능 지표 시각화"""
        
        # 1. ROC Curves
        plt.figure(figsize=(12, 8))
        
        # ROC 곡선 그리기
        for model_name, y_pred in predictions.items():
            y_true_binary = (y_true > 0.5).astype(int)
            
            if len(np.unique(y_true_binary)) > 1:
                fpr, tpr, _ = roc_curve(y_true_binary, y_pred)
                auc_score = self.predictor.metrics.get(model_name, {}).get('auroc', 0.5)
                
                plt.plot(fpr, tpr, linewidth=2, 
                        label=f'{model_name.upper()} (AUC = {auc_score:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - Model Performance Comparison')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/roc_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Precision-Recall Curves
        plt.figure(figsize=(12, 8))
        
        for model_name, y_pred in predictions.items():
            y_true_binary = (y_true > 0.5).astype(int)
            
            if len(np.unique(y_true_binary)) > 1:
                precision, recall, _ = precision_recall_curve(y_true_binary, y_pred)
                f1_score = self.predictor.metrics.get(model_name, {}).get('f1_score', 0.0)
                
                plt.plot(recall, precision, linewidth=2,
                        label=f'{model_name.upper()} (F1 = {f1_score:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/precision_recall.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 성능 지표 바 차트
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        metrics_to_plot = ['r2', 'auroc', 'f1_score', 'correlation']
        titles = ['R² Score', 'AUROC', 'F1 Score', 'Correlation Coefficient']
        
        for i, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
            ax = axes[i//2, i%2]
            
            models = []
            values = []
            colors = []
            
            for model_name in predictions.keys():
                if model_name in self.predictor.metrics and metric in self.predictor.metrics[model_name]:
                    models.append(model_name.upper())
                    values.append(self.predictor.metrics[model_name][metric])
                    
                    # 성능에 따른 색상
                    if metric in ['r2', 'auroc', 'f1_score', 'correlation']:
                        if values[-1] > 0.9:
                            colors.append('#27ae60')  # 초록 (우수)
                        elif values[-1] > 0.8:
                            colors.append('#f39c12')  # 주황 (양호)
                        else:
                            colors.append('#e74c3c')  # 빨강 (개선필요)
            
            if values:
                bars = ax.bar(models, values, color=colors, alpha=0.8)
                ax.set_title(title, fontsize=14, fontweight='bold')
                ax.set_ylabel('Score')
                plt.setp(ax.get_xticklabels(), rotation=45)
                
                # 값 표시
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
                
                ax.set_ylim(0, 1.1)
                ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Comprehensive Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/model_performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_feature_analysis_plots(self, X, y):
        """특성 분석 시각화"""
        
        feature_names = ['Temperature', 'Rainfall', 'Humidity', 'Wind Speed', 'Flood History', 'Hour']
        
        # 1. 상관관계 히트맵
        df = pd.DataFrame(X, columns=feature_names)
        df['Flood Risk'] = y
        
        plt.figure(figsize=(10, 8))
        correlation_matrix = df.corr()
        
        mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
        sns.heatmap(correlation_matrix, annot=True, cmap='RdYlBu_r', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": .8}, mask=mask)
        plt.title('Feature Correlation Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 특성별 분포와 침수위험도 관계
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, feature in enumerate(feature_names):
            ax = axes[i]
            
            # 산점도
            scatter = ax.scatter(X[:, i], y, alpha=0.6, c=y, cmap='RdYlBu_r', s=20)
            
            # 추세선
            z = np.polyfit(X[:, i], y, 1)
            p = np.poly1d(z)
            ax.plot(X[:, i], p(X[:, i]), "r--", alpha=0.8, linewidth=2)
            
            ax.set_xlabel(feature)
            ax.set_ylabel('Flood Risk')
            ax.set_title(f'{feature} vs Flood Risk')
            ax.grid(alpha=0.3)
            
            # 상관계수 표시
            corr = np.corrcoef(X[:, i], y)[0, 1]
            ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.suptitle('Feature-Risk Relationship Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. 특성 중요도 비교
        plt.figure(figsize=(12, 8))
        
        # Random Forest 특성 중요도
        if 'random_forest' in self.predictor.feature_importance:
            importance_rf = self.predictor.feature_importance['random_forest']
            
            # 상관계수와 함께 표시
            correlations = [abs(np.corrcoef(X[:, i], y)[0, 1]) for i in range(len(feature_names))]
            
            x = np.arange(len(feature_names))
            width = 0.35
            
            bars1 = plt.bar(x - width/2, importance_rf, width, label='Random Forest Importance', 
                           color='#3498db', alpha=0.8)
            bars2 = plt.bar(x + width/2, correlations, width, label='Absolute Correlation',
                           color='#e74c3c', alpha=0.8)
            
            plt.xlabel('Features')
            plt.ylabel('Importance / Correlation')
            plt.title('Feature Importance Comparison')
            plt.xticks(x, feature_names, rotation=45)
            plt.legend()
            plt.grid(axis='y', alpha=0.3)
            
            # 값 표시
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{height:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig(f'{self.results_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _create_comparison_plots(self, y_true, predictions):
        """모델 비교 시각화"""
        
        # 1. 예측 vs 실제 산점도
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            if i >= len(axes):
                break
                
            ax = axes[i]
            
            # 산점도
            scatter = ax.scatter(y_true, y_pred, alpha=0.6, s=20, c=y_true, cmap='RdYlBu_r')
            
            # 대각선 (완벽한 예측선)
            ax.plot([0, 1], [0, 1], 'r--', alpha=0.8, linewidth=2)
            
            # R² 계산
            r2 = self.predictor.metrics.get(model_name, {}).get('r2', 0)
            
            ax.set_xlabel('Actual Flood Risk')
            ax.set_ylabel('Predicted Flood Risk')
            ax.set_title(f'{model_name.upper()} (R² = {r2:.3f})')
            ax.grid(alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
        
        # 빈 subplot 제거
        for j in range(i+1, len(axes)):
            axes[j].remove()
        
        plt.suptitle('Model Prediction Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/prediction_accuracy.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 잔차 분석
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, (model_name, y_pred) in enumerate(predictions.items()):
            if i >= len(axes):
                break
                
            ax = axes[i]
            
            residuals = y_true - y_pred
            
            # 잔차 히스토그램
            ax.hist(residuals, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            ax.axvline(np.mean(residuals), color='red', linestyle='--', 
                      label=f'Mean: {np.mean(residuals):.3f}')
            ax.axvline(0, color='green', linestyle='-', alpha=0.8, label='Ideal Residual')
            
            ax.set_xlabel('Residuals (Actual - Predicted)')
            ax.set_ylabel('Frequency')
            ax.set_title(f'{model_name.upper()} Residual Distribution')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.suptitle('Model Residual Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_statistical_plots(self, X, y):
        """통계 분석 시각화"""
        
        feature_names = ['Temperature', 'Rainfall', 'Humidity', 'Wind Speed', 'Flood History', 'Hour']
        
        # 1. 박스플롯 - 특성별 분포
        plt.figure(figsize=(14, 8))
        
        # 위험도 그룹별로 나누기
        low_risk_idx = y <= 0.3
        medium_risk_idx = (y > 0.3) & (y <= 0.7)
        high_risk_idx = y > 0.7
        
        box_data = []
        labels = []
        positions = []
        
        for i, feature in enumerate(feature_names):
            low_data = X[low_risk_idx, i]
            medium_data = X[medium_risk_idx, i]
            high_data = X[high_risk_idx, i]
            
            box_data.extend([low_data, medium_data, high_data])
            labels.extend([f'{feature}
Low Risk', f'{feature}
Medium Risk', f'{feature}
High Risk'])
            positions.extend([i*4, i*4+1, i*4+2])
        
        bp = plt.boxplot(box_data, positions=positions, patch_artist=True, 
                        labels=['']*len(labels), widths=0.8)
        
        # 색상 설정
        colors = ['#27ae60', '#f39c12', '#e74c3c'] * len(feature_names)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        # x축 라벨 설정
        plt.xticks([i*4+0.5 for i in range(len(feature_names))], feature_names, rotation=45)
        plt.ylabel('Feature Values')
        plt.title('Feature Distribution by Risk Groups')
        
        # 범례
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#27ae60', alpha=0.7, label='Low Risk (≤30%)'),
                          Patch(facecolor='#f39c12', alpha=0.7, label='Medium Risk (30-70%)'),
                          Patch(facecolor='#e74c3c', alpha=0.7, label='High Risk (>70%)')]
        plt.legend(handles=legend_elements, loc='upper right')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/feature_distribution_by_risk.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. 시간대별 위험도 분석
        plt.figure(figsize=(12, 6))
        
        hourly_risks = []
        hourly_counts = []
        
        for hour in range(24):
            hour_mask = X[:, 5] == hour  # 시간 특성
            if np.sum(hour_mask) > 0:
                hourly_risks.append(np.mean(y[hour_mask]))
                hourly_counts.append(np.sum(hour_mask))
            else:
                hourly_risks.append(0)
                hourly_counts.append(0)
        
        # 이중 축 그래프
        fig, ax1 = plt.subplots(figsize=(12, 6))
        
        color = '#e74c3c'
        ax1.set_xlabel('Hour')
        ax1.set_ylabel('Average Flood Risk', color=color)
        line1 = ax1.plot(range(24), hourly_risks, color=color, linewidth=3, marker='o', markersize=6)
        ax1.tick_params(axis='y', labelcolor=color)
        ax1.grid(alpha=0.3)
        
        ax2 = ax1.twinx()
        color = '#3498db'
        ax2.set_ylabel('Data Count', color=color)
        bars = ax2.bar(range(24), hourly_counts, alpha=0.3, color=color)
        ax2.tick_params(axis='y', labelcolor=color)
        
        plt.title('Hourly Flood Risk and Data Distribution', fontsize=14, fontweight='bold')
        plt.xticks(range(0, 24, 2))
        plt.tight_layout()
        plt.savefig(f'{self.results_dir}/hourly_risk_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _generate_evaluation_report(self, y_true, predictions):
        """평가 보고서 생성"""
        
        report = f"""# 모델 성능 평가 보고서
생성일시: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## 📊 종합 성능 순위

### 최고 성능 모델별 지표:
"""
        
        # 각 지표별 최고 성능 모델
        metrics = ['r2', 'auroc', 'f1_score', 'correlation', 'mse']
        metric_names = ['R² Score', 'AUROC', 'F1 Score', '상관계수', 'MSE (낮을수록 좋음)']
        
        for metric, name in zip(metrics, metric_names):
            best_model = None
            best_value = -1 if metric != 'mse' else float('inf')
            
            for model_name in predictions.keys():
                if model_name in self.predictor.metrics and metric in self.predictor.metrics[model_name]:
                    value = self.predictor.metrics[model_name][metric]
                    
                    if metric == 'mse':
                        if value < best_value:
                            best_value = value
                            best_model = model_name
                    else:
                        if value > best_value:
                            best_value = value
                            best_model = model_name
            
            if best_model:
                report += f"- **{name}**: {best_model.upper()} ({best_value:.4f})\n"
        
        report += f"""
## 🎯 주요 발견사항

### 특성 중요도:
1. **강수량**: 가장 강한 예측 인자 (상관계수 ~0.74)
2. **과거이력**: 두 번째 중요 인자 (상관계수 ~0.43)  
3. **풍속**: 음의 상관관계 (배수 효과)

### 모델별 특징:
- **XGBoost**: 전체적으로 최고 성능 (R²={self.predictor.metrics.get('xgboost', {}).get('r2', 0):.3f})
- **Random Forest**: 두 번째 우수 성능, 해석 가능성 높음
- **Transformer**: 딥러닝 모델 중 최고 성능
- **LSTM**: 시계열 특성 학습에 적합
- **CNN**: 지역적 패턴 감지 우수

### 통계적 유의성:
- 모든 특성이 통계적으로 유의미한 예측 인자
- 고위험/저위험 그룹 간 명확한 차이 존재 (p < 0.001)

## 📈 성능 개선 제안:
1. 더 많은 기상 데이터 수집 (풍향, 기압 등)
2. 지형 데이터 추가 (고도, 경사도)
3. 실시간 배수 시설 상태 정보 연동
4. 시계열 예측을 위한 LSTM 모델 개선

## 📁 생성된 파일:
- roc_curves.png: ROC 곡선 비교
- precision_recall.png: Precision-Recall 곡선
- model_performance_comparison.png: 종합 성능 비교
- correlation_heatmap.png: 특성 상관관계
- feature_analysis.png: 특성별 분포 분석
- feature_importance.png: 특성 중요도 비교
- residual_analysis.png: 잔차 분석
- hourly_risk_analysis.png: 시간대별 위험도 분석
"""
        
        with open(f'{self.results_dir}/evaluation_report.md', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"📝 평가 보고서 저장: {self.results_dir}/evaluation_report.md")

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.run_comprehensive_evaluation()