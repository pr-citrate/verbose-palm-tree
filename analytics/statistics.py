import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, confusion_matrix
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

class StatisticalAnalyzer:
    def __init__(self):
        self.correlation_matrix = None
        self.significance_tests = {}
        self.model_comparisons = {}
        self.metrics = {}
    
    def correlation_analysis(self, X: np.ndarray, y: np.ndarray, feature_names: List[str]) -> Dict:
        """상관관계 분석 및 유의성 검정"""
        
        # 데이터프레임 생성
        df = pd.DataFrame(X, columns=feature_names)
        df['target'] = y
        
        # 상관계수 행렬
        correlation_matrix = df.corr()
        self.correlation_matrix = correlation_matrix
        
        # 각 특성과 타겟 변수 간 상관관계 분석
        correlations = {}
        for feature in feature_names:
            corr_coef, p_value = stats.pearsonr(df[feature], df['target'])
            
            # 유의성 판단
            significance = "매우 유의함" if p_value < 0.001 else \
                          "유의함" if p_value < 0.01 else \
                          "약간 유의함" if p_value < 0.05 else "유의하지 않음"
            
            correlations[feature] = {
                'correlation': corr_coef,
                'p_value': p_value,
                'significance': significance,
                'strength': self._interpret_correlation(abs(corr_coef))
            }
        
        return correlations
    
    def _interpret_correlation(self, abs_corr: float) -> str:
        """상관계수 강도 해석"""
        if abs_corr >= 0.7:
            return "강한 상관관계"
        elif abs_corr >= 0.5:
            return "중간 상관관계"
        elif abs_corr >= 0.3:
            return "약한 상관관계"
        else:
            return "상관관계 없음"
    
    def hypothesis_testing(self, group1: np.ndarray, group2: np.ndarray, 
                          test_name: str = "위험도 차이 검정") -> Dict:
        """가설 검정 (t-test, Mann-Whitney U test)"""
        
        # 정규성 검정
        _, p_normal1 = stats.shapiro(group1[:min(5000, len(group1))])
        _, p_normal2 = stats.shapiro(group2[:min(5000, len(group2))])
        
        is_normal = p_normal1 > 0.05 and p_normal2 > 0.05
        
        if is_normal:
            # 등분산성 검정
            _, p_var = stats.levene(group1, group2)
            equal_var = p_var > 0.05
            
            # t-test
            statistic, p_value = stats.ttest_ind(group1, group2, equal_var=equal_var)
            test_type = "Independent t-test"
        else:
            # Mann-Whitney U test (비모수 검정)
            statistic, p_value = stats.mannwhitneyu(group1, group2, alternative='two-sided')
            test_type = "Mann-Whitney U test"
        
        result = {
            'test_name': test_name,
            'test_type': test_type,
            'statistic': statistic,
            'p_value': p_value,
            'is_significant': p_value < 0.05,
            'effect_size': self._calculate_effect_size(group1, group2),
            'group1_stats': {'mean': np.mean(group1), 'std': np.std(group1), 'n': len(group1)},
            'group2_stats': {'mean': np.mean(group2), 'std': np.std(group2), 'n': len(group2)}
        }
        
        self.significance_tests[test_name] = result
        return result
    
    def _calculate_effect_size(self, group1: np.ndarray, group2: np.ndarray) -> float:
        """Cohen's d 효과 크기 계산"""
        pooled_std = np.sqrt(((len(group1) - 1) * np.var(group1) + 
                             (len(group2) - 1) * np.var(group2)) / 
                            (len(group1) + len(group2) - 2))
        
        if pooled_std == 0:
            return 0
        
        return abs(np.mean(group1) - np.mean(group2)) / pooled_std
    
    def model_performance_analysis(self, models_metrics: Dict) -> Dict:
        """모델 성능 비교 분석"""
        
        results = {}
        metric_names = ['mse', 'mae', 'r2', 'correlation', 'auroc', 'f1_score']
        
        for metric in metric_names:
            values = []
            model_names = []
            
            for model_name, metrics in models_metrics.items():
                if metric in metrics:
                    values.append(metrics[metric])
                    model_names.append(model_name)
            
            if len(values) > 1:
                # 최고 성능 모델
                if metric in ['mse', 'mae']:  # 낮을수록 좋음
                    best_idx = np.argmin(values)
                else:  # 높을수록 좋음
                    best_idx = np.argmax(values)
                
                results[metric] = {
                    'best_model': model_names[best_idx],
                    'best_value': values[best_idx],
                    'all_values': dict(zip(model_names, values)),
                    'variance': np.var(values),
                    'range': max(values) - min(values)
                }
        
        self.model_comparisons = results
        return results
    
    def advanced_statistical_tests(self, X: np.ndarray, y: np.ndarray, 
                                  feature_names: List[str]) -> Dict:
        """고급 통계 분석"""
        
        results = {}
        
        # 1. 다중 선형 회귀 분석
        from sklearn.linear_model import LinearRegression
        from sklearn.feature_selection import f_regression
        
        model = LinearRegression()
        model.fit(X, y)
        
        # F-statistic과 p-values
        f_stats, p_values = f_regression(X, y)
        
        results['regression_analysis'] = {
            'coefficients': dict(zip(feature_names, model.coef_)),
            'intercept': model.intercept_,
            'r_squared': model.score(X, y),
            'f_statistics': dict(zip(feature_names, f_stats)),
            'p_values': dict(zip(feature_names, p_values))
        }
        
        # 2. ANOVA 분석
        risk_groups = {
            'low': y[y <= 0.3],
            'medium': y[(y > 0.3) & (y <= 0.7)],
            'high': y[y > 0.7]
        }
        
        if all(len(group) > 0 for group in risk_groups.values()):
            f_stat, p_val = stats.f_oneway(*risk_groups.values())
            results['anova'] = {
                'f_statistic': f_stat,
                'p_value': p_val,
                'significant': p_val < 0.05,
                'group_means': {k: np.mean(v) for k, v in risk_groups.items()}
            }
        
        # 3. 카이제곱 검정 (범주형 변수)
        if len(feature_names) > 4:  # 과거이력 특성이 있다고 가정
            history_feature = X[:, 4]  # 과거이력
            high_risk = (y > 0.5).astype(int)
            
            # 교차표 생성
            contingency = pd.crosstab(history_feature, high_risk)
            chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
            
            results['chi_square'] = {
                'chi2_statistic': chi2,
                'p_value': p_val,
                'degrees_of_freedom': dof,
                'significant': p_val < 0.05,
                'contingency_table': contingency.to_dict()
            }
        
        return results
    
    def generate_report(self) -> str:
        """통계 분석 보고서 생성"""
        
        report = "📊 서울시 침수 예측 시스템 - 통계 분석 보고서\n"
        report += "=" * 60 + "\n\n"
        
        # 모델 성능 요약
        if self.model_comparisons:
            report += "🏆 모델 성능 순위:\n"
            for metric, data in self.model_comparisons.items():
                report += f"  {metric.upper()}: {data['best_model']} ({data['best_value']:.4f})\n"
            report += "\n"
        
        # 상관관계 분석 결과
        if self.metrics:
            report += "📈 모델별 성능 지표:\n"
            for model, metrics in self.metrics.items():
                report += f"  {model.upper()}:\n"
                report += f"    - R²: {metrics.get('r2', 0):.4f}\n"
                report += f"    - 상관계수: {metrics.get('correlation', 0):.4f}\n"
                report += f"    - AUROC: {metrics.get('auroc', 0):.4f}\n"
                report += f"    - F1 Score: {metrics.get('f1_score', 0):.4f}\n"
            report += "\n"
        
        # 유의성 검정 결과
        if self.significance_tests:
            report += "🔬 통계적 유의성 검정:\n"
            for test_name, result in self.significance_tests.items():
                report += f"  {test_name}:\n"
                report += f"    - 검정방법: {result['test_type']}\n"
                report += f"    - p-value: {result['p_value']:.6f}\n"
                report += f"    - 유의함: {'예' if result['is_significant'] else '아니오'}\n"
                report += f"    - 효과크기: {result['effect_size']:.4f}\n"
            report += "\n"
        
        return report
    
    def create_visualizations(self) -> Dict[str, str]:
        """시각화 생성"""
        
        plots = {}
        
        # 상관계수 히트맵
        if self.correlation_matrix is not None:
            plt.figure(figsize=(10, 8))
            sns.heatmap(self.correlation_matrix, annot=True, cmap='coolwarm', center=0)
            plt.title('특성 간 상관관계 히트맵')
            plt.tight_layout()
            plt.savefig('/tmp/correlation_heatmap.png', dpi=150, bbox_inches='tight')
            plt.close()
            plots['correlation'] = '/tmp/correlation_heatmap.png'
        
        # 모델 성능 비교
        if self.metrics:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            metrics_to_plot = ['r2', 'auroc', 'f1_score', 'correlation']
            titles = ['R² Score', 'AUROC', 'F1 Score', 'Correlation']
            
            for i, (metric, title) in enumerate(zip(metrics_to_plot, titles)):
                ax = axes[i//2, i%2]
                
                models = []
                values = []
                for model_name, model_metrics in self.metrics.items():
                    if metric in model_metrics:
                        models.append(model_name)
                        values.append(model_metrics[metric])
                
                if values:
                    bars = ax.bar(models, values, color=plt.cm.viridis(np.linspace(0, 1, len(models))))
                    ax.set_title(title)
                    ax.set_ylabel('Score')
                    plt.setp(ax.get_xticklabels(), rotation=45)
                    
                    # 값 표시
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                               f'{value:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plt.savefig('/tmp/model_performance.png', dpi=150, bbox_inches='tight')
            plt.close()
            plots['performance'] = '/tmp/model_performance.png'
        
        return plots