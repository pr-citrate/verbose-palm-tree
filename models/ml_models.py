import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
import xgboost as xgb
from datetime import datetime
from typing import Tuple, Dict, List
import pandas as pd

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
            nn.Conv1d(input_size, 32, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=1),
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
        # x shape: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.permute(0, 2, 1)  # (batch, seq_len, features) -> (batch, features, seq_len)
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

class AdvancedFloodPredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.metrics = {}
        self.feature_importance = {}
        self._initialize_models()
    
    def _initialize_models(self):
        # 딥러닝 모델
        self.models['lstm'] = FloodLSTM()
        self.models['cnn'] = FloodCNN()
        self.models['transformer'] = FloodTransformer()
        
        # 전통적 ML 모델
        self.models['random_forest'] = RandomForestRegressor(n_estimators=100, random_state=42)
        self.models['svm'] = SVR(kernel='rbf', C=1.0, gamma='scale')
        self.models['xgboost'] = xgb.XGBRegressor(n_estimators=100, random_state=42)
        
        # 스케일러
        for model_name in self.models.keys():
            self.scalers[model_name] = StandardScaler()
    
    def generate_training_data(self, n_samples: int = 3000) -> Tuple[np.ndarray, np.ndarray]:
        data = []
        labels = []
        
        for _ in range(n_samples):
            # 특성 생성
            temp = np.random.normal(15, 12)
            rainfall = np.random.exponential(10)
            humidity = np.clip(np.random.normal(65, 20), 0, 100)
            wind = np.random.exponential(5)
            history = np.random.choice([0, 1], p=[0.65, 0.35])
            hour = np.random.randint(0, 24)
            
            features = [temp, rainfall, humidity, wind, history, hour]
            
            # 복잡한 물리 기반 위험도 계산
            risk = self._calculate_physics_risk(temp, rainfall, humidity, wind, history, hour)
            
            data.append(features)
            labels.append(risk)
        
        return np.array(data), np.array(labels)
    
    def _calculate_physics_risk(self, temp, rainfall, humidity, wind, history, hour):
        risk = 0.05
        
        # 강수량 (지수적 증가)
        if rainfall > 5:
            risk += min((rainfall / 25) ** 1.8, 0.8)
        
        # 온도 효과
        if temp < -10:
            risk += 0.4  # 극한 결빙
        elif temp < 0:
            risk += 0.2
        elif temp > 38:
            risk += 0.15  # 극한 더위로 인한 인프라 스트레스
        
        # 습도-강수량 상호작용
        humidity_factor = (humidity / 100) * (rainfall / 50)
        risk += min(humidity_factor, 0.3)
        
        # 풍속 (배수 도움)
        risk -= min(wind / 30, 0.15)
        
        # 과거 이력
        if history:
            risk += 0.4
        
        # 시간대 (배수 시스템 효율)
        if 3 <= hour <= 7:
            risk += 0.2  # 새벽 배수 효율 저하
        elif hour in [8, 9, 18, 19]:
            risk += 0.15  # 출퇴근 시간
        
        return min(max(risk, 0.0), 1.0)
    
    def train_all_models(self):
        print("🤖 고급 ML 모델 앙상블 학습 시작...")
        
        X, y = self.generate_training_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 각 모델별 학습 및 평가
        for model_name, model in self.models.items():
            print(f"\n📊 {model_name.upper()} 모델 학습...")
            
            if model_name in ['lstm', 'cnn', 'transformer']:
                self._train_deep_model(model_name, model, X_train, y_train, X_test, y_test)
            else:
                self._train_traditional_model(model_name, model, X_train, y_train, X_test, y_test)
        
        self._evaluate_ensemble(X_test, y_test)
        self._analyze_feature_importance(X, y)
        
        print("✅ 모든 모델 학습 완료!")
    
    def _train_deep_model(self, name: str, model: nn.Module, X_train, y_train, X_test, y_test):
        import torch.optim as optim
        
        # 데이터 전처리
        X_train_scaled = self.scalers[name].fit_transform(X_train)
        X_test_scaled = self.scalers[name].transform(X_test)
        
        X_train_tensor = torch.FloatTensor(X_train_scaled).unsqueeze(1)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_test_tensor = torch.FloatTensor(X_test_scaled).unsqueeze(1)
        
        model.train()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        
        for epoch in range(50):
            optimizer.zero_grad()
            outputs = model(X_train_tensor)
            loss = criterion(outputs, y_train_tensor)
            loss.backward()
            optimizer.step()
            
            if epoch % 15 == 0:
                print(f"  Epoch {epoch}, Loss: {loss.item():.4f}")
        
        # 평가
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_tensor)
            test_predictions = test_outputs.squeeze().numpy()
        
        self._calculate_metrics(name, y_test, test_predictions)
    
    def _train_traditional_model(self, name: str, model, X_train, y_train, X_test, y_test):
        # 데이터 전처리
        X_train_scaled = self.scalers[name].fit_transform(X_train)
        X_test_scaled = self.scalers[name].transform(X_test)
        
        # 모델 학습
        model.fit(X_train_scaled, y_train)
        
        # 예측
        test_predictions = model.predict(X_test_scaled)
        
        # 특성 중요도 (가능한 경우)
        if hasattr(model, 'feature_importances_'):
            self.feature_importance[name] = model.feature_importances_
        
        self._calculate_metrics(name, y_test, test_predictions)
    
    def _calculate_metrics(self, model_name: str, y_true, y_pred):
        from scipy.stats import pearsonr
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        
        # 기본 회귀 메트릭
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        
        # 상관계수
        correlation, p_value = pearsonr(y_true, y_pred)
        
        # 분류 문제로 변환하여 AUROC, F1 계산
        y_true_binary = (y_true > 0.5).astype(int)
        y_pred_binary = (y_pred > 0.5).astype(int)
        
        try:
            auroc = roc_auc_score(y_true_binary, y_pred)
            f1 = f1_score(y_true_binary, y_pred_binary)
        except:
            auroc = 0.5
            f1 = 0.0
        
        self.metrics[model_name] = {
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'correlation': correlation,
            'p_value': p_value,
            'auroc': auroc,
            'f1_score': f1
        }
        
        print(f"  📈 {model_name} 성능:")
        print(f"    MSE: {mse:.4f}, R²: {r2:.4f}")
        print(f"    상관계수: {correlation:.4f} (p={p_value:.4f})")
        print(f"    AUROC: {auroc:.4f}, F1: {f1:.4f}")
    
    def _evaluate_ensemble(self, X_test, y_test):
        print(f"\n🎯 앙상블 모델 평가...")
        
        ensemble_preds = []
        weights = [0.25, 0.25, 0.25, 0.15, 0.05, 0.05]  # 각 모델별 가중치
        
        for i, (name, model) in enumerate(self.models.items()):
            X_test_scaled = self.scalers[name].transform(X_test)
            
            if name in ['lstm', 'cnn', 'transformer']:
                X_test_tensor = torch.FloatTensor(X_test_scaled).unsqueeze(1)
                with torch.no_grad():
                    pred = model(X_test_tensor).squeeze().numpy()
            else:
                pred = model.predict(X_test_scaled)
            
            ensemble_preds.append(pred * weights[i])
        
        final_ensemble = np.sum(ensemble_preds, axis=0)
        self._calculate_metrics('ensemble', y_test, final_ensemble)
    
    def _analyze_feature_importance(self, X, y):
        from scipy.stats import pearsonr
        
        feature_names = ['온도', '강수량', '습도', '풍속', '과거이력', '시간']
        
        print(f"\n📊 특성 중요도 분석:")
        
        # 상관계수 분석
        correlations = []
        for i, feature_name in enumerate(feature_names):
            corr, p_val = pearsonr(X[:, i], y)
            correlations.append((feature_name, corr, p_val))
            print(f"  {feature_name}: 상관계수={corr:.3f}, p-value={p_val:.4f}")
        
        # Random Forest 특성 중요도
        if 'random_forest' in self.feature_importance:
            print(f"\n🌳 Random Forest 특성 중요도:")
            for i, importance in enumerate(self.feature_importance['random_forest']):
                print(f"  {feature_names[i]}: {importance:.3f}")
    
    def predict_ensemble(self, temperature: float, rainfall: float, date_str: str, location: str) -> Dict:
        try:
            hour = datetime.now().hour
            humidity = 70.0 + np.random.normal(0, 5)
            wind = 5.0 + np.random.normal(0, 2)
            history = 1.0 if any(keyword in location for keyword in ["침수", "교", "간선", "대로"]) else 0.0
            
            features = np.array([[temperature, rainfall, humidity, wind, history, hour]])
            
            predictions = {}
            weights = [0.25, 0.25, 0.25, 0.15, 0.05, 0.05]
            weighted_sum = 0
            
            for i, (name, model) in enumerate(self.models.items()):
                features_scaled = self.scalers[name].transform(features)
                
                if name in ['lstm', 'cnn', 'transformer']:
                    features_tensor = torch.FloatTensor(features_scaled).unsqueeze(1)
                    with torch.no_grad():
                        pred = model(features_tensor).item()
                else:
                    pred = model.predict(features_scaled)[0]
                
                predictions[name] = pred
                weighted_sum += pred * weights[i]
            
            predictions['ensemble'] = weighted_sum
            
            return {
                'predictions': predictions,
                'ensemble_risk': min(max(weighted_sum, 0.0), 1.0),
                'feature_values': {
                    'temperature': temperature,
                    'rainfall': rainfall,
                    'humidity': humidity,
                    'wind': wind,
                    'history': history,
                    'hour': hour
                }
            }
            
        except Exception as e:
            print(f"앙상블 예측 오류: {e}")
            return {
                'predictions': {'ensemble': 0.5},
                'ensemble_risk': 0.5,
                'error': str(e)
            }
    
    def get_model_performance(self) -> Dict:
        return {
            'metrics': self.metrics,
            'feature_importance': self.feature_importance,
            'model_count': len(self.models)
        }