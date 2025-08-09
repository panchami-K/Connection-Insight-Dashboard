import pandas as pd
import numpy as np
import joblib
import logging
from typing import Tuple, Optional, Dict, Any, List
from dataclasses import dataclass
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration class for model parameters"""
    n_estimators: int = 100
    random_state: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    correlation_threshold: float = 0.8
    min_class_ratio: float = 0.2
    quantiles_to_try: List[float] = None
    
    def __post_init__(self):
        if self.quantiles_to_try is None:
            self.quantiles_to_try = [0.5, 0.25, 0.75]

class MLPipeline:
    """
    Reusable ML Pipeline for binary classification with data leakage detection
    """
    
    def __init__(self, config: ModelConfig = None):
        self.config = config or ModelConfig()
        self.model = None
        self.xgb_model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.target_feature = None
        self.threshold = None
        self.feature_importances_ = None
        self.is_fitted = False
        
    def get_balanced_target(self, df: pd.DataFrame, feature: str, 
                          quantile: float = 0.5) -> Tuple[Optional[pd.Series], Optional[float]]:
        """Create a balanced binary target from continuous feature"""
        values = df[feature].dropna()
        if values.nunique() <= 1:
            return None, None
        
        threshold = values.quantile(quantile)
        target = (df[feature] > threshold).astype(int)
        counts = target.value_counts()
        
        if len(counts) == 2 and min(counts) > self.config.min_class_ratio * len(target):
            return target, threshold
        
        # Try alternative quantiles
        for q in [0.25, 0.75]:
            threshold = values.quantile(q)
            target = (df[feature] > threshold).astype(int)
            counts = target.value_counts()
            if len(counts) == 2 and min(counts) > self.config.min_class_ratio * len(target):
                return target, threshold
        
        return None, None
    
    def detect_data_leakage(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Detect potential data leakage in features"""
        logger.info("Checking for potential data leakage...")
        
        # Calculate correlations
        correlations = []
        for col in X.columns:
            if X[col].nunique() > 1:
                corr = np.corrcoef(X[col], y)[0, 1]
                if not np.isnan(corr):
                    correlations.append((col, abs(corr)))
        
        # Sort by correlation strength
        leak_prone = sorted(correlations, key=lambda x: x[1], reverse=True)
        
        # Permutation test
        y_shuffled = y.sample(frac=1, random_state=self.config.random_state).reset_index(drop=True)
        X_train, X_test, y_train_shuf, y_test_shuf = train_test_split(
            X, y_shuffled, stratify=y_shuffled, 
            test_size=self.config.test_size, 
            random_state=self.config.random_state
        )
        
        clf_test = RandomForestClassifier(
            n_estimators=self.config.n_estimators, 
            random_state=self.config.random_state
        )
        clf_test.fit(X_train, y_train_shuf)
        y_pred_shuf = clf_test.predict(X_test)
        shuffled_accuracy = accuracy_score(y_test_shuf, y_pred_shuf)
        
        return {
            'top_correlated_features': leak_prone[:10],
            'shuffled_target_accuracy': shuffled_accuracy,
            'potential_leakage': shuffled_accuracy > 0.6  # Flag if > 60% on shuffled
        }
    
    def prepare_data(self, df: pd.DataFrame, target_candidates: List[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare data for training"""
        if target_candidates is None:
            target_candidates = ['rolling_sentiment_3', 'degree_centrality']
        
        # Find suitable target
        target = None
        for candidate in target_candidates:
            if candidate in df.columns:
                target, threshold = self.get_balanced_target(df, candidate)
                if target is not None:
                    self.target_feature = candidate
                    self.threshold = threshold
                    break
        
        if target is None:
            raise ValueError("Could not find a suitable feature for a balanced binary target.")
        
        df = df.copy()
        df['binary_target'] = target
        
        # Select feature columns
        feature_cols = [
            col for col in df.columns
            if col not in ['individual_id', 'binary_target', 'role']
            and df[col].dtype in [np.float64, np.int64, np.float32, np.int32]
        ]
        
        self.feature_columns = feature_cols
        X = df[feature_cols].fillna(0)
        y = df['binary_target']
        
        logger.info(f"Using '{self.target_feature}' > {self.threshold:.3f} as binary target.")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        logger.info(f"Positive class ratio: {y.mean():.2%}")
        
        return X, y
    
    def train(self, df: pd.DataFrame, target_candidates: List[str] = None, 
              check_leakage: bool = True) -> Dict[str, Any]:
        """Train the models"""
        logger.info("Starting model training...")
        
        # Prepare data
        X, y = self.prepare_data(df, target_candidates)
        
        # Check for data leakage
        leakage_results = {}
        if check_leakage:
            leakage_results = self.detect_data_leakage(X, y)
            
            if leakage_results['potential_leakage']:
                logger.warning("⚠️  Potential data leakage detected! Review features carefully.")
                logger.warning(f"Shuffled target accuracy: {leakage_results['shuffled_target_accuracy']:.3f}")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, stratify=y, 
            test_size=self.config.test_size, 
            random_state=self.config.random_state
        )
        
        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=self.config.n_estimators,
            random_state=self.config.random_state
        )
        self.model.fit(X_train, y_train)
        
        # Train XGBoost
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=self.config.n_estimators,
            use_label_encoder=False,
            eval_metric='logloss',
            random_state=self.config.random_state
        )
        self.xgb_model.fit(X_train, y_train)
        
        # Evaluate models
        rf_pred = self.model.predict(X_test)
        xgb_pred = self.xgb_model.predict(X_test)
        
        # Cross-validation
        cv = StratifiedKFold(n_splits=self.config.cv_folds, shuffle=True, 
                           random_state=self.config.random_state)
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=cv)
        
        # Feature importances
        self.feature_importances_ = dict(zip(
            self.feature_columns, 
            self.model.feature_importances_
        ))
        
        self.is_fitted = True
        
        # Compile results
        results = {
            'rf_accuracy': accuracy_score(y_test, rf_pred),
            'xgb_accuracy': accuracy_score(y_test, xgb_pred),
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importances': self.feature_importances_,
            'leakage_check': leakage_results,
            'test_classification_report': classification_report(y_test, rf_pred, output_dict=True)
        }
        
        logger.info(f"Random Forest Accuracy: {results['rf_accuracy']:.3f}")
        logger.info(f"XGBoost Accuracy: {results['xgb_accuracy']:.3f}")
        logger.info(f"CV Mean Accuracy: {results['cv_mean']:.3f} (±{results['cv_std']:.3f})")
        
        return results
    
    def predict(self, X: pd.DataFrame, model_type: str = 'rf') -> np.ndarray:
        """Make predictions"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Ensure same feature columns
        X_processed = X[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X_processed)
        
        if model_type == 'rf':
            return self.model.predict(X_scaled)
        elif model_type == 'xgb':
            return self.xgb_model.predict(X_scaled)
        else:
            raise ValueError("model_type must be 'rf' or 'xgb'")
    
    def predict_proba(self, X: pd.DataFrame, model_type: str = 'rf') -> np.ndarray:
        """Get prediction probabilities"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        X_processed = X[self.feature_columns].fillna(0)
        X_scaled = self.scaler.transform(X_processed)
        
        if model_type == 'rf':
            return self.model.predict_proba(X_scaled)
        elif model_type == 'xgb':
            return self.xgb_model.predict_proba(X_scaled)
        else:
            raise ValueError("model_type must be 'rf' or 'xgb'")
    
    def get_feature_importance(self, top_n: int = 10) -> Dict[str, float]:
        """Get top feature importances"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted first")
        
        sorted_features = sorted(
            self.feature_importances_.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        return dict(sorted_features[:top_n])
    
    def save_model(self, filepath: str):
        """Save the trained pipeline"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        model_data = {
            'model': self.model,
            'xgb_model': self.xgb_model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'target_feature': self.target_feature,
            'threshold': self.threshold,
            'feature_importances_': self.feature_importances_,
            'config': self.config
        }
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str):
        """Load a trained pipeline"""
        model_data = joblib.load(filepath)
        
        pipeline = cls(model_data['config'])
        pipeline.model = model_data['model']
        pipeline.xgb_model = model_data['xgb_model']
        pipeline.scaler = model_data['scaler']
        pipeline.feature_columns = model_data['feature_columns']
        pipeline.target_feature = model_data['target_feature']
        pipeline.threshold = model_data['threshold']
        pipeline.feature_importances_ = model_data['feature_importances_']
        pipeline.is_fitted = True
        
        logger.info(f"Model loaded from {filepath}")
        return pipeline

# Example usage and deployment wrapper
class ModelAPI:
    """Simple API wrapper for deployment"""
    
    def __init__(self, model_path: str = None):
        if model_path:
            self.pipeline = MLPipeline.load_model(model_path)
        else:
            self.pipeline = None
    
    def train_and_save(self, df: pd.DataFrame, model_path: str, 
                      target_candidates: List[str] = None) -> Dict[str, Any]:
        """Train model and save"""
        self.pipeline = MLPipeline()
        results = self.pipeline.train(df, target_candidates)
        self.pipeline.save_model(model_path)
        return results
    
    def predict_single(self, data_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Predict for a single sample"""
        if not self.pipeline or not self.pipeline.is_fitted:
            raise ValueError("Model not loaded or trained")
        
        # Convert dict to DataFrame
        df = pd.DataFrame([data_dict])
        
        # Get predictions
        prediction = self.pipeline.predict(df)[0]
        probabilities = self.pipeline.predict_proba(df)[0]
        
        return {
            'prediction': int(prediction),
            'probability_low': float(probabilities[0]),
            'probability_high': float(probabilities[1]),
            'confidence': float(max(probabilities))
        }
    
    def batch_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict for batch of samples"""
        if not self.pipeline or not self.pipeline.is_fitted:
            raise ValueError("Model not loaded or trained")
        
        predictions = self.pipeline.predict(df)
        probabilities = self.pipeline.predict_proba(df)
        
        result_df = df.copy()
        result_df['prediction'] = predictions
        result_df['probability_low'] = probabilities[:, 0]
        result_df['probability_high'] = probabilities[:, 1]
        result_df['confidence'] = np.max(probabilities, axis=1)
        
        return result_df

# Example deployment usage:
"""
# Training
config = ModelConfig(n_estimators=200, random_state=42)
pipeline = MLPipeline(config)
results = pipeline.train(df_nodes, check_leakage=True)
pipeline.save_model('model.joblib')

# Deployment
api = ModelAPI('model.joblib')
prediction = api.predict_single({'feature1': 0.5, 'feature2': 1.2, ...})
print(prediction)

# Batch prediction
batch_results = api.batch_predict(new_data_df)
"""