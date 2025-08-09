import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
import joblib
import logging
from typing import Tuple, Dict, Any, Optional
import warnings

class ImbalancedDataClassifier:
    """
    A production-ready classifier for handling imbalanced datasets using SMOTE and class weighting.
    
    This class provides a complete pipeline for training, evaluating, and deploying
    machine learning models on imbalanced datasets.
    """
    
    def __init__(self, 
                 use_smote: bool = True,
                 use_class_weights: bool = True,
                 smote_params: Optional[Dict] = None,
                 classifier_params: Optional[Dict] = None,
                 test_size: float = 0.2,
                 random_state: int = 42):
        """
        Initialize the ImbalancedDataClassifier.
        
        Args:
            use_smote: Whether to apply SMOTE oversampling
            use_class_weights: Whether to use balanced class weights
            smote_params: Parameters for SMOTE (default: {'random_state': 42})
            classifier_params: Parameters for RandomForestClassifier
            test_size: Proportion of data for testing
            random_state: Random state for reproducibility
        """
        self.use_smote = use_smote
        self.use_class_weights = use_class_weights
        self.test_size = test_size
        self.random_state = random_state
        
        # Default SMOTE parameters
        self.smote_params = smote_params or {'random_state': random_state}
        
        # Default classifier parameters
        default_clf_params = {
            'n_estimators': 100,
            'random_state': random_state,
            'n_jobs': -1
        }
        self.classifier_params = {**default_clf_params, **(classifier_params or {})}
        
        # Initialize components
        self.smote = None
        self.classifier = None
        self.class_weights_dict = None
        self.is_fitted = False
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def _compute_class_weights(self, y: np.ndarray) -> Dict[Any, float]:
        """Compute balanced class weights."""
        class_weights = compute_class_weight(
            'balanced', 
            classes=np.unique(y), 
            y=y
        )
        return dict(zip(np.unique(y), class_weights))
    
    def _apply_smote(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply SMOTE oversampling."""
        self.smote = SMOTE(**self.smote_params)
        X_resampled, y_resampled = self.smote.fit_resample(X, y)
        
        self.logger.info(f"Original dataset shape: {X.shape}")
        self.logger.info(f"Resampled dataset shape: {X_resampled.shape}")
        self.logger.info(f"Original class distribution: {np.bincount(y)}")
        self.logger.info(f"Resampled class distribution: {np.bincount(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'ImbalancedDataClassifier':
        """
        Fit the classifier on the training data.
        
        Args:
            X: Feature matrix
            y: Target vector
            
        Returns:
            self: Fitted classifier instance
        """
        try:
            # Apply SMOTE if enabled
            if self.use_smote:
                X_processed, y_processed = self._apply_smote(X, y)
            else:
                X_processed, y_processed = X.copy(), y.copy()
            
            # Compute class weights if enabled
            if self.use_class_weights:
                # Use original y for class weight computation to maintain true distribution
                self.class_weights_dict = self._compute_class_weights(y)
                self.classifier_params['class_weight'] = self.class_weights_dict
                self.logger.info(f"Class weights: {self.class_weights_dict}")
            
            # Initialize and fit classifier
            self.classifier = RandomForestClassifier(**self.classifier_params)
            self.classifier.fit(X_processed, y_processed)
            
            self.is_fitted = True
            self.logger.info("Model training completed successfully")
            
            return self
            
        except Exception as e:
            self.logger.error(f"Error during model fitting: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.classifier.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        return self.classifier.predict_proba(X)
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """
        Evaluate the model performance.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        try:
            # Make predictions
            y_pred = self.predict(X_test)
            y_pred_proba = self.predict_proba(X_test)
            
            # Calculate metrics
            results = {
                'classification_report': classification_report(y_test, y_pred, output_dict=True),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'accuracy': (y_pred == y_test).mean()
            }
            
            # Add AUC for binary classification
            if len(np.unique(y_test)) == 2:
                results['roc_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
            
            self.logger.info(f"Model evaluation completed. Accuracy: {results['accuracy']:.4f}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error during model evaluation: {str(e)}")
            raise
    
    def train_test_pipeline(self, X: np.ndarray, y: np.ndarray, 
                           stratify: bool = True) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
        """
        Complete training and testing pipeline.
        
        Args:
            X: Feature matrix
            y: Target vector
            stratify: Whether to stratify the train-test split
            
        Returns:
            Tuple of (evaluation_results, X_test, y_test)
        """
        try:
            # Train-test split
            stratify_param = y if stratify else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.test_size, 
                random_state=self.random_state,
                stratify=stratify_param
            )
            
            self.logger.info(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
            
            # Fit the model
            self.fit(X_train, y_train)
            
            # Evaluate the model
            results = self.evaluate(X_test, y_test)
            
            return results, X_test, y_test
            
        except Exception as e:
            self.logger.error(f"Error in train-test pipeline: {str(e)}")
            raise
    
    def save_model(self, filepath: str) -> None:
        """Save the trained model to disk."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        try:
            model_data = {
                'classifier': self.classifier,
                'smote': self.smote,
                'class_weights_dict': self.class_weights_dict,
                'use_smote': self.use_smote,
                'use_class_weights': self.use_class_weights,
                'classifier_params': self.classifier_params,
                'smote_params': self.smote_params
            }
            
            joblib.dump(model_data, filepath)
            self.logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            self.logger.error(f"Error saving model: {str(e)}")
            raise
    
    @classmethod
    def load_model(cls, filepath: str) -> 'ImbalancedDataClassifier':
        """Load a trained model from disk."""
        try:
            model_data = joblib.load(filepath)
            
            # Create instance
            instance = cls(
                use_smote=model_data['use_smote'],
                use_class_weights=model_data['use_class_weights'],
                smote_params=model_data['smote_params'],
                classifier_params=model_data['classifier_params']
            )
            
            # Restore fitted components
            instance.classifier = model_data['classifier']
            instance.smote = model_data['smote']
            instance.class_weights_dict = model_data['class_weights_dict']
            instance.is_fitted = True
            
            instance.logger.info(f"Model loaded from {filepath}")
            
            return instance
            
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise

# Example usage and deployment functions
def train_and_deploy_model(X: np.ndarray, y: np.ndarray, 
                          model_path: str = "imbalanced_classifier.joblib") -> ImbalancedDataClassifier:
    """
    Train a model and save it for deployment.
    
    Args:
        X: Feature matrix
        y: Target vector
        model_path: Path to save the model
        
    Returns:
        Trained classifier instance
    """
    # Initialize classifier with production settings
    classifier = ImbalancedDataClassifier(
        use_smote=True,
        use_class_weights=True,
        classifier_params={
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42,
            'n_jobs': -1
        }
    )
    
    # Train and evaluate
    results, X_test, y_test = classifier.train_test_pipeline(X, y)
    
    # Print results
    print("Model Performance:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    if 'roc_auc' in results:
        print(f"ROC AUC: {results['roc_auc']:.4f}")
    
    # Save model
    classifier.save_model(model_path)
    
    return classifier

def load_and_predict(model_path: str, X_new: np.ndarray) -> np.ndarray:
    """
    Load a trained model and make predictions.
    
    Args:
        model_path: Path to the saved model
        X_new: New data for prediction
        
    Returns:
        Predictions array
    """
    # Load model
    classifier = ImbalancedDataClassifier.load_model(model_path)
    
    # Make predictions
    predictions = classifier.predict(X_new)
    probabilities = classifier.predict_proba(X_new)
    
    return predictions, probabilities

# Example usage:
"""
# Training phase
X, y = load_your_data()  # Replace with your data loading
classifier = train_and_deploy_model(X, y, "production_model.joblib")

# Deployment/Inference phase
X_new = load_new_data()  # Replace with new data
predictions, probabilities = load_and_predict("production_model.joblib", X_new)
"""