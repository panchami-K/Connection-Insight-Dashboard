import pandas as pd
import numpy as np
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import warnings
from typing import Dict, List, Optional, Tuple, Any
import logging
from datetime import datetime, timedelta

class NetworkFeatureEngineer:
    """
    Advanced feature engineering pipeline for network analysis and relationship modeling.
    
    This class provides comprehensive feature extraction including:
    - Graph centrality metrics
    - Temporal interaction patterns
    - Relationship evolution tracking
    - Role-based attributes
    - Dimensionality reduction
    """
    
    def __init__(self, 
                 pca_components: int = 2,
                 rolling_window_days: int = 90,
                 sentiment_window: int = 3,
                 standardize_features: bool = True,
                 logger: Optional[logging.Logger] = None):
        """
        Initialize the feature engineering pipeline.
        
        Args:
            pca_components: Number of PCA components for dimensionality reduction
            rolling_window_days: Days for rolling interaction count calculation
            sentiment_window: Window size for rolling sentiment calculation
            standardize_features: Whether to standardize features before PCA
            logger: Optional logger instance
        """
        self.pca_components = pca_components
        self.rolling_window_days = rolling_window_days
        self.sentiment_window = sentiment_window
        self.standardize_features = standardize_features
        
        # Initialize components
        self.pca = PCA(n_components=pca_components)
        self.scaler = StandardScaler() if standardize_features else None
        self.logger = logger or self._setup_logger()
        
        # Feature mappings
        self.sentiment_map = {'Negative': -1, 'Neutral': 0, 'Positive': 1}
        self.role_map = {
            'CEO': 3, 'Director': 2, 'Manager': 1, 
            'Consultant': 0, 'Employee': 0, 'Unknown': -1
        }
        
        # Store fitted parameters
        self.is_fitted = False
        self.feature_columns = []
        
    def _setup_logger(self) -> logging.Logger:
        """Setup default logger."""
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger
    
    def fit_transform(self, df: pd.DataFrame, graph: nx.Graph) -> pd.DataFrame:
        """
        Fit the feature engineering pipeline and transform the data.
        
        Args:
            df: DataFrame with columns: individual_id, interaction_date, interaction_type, 
                sentiment_score, role
            graph: NetworkX graph object
            
        Returns:
            DataFrame with engineered features
        """
        self.logger.info("Starting advanced feature engineering pipeline...")
        
        # Validate inputs
        self._validate_inputs(df, graph)
        
        # Create base node DataFrame
        df_nodes = pd.DataFrame({'individual_id': list(graph.nodes)})
        
        # Apply all feature engineering steps
        df_nodes = self._calculate_graph_metrics(df_nodes, graph)
        df_nodes = self._calculate_temporal_features(df_nodes, df)
        df_nodes = self._calculate_interaction_diversity(df_nodes, df)
        df_nodes = self._calculate_relationship_evolution(df_nodes, df)
        df_nodes = self._add_role_attributes(df_nodes, df)
        df_nodes = self._encode_protocol_features(df_nodes, df)
        df_nodes = self._apply_dimensionality_reduction(df_nodes)
        
        self.is_fitted = True
        self.logger.info("Feature engineering pipeline completed successfully")
        
        return df_nodes
    
    def transform(self, df: pd.DataFrame, graph: nx.Graph) -> pd.DataFrame:
        """
        Transform new data using fitted pipeline.
        
        Args:
            df: New DataFrame to transform
            graph: NetworkX graph object
            
        Returns:
            DataFrame with engineered features
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before transform. Use fit_transform() first.")
        
        self.logger.info("Transforming new data...")
        
        # Apply same transformations (without fitting)
        df_nodes = pd.DataFrame({'individual_id': list(graph.nodes)})
        df_nodes = self._calculate_graph_metrics(df_nodes, graph)
        df_nodes = self._calculate_temporal_features(df_nodes, df)
        df_nodes = self._calculate_interaction_diversity(df_nodes, df)
        df_nodes = self._calculate_relationship_evolution(df_nodes, df)
        df_nodes = self._add_role_attributes(df_nodes, df)
        df_nodes = self._encode_protocol_features(df_nodes, df)
        
        # Apply fitted PCA transformation
        X = df_nodes[self.feature_columns].fillna(0)
        if self.standardize_features:
            X = self.scaler.transform(X)
        
        X_pca = self.pca.transform(X)
        for i in range(self.pca_components):
            df_nodes[f'pca{i+1}'] = X_pca[:, i]
        
        return df_nodes
    
    def _validate_inputs(self, df: pd.DataFrame, graph: nx.Graph) -> None:
        """Validate input data."""
        required_columns = ['individual_id', 'interaction_date', 'interaction_type', 'sentiment_score', 'role']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        if not isinstance(graph, nx.Graph):
            raise TypeError("graph must be a NetworkX Graph object")
    
    def _calculate_graph_metrics(self, df_nodes: pd.DataFrame, graph: nx.Graph) -> pd.DataFrame:
        """Calculate network centrality and clustering metrics."""
        self.logger.info("Calculating network centrality and cohesion features...")
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            
            df_nodes['degree_centrality'] = df_nodes['individual_id'].map(
                nx.degree_centrality(graph))
            df_nodes['betweenness_centrality'] = df_nodes['individual_id'].map(
                nx.betweenness_centrality(graph))
            df_nodes['closeness_centrality'] = df_nodes['individual_id'].map(
                nx.closeness_centrality(graph))
            
            try:
                df_nodes['eigenvector_centrality'] = df_nodes['individual_id'].map(
                    nx.eigenvector_centrality_numpy(graph))
            except:
                self.logger.warning("Eigenvector centrality calculation failed, setting to 0")
                df_nodes['eigenvector_centrality'] = 0
            
            df_nodes['clustering'] = df_nodes['individual_id'].map(nx.clustering(graph))
        
        return df_nodes
    
    def _calculate_temporal_features(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate temporal interaction patterns."""
        self.logger.info("Calculating temporal features...")
        
        # Ensure datetime format
        df = df.copy()
        df['interaction_date'] = pd.to_datetime(df['interaction_date'], errors='coerce')
        df['year_month'] = df['interaction_date'].dt.to_period('M')
        
        # Monthly interaction frequency
        monthly_freq = df.groupby(['individual_id', 'year_month']).size().reset_index(name='monthly_interactions')
        seasonality = monthly_freq.groupby('individual_id')['monthly_interactions'].mean().reset_index()
        seasonality.rename(columns={'monthly_interactions': 'avg_monthly_interactions'}, inplace=True)
        df_nodes = df_nodes.merge(seasonality, on='individual_id', how='left')
        
        # Recency features
        current_date = pd.Timestamp.now()
        last_interaction = df.groupby('individual_id')['interaction_date'].max().reset_index()
        last_interaction['days_since_last_interaction'] = (
            current_date - last_interaction['interaction_date']).dt.days
        df_nodes = df_nodes.merge(
            last_interaction[['individual_id', 'days_since_last_interaction']], 
            on='individual_id', how='left')
        
        # Rolling interaction counts
        df_nodes = self._calculate_rolling_interactions(df_nodes, df)
        
        return df_nodes
    
    def _calculate_rolling_interactions(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate rolling interaction counts."""
        self.logger.info(f"Calculating rolling {self.rolling_window_days}-day interaction counts...")
        
        df = df.sort_values(['individual_id', 'interaction_date'])
        df['ones'] = 1
        
        def group_rolling_count(subdf):
            if len(subdf) == 0:
                return subdf
            subdf = subdf.set_index('interaction_date')
            subdf[f'rolling_{self.rolling_window_days}d_interactions'] = (
                subdf['ones'].rolling(f'{self.rolling_window_days}D', min_periods=1).sum().values)
            return subdf.reset_index()
        
        df_rolling = df.groupby('individual_id', group_keys=False).apply(group_rolling_count)
        
        # Get latest rolling count for each individual
        latest_rolling = (
            df_rolling.sort_values('interaction_date')
            .drop_duplicates('individual_id', keep='last')
            [['individual_id', f'rolling_{self.rolling_window_days}d_interactions']]
        )
        
        return df_nodes.merge(latest_rolling, on='individual_id', how='left')
    
    def _calculate_interaction_diversity(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate interaction type diversity."""
        self.logger.info("Calculating interaction diversity features...")
        
        diversity = df.groupby('individual_id')['interaction_type'].nunique().reset_index()
        diversity.rename(columns={'interaction_type': 'interaction_type_diversity'}, inplace=True)
        
        return df_nodes.merge(diversity, on='individual_id', how='left')
    
    def _calculate_relationship_evolution(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate relationship evolution metrics."""
        self.logger.info("Calculating relationship evolution features...")
        
        df = df.copy()
        df['sentiment_score_num'] = df['sentiment_score'].map(self.sentiment_map).fillna(0)
        
        # Rolling sentiment
        df_nodes = self._calculate_rolling_sentiment(df_nodes, df)
        
        # Sentiment trend
        df_nodes = self._calculate_sentiment_trend(df_nodes, df)
        
        return df_nodes
    
    def _calculate_rolling_sentiment(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate rolling sentiment scores."""
        def group_rolling_sentiment(subdf):
            if len(subdf) == 0:
                return subdf
            subdf = subdf.set_index('interaction_date')
            subdf[f'rolling_sentiment_{self.sentiment_window}'] = (
                subdf['sentiment_score_num'].rolling(
                    window=self.sentiment_window, min_periods=1).mean().values)
            return subdf.reset_index()
        
        df_rolling_sent = df.groupby('individual_id', group_keys=False).apply(group_rolling_sentiment)
        
        latest_sent = (
            df_rolling_sent.sort_values('interaction_date')
            .drop_duplicates('individual_id', keep='last')
            [['individual_id', f'rolling_sentiment_{self.sentiment_window}']]
        )
        
        return df_nodes.merge(latest_sent, on='individual_id', how='left')
    
    def _calculate_sentiment_trend(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate sentiment trend over time."""
        def sentiment_trend(subdf):
            if len(subdf) < 2:
                return pd.Series({
                    'individual_id': subdf['individual_id'].iloc[0], 
                    'sentiment_trend': 0
                })
            
            subdf = subdf.sort_values('interaction_date')
            x = (subdf['interaction_date'] - subdf['interaction_date'].min()).dt.days.values
            y = subdf['sentiment_score_num'].values
            
            if len(np.unique(x)) == 1:
                return pd.Series({
                    'individual_id': subdf['individual_id'].iloc[0], 
                    'sentiment_trend': 0
                })
            
            try:
                slope = np.polyfit(x, y, 1)[0]
            except:
                slope = 0
            
            return pd.Series({
                'individual_id': subdf['individual_id'].iloc[0], 
                'sentiment_trend': slope
            })
        
        trend_list = df.groupby('individual_id', group_keys=False).apply(sentiment_trend)
        trend_df = pd.DataFrame(list(trend_list))
        
        return df_nodes.merge(trend_df[['individual_id', 'sentiment_trend']], on='individual_id', how='left')
    
    def _add_role_attributes(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Add role-based attributes."""
        self.logger.info("Adding role-based attributes...")
        
        role_df = df[['individual_id', 'role']].drop_duplicates()
        role_df['role_seniority'] = role_df['role'].map(self.role_map).fillna(0)
        
        return df_nodes.merge(role_df[['individual_id', 'role', 'role_seniority']], 
                             on='individual_id', how='left')
    
    def _encode_protocol_features(self, df_nodes: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Encode communication protocol features."""
        self.logger.info("Encoding communication protocol features...")
        
        protocol_counts = pd.get_dummies(df[['individual_id', 'interaction_type']], 
                                       columns=['interaction_type'])
        protocol_agg = protocol_counts.groupby('individual_id').sum().reset_index()
        
        return df_nodes.merge(protocol_agg, on='individual_id', how='left')
    
    def _apply_dimensionality_reduction(self, df_nodes: pd.DataFrame) -> pd.DataFrame:
        """Apply PCA for dimensionality reduction."""
        self.logger.info("Applying PCA for dimensionality reduction...")
        
        # Define feature columns
        base_features = [
            'degree_centrality', 'betweenness_centrality', 'closeness_centrality', 
            'eigenvector_centrality', 'clustering', 'avg_monthly_interactions', 
            'days_since_last_interaction', f'rolling_{self.rolling_window_days}d_interactions',
            'interaction_type_diversity', f'rolling_sentiment_{self.sentiment_window}', 
            'sentiment_trend', 'role_seniority'
        ]
        
        protocol_features = [col for col in df_nodes.columns if col.startswith('interaction_type_')]
        self.feature_columns = base_features + protocol_features
        
        # Prepare features for PCA
        X = df_nodes[self.feature_columns].fillna(0)
        
        # Standardize if requested
        if self.standardize_features:
            X = self.scaler.fit_transform(X)
        
        # Apply PCA
        X_pca = self.pca.fit_transform(X)
        
        # Add PCA components to dataframe
        for i in range(self.pca_components):
            df_nodes[f'pca{i+1}'] = X_pca[:, i]
        
        self.logger.info(f"PCA explained variance ratio: {self.pca.explained_variance_ratio_}")
        
        return df_nodes
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from PCA components."""
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted first")
        
        feature_importance = pd.DataFrame(
            self.pca.components_.T,
            columns=[f'PC{i+1}' for i in range(self.pca_components)],
            index=self.feature_columns
        )
        
        return feature_importance
    
    def visualize_pca(self, df_nodes: pd.DataFrame, color_by: str = 'degree_centrality', 
                     figsize: Tuple[int, int] = (10, 6)) -> None:
        """Visualize PCA results."""
        if self.pca_components < 2:
            self.logger.warning("Need at least 2 PCA components for visualization")
            return
        
        plt.figure(figsize=figsize)
        scatter = plt.scatter(df_nodes['pca1'], df_nodes['pca2'], 
                            alpha=0.6, c=df_nodes[color_by], cmap='viridis')
        plt.colorbar(scatter, label=color_by)
        plt.title("PCA Projection of Network Features")
        plt.xlabel(f"PC1 ({self.pca.explained_variance_ratio_[0]:.2%} variance)")
        plt.ylabel(f"PC2 ({self.pca.explained_variance_ratio_[1]:.2%} variance)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def get_summary_statistics(self, df_nodes: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics of engineered features."""
        numeric_columns = df_nodes.select_dtypes(include=[np.number]).columns
        
        summary = {
            'total_nodes': len(df_nodes),
            'feature_count': len(self.feature_columns) if self.is_fitted else 0,
            'pca_variance_explained': self.pca.explained_variance_ratio_.tolist() if self.is_fitted else [],
            'feature_statistics': df_nodes[numeric_columns].describe().to_dict()
        }
        
        return summary


# Example usage and deployment wrapper
class NetworkFeatureEngineerAPI:
    """
    Deployment-ready API wrapper for the NetworkFeatureEngineer.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize with configuration."""
        config = config or {}
        self.feature_engineer = NetworkFeatureEngineer(**config)
        self.is_trained = False
    
    def train(self, df: pd.DataFrame, graph: nx.Graph) -> Dict[str, Any]:
        """Train the feature engineering pipeline."""
        try:
            result_df = self.feature_engineer.fit_transform(df, graph)
            self.is_trained = True
            
            return {
                'status': 'success',
                'message': 'Feature engineering pipeline trained successfully',
                'summary': self.feature_engineer.get_summary_statistics(result_df),
                'features': result_df.to_dict('records')
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': f'Training failed: {str(e)}',
                'features': []
            }
    
    def predict(self, df: pd.DataFrame, graph: nx.Graph) -> Dict[str, Any]:
        """Generate features for new data."""
        if not self.is_trained:
            return {
                'status': 'error',
                'message': 'Model not trained. Call train() first.',
                'features': []
            }
        
        try:
            result_df = self.feature_engineer.transform(df, graph)
            
            return {
                'status': 'success',
                'message': 'Features generated successfully',
                'features': result_df.to_dict('records')
            }
        except Exception as e:
            return {
                'status': 'error',
                'message': f'Feature generation failed: {str(e)}',
                'features': []
            }