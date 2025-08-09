import pandas as pd
import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, precision_score, recall_score, silhouette_score
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import SpectralClustering, KMeans
import pickle
import json
import warnings
from typing import Dict, List, Tuple, Optional, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NetworkAnalysisPipeline:
    """
    A comprehensive network analysis and machine learning pipeline for deployment.
    Handles community detection, link prediction, sentiment analysis, and clustering.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the pipeline with configuration.
        
        Args:
            config: Configuration dictionary with model parameters
        """
        self.config = config or self._get_default_config()
        self.models = {}
        self.encoders = {}
        self.graph = None
        self.node_features = None
        self.edge_features = None
        self.is_fitted = False
        
    def _get_default_config(self) -> Dict:
        """Get default configuration for the pipeline."""
        return {
            'random_state': 42,
            'test_size': 0.2,
            'rf_params': {
                'n_estimators': [50, 100, 150],
                'max_depth': [None, 5, 10]
            },
            'clustering_params': {
                'n_clusters': 5,
                'affinity': 'nearest_neighbors'
            },
            'cv_folds': 3,
            'sentiment_threshold': 0.1
        }
    
    def load_data(self, df_edges: pd.DataFrame, df_nodes: pd.DataFrame) -> None:
        """
        Load and validate input data.
        
        Args:
            df_edges: DataFrame with edge information
            df_nodes: DataFrame with node information
        """
        try:
            self.df_edges = df_edges.copy()
            self.df_nodes = df_nodes.copy()
            
            # Validate required columns
            required_edge_cols = ['individual_id', 'connected_to_id']
            required_node_cols = ['individual_id']
            
            for col in required_edge_cols:
                if col not in self.df_edges.columns:
                    raise ValueError(f"Missing required edge column: {col}")
                    
            for col in required_node_cols:
                if col not in self.df_nodes.columns:
                    raise ValueError(f"Missing required node column: {col}")
            
            # Create network graph
            self.graph = nx.from_pandas_edgelist(
                self.df_edges, 
                'individual_id', 
                'connected_to_id', 
                edge_attr=True, 
                create_using=nx.Graph()
            )
            
            logger.info(f"Loaded graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def detect_communities(self) -> Dict[str, Any]:
        """
        Perform community detection using Louvain and Girvan-Newman algorithms.
        
        Returns:
            Dictionary with community detection results
        """
        try:
            results = {}
            
            # Louvain community detection
            try:
                import community as community_louvain
                
                weight_attr = 'strength_score' if 'strength_score' in self.df_edges.columns else None
                partition = community_louvain.best_partition(self.graph, weight=weight_attr)
                
                self.df_nodes['louvain_community'] = self.df_nodes['individual_id'].map(partition)
                
                # Calculate modularity
                louvain_communities = {}
                for node, comm in partition.items():
                    louvain_communities.setdefault(comm, set()).add(node)
                louvain_community_list = list(louvain_communities.values())
                
                modularity_score = nx.algorithms.community.modularity(self.graph, louvain_community_list)
                results['louvain'] = {
                    'communities': partition,
                    'modularity': modularity_score,
                    'n_communities': len(set(partition.values()))
                }
                
                logger.info(f"Louvain: {results['louvain']['n_communities']} communities, modularity: {modularity_score:.3f}")
                
            except ImportError:
                logger.warning("python-louvain not available, skipping Louvain community detection")
            
            # Girvan-Newman community detection (for smaller graphs)
            if self.graph.number_of_nodes() <= 100:  # Limit for computational efficiency
                try:
                    communities_gn = next(nx.algorithms.community.girvan_newman(self.graph))
                    gn_communities = {}
                    for cid, comm in enumerate(communities_gn):
                        for node in comm:
                            gn_communities[node] = cid
                    
                    self.df_nodes['girvan_newman_community'] = self.df_nodes['individual_id'].map(gn_communities)
                    results['girvan_newman'] = {
                        'communities': gn_communities,
                        'n_communities': len(communities_gn)
                    }
                    
                    logger.info(f"Girvan-Newman: {results['girvan_newman']['n_communities']} communities")
                    
                except Exception as e:
                    logger.warning(f"Girvan-Newman failed: {str(e)}")
            else:
                logger.info("Skipping Girvan-Newman for large graph (>100 nodes)")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in community detection: {str(e)}")
            raise
    
    def predict_links(self, top_k: int = 5) -> Dict[str, List[Tuple]]:
        """
        Predict potential new links using various heuristics.
        
        Args:
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with link predictions from different methods
        """
        try:
            predictions = {}
            
            # Jaccard Coefficient
            jaccard_preds = nx.jaccard_coefficient(self.graph)
            jaccard_links = sorted(jaccard_preds, key=lambda x: x[2], reverse=True)[:top_k]
            predictions['jaccard'] = jaccard_links
            
            # Adamic-Adar Index
            adamic_adar_preds = nx.adamic_adar_index(self.graph)
            adamic_adar_links = sorted(adamic_adar_preds, key=lambda x: x[2], reverse=True)[:top_k]
            predictions['adamic_adar'] = adamic_adar_links
            
            # Preferential Attachment
            pref_attach_preds = nx.preferential_attachment(self.graph)
            pref_attach_links = sorted(pref_attach_preds, key=lambda x: x[2], reverse=True)[:top_k]
            predictions['preferential_attachment'] = pref_attach_links
            
            logger.info(f"Generated {top_k} link predictions for each method")
            return predictions
            
        except Exception as e:
            logger.error(f"Error in link prediction: {str(e)}")
            raise
    
    def prepare_edge_features(self) -> np.ndarray:
        """
        Prepare features for edge-based machine learning tasks.
        
        Returns:
            Feature matrix for edges
        """
        try:
            edge_features = []
            
            # Ensure required centrality measures exist
            required_centralities = ['degree_centrality', 'betweenness_centrality', 'closeness_centrality']
            for centrality in required_centralities:
                if centrality not in self.df_nodes.columns:
                    logger.warning(f"Missing {centrality}, computing...")
                    if centrality == 'degree_centrality':
                        centrality_dict = nx.degree_centrality(self.graph)
                    elif centrality == 'betweenness_centrality':
                        centrality_dict = nx.betweenness_centrality(self.graph)
                    elif centrality == 'closeness_centrality':
                        centrality_dict = nx.closeness_centrality(self.graph)
                    
                    self.df_nodes[centrality] = self.df_nodes['individual_id'].map(centrality_dict)
            
            for _, row in self.df_edges.iterrows():
                u, v = row['individual_id'], row['connected_to_id']
                
                # Get node features
                u_feats = self.df_nodes[self.df_nodes['individual_id'] == u]
                v_feats = self.df_nodes[self.df_nodes['individual_id'] == v]
                
                if u_feats.empty or v_feats.empty:
                    continue
                    
                u_feats = u_feats.iloc[0]
                v_feats = v_feats.iloc[0]
                
                # Create feature vector
                feature_vec = [
                    u_feats.get('degree_centrality', 0),
                    v_feats.get('degree_centrality', 0),
                    u_feats.get('betweenness_centrality', 0),
                    v_feats.get('betweenness_centrality', 0),
                    u_feats.get('closeness_centrality', 0),
                    v_feats.get('closeness_centrality', 0),
                    u_feats.get('rolling_sentiment_3', 0),
                    v_feats.get('rolling_sentiment_3', 0),
                    abs(u_feats.get('role_seniority', 0) - v_feats.get('role_seniority', 0)),
                    row.get('strength_score', 0),
                    row.get('sentiment_score_num', 0)
                ]
                
                edge_features.append(feature_vec)
            
            self.edge_features = np.array(edge_features)
            logger.info(f"Prepared edge features with shape: {self.edge_features.shape}")
            return self.edge_features
            
        except Exception as e:
            logger.error(f"Error preparing edge features: {str(e)}")
            raise
    
    def train_relationship_strength_model(self) -> Dict[str, Any]:
        """
        Train a model to predict relationship strength.
        
        Returns:
            Training results and model performance
        """
        try:
            if self.edge_features is None:
                self.prepare_edge_features()
            
            # Prepare target variable
            if 'strength_score' not in self.df_edges.columns:
                logger.warning("No strength_score column found, using random values for demo")
                self.df_edges['strength_score'] = np.random.rand(len(self.df_edges))
            
            y = self.df_edges['strength_score'].values[:len(self.edge_features)]
            X = self.edge_features
            
            # Check target variance
            if np.var(y) == 0:
                logger.warning("Target variable is constant, cannot train model")
                return {'error': 'Constant target variable'}
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.config['test_size'], 
                random_state=self.config['random_state']
            )
            
            # Hyperparameter tuning
            rf = RandomForestRegressor(random_state=self.config['random_state'])
            grid_search = GridSearchCV(
                rf, 
                self.config['rf_params'], 
                cv=self.config['cv_folds'], 
                scoring='neg_mean_squared_error',
                n_jobs=-1
            )
            
            grid_search.fit(X_train, y_train)
            
            # Evaluate best model
            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            
            # Store model
            self.models['relationship_strength'] = best_model
            
            results = {
                'best_params': grid_search.best_params_,
                'best_cv_score': grid_search.best_score_,
                'test_mse': mse,
                'feature_importance': dict(zip(
                    [f'feature_{i}' for i in range(X.shape[1])],
                    best_model.feature_importances_
                ))
            }
            
            logger.info(f"Relationship strength model trained. Test MSE: {mse:.3f}")
            return results
            
        except Exception as e:
            logger.error(f"Error training relationship strength model: {str(e)}")
            raise
    
    def analyze_sentiment(self) -> Dict[str, Any]:
        """
        Perform sentiment analysis on text data.
        
        Returns:
            Sentiment analysis results
        """
        try:
            # Try to import VADER
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                analyzer = SentimentIntensityAnalyzer()
                
                def get_vader_sentiment(text):
                    if pd.isnull(text):
                        return 0
                    return analyzer.polarity_scores(str(text))['compound']
                
                if 'notes' in self.df_edges.columns:
                    self.df_edges['vader_sentiment'] = self.df_edges['notes'].apply(get_vader_sentiment)
                    
                    results = {
                        'mean_sentiment': self.df_edges['vader_sentiment'].mean(),
                        'sentiment_std': self.df_edges['vader_sentiment'].std(),
                        'positive_ratio': (self.df_edges['vader_sentiment'] > self.config['sentiment_threshold']).mean(),
                        'negative_ratio': (self.df_edges['vader_sentiment'] < -self.config['sentiment_threshold']).mean()
                    }
                    
                    logger.info(f"Sentiment analysis completed. Mean sentiment: {results['mean_sentiment']:.3f}")
                    return results
                else:
                    logger.warning("No 'notes' column found for sentiment analysis")
                    return {'error': 'No text data available'}
                    
            except ImportError:
                logger.warning("VADER sentiment analyzer not available")
                return {'error': 'VADER not installed'}
                
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {str(e)}")
            raise
    
    def cluster_nodes(self) -> Dict[str, Any]:
        """
        Perform clustering on node features.
        
        Returns:
            Clustering results
        """
        try:
            # Prepare clustering features
            feature_cols = ['degree_centrality', 'betweenness_centrality', 'closeness_centrality']
            if 'rolling_sentiment_3' in self.df_nodes.columns:
                feature_cols.append('rolling_sentiment_3')
            
            # Filter for available columns
            available_cols = [col for col in feature_cols if col in self.df_nodes.columns]
            
            if not available_cols:
                logger.warning("No suitable features for clustering")
                return {'error': 'No clustering features available'}
            
            X_cluster = self.df_nodes[available_cols].fillna(0)
            
            if X_cluster.shape[0] <= 1:
                logger.warning("Insufficient data for clustering")
                return {'error': 'Insufficient data'}
            
            results = {}
            
            # Spectral Clustering
            try:
                n_clusters = min(self.config['clustering_params']['n_clusters'], X_cluster.shape[0])
                if n_clusters > 1:
                    sc = SpectralClustering(
                        n_clusters=n_clusters,
                        affinity=self.config['clustering_params']['affinity'],
                        random_state=self.config['random_state']
                    )
                    
                    spectral_labels = sc.fit_predict(X_cluster)
                    self.df_nodes['spectral_cluster'] = spectral_labels
                    
                    if len(set(spectral_labels)) > 1:
                        sil_score = silhouette_score(X_cluster, spectral_labels)
                        results['spectral'] = {
                            'n_clusters': len(set(spectral_labels)),
                            'silhouette_score': sil_score
                        }
                        logger.info(f"Spectral clustering: {len(set(spectral_labels))} clusters, silhouette: {sil_score:.3f}")
                    
            except Exception as e:
                logger.warning(f"Spectral clustering failed: {str(e)}")
            
            # K-Means as fallback
            try:
                kmeans = KMeans(n_clusters=min(3, X_cluster.shape[0]), random_state=self.config['random_state'])
                kmeans_labels = kmeans.fit_predict(X_cluster)
                self.df_nodes['kmeans_cluster'] = kmeans_labels
                
                if len(set(kmeans_labels)) > 1:
                    sil_score_kmeans = silhouette_score(X_cluster, kmeans_labels)
                    results['kmeans'] = {
                        'n_clusters': len(set(kmeans_labels)),
                        'silhouette_score': sil_score_kmeans
                    }
                    logger.info(f"K-Means clustering: {len(set(kmeans_labels))} clusters, silhouette: {sil_score_kmeans:.3f}")
                    
            except Exception as e:
                logger.warning(f"K-Means clustering failed: {str(e)}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in clustering: {str(e)}")
            raise
    
    def fit(self, df_edges: pd.DataFrame, df_nodes: pd.DataFrame) -> Dict[str, Any]:
        """
        Fit the entire pipeline on the provided data.
        
        Args:
            df_edges: Edge DataFrame
            df_nodes: Node DataFrame
            
        Returns:
            Complete analysis results
        """
        try:
            logger.info("Starting network analysis pipeline...")
            
            # Load data
            self.load_data(df_edges, df_nodes)
            
            results = {}
            
            # Community detection
            results['communities'] = self.detect_communities()
            
            # Link prediction
            results['link_predictions'] = self.predict_links()
            
            # Relationship strength modeling
            results['relationship_model'] = self.train_relationship_strength_model()
            
            # Sentiment analysis
            results['sentiment'] = self.analyze_sentiment()
            
            # Clustering
            results['clustering'] = self.cluster_nodes()
            
            self.is_fitted = True
            logger.info("Pipeline fitting completed successfully")
            
            return results
            
        except Exception as e:
            logger.error(f"Error in pipeline fitting: {str(e)}")
            raise
    
    def predict_relationship_strength(self, edge_pairs: List[Tuple]) -> np.ndarray:
        """
        Predict relationship strength for new edge pairs.
        
        Args:
            edge_pairs: List of (node1, node2) tuples
            
        Returns:
            Array of predicted relationship strengths
        """
        if not self.is_fitted or 'relationship_strength' not in self.models:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Prepare features for new edge pairs
        # This would need to be implemented based on your specific feature engineering
        # For now, returning placeholder
        logger.warning("predict_relationship_strength needs feature engineering implementation")
        return np.random.rand(len(edge_pairs))
    
    def save_models(self, filepath: str) -> None:
        """
        Save trained models and encoders to disk.
        
        Args:
            filepath: Path to save the models
        """
        try:
            model_data = {
                'models': self.models,
                'encoders': self.encoders,
                'config': self.config,
                'is_fitted': self.is_fitted
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
                
            logger.info(f"Models saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving models: {str(e)}")
            raise
    
    def load_models(self, filepath: str) -> None:
        """
        Load trained models and encoders from disk.
        
        Args:
            filepath: Path to load the models from
        """
        try:
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            self.models = model_data['models']
            self.encoders = model_data['encoders']
            self.config = model_data['config']
            self.is_fitted = model_data['is_fitted']
            
            logger.info(f"Models loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    # Create sample data
    sample_edges = pd.DataFrame({
        'individual_id': [1, 2, 3, 1, 2],
        'connected_to_id': [2, 3, 4, 3, 4],
        'strength_score': [0.8, 0.6, 0.7, 0.9, 0.5],
        'notes': ['Good collaboration', 'Regular meetings', 'Project work', 'Strong partnership', 'Occasional contact']
    })
    
    sample_nodes = pd.DataFrame({
        'individual_id': [1, 2, 3, 4],
        'degree_centrality': [0.5, 0.7, 0.3, 0.6],
        'betweenness_centrality': [0.2, 0.4, 0.1, 0.3],
        'closeness_centrality': [0.6, 0.8, 0.4, 0.7],
        'rolling_sentiment_3': [0.1, 0.3, -0.1, 0.2],
        'role_seniority': [3, 5, 2, 4]
    })
    
    # Initialize and run pipeline
    pipeline = NetworkAnalysisPipeline()
    
    try:
        results = pipeline.fit(sample_edges, sample_nodes)
        print("Pipeline completed successfully!")
        print(f"Results keys: {list(results.keys())}")
        
        # Save models
        pipeline.save_models('network_analysis_models.pkl')
        
    except Exception as e:
        print(f"Pipeline failed: {str(e)}")