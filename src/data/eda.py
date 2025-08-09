import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from networkx.algorithms.community import greedy_modularity_communities

class SocialNetworkAnalyzer:
    """
    A comprehensive social network analysis tool for relationship data.
    
    Expected DataFrame columns:
    - individual_id: Unique identifier for person 1
    - connected_to_id: Unique identifier for person 2
    - relationship_type: Type of relationship (optional)
    - strength_score: Numeric strength of relationship (optional)
    - relationship_duration_years: Duration in years (optional)
    - sentiment_score: Sentiment as string or numeric (optional)
    - individual_name: Name for visualization (optional)
    """
    
    def __init__(self, df, sentiment_mapping=None):
        """
        Initialize the analyzer with a DataFrame.
        
        Args:
            df (pd.DataFrame): DataFrame with relationship data
            sentiment_mapping (dict): Custom sentiment to numeric mapping
        """
        self.df = df.copy()
        self.G = None
        self.centrality_measures = {}
        self.communities = None
        self.anomalies = None
        
        # Default sentiment mapping
        self.sentiment_mapping = sentiment_mapping or {
            'Negative': -1, 'negative': -1,
            'Neutral': 0, 'neutral': 0,
            'Positive': 1, 'positive': 1
        }
        
        self._validate_dataframe()
        self._build_graph()
    
    def _validate_dataframe(self):
        """Validate required columns exist."""
        required_cols = ['individual_id', 'connected_to_id']
        missing_cols = [col for col in required_cols if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
    
    def _build_graph(self):
        """Build NetworkX graph from DataFrame."""
        self.G = nx.Graph()
        
        for _, row in self.df.iterrows():
            # Base edge attributes
            edge_attrs = {'interaction_count': 1}
            
            # Add optional attributes if they exist
            optional_attrs = {
                'relation': 'relationship_type',
                'strength': 'strength_score',
                'duration': 'relationship_duration_years',
                'sentiment': 'sentiment_score'
            }
            
            for attr_name, col_name in optional_attrs.items():
                if col_name in self.df.columns:
                    edge_attrs[attr_name] = row[col_name]
            
            self.G.add_edge(row['individual_id'], row['connected_to_id'], **edge_attrs)
    
    def calculate_centrality_measures(self):
        """Calculate various centrality measures."""
        self.centrality_measures = {
            'degree': nx.degree_centrality(self.G),
            'betweenness': nx.betweenness_centrality(self.G),
            'closeness': nx.closeness_centrality(self.G)
        }
        return self.centrality_measures
    
    def detect_communities(self):
        """Detect communities using greedy modularity optimization."""
        self.communities = list(greedy_modularity_communities(self.G))
        return self.communities
    
    def detect_anomalies(self, percentile=99):
        """
        Detect unusually frequent interactions.
        
        Args:
            percentile (int): Percentile threshold for anomaly detection (default: 99)
        """
        interaction_counts = self.df.groupby(['individual_id', 'connected_to_id']).size().reset_index(name='interaction_count')
        threshold = np.percentile(interaction_counts['interaction_count'], percentile)
        self.anomalies = interaction_counts[interaction_counts['interaction_count'] > threshold]
        return self.anomalies
    
    def analyze_sentiment_correlation(self):
        """Analyze correlation between interaction frequency and sentiment."""
        if 'sentiment_score' not in self.df.columns:
            print("No sentiment_score column found")
            return None
        
        # Convert sentiment to numeric if needed
        if self.df['sentiment_score'].dtype == 'object':
            self.df['sentiment_score_num'] = self.df['sentiment_score'].map(self.sentiment_mapping).fillna(0)
        else:
            self.df['sentiment_score_num'] = self.df['sentiment_score']
        
        # Aggregate by connection pair
        agg = self.df.groupby(['individual_id', 'connected_to_id']).agg({
            'sentiment_score_num': 'mean',
            'individual_id': 'count'  # Count interactions
        }).rename(columns={'individual_id': 'interaction_count'}).reset_index()
        
        correlation = agg['interaction_count'].corr(agg['sentiment_score_num'])
        return correlation
    
    def get_top_nodes(self, centrality_type='degree', n=5):
        """
        Get top N nodes by centrality measure.
        
        Args:
            centrality_type (str): 'degree', 'betweenness', or 'closeness'
            n (int): Number of top nodes to return
        """
        if not self.centrality_measures:
            self.calculate_centrality_measures()
        
        centrality = self.centrality_measures[centrality_type]
        return sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:n]
    
    def print_summary(self):
        """Print comprehensive analysis summary."""
        if not self.centrality_measures:
            self.calculate_centrality_measures()
        if not self.communities:
            self.detect_communities()
        if self.anomalies is None:
            self.detect_anomalies()
        
        print("=== SOCIAL NETWORK ANALYSIS SUMMARY ===")
        print(f"Network size: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")
        print(f"Average degree: {sum(dict(self.G.degree()).values()) / self.G.number_of_nodes():.2f}")
        
        print("\nTop 5 by Degree Centrality:")
        for node, score in self.get_top_nodes('degree', 5):
            print(f"  {node}: {score:.3f}")
        
        print("\nTop 5 by Betweenness Centrality:")
        for node, score in self.get_top_nodes('betweenness', 5):
            print(f"  {node}: {score:.3f}")
        
        print("\nTop 5 by Closeness Centrality:")
        for node, score in self.get_top_nodes('closeness', 5):
            print(f"  {node}: {score:.3f}")
        
        print(f"\nCommunity Detection:")
        print(f"  Number of communities: {len(self.communities)}")
        community_sizes = [len(c) for c in sorted(self.communities, key=len, reverse=True)[:5]]
        print(f"  Top 5 community sizes: {community_sizes}")
        
        print(f"\nAnomalies:")
        print(f"  High-frequency connections (top 1%): {len(self.anomalies)}")
        if len(self.anomalies) > 0:
            print("  Top anomalous connections:")
            for _, row in self.anomalies.head(3).iterrows():
                print(f"    {row['individual_id']} ↔ {row['connected_to_id']}: {row['interaction_count']} interactions")
        
        correlation = self.analyze_sentiment_correlation()
        if correlation is not None:
            print(f"\nSentiment Analysis:")
            print(f"  Correlation (frequency ↔ sentiment): {correlation:.3f}")
    
    def visualize_network(self, figsize=(14, 14), top_n_labels=5, layout='spring'):
        """
        Create an enhanced network visualization.
        
        Args:
            figsize (tuple): Figure size
            top_n_labels (int): Number of top nodes to label
            layout (str): Layout algorithm ('spring', 'circular', 'random')
        """
        if not self.centrality_measures:
            self.calculate_centrality_measures()
        
        # Get layout
        if layout == 'spring':
            pos = nx.spring_layout(self.G, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(self.G)
        else:
            pos = nx.random_layout(self.G, seed=42)
        
        # Prepare node attributes
        degree_centrality = self.centrality_measures['degree']
        betweenness_centrality = self.centrality_measures['betweenness']
        
        node_sizes = [5000 * degree_centrality[n] for n in self.G.nodes()]
        node_colors = [betweenness_centrality[n] for n in self.G.nodes()]
        
        # Get top nodes for labeling
        top_nodes = self.get_top_nodes('degree', top_n_labels)
        top_node_ids = [n for n, _ in top_nodes]
        
        # Create visualization
        fig, ax = plt.subplots(figsize=figsize)
        
        # Draw nodes
        nodes = nx.draw_networkx_nodes(
            self.G, pos,
            node_size=node_sizes,
            node_color=node_colors,
            cmap=plt.cm.viridis,
            alpha=0.85,
            ax=ax
        )
        
        # Draw edges
        nx.draw_networkx_edges(self.G, pos, edge_color='lightgray', alpha=0.4, ax=ax)
        
        # Draw labels for top nodes
        labels = {}
        for n in top_node_ids:
            if 'individual_name' in self.df.columns:
                name = self.df.loc[self.df['individual_id'] == n, 'individual_name'].values
                labels[n] = name[0] if len(name) > 0 else str(n)
            else:
                labels[n] = str(n)
        
        nx.draw_networkx_labels(self.G, pos, labels, font_size=14, 
                               font_color='black', font_weight='bold', ax=ax)
        
        # Add colorbar
        if node_colors:
            sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, 
                                     norm=plt.Normalize(vmin=min(node_colors), vmax=max(node_colors)))
            sm._A = []
            cbar = plt.colorbar(sm, ax=ax, shrink=0.7)
            cbar.set_label('Betweenness Centrality (Node Color)', fontsize=14)
        
        # Add legend for node size
        max_degree = max(degree_centrality.values())
        for degree_pct in [0.2, 0.5, 1.0]:
            size = 5000 * degree_pct
            ax.scatter([], [], s=size, c='gray', alpha=0.5,
                      label=f'Degree: {degree_pct*max_degree:.2f}')
        ax.legend(scatterpoints=1, frameon=True, labelspacing=1, 
                 loc='lower left', fontsize=12, title="Node Degree (Size)")
        
        # Title and formatting
        ax.set_title(
            f"Social Network Graph ({self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges)\n"
            f"Node size = Degree Centrality, Node color = Betweenness Centrality\n"
            f"Top {top_n_labels} most connected individuals are labeled",
            fontsize=16, pad=30
        )
        ax.axis('off')
        plt.tight_layout()
        plt.show()
    
    def export_results(self, filename_prefix='network_analysis'):
        """Export analysis results to files."""
        # Export centrality measures
        if self.centrality_measures:
            centrality_df = pd.DataFrame(self.centrality_measures)
            centrality_df.to_csv(f'{filename_prefix}_centrality.csv')
        
        # Export communities
        if self.communities:
            community_data = []
            for i, community in enumerate(self.communities):
                for node in community:
                    community_data.append({'node': node, 'community': i})
            pd.DataFrame(community_data).to_csv(f'{filename_prefix}_communities.csv', index=False)
        
        # Export anomalies
        if self.anomalies is not None:
            self.anomalies.to_csv(f'{filename_prefix}_anomalies.csv', index=False)
        
        print(f"Results exported with prefix: {filename_prefix}")

# Example usage:
"""
# Load your data
df = pd.read_csv('your_network_data.csv')

# Create analyzer
analyzer = SocialNetworkAnalyzer(df)

# Run complete analysis
analyzer.print_summary()

# Create visualization
analyzer.visualize_network()

# Export results
analyzer.export_results('my_network_analysis')

# Access specific results
top_influencers = analyzer.get_top_nodes('betweenness', 10)
communities = analyzer.detect_communities()
anomalies = analyzer.detect_anomalies(percentile=95)
"""