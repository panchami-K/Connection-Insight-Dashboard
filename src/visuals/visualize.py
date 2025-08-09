"""
Social Network Visualization Module

A reusable module for creating interactive social network graphs with community detection
using NetworkX and Plotly.

Author: Generated for deployment
Dependencies: networkx, plotly, pandas
"""

import networkx as nx
import plotly.graph_objects as go
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SocialNetworkVisualizer:
    """
    A class for creating interactive social network visualizations with community detection.
    """
    
    DEFAULT_COLORS = [
        '#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A', 
        '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52'
    ]
    
    def __init__(self, 
                 graph: nx.Graph = None,
                 node_data: pd.DataFrame = None,
                 community_column: str = 'louvain_community',
                 node_id_column: str = 'individual_id',
                 colors: List[str] = None):
        """
        Initialize the Social Network Visualizer.
        
        Args:
            graph: NetworkX graph object
            node_data: DataFrame containing node attributes
            community_column: Column name for community assignments
            node_id_column: Column name for node IDs
            colors: List of colors for communities
        """
        self.graph = graph
        self.node_data = node_data
        self.community_column = community_column
        self.node_id_column = node_id_column
        self.colors = colors or self.DEFAULT_COLORS
        self.pos = None
        self.community_color_map = {}
        self.id_to_comm = {}
        
    def load_data(self, 
                  graph: nx.Graph, 
                  node_data: pd.DataFrame) -> None:
        """
        Load graph and node data.
        
        Args:
            graph: NetworkX graph object
            node_data: DataFrame containing node attributes
        """
        self.graph = graph
        self.node_data = node_data
        logger.info(f"Loaded graph with {len(graph.nodes())} nodes and {len(graph.edges())} edges")
        
    def prepare_data(self) -> None:
        """
        Prepare data for visualization by creating community mappings and color assignments.
        """
        if self.graph is None or self.node_data is None:
            raise ValueError("Graph and node data must be loaded first")
            
        # Remove duplicates and create community mapping
        df_nodes_unique = self.node_data.drop_duplicates(
            subset=self.node_id_column, keep='first'
        ).copy()
        
        self.id_to_comm = df_nodes_unique.set_index(
            self.node_id_column
        )[self.community_column].to_dict()
        
        # Create color mapping for communities
        community_labels = sorted(df_nodes_unique[self.community_column].unique())
        self.community_color_map = {
            comm: self.colors[i % len(self.colors)] 
            for i, comm in enumerate(community_labels)
        }
        
        logger.info(f"Prepared data for {len(community_labels)} communities")
        
    def calculate_layout(self, layout_algorithm: str = 'spring', **kwargs) -> Dict:
        """
        Calculate node positions using specified layout algorithm.
        
        Args:
            layout_algorithm: Layout algorithm ('spring', 'circular', 'kamada_kawai', etc.)
            **kwargs: Additional arguments for layout algorithm
            
        Returns:
            Dictionary of node positions
        """
        if self.graph is None:
            raise ValueError("Graph must be loaded first")
            
        layout_functions = {
            'spring': nx.spring_layout,
            'circular': nx.circular_layout,
            'kamada_kawai': nx.kamada_kawai_layout,
            'random': nx.random_layout,
            'shell': nx.shell_layout
        }
        
        if layout_algorithm not in layout_functions:
            raise ValueError(f"Unknown layout algorithm: {layout_algorithm}")
            
        self.pos = layout_functions[layout_algorithm](self.graph, **kwargs)
        return self.pos
        
    def create_edge_trace(self) -> go.Scatter:
        """
        Create edge trace for Plotly visualization.
        
        Returns:
            Plotly Scatter trace for edges
        """
        if self.pos is None:
            raise ValueError("Layout must be calculated first")
            
        edge_x, edge_y = [], []
        for edge in self.graph.edges():
            x0, y0 = self.pos[edge[0]]
            x1, y1 = self.pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            
        return go.Scatter(
            x=edge_x, y=edge_y,
            line=dict(width=0.5, color='#888'),
            hoverinfo='none',
            mode='lines',
            name='Edges',
            showlegend=False
        )
        
    def create_node_trace(self, 
                         size_metric: str = 'degree_centrality',
                         size_multiplier: float = 5000) -> go.Scatter:
        """
        Create node trace for Plotly visualization.
        
        Args:
            size_metric: Metric to use for node sizing
            size_multiplier: Multiplier for node sizes
            
        Returns:
            Plotly Scatter trace for nodes
        """
        if self.pos is None or not self.id_to_comm:
            raise ValueError("Layout and community data must be prepared first")
            
        # Calculate centrality measures
        centrality_measures = {
            'degree_centrality': nx.degree_centrality(self.graph),
            'betweenness_centrality': nx.betweenness_centrality(self.graph),
            'closeness_centrality': nx.closeness_centrality(self.graph),
            'eigenvector_centrality': nx.eigenvector_centrality(self.graph, max_iter=1000)
        }
        
        if size_metric not in centrality_measures:
            raise ValueError(f"Unknown size metric: {size_metric}")
            
        centrality = centrality_measures[size_metric]
        
        # Prepare node attributes
        node_x = [self.pos[n][0] for n in self.graph.nodes()]
        node_y = [self.pos[n][1] for n in self.graph.nodes()]
        node_colors = [self.community_color_map[self.id_to_comm[n]] for n in self.graph.nodes()]
        node_sizes = [size_multiplier * centrality[n] for n in self.graph.nodes()]
        node_text = [f"ID: {n}<br>Community: {self.id_to_comm[n]}<br>{size_metric.title()}: {centrality[n]:.3f}" 
                    for n in self.graph.nodes()]
        
        return go.Scatter(
            x=node_x, y=node_y,
            mode='markers',
            marker=dict(
                size=node_sizes,
                color=node_colors,
                showscale=False,
                line=dict(color='black', width=0.5)
            ),
            text=node_text,
            hoverinfo='text',
            name='Nodes',
            showlegend=False
        )
        
    def create_legend_traces(self) -> List[go.Scatter]:
        """
        Create legend traces for communities.
        
        Returns:
            List of Plotly Scatter traces for legend
        """
        legend_traces = []
        for comm, color in self.community_color_map.items():
            legend_traces.append(
                go.Scatter(
                    x=[None], y=[None],
                    mode='markers',
                    marker=dict(size=12, color=color, line=dict(color='black', width=0.5)),
                    name=f"Community {comm}",
                    showlegend=True,
                    legendgroup=f"community_{comm}"
                )
            )
        return legend_traces
        
    def create_visualization(self,
                           title: str = "Social Network Graph",
                           layout_algorithm: str = 'spring',
                           size_metric: str = 'degree_centrality',
                           size_multiplier: float = 5000,
                           width: int = 1000,
                           height: int = 800,
                           **layout_kwargs) -> go.Figure:
        """
        Create complete interactive visualization.
        
        Args:
            title: Graph title
            layout_algorithm: Layout algorithm to use
            size_metric: Metric for node sizing
            size_multiplier: Multiplier for node sizes
            width: Figure width
            height: Figure height
            **layout_kwargs: Additional layout algorithm parameters
            
        Returns:
            Plotly Figure object
        """
        # Prepare all data
        self.prepare_data()
        self.calculate_layout(layout_algorithm, **layout_kwargs)
        
        # Create traces
        edge_trace = self.create_edge_trace()
        node_trace = self.create_node_trace(size_metric, size_multiplier)
        legend_traces = self.create_legend_traces()
        
        # Create figure
        fig = go.Figure(data=[edge_trace, node_trace] + legend_traces)
        
        fig.update_layout(
            title={
                'text': title,
                'y': 0.95,
                'x': 0.5,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            showlegend=True,
            legend=dict(
                title="Communities",
                x=1.02,
                y=0.5,
                tracegroupgap=0
            ),
            margin=dict(l=40, r=200, t=100, b=80),
            width=width,
            height=height,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
        )
        
        return fig
        
    def save_visualization(self, 
                          fig: go.Figure, 
                          filename: str, 
                          format: str = 'html') -> None:
        """
        Save visualization to file.
        
        Args:
            fig: Plotly Figure object
            filename: Output filename
            format: Output format ('html', 'png', 'jpg', 'svg', 'pdf')
        """
        if format == 'html':
            fig.write_html(filename)
        else:
            fig.write_image(filename)
        logger.info(f"Visualization saved as {filename}")


def quick_visualize(graph: nx.Graph, 
                   node_data: pd.DataFrame,
                   community_column: str = 'louvain_community',
                   node_id_column: str = 'individual_id',
                   title: str = "Social Network Graph") -> go.Figure:
    """
    Quick function to create a basic social network visualization.
    
    Args:
        graph: NetworkX graph object
        node_data: DataFrame containing node attributes
        community_column: Column name for community assignments
        node_id_column: Column name for node IDs
        title: Graph title
        
    Returns:
        Plotly Figure object
    """
    visualizer = SocialNetworkVisualizer(
        graph=graph,
        node_data=node_data,
        community_column=community_column,
        node_id_column=node_id_column
    )
    
    return visualizer.create_visualization(title=title)


# Example usage and deployment functions
def create_sample_network() -> Tuple[nx.Graph, pd.DataFrame]:
    """
    Create a sample network for testing purposes.
    
    Returns:
        Tuple of (NetworkX graph, node DataFrame)
    """
    # Create sample graph
    G = nx.karate_club_graph()
    
    # Add sample community data
    communities = nx.community.greedy_modularity_communities(G)
    community_map = {}
    for i, community in enumerate(communities):
        for node in community:
            community_map[node] = i
            
    # Create node DataFrame
    node_data = pd.DataFrame({
        'individual_id': list(G.nodes()),
        'louvain_community': [community_map[node] for node in G.nodes()]
    })
    
    return G, node_data


def deploy_example():
    """
    Example deployment function showing how to use the visualizer.
    """
    # Create sample data
    G, node_data = create_sample_network()
    
    # Create visualizer
    visualizer = SocialNetworkVisualizer(G, node_data)
    
    # Create visualization
    fig = visualizer.create_visualization(
        title="Karate Club Network",
        layout_algorithm='spring',
        size_metric='betweenness_centrality'
    )
    
    # Save visualization
    visualizer.save_visualization(fig, "network_visualization.html")
    
    return fig


if __name__ == "__main__":
    # Run example deployment
    fig = deploy_example()
    fig.show()