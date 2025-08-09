import torch
import numpy as np
import pandas as pd
import networkx as nx
from torch_geometric.utils import from_networkx
from torch_geometric.nn import GCNConv
import torch.nn.functional as F
from typing import List, Dict, Tuple, Optional

class PyTorchGeometricInstaller:
    """Utility class to install PyTorch Geometric dependencies"""
    
    @staticmethod
    def install_dependencies():
        """Install PyTorch Geometric and its dependencies"""
        import subprocess
        import sys
        
        TORCH = torch.__version__.split('+')[0]
        CUDA = torch.version.cuda
        if CUDA is None:
            CUDA = 'cpu'
        else:
            CUDA = 'cu' + torch.version.cuda.replace('.', '')
        
        packages = [
            f"torch-scatter -f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html",
            f"torch-sparse -f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html",
            f"torch-cluster -f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html",
            f"torch-spline-conv -f https://data.pyg.org/whl/torch-{TORCH}+{CUDA}.html",
            "torch-geometric"
        ]
        
        for package in packages:
            subprocess.check_call([sys.executable, "-m", "pip", "install"] + package.split())

class GraphDataProcessor:
    """Class to handle graph data preprocessing"""
    
    def __init__(self, 
                 feature_cols: List[str] = ['degree_centrality', 'betweenness_centrality', 
                                          'closeness_centrality', 'eigenvector_centrality'],
                 label_col: str = 'binary_target',
                 node_id_col: str = 'individual_id'):
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.node_id_col = node_id_col
    
    def preprocess_nodes(self, df_nodes: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate node IDs from dataframe"""
        return df_nodes.drop_duplicates(subset=self.node_id_col, keep='first').copy()
    
    def filter_graph(self, G: nx.Graph, df_nodes_unique: pd.DataFrame) -> nx.Graph:
        """Filter graph to only contain nodes present in the dataframe"""
        valid_ids = set(df_nodes_unique[self.node_id_col])
        return G.subgraph(valid_ids).copy()
    
    def assign_node_attributes(self, G: nx.Graph, df_nodes_unique: pd.DataFrame) -> nx.Graph:
        """Assign features and labels to graph nodes"""
        features = df_nodes_unique.set_index(self.node_id_col)[self.feature_cols].to_dict('index')
        labels = df_nodes_unique.set_index(self.node_id_col)[self.label_col].to_dict()
        
        for n in G.nodes():
            G.nodes[n]['x'] = np.array(list(features[n].values()), dtype=float)
            G.nodes[n]['y'] = int(labels[n])
        
        return G
    
    def create_pytorch_geometric_data(self, G: nx.Graph):
        """Convert NetworkX graph to PyTorch Geometric Data object"""
        node_list = list(G.nodes())
        data = from_networkx(G)
        data.x = torch.tensor([G.nodes[n]['x'] for n in node_list], dtype=torch.float)
        data.y = torch.tensor([G.nodes[n]['y'] for n in node_list], dtype=torch.long)
        return data
    
    def create_train_val_test_masks(self, data, 
                                   train_ratio: float = 0.6, 
                                   val_ratio: float = 0.2, 
                                   test_ratio: float = 0.2):
        """Create train/validation/test masks for the data"""
        num_nodes = data.num_nodes
        perm = torch.randperm(num_nodes)
        
        train_end = int(train_ratio * num_nodes)
        val_end = int((train_ratio + val_ratio) * num_nodes)
        
        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask = torch.zeros(num_nodes, dtype=torch.bool)
        
        train_mask[perm[:train_end]] = True
        val_mask[perm[train_end:val_end]] = True
        test_mask[perm[val_end:]] = True
        
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask
        
        return data

class GCN(torch.nn.Module):
    """Graph Convolutional Network model"""
    
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.dropout = dropout
    
    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x

class GNNTrainer:
    """Class to handle GNN training and evaluation"""
    
    def __init__(self, 
                 model: torch.nn.Module,
                 learning_rate: float = 0.01,
                 device: str = 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.loss_fn = torch.nn.CrossEntropyLoss()
        
    def train_epoch(self, data):
        """Train model for one epoch"""
        self.model.train()
        self.optimizer.zero_grad()
        
        data = data.to(self.device)
        out = self.model(data.x, data.edge_index)
        loss = self.loss_fn(out[data.train_mask], data.y[data.train_mask])
        
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate(self, data, mask_name: str = 'test_mask'):
        """Evaluate model on given mask"""
        self.model.eval()
        data = data.to(self.device)
        
        with torch.no_grad():
            out = self.model(data.x, data.edge_index)
            mask = getattr(data, mask_name)
            _, pred = out[mask].max(dim=1)
            acc = (pred == data.y[mask]).float().mean().item()
        
        return acc
    
    def train(self, data, epochs: int = 200, print_every: int = 50):
        """Full training loop"""
        print("Starting training...")
        
        for epoch in range(epochs + 1):
            loss = self.train_epoch(data)
            
            if epoch % print_every == 0:
                test_acc = self.evaluate(data, 'test_mask')
                val_acc = self.evaluate(data, 'val_mask')
                print(f"Epoch {epoch:3d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}, Test Acc: {test_acc:.4f}")
        
        # Final evaluation
        final_test_acc = self.evaluate(data, 'test_mask')
        final_val_acc = self.evaluate(data, 'val_mask')
        
        print(f"\nTraining complete!")
        print(f"Final Validation Accuracy: {final_val_acc:.4f}")
        print(f"Final Test Accuracy: {final_test_acc:.4f}")
        
        return final_test_acc, final_val_acc

class GNNNodeClassificationPipeline:
    """Complete pipeline for GNN node classification"""
    
    def __init__(self, 
                 feature_cols: List[str] = ['degree_centrality', 'betweenness_centrality', 
                                          'closeness_centrality', 'eigenvector_centrality'],
                 label_col: str = 'binary_target',
                 node_id_col: str = 'individual_id',
                 hidden_channels: int = 16,
                 learning_rate: float = 0.01,
                 dropout: float = 0.0,
                 device: str = 'cpu'):
        
        self.processor = GraphDataProcessor(feature_cols, label_col, node_id_col)
        self.hidden_channels = hidden_channels
        self.learning_rate = learning_rate
        self.dropout = dropout
        self.device = device
        self.model = None
        self.trainer = None
    
    def prepare_data(self, df_nodes: pd.DataFrame, G: nx.Graph, 
                    train_ratio: float = 0.6, val_ratio: float = 0.2):
        """Prepare data for training"""
        print("Preparing data...")
        
        # Preprocess nodes
        df_nodes_unique = self.processor.preprocess_nodes(df_nodes)
        
        # Filter graph
        G_filtered = self.processor.filter_graph(G, df_nodes_unique)
        
        # Assign node attributes
        G_with_attrs = self.processor.assign_node_attributes(G_filtered, df_nodes_unique)
        
        # Convert to PyTorch Geometric format
        data = self.processor.create_pytorch_geometric_data(G_with_attrs)
        
        # Create masks
        data = self.processor.create_train_val_test_masks(data, train_ratio, val_ratio)
        
        print(f"Data prepared: {data.num_nodes} nodes, {data.num_edges} edges, {data.num_node_features} features")
        
        return data
    
    def create_model(self, data):
        """Create and initialize the model"""
        num_classes = data.y.max().item() + 1
        self.model = GCN(data.num_node_features, self.hidden_channels, num_classes, self.dropout)
        self.trainer = GNNTrainer(self.model, self.learning_rate, self.device)
        
        print(f"Model created: {data.num_node_features} -> {self.hidden_channels} -> {num_classes}")
        
        return self.model
    
    def run_pipeline(self, df_nodes: pd.DataFrame, G: nx.Graph, 
                    epochs: int = 200, print_every: int = 50,
                    train_ratio: float = 0.6, val_ratio: float = 0.2):
        """Run the complete pipeline"""
        # Prepare data
        data = self.prepare_data(df_nodes, G, train_ratio, val_ratio)
        
        # Create model
        self.create_model(data)
        
        # Train model
        test_acc, val_acc = self.trainer.train(data, epochs, print_every)
        
        return {
            'data': data,
            'model': self.model,
            'trainer': self.trainer,
            'test_accuracy': test_acc,
            'val_accuracy': val_acc
        }

# Example usage function
def run_gnn_node_classification(df_nodes: pd.DataFrame, 
                               G: nx.Graph,
                               feature_cols: Optional[List[str]] = None,
                               label_col: str = 'binary_target',
                               node_id_col: str = 'individual_id',
                               hidden_channels: int = 16,
                               learning_rate: float = 0.01,
                               epochs: int = 200,
                               device: str = 'cpu'):
    """
    Convenience function to run the complete GNN node classification pipeline
    
    Args:
        df_nodes: DataFrame containing node features and labels
        G: NetworkX graph
        feature_cols: List of feature column names
        label_col: Name of the label column
        node_id_col: Name of the node ID column
        hidden_channels: Number of hidden channels in GCN
        learning_rate: Learning rate for training
        epochs: Number of training epochs
        device: Device to run on ('cpu' or 'cuda')
    
    Returns:
        Dictionary with results including trained model and accuracies
    """
    if feature_cols is None:
        feature_cols = ['degree_centrality', 'betweenness_centrality', 
                       'closeness_centrality', 'eigenvector_centrality']
    
    # Install dependencies if needed (uncomment if running in new environment)
    # PyTorchGeometricInstaller.install_dependencies()
    
    # Create and run pipeline
    pipeline = GNNNodeClassificationPipeline(
        feature_cols=feature_cols,
        label_col=label_col,
        node_id_col=node_id_col,
        hidden_channels=hidden_channels,
        learning_rate=learning_rate,
        device=device
    )
    
    results = pipeline.run_pipeline(df_nodes, G, epochs)
    
    return results

# Example usage:
"""
# Basic usage
results = run_gnn_node_classification(df_nodes, G)

# Advanced usage with custom parameters
results = run_gnn_node_classification(
    df_nodes=df_nodes,
    G=G,
    feature_cols=['custom_feature1', 'custom_feature2'],
    label_col='my_target',
    hidden_channels=32,
    learning_rate=0.005,
    epochs=300,
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

# Access results
model = results['model']
test_accuracy = results['test_accuracy']
data = results['data']
"""