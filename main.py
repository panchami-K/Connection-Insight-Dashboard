import argparse
import os
import sys
import pandas as pd

from src.data.data_preprocessing import create_preprocessor, ConnectionDataPreprocessor
from src.models.modeling import MLPipeline, ModelConfig
from src.analysis.network_analysis import NetworkAnalysisPipeline
from src.models.imbalance_handling import train_and_deploy_model
from src.models.gnn_module import run_gnn_node_classification
from src.visuals.visualize import SocialNetworkVisualizer

# Import EDA and Feature Engineering classes you provided
from src.data.eda import SocialNetworkAnalyzer
from src.data.feature_engineering import NetworkFeatureEngineer


def merge_config(default_config, custom_config):
    """Merge custom config into default config, with custom taking precedence."""
    merged = default_config.copy()
    if custom_config:
        merged.update({k: v for k, v in custom_config.items() if v is not None})
    return merged


def run_eda_pipeline(processed_df):
    print("\n=== Running EDA Pipeline (Social Network Analysis) ===")
    try:
        analyzer = SocialNetworkAnalyzer(processed_df)
        analyzer.print_summary()
        # Optionally visualize (commented out here, can also expose as flag)
        # analyzer.visualize_network()
        # Optionally export results if needed
        analyzer.export_results('eda_results')
    except Exception as e:
        print(f"EDA pipeline failed: {e}")


def run_feature_engineering(processed_df):
    print("\n=== Running Feature Engineering Pipeline ===")
    try:
        import networkx as nx
        # Build graph from processed data edges
        if 'individual_id' not in processed_df.columns or 'connected_to_id' not in processed_df.columns:
            print("Feature engineering requires 'individual_id' and 'connected_to_id' columns.")
            return processed_df

        G = nx.from_pandas_edgelist(processed_df, 'individual_id', 'connected_to_id')

        feature_engineer = NetworkFeatureEngineer()
        feat_df = feature_engineer.fit_transform(processed_df, G)
        print("Feature Engineering completed. Sample features:")
        print(feat_df.head())
        # Optionally save features
        os.makedirs('data/processed', exist_ok=True)
        feat_df.to_csv('data/processed/engineered_features.csv', index=False)
        return feat_df
    except Exception as e:
        print(f"Feature engineering pipeline failed: {e}")
        return processed_df


def run_network_analysis(processed_df):
    print("\n=== Running Network Analysis Pipeline ===")
    try:
        edge_cols = ['individual_id', 'connected_to_id', 'strength_score', 'notes']
        node_cols = ['individual_id', 'degree_centrality', 'betweenness_centrality', 'closeness_centrality',
                     'rolling_sentiment_3', 'role_seniority']
        df_edges = processed_df[[col for col in edge_cols if col in processed_df.columns]].dropna(subset=['individual_id', 'connected_to_id'])
        df_nodes = processed_df[[col for col in node_cols if col in processed_df.columns]].drop_duplicates(subset=['individual_id'])
        pipeline = NetworkAnalysisPipeline()
        results = pipeline.fit(df_edges, df_nodes)
        print("Network analysis completed. Results keys:", list(results.keys()))
        pipeline.save_models('network_analysis_models.pkl')
    except Exception as e:
        print(f"Network analysis failed: {e}")


def run_ml_modeling(processed_df):
    print("\n=== Running Classical ML Modeling Pipeline ===")
    try:
        ml_pipeline = MLPipeline(ModelConfig())
        ml_results = ml_pipeline.train(processed_df, check_leakage=True)
        ml_pipeline.save_model('ml_model.joblib')
        print("ML modeling completed. Random Forest accuracy:", ml_results['rf_accuracy'])
    except Exception as e:
        print(f"ML modeling failed: {e}")


def run_imbalance_pipeline(processed_df):
    print("\n=== Running Imbalanced Data Classifier ===")
    if 'binary_target' not in processed_df.columns:
        print("Column 'binary_target' not found in processed data. Skipping imbalance handling.")
        return
    feature_cols = [col for col in processed_df.columns if col not in ['binary_target', 'individual_id']]
    X = processed_df[feature_cols].values
    y = processed_df['binary_target'].values
    train_and_deploy_model(X, y, model_path="imbalanced_classifier.joblib")


def run_gnn_pipeline(processed_df):
    print("\n=== Running GNN Node Classification Pipeline ===")
    try:
        import networkx as nx
        from src.data.eda import SocialNetworkAnalyzer
        from src.data.feature_engineering import NetworkFeatureEngineer

        analyzer = SocialNetworkAnalyzer(processed_df)
        G = analyzer.G
        feature_engineer = NetworkFeatureEngineer()
        df_nodes = feature_engineer.fit_transform(processed_df, G)

        if 'binary_target' not in df_nodes.columns:
            print("Column 'binary_target' not found in node features. Skipping GNN node classification.")
            return

        results = run_gnn_node_classification(
            df_nodes=df_nodes,
            G=G,
            feature_cols=['degree_centrality', 'betweenness_centrality', 'closeness_centrality', 'eigenvector_centrality'],
            label_col='binary_target',
            node_id_col='individual_id',
            hidden_channels=16,
            learning_rate=0.01,
            epochs=200,
            device='cuda' if (hasattr(sys, 'cuda') and sys.cuda) else 'cpu'
        )
        print(f"GNN Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"GNN Validation Accuracy: {results['val_accuracy']:.4f}")
    except ImportError as e:
        print("Required libraries for GNN pipeline are missing:", e)
    except Exception as e:
        print("Error during GNN pipeline:", e)


def run_visualization(processed_df):
    print("\n=== Running Interactive Network Visualization ===")
    try:
        import networkx as nx

        if 'individual_id' not in processed_df.columns or 'connected_to_id' not in processed_df.columns:
            print("Processed data must contain 'individual_id' and 'connected_to_id' columns for visualization.")
            return

        G = nx.from_pandas_edgelist(processed_df, 'individual_id', 'connected_to_id')
        community_col = 'louvain_community' if 'louvain_community' in processed_df.columns else None
        node_data = processed_df[['individual_id']].drop_duplicates()

        if community_col:
            node_data[community_col] = processed_df.groupby('individual_id')[community_col].first().values
        else:
            node_data['louvain_community'] = 0

        visualizer = SocialNetworkVisualizer(
            graph=G,
            node_data=node_data,
            community_column='louvain_community',
            node_id_column='individual_id'
        )
        fig = visualizer.create_visualization(
            title="Social Network Graph",
            layout_algorithm='spring',
            size_metric='degree_centrality'
        )
        visualizer.save_visualization(fig, "network_visualization.html", format='html')
        print("Interactive network visualization saved as 'network_visualization.html'.")
    except Exception as e:
        print(f"Network visualization failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Connection Insights Dashboard - Complete Data Science Pipeline")
    parser.add_argument("--data-dir", type=str, default="data", help="Input directory holding raw CSV files")
    parser.add_argument("--output", type=str, default=os.path.join("data", "processed", "processed_connections.csv"),
                        help="Output path for processed CSV data")
    parser.add_argument("--no-plots", action="store_true", help="Disable plot generation")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    parser.add_argument("--run-network-analysis", action="store_true", help="Run network analysis")
    parser.add_argument("--run-ml", action="store_true", help="Run classical ML model")
    parser.add_argument("--run-imbalance", action="store_true", help="Run imbalance classifier pipeline")
    parser.add_argument("--run-gnn", action="store_true", help="Run GNN node classification")
    parser.add_argument("--run-visualize", action="store_true", help="Run interactive visualization")
    # New flags to run eda and feature engineering
    parser.add_argument("--run-eda", action="store_true", help="Run exploratory data analysis pipeline")
    parser.add_argument("--run-feature-eng", action="store_true", help="Run feature engineering pipeline")
    args = parser.parse_args()

    # Compose file paths from raw data directory, create data/raw if needed
    raw_data_dir = os.path.join(args.data_dir, "raw")
    os.makedirs(raw_data_dir, exist_ok=True)  # Create if missing

    file_paths = [
        os.path.join(raw_data_dir, "connection.csv"),
        os.path.join(raw_data_dir, "connection1.csv")
    ]

    # Prepare preprocessor with configuration
    default_config = ConnectionDataPreprocessor()._get_default_config()
    custom_config = {
        "generate_plots": not args.no_plots,
        "log_level": args.log_level,
    }
    merged_config = merge_config(default_config, custom_config)
    preprocessor = create_preprocessor(merged_config)

    # Data preprocessing
    processed_df, insights = preprocessor.process(file_paths)

    # Create processed data folder if not exist
    processed_dir = os.path.dirname(args.output)
    os.makedirs(processed_dir, exist_ok=True)

    # Save processed data
    processed_df.to_csv(args.output, index=False)
    print(f"Processed data saved to '{args.output}'")

    # Show preprocessing summary
    summary = preprocessor.get_preprocessing_summary()
    print("\nPreprocessing Summary:")
    for k, v in summary.items():
        print(f"{k}: {v}")

    # Run pipelines based on arguments
    if args.run_eda:
        run_eda_pipeline(processed_df)

    if args.run_feature_eng:
        processed_df = run_feature_engineering(processed_df)

    if args.run_network_analysis:
        run_network_analysis(processed_df)

    if args.run_ml:
        run_ml_modeling(processed_df)

    if args.run_imbalance:
        run_imbalance_pipeline(processed_df)

    if args.run_gnn:
        run_gnn_pipeline(processed_df)

    if args.run_visualize:
        run_visualization(processed_df)


if __name__ == "__main__":
    main()
