import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import KNNImputer
from pandas.api.types import CategoricalDtype
import logging
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class ConnectionDataPreprocessor:
    """
    A reusable data preprocessing pipeline for connection/relationship datasets.
    Handles missing values, data type conversions, and basic data cleaning.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the preprocessor with configuration options.
        
        Args:
            config (dict, optional): Configuration dictionary with preprocessing options
        """
        self.config = config or self._get_default_config()
        self.setup_logging()
        self.original_shape = None
        self.processed_shape = None
        self.missing_summary = {}
        
    def _get_default_config(self) -> Dict:
        """Get default configuration for preprocessing."""
        return {
            'knn_neighbors': 5,
            'categorical_columns': [
                'role', 'relationship_type', 'power_dynamics', 'connection_status',
                'relationship_tags', 'interaction_type', 'interaction_outcome',
                'group_name', 'role_in_group', 'behavior_summary', 'relationship_insight',
                'sentiment_score'
            ],
            'date_columns': ['interaction_date', 'last_updated'],
            'key_missing_columns': ['influence_score', 'group_name', 'role_in_group'],
            'special_numeric_columns': ['group_id', 'influence_score'],
            'unknown_category': 'Unknown',
            'missing_fill_value': -1,
            'remove_duplicates': True,
            'generate_plots': True,
            'log_level': 'INFO'
        }
    
    def setup_logging(self):
        """Setup logging configuration."""
        logging.basicConfig(
            level=getattr(logging, self.config['log_level']),
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def load_and_combine_data(self, file_paths: List[str]) -> pd.DataFrame:
        """
        Load and combine multiple CSV files.
        
        Args:
            file_paths (List[str]): List of CSV file paths to load and combine
            
        Returns:
            pd.DataFrame: Combined dataframe
        """
        try:
            dataframes = []
            for file_path in file_paths:
                df = pd.read_csv(file_path)
                dataframes.append(df)
                self.logger.info(f"Loaded {file_path}: {df.shape}")
            
            combined_df = pd.concat(dataframes, ignore_index=True)
            self.original_shape = combined_df.shape
            self.logger.info(f"Combined data shape: {combined_df.shape}")
            
            return combined_df
            
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
    
    def analyze_missing_values(self, df: pd.DataFrame) -> Dict:
        """
        Analyze missing values in the dataset.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            Dict: Missing value summary
        """
        missing = df.isnull().sum()
        missing_pct = (missing / len(df)) * 100
        
        missing_summary = {
            'total_missing': missing.sum(),
            'columns_with_missing': (missing > 0).sum(),
            'missing_by_column': pd.DataFrame({
                'Missing_Values': missing,
                'Percentage': missing_pct
            }).sort_values('Missing_Values', ascending=False)
        }
        
        self.missing_summary = missing_summary
        self.logger.info(f"Total missing values: {missing_summary['total_missing']}")
        self.logger.info(f"Columns with missing values: {missing_summary['columns_with_missing']}")
        
        return missing_summary
    
    def visualize_missing_values(self, df: pd.DataFrame):
        """
        Create visualizations for missing values.
        
        Args:
            df (pd.DataFrame): Input dataframe
        """
        if not self.config['generate_plots']:
            return
            
        try:
            import missingno as msno
            
            cols_with_missing = df.isnull().sum().sum()
            
            if cols_with_missing > 0:
                fig, axes = plt.subplots(2, 1, figsize=(14, 12))
                
                # Missing values matrix
                msno.matrix(df, ax=axes[0])
                axes[0].set_title('Missing Values Heatmap', fontsize=16)
                
                # Missing values bar chart
                msno.bar(df, ax=axes[1], color='skyblue')
                axes[1].set_title('Missing Values Bar Chart', fontsize=16)
                
                plt.tight_layout()
                plt.show()
                
                # Correlation heatmap if multiple columns have missing values
                if (df.isnull().sum() > 0).sum() >= 2:
                    plt.figure(figsize=(12, 8))
                    msno.heatmap(df)
                    plt.title('Correlation of Missing Values', fontsize=16)
                    plt.show()
            else:
                self.logger.info("No missing values to visualize!")
                
        except ImportError:
            self.logger.warning("missingno library not available. Skipping missing value visualizations.")
        except Exception as e:
            self.logger.error(f"Error creating missing value plots: {str(e)}")
    
    def create_missing_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create missing value indicators for key columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with missing indicators added
        """
        df_copy = df.copy()
        
        for col in self.config['key_missing_columns']:
            if col in df_copy.columns:
                df_copy[f'{col}_missing'] = df_copy[col].isnull().astype(int)
                self.logger.info(f"Created missing indicator for {col}")
        
        return df_copy
    
    def impute_numeric_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values in numeric columns using KNN imputation.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with imputed numeric values
        """
        df_copy = df.copy()
        
        # Get numeric columns excluding special ones
        num_cols = df_copy.select_dtypes(include=np.number).columns.difference(
            self.config['special_numeric_columns']
        )
        
        if len(num_cols) > 0 and df_copy[num_cols].isnull().any().any():
            self.logger.info(f"Applying KNN imputation to {len(num_cols)} numeric columns")
            imputer = KNNImputer(n_neighbors=self.config['knn_neighbors'])
            df_copy[num_cols] = imputer.fit_transform(df_copy[num_cols])
        
        # Handle special numeric columns
        for col in self.config['special_numeric_columns']:
            if col in df_copy.columns and df_copy[col].isnull().any():
                if col == 'group_id':
                    df_copy[col] = df_copy[col].fillna(self.config['missing_fill_value']).astype(int)
                elif col == 'influence_score':
                    df_copy[col] = df_copy[col].fillna(self.config['missing_fill_value'])
                self.logger.info(f"Filled missing values in {col}")
        
        return df_copy
    
    def impute_categorical_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values in categorical columns.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with imputed categorical values
        """
        df_copy = df.copy()
        
        # Get all categorical columns (both object type and specified in config)
        cat_cols = list(set(
            df_copy.select_dtypes(include='object').columns.tolist() +
            self.config['categorical_columns']
        ))
        
        for col in cat_cols:
            if col in df_copy.columns and df_copy[col].isnull().any():
                # Convert to category if not already
                if not isinstance(df_copy[col].dtype, CategoricalDtype):
                    df_copy[col] = df_copy[col].astype('category')
                
                # Add 'Unknown' category if not present
                if self.config['unknown_category'] not in df_copy[col].cat.categories:
                    df_copy[col] = df_copy[col].cat.add_categories([self.config['unknown_category']])
                
                # Fill missing values
                df_copy[col] = df_copy[col].fillna(self.config['unknown_category'])
                self.logger.info(f"Filled missing values in categorical column: {col}")
        
        return df_copy
    
    def convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convert columns to appropriate data types.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with converted data types
        """
        df_copy = df.copy()
        
        # Convert date columns
        for col in self.config['date_columns']:
            if col in df_copy.columns:
                try:
                    df_copy[col] = pd.to_datetime(df_copy[col].astype(str), errors='coerce')
                    self.logger.info(f"Converted {col} to datetime")
                except Exception as e:
                    self.logger.warning(f"Could not convert {col} to datetime: {str(e)}")
        
        # Convert categorical columns
        for col in self.config['categorical_columns']:
            if col in df_copy.columns:
                df_copy[col] = df_copy[col].astype('category')
        
        return df_copy
    
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove duplicate rows from the dataframe.
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: Dataframe with duplicates removed
        """
        if not self.config['remove_duplicates']:
            return df
        
        before = df.shape[0]
        df_cleaned = df.drop_duplicates()
        after = df_cleaned.shape[0]
        
        removed = before - after
        if removed > 0:
            self.logger.info(f"Removed {removed} duplicate rows")
        
        return df_cleaned
    
    def generate_insights(self, df: pd.DataFrame) -> Dict:
        """
        Generate key insights from the processed data.
        
        Args:
            df (pd.DataFrame): Processed dataframe
            
        Returns:
            Dict: Key insights
        """
        insights = {}
        
        try:
            insights['total_connections'] = df.shape[0]
            
            if 'individual_name' in df.columns:
                insights['unique_individuals'] = df['individual_name'].nunique()
            
            if 'relationship_type' in df.columns:
                insights['most_common_relationship'] = df['relationship_type'].value_counts().index[0]
            
            if 'strength_score' in df.columns:
                insights['avg_strength_score'] = df['strength_score'].mean()
            
            if 'group_id' in df.columns:
                insights['connections_in_groups'] = df['group_id'].notna().sum()
                insights['group_percentage'] = (insights['connections_in_groups'] / len(df)) * 100
            
            if 'relationship_duration_years' in df.columns:
                insights['avg_relationship_duration'] = df['relationship_duration_years'].mean()
            
        except Exception as e:
            self.logger.warning(f"Error generating insights: {str(e)}")
        
        return insights
    
    def print_insights(self, insights: Dict):
        """Print key insights in a formatted manner."""
        print("\n" + "="*50)
        print("KEY INSIGHTS FROM DATA PREPARATION")
        print("="*50)
        
        for key, value in insights.items():
            if isinstance(value, float):
                print(f"{key.replace('_', ' ').title()}: {value:.2f}")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")
        
        print("="*50)
    
    def process(self, file_paths: List[str]) -> Tuple[pd.DataFrame, Dict]:
        """
        Main processing pipeline that combines all preprocessing steps.
        
        Args:
            file_paths (List[str]): List of CSV file paths to process
            
        Returns:
            Tuple[pd.DataFrame, Dict]: Processed dataframe and insights
        """
        self.logger.info("Starting data preprocessing pipeline...")
        
        # Load and combine data
        df = self.load_and_combine_data(file_paths)
        
        # Analyze missing values
        missing_summary = self.analyze_missing_values(df)
        
        # Visualize missing values
        self.visualize_missing_values(df)
        
        # Create missing indicators
        df = self.create_missing_indicators(df)
        
        # Impute missing values
        df = self.impute_numeric_values(df)
        df = self.impute_categorical_values(df)
        
        # Convert data types
        df = self.convert_data_types(df)
        
        # Remove duplicates
        df = self.remove_duplicates(df)
        
        # Store final shape
        self.processed_shape = df.shape
        
        # Generate insights
        insights = self.generate_insights(df)
        
        # Print insights
        self.print_insights(insights)
        
        self.logger.info("Data preprocessing pipeline completed successfully!")
        self.logger.info(f"Final data shape: {df.shape}")
        
        return df, insights
    
    def get_preprocessing_summary(self) -> Dict:
        """
        Get a summary of the preprocessing operations performed.
        
        Returns:
            Dict: Preprocessing summary
        """
        return {
            'original_shape': self.original_shape,
            'processed_shape': self.processed_shape,
            'missing_summary': self.missing_summary,
            'config_used': self.config
        }


# Usage Example and Factory Function
def create_preprocessor(custom_config: Optional[Dict] = None) -> ConnectionDataPreprocessor:
    """
    Factory function to create a preprocessor instance.
    
    Args:
        custom_config (dict, optional): Custom configuration to override defaults
        
    Returns:
        ConnectionDataPreprocessor: Configured preprocessor instance
    """
    return ConnectionDataPreprocessor(custom_config)


# Example usage script
if __name__ == "__main__":
    # Example usage
    
    # Create preprocessor with default config
    preprocessor = create_preprocessor()
    
    # Or create with custom config
    custom_config = {
        'knn_neighbors': 3,  # Use 3 neighbors instead of 5
        'generate_plots': False,  # Disable plots for deployment
        'log_level': 'WARNING'  # Reduce logging verbosity
    }
    # preprocessor = create_preprocessor(custom_config)
    
    # Process the data
    file_paths = ['connection.csv', 'connection1.csv']
    processed_df, insights = preprocessor.process(file_paths)
    
    # Get preprocessing summary
    summary = preprocessor.get_preprocessing_summary()
    
    # Save processed data
    processed_df.to_csv('processed_connections.csv', index=False)
    print("Processed data saved to 'processed_connections.csv'")