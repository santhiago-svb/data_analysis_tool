import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import scipy.stats as stats
from google.colab import files
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler, OneHotEncoder, OrdinalEncoder

class PlottingMethods:
    """
    A utility class dedicated to generating standalone, customizable Plotly 
    visualizations that return figures or HTML-wrapped string representations.
    """
    
    @staticmethod
    def generate_bar_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str = "") -> go.Figure:
        """Generates a standard bar chart."""
        fig = px.bar(df, x=x_col, y=y_col, title=title, template="plotly_white")
        return fig

    @staticmethod
    def generate_pie_chart(df: pd.DataFrame, names_col: str, values_col: str, title: str = "") -> go.Figure:
        """Generates a standard pie chart."""
        fig = px.pie(df, names=names_col, values=values_col, title=title, template="plotly_white")
        return fig

    @staticmethod
    def generate_histogram(df: pd.DataFrame, col: str, bins: int = 30, title: str = "") -> go.Figure:
        """Generates a histogram."""
        fig = px.histogram(df, x=col, nbins=bins, title=title, template="plotly_white")
        return fig

    @staticmethod
    def to_html_string(fig: go.Figure) -> str:
        """Wraps a Plotly figure object into an HTML string wrapper for external rendering."""
        return fig.to_html(full_html=False, include_plotlyjs='cdn')
    
class DataInspector:
    """
    A comprehensive data sanitization, imputation, structural engineering,
    and statistical plotting engine designed to automate data exploration workflow.
    """
    def __init__(self):
        self.df = None
        self.garbage_values = ['?', 'n/a', 'N/A', 'NaN', 'NULL', 'null', ' ', '']

    # --- 1. Data Ingestion & Sanitization ---
    def upload_data(self) -> None:
        """Handles local file uploads directly within Google Colab environments."""
        print("Please select your CSV file to upload:")
        uploaded = files.upload()
        if not uploaded:
            print("No file uploaded.")
            return
        
        file_name = list(uploaded.keys())[0]
        # Ingest data while mapping garbage strings directly to real NaNs
        self.df = pd.read_csv(io.BytesIO(uploaded[file_name]), na_values=self.garbage_values)
        print(f"\nSuccessfully loaded '{file_name}' into the engine.")
        self._auto_type_correction()

    def load_dataframe(self, dataframe: pd.DataFrame) -> None:
        """Alternative manual entry point to inject an existing Pandas DataFrame."""
        self.df = dataframe.copy()
        # Clean existing garbage string configurations
        self.df.replace(self.garbage_values, np.nan, inplace=True)
        self._auto_type_correction()

    def _auto_type_correction(self) -> None:
        """Force-converts mixed structural data columns into numeric types where safe."""
        if self.df is None: return
        for col in self.df.columns:
            # Check if column is object/string but can be converted to numerical data
            if self.df[col].dtype == 'object':
                converted = pd.to_numeric(self.df[col], errors='coerce')
                # If the conversion doesn't create an entirely empty null column, apply it
                if not converted.isna().all():
                    self.df[col] = converted

    # --- 2. Structural Analysis & Cleaning ---
    def display_summary(self) -> None:
        """Displays data matrix shape, sample views, and explicit categorical vs numeric splits."""
        if self.df is None: 
            print("No active dataframe detected.")
            return
        
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        print("="*60)
        print(f"DATA SUMMARY: {self.df.shape[0]} rows | {self.df.shape[1]} columns")
        print("="*60)
        print(f"Numerical Columns ({len(num_cols)}): {num_cols}")
        print(f"Categorical Columns ({len(cat_cols)}): {cat_cols}\n")
        print("--- Missing Values Baseline ---")
        print(self.df.isna().sum()[self.df.isna().sum() > 0])
        print("\n--- First 20 Rows Preview ---")
        display(self.df.head(20))

    def handle_missing_values(self, columns: list, strategy: str = 'mean', constant_val=None) -> None:
        """Imputes missing cells using customizable mathematical strategies."""
        if self.df is None: return
        for col in columns:
            if col not in self.df.columns: continue
            
            if strategy == 'mean' and pd.api.types.is_numeric_dtype(self.df[col]):
                self.df[col] = self.df[col].fillna(self.df[col].mean())
            elif strategy == 'median' and pd.api.types.is_numeric_dtype(self.df[col]):
                self.df[col] = self.df[col].fillna(self.df[col].median())
            elif strategy == 'mode':
                mode_val = self.df[col].mode()
                if not mode_val.empty:
                    self.df[col] = self.df[col].fillna(mode_val[0])
            elif strategy == 'constant':
                self.df[col] = self.df[col].fillna(constant_val)

    def remove_duplicates(self) -> None:
        """Prunes exact duplicated row matches from the primary frame state."""
        if self.df is None: return
        initial_count = len(self.df)
        self.df.drop_duplicates(inplace=True)
        print(f"Removed {initial_count - len(self.df)} duplicate row configurations.")

    def handle_outliers(self, columns: list, action: str = 'delete') -> pd.DataFrame:
        """Detects outliers using the Interquartile Range (IQR) rule ($IQR = Q3 - Q1$)."""
        if self.df is None: return
        outlier_mask = pd.Series(False, index=self.df.index)
        
        for col in columns:
            if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col]):
                q1 = self.df[col].quantile(0.25)
                q3 = self.df[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                
                col_outliers = (self.df[col] < lower_bound) | (self.df[col] > upper_bound)
                outlier_mask = outlier_mask | col_outliers
                
        if action == 'flag':
            self.df['is_outlier'] = outlier_mask.astype(int)
            print("Outlier flags appended to index rows under 'is_outlier' marker.")
        elif action == 'delete':
            initial_count = len(self.df)
            self.df = self.df[~outlier_mask]
            print(f"Dropped {initial_count - len(self.df)} structural rows identified as outliers.")
        return self.df

    def delete_rows(self) -> None:
        """Interactive targeted removal of specific index points via standard input strings."""
        if self.df is None: return
        user_input = input("Enter comma-separated row indexes to drop (e.g., 0, 5, 22): ")
        try:
            indices = [int(idx.strip()) for idx in user_input.split(',') if idx.strip().isdigit()]
            self.df.drop(index=indices, inplace=True, errors='ignore')
            print(f"Dropped targeted indices: {indices}")
        except Exception as e:
            print(f"Action terminated due to input error: {e}")

    def delete_columns(self) -> None:
        """Interactive targeted column stripping via a clean user entry stream."""
        if self.df is None: return
        user_input = input("Enter comma-separated column names to remove: ")
        cols = [col.strip() for col in user_input.split(',') if col.strip() in self.df.columns]
        self.df.drop(columns=cols, inplace=True)
        print(f"Purged target feature vectors: {cols}")

    # --- 3. Feature Engineering Preparation (Normalization) ---
    def extract_normalized_numeric_data(self, columns: list, strategy: str = 'standard') -> pd.DataFrame:
        """Scales continuous features using standard MinMaxScaler, StandardScaler, or RobustScaler models."""
        if self.df is None or not columns: return pd.DataFrame()
        
        data_subset = self.df[columns].copy()
        if strategy == 'minmax':
            scaler = MinMaxScaler()
        elif strategy == 'robust':
            scaler = RobustScaler()
        else:
            scaler = StandardScaler()
            
        scaled_array = scaler.fit_transform(data_subset)
        return pd.DataFrame(scaled_array, columns=[f"{c}_{strategy}" for c in columns], index=self.df.index)

    def extract_normalized_categorical_data(self, columns: list, strategy: str = 'onehot') -> pd.DataFrame:
        """Transforms structural strings into model-ready numeric arrays."""
        if self.df is None or not columns: return pd.DataFrame()
        
        data_subset = self.df[columns].fillna('Missing').astype(str)
        
        if strategy == 'onehot':
            encoder = OneHotEncoder(sparse_output=False, drop='first')
            encoded_array = encoder.fit_transform(data_subset)
            feature_names = encoder.get_feature_names_out(columns)
            return pd.DataFrame(encoded_array, columns=feature_names, index=self.df.index)
            
        elif strategy in ['ordinal', 'uniform']:
            encoder = OrdinalEncoder()
            encoded_array = encoder.fit_transform(data_subset)
            df_enc = pd.DataFrame(encoded_array, columns=[f"{c}_encoded" for c in columns], index=self.df.index)
            if strategy == 'uniform':
                # Scale explicitly bounded strictly between 0 and 1
                for c in df_enc.columns:
                    max_val = df_enc[c].max()
                    if max_val > 0: df_enc[c] = df_enc[c] / max_val
            return df_enc

    def generate_unified_dataset(self, numeric_cols: list, categorical_cols: list, 
                                 num_strategy='standard', cat_strategy='onehot') -> pd.DataFrame:
        """Combines original scale numeric vectors with the engineered categorical arrays."""
        if self.df is None: return pd.DataFrame()
        df_num = self.df[numeric_cols].copy()
        df_cat_encoded = self.extract_normalized_categorical_data(categorical_cols, strategy=cat_strategy)
        return pd.concat([df_num, df_cat_encoded], axis=1)

    # --- 4. Advanced Interactive Visualization (Plotly) ---
    def generate_univariate_subplots(self, column: str) -> None:
        """Generates a comprehensive 3-panel subplot layout profiling a single numeric field."""
        if self.df is None or column not in self.df.columns: return
        
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(f"Violin/Box Evaluation: {column}", f"Index Tracking Plot", f"Distribution Frequency"),
            vertical_spacing=0.12
        )
        
        # Panel 1: Violin & Box layout combined
        fig.add_trace(go.Violin(x=self.df[column], box_visible=True, meanline_visible=True, name=""), row=1, col=1)
        # Panel 2: Value index dispersion tracking
        fig.add_trace(go.Scatter(y=self.df[column], mode='markers', marker=dict(opacity=0.6), name="Index Point"), row=2, col=1)
        # Panel 3: Continuous distribution binning
        fig.add_trace(go.Histogram(x=self.df[column], name="Bins"), row=3, col=1)
        
        fig.update_layout(height=800, title_text=f"Continuous Diagnostic Suite -> {column}", showlegend=False, template="plotly_white")
        fig.show()

    def plot_relationship(self, col_x: str, col_y: str) -> None:
        """Autodetects feature datatypes to dynamically select the correct analytical chart style."""
        if self.df is None: return
        
        is_x_num = pd.api.types.is_numeric_dtype(self.df[col_x])
        is_y_num = pd.api.types.is_numeric_dtype(self.df[col_y])
        
        # Configuration Case 1: Numeric vs Numeric (Scatter + Trendline)
        if is_x_num and is_y_num:
            fig = px.scatter(self.df, x=col_x, y=col_y, trendline="ols", 
                             title=f"Numeric Interaction Scatter: {col_x} vs {col_y}", template="plotly_white")
        
        # Configuration Case 2: Categorical vs Numeric (Box Plot + Jitter)
        elif (not is_x_num and is_y_num) or (is_x_num and not is_y_num):
            cat, num = (col_x, col_y) if not is_x_num else (col_y, col_x)
            fig = px.box(self.df, x=cat, y=num, points="all",
                         title=f"Distribution Split Boxplot: {cat} across {num}", template="plotly_white")
        
        # Configuration Case 3: Categorical vs Categorical (Grouped Bar Chart)
        else:
            grouped = self.df.groupby([col_x, col_y]).size().reset_index(name='Count')
            fig = px.bar(grouped, x=col_x, y='Count', color=col_y, barmode='group',
                         title=f"Contingency Interaction: {col_x} vs {col_y}", template="plotly_white")
            
        fig.show()

    def plot_categorical_frequency(self, column: str) -> None:
        """Plots categorical distribution bar graphs showing both raw counts and exact weights."""
        if self.df is None or column not in self.df.columns: return
        
        counts = self.df[column].value_counts(dropna=False).reset_index()
        counts.columns = [column, 'Count']
        counts['Percentage'] = (counts['Count'] / counts['Count'].sum() * 100).round(2)
        counts['Label'] = counts.apply(lambda r: f"{r['Count']} ({r['Percentage']}%)", axis=1)
        
        fig = px.bar(counts, x=column, y='Count', text='Label', 
                     title=f"Categorical Metric Weightings: {column}", template="plotly_white")
        fig.update_traces(textposition='outside')
        fig.show()

    # --- 5. Deep Statistical Insights ---
    def plot_all_associations_heatmap(self) -> None:
        """
        Maps a unified association matrix across all data types using Pearson's $r$,
        Cramér's $V$, and Eta ($\eta$) via ANOVA calculations.
        """
        if self.df is None: return
        
        # Temporary analytical subset copy drops complete empty lines
        df_local = self.df.dropna(how='all').copy()
        cols = df_local.columns.tolist()
        n = len(cols)
        matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i == j:
                    matrix[i, j] = 1.0
                    continue
                
                col1, col2 = cols[i], cols[j]
                is_1_num = pd.api.types.is_numeric_dtype(df_local[col1])
                is_2_num = pd.api.types.is_numeric_dtype(df_local[col2])
                
                # Context A: Numeric-Numeric Evaluation (Pearson correlation Coefficient)
                if is_1_num and is_2_num:
                    valid = df_local[[col1, col2]].dropna()
                    if len(valid) > 1:
                        r, _ = stats.pearsonr(valid[col1], valid[col2])
                        matrix[i, j] = np.nan_to_num(r)
                
                # Context B: Categorical-Categorical Evaluation (Cramér's V Coefficient)
                elif not is_1_num and not is_2_num:
                    valid = df_local[[col1, col2]].dropna()
                    confusion_matrix = pd.crosstab(valid[col1], valid[col2])
                    if not confusion_matrix.empty and confusion_matrix.sum().sum() > 0:
                        chi2 = stats.chi2_contingency(confusion_matrix)[0]
                        n_obs = confusion_matrix.sum().sum()
                        r, c = confusion_matrix.shape
                        if n_obs > 0 and min(r-1, c-1) > 0:
                            matrix[i, j] = np.sqrt(chi2 / (n_obs * min(r-1, c-1)))
                
                # Context C: Mixed Numeric-Categorical (Eta via ANOVA Framework)
                else:
                    num_col, cat_col = (col1, col2) if is_1_num else (col2, col1)
                    valid = df_local[[num_col, cat_col]].dropna()
                    groups = [group[num_col].values for name, group in valid.groupby(cat_col)]
                    if len(groups) > 1 and sum(len(g) for g in groups) > len(groups):
                        f_val, _ = stats.f_oneway(*groups)
                        # Derive structural Eta squared mapping: $\eta^2 = \frac{F \times df_{num}}{F \times df_{num} + df_{den}}$
                        df_num = len(groups) - 1
                        df_den = sum(len(g) for g in groups) - len(groups)
                        if (f_val * df_num + df_den) > 0:
                            eta_sq = (f_val * df_num) / (f_val * df_num + df_den)
                            matrix[i, j] = np.sqrt(eta_sq)
                            
        fig = go.Figure(data=go.Heatmap(
            z=matrix, x=cols, y=cols,
            zmin=-1.0, zmax=1.0,
            colorscale='RdBu',
            text=np.round(matrix, 2),
            texttemplate="%{text}",
            hoverongaps=False
        ))
        fig.update_layout(title="Unified Heterogeneous Association Matrix (Pearson / Cramér's V / Eta)", 
                          template="plotly_white", width=800, height=800)
        fig.show()
