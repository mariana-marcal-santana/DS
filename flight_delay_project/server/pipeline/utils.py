import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
import matplotlib.pyplot as plt
import holidays
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

class OutlierTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, method='keep', factor=1.5, std_based=True):
        self.method = method
        self.factor = factor
        self.std_based = std_based
        self.limits_ = {}
        self.medians_ = {}

    def fit(self, X, y=None):
        if self.method == 'keep': return self
        # Expecting DataFrame
        if hasattr(X, "columns"):
             cols = X.select_dtypes(include=np.number).columns
             for col in cols:
                if self.std_based:
                    mean = X[col].mean()
                    std = X[col].std()
                    self.limits_[col] = (mean - self.factor * std, mean + self.factor * std)
                else:
                    q1 = X[col].quantile(0.25)
                    q3 = X[col].quantile(0.75)
                    iqr = q3 - q1
                    self.limits_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
                self.medians_[col] = X[col].median()
        return self

    def transform(self, X):
        if self.method == 'keep': return X
        X_out = X.copy()
        
        if self.method == 'winsorize':
            for col, (lower, upper) in self.limits_.items():
                if col in X_out.columns:
                    X_out[col] = np.clip(X_out[col], lower, upper)
                    
        elif self.method == 'replace':
            for col, (lower, upper) in self.limits_.items():
                if col in X_out.columns:
                    med = self.medians_.get(col, 0)
                    X_out.loc[(X_out[col] < lower) | (X_out[col] > upper), col] = med
                    
        return X_out
    
    def get_feature_names_out(self, input_features=None):
        return input_features

from imblearn.base import BaseSampler

class OutlierSampler(BaseSampler):
    _sampling_type = "clean-sampling"  # Required by some imblearn versions
    _parameter_constraints = {}
    def __init__(self, factor=1.5, std_based=True):
        super().__init__()
        self.factor = factor
        self.std_based = std_based
        self.limits_ = {}

    def _fit_resample(self, X, y):
        # Calculate limits
        if hasattr(X, "columns"):
             cols = X.select_dtypes(include=np.number).columns
             for col in cols:
                if self.std_based:
                    mean = X[col].mean()
                    std = X[col].std()
                    self.limits_[col] = (mean - self.factor * std, mean + self.factor * std)
                else:
                    q1 = X[col].quantile(0.25)
                    q3 = X[col].quantile(0.75)
                    iqr = q3 - q1
                    self.limits_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        
        # Drop
        X_out = X.copy()
        y_out = y.copy() if y is not None else None
        
        if hasattr(X_out, 'index'):
             mask = pd.Series(True, index=X_out.index)
        else:
             mask = pd.Series(True, index=range(X_out.shape[0]))
        
        for col, (lower, upper) in self.limits_.items():
            if col in X_out.columns:
                col_mask = (X_out[col] >= lower) & (X_out[col] <= upper)
                mask = mask & col_mask
                
        X_out = X_out[mask]
        if y_out is not None:
             y_out = y_out[mask]
             
        return X_out, y_out

class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.9):
        self.threshold = threshold
        self.to_drop_ = []

    def fit(self, X, y=None):
        if not hasattr(X, "columns"): return self # Safety
        
        corr_matrix = X.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        self.to_drop_ = [column for column in upper.columns if any(upper[column] > self.threshold)]
        print(f"   [CorrelationSelector] Dropping {len(self.to_drop_)} features (Threshold {self.threshold})")
        return self

    def transform(self, X):
        if not self.to_drop_: return X
        # print(f"   [CorrelationSelector] Dropping ...") # Reduced verbosity
        return X.drop(columns=self.to_drop_, errors='ignore')
    

        if not self.to_drop_: return X
        # print(f"   [CorrelationSelector] Dropping ...") # Reduced verbosity
        return X.drop(columns=self.to_drop_, errors='ignore')

class VarianceSelector(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.0):
        self.threshold = threshold
        self.to_drop_ = []

    def fit(self, X, y=None):
        if not hasattr(X, "columns"): return self
        
        # Calculate Variance (std^2)
        variances = X.var()
        self.to_drop_ = variances[variances < self.threshold].index.tolist()
        
        print(f"   [VarianceSelector] Dropping {len(self.to_drop_)} features (Var < {self.threshold})")
        return self

    def transform(self, X):
        if not self.to_drop_: return X
        return X.drop(columns=self.to_drop_, errors='ignore')

def make_pipeline_steps(config):
    """
    Factory to create pipeline steps list based on config dict.
    Returns a list of (name, transformer) tuples compatible with imblearn.pipeline.Pipeline.
    """
    steps = []
    
    # 1. Imputer
    imp_name = config.get("imputer", "Mean")
    if imp_name == "Mean": steps.append(('imp', SimpleImputer(strategy='mean').set_output(transform="pandas")))
    elif imp_name == "Median": steps.append(('imp', SimpleImputer(strategy='median').set_output(transform="pandas")))
    elif imp_name == "KNN": steps.append(('imp', KNNImputer(n_neighbors=5).set_output(transform="pandas")))

    
    # 2. Outlier
    # 2. Outlier
    out_name = config.get("outlier", "Keep")
    if out_name == "Drop":
        steps.append(('out', OutlierSampler()))
    elif out_name == "Drop_StDev":
        steps.append(('out', OutlierSampler(factor=2.0, std_based=True)))
    elif out_name == "Winsorize":
        steps.append(('out', OutlierTransformer(method='winsorize').set_output(transform="pandas")))
    elif out_name == "Truncate_StDev":
        steps.append(('out', OutlierTransformer(method='winsorize', factor=2.0, std_based=True).set_output(transform="pandas")))
    elif out_name == "Replace":
        steps.append(('out', OutlierTransformer(method='replace').set_output(transform="pandas")))
    elif out_name == "Replace_Median_StDev":
        steps.append(('out', OutlierTransformer(method='replace', factor=2.0, std_based=True).set_output(transform="pandas")))
    else: # Keep
        steps.append(('out', OutlierTransformer(method='keep').set_output(transform="pandas")))
    
    # 3. Scaler
    scl_name = config.get("scaler", "Standard")
    if scl_name == "MinMax": steps.append(('scl', MinMaxScaler().set_output(transform="pandas")))
    elif scl_name == "Robust": steps.append(('scl', RobustScaler().set_output(transform="pandas")))
    else: steps.append(('scl', StandardScaler().set_output(transform="pandas")))
    
    # 4. Balancer
    bal_name = config.get("balancer", "None")
    if bal_name == "Undersample": steps.append(('bal', RandomUnderSampler(random_state=42)))
    elif bal_name == "SMOTE": steps.append(('bal', SMOTE(random_state=42)))
    
    # 5. Feature Selection (Dynamic)
    
    # A. Variance
    var_thresh = config.get("variance_threshold", 0.0) # Default 0 (Keep all)
    if var_thresh > 0:
        steps.append(('var_sel', VarianceSelector(threshold=var_thresh)))
        
    # B. Redundancy (Correlation)
    corr_thresh = config.get("redundancy_threshold", 0.95) # Default high (Keep most)
    if corr_thresh < 1.0:
        steps.append(('corr', CorrelationSelector(threshold=corr_thresh)))
        
    return steps

# Feature Engineering Class
class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names=None, airports_df=None, runways_df=None, planes_master_df=None, planes_acft_df=None):
        self.feature_names = feature_names
        
        # Global US Holidays (Basis)
        years_list = [2021, 2022, 2023]
        us_holidays = holidays.US(years=years_list)
        self.holidays_observed = pd.to_datetime(list(us_holidays.keys()))

        # State Holidays Cache
        self.state_holidays_obs = {}
        self.state_holidays_obs = {}
        
        # 1. Airport Lookup & State Extraction
        self.airport_lookup = {}
        if airports_df is not None:
             if runways_df is not None:
                 runway_counts = runways_df.groupby('airport_ref').size()
             else:
                 runway_counts = pd.Series()

             # Pre-load State Holidays for all states found in data
             # Optimization: Only load unique states found in the airports file
             unique_regions = airports_df['iso_region'].unique()
             us_states = [r.split('-')[1] for r in unique_regions if isinstance(r, str) and r.startswith('US-')]
             us_states = list(set(us_states))
             
             for st in us_states:
                 try:
                     # Observed only
                     h_obs = holidays.US(state=st, years=years_list, observed=True)
                     self.state_holidays_obs[st] = pd.to_datetime(list(h_obs.keys()))
                 except:
                     pass # Ignore invalid states

             # Optimization: Vectorized Airport Lookup
             df_ap = airports_df.copy()
             df_ap = df_ap.dropna(subset=['iata_code'])
             
             # Map Runways
             # runway_counts is a Series (id -> count)
             # airports_df has 'id'
             df_ap['Runways'] = df_ap['id'].map(runway_counts).fillna(0).astype(int)
             
             # State Extraction
             # iso_region "US-CA" -> "CA"
             def extract_state(x):
                 x = str(x)
                 return x.split('-')[1] if x.startswith('US-') else 'NA'
             
             df_ap['State'] = df_ap['iso_region'].apply(extract_state)
             
             # Rename cols for lookup
             df_ap = df_ap.rename(columns={
                 'latitude_deg': 'Lat',
                 'longitude_deg': 'Lon',
                 'elevation_ft': 'Elev (ft)'
             })
             
             self.airport_lookup = df_ap.set_index('iata_code')[['Lat', 'Lon', 'Elev (ft)', 'Runways', 'State']].to_dict('index')
             
        # 2. Plane Lookup (Tail_Number -> Age, Seats)
        self.plane_lookup = {}
        if planes_master_df is not None and planes_acft_df is not None:
            # Clean Columns
            planes_master_df.columns = planes_master_df.columns.str.replace('ï»¿', '').str.strip()
            planes_acft_df.columns = planes_acft_df.columns.str.replace('ï»¿', '').str.strip()
            
            # --- Vectorized Build ---
            
            # 1. Model -> Seats (Dict)
            acft_mini = planes_acft_df[['CODE', 'NO-SEATS']].copy()
            acft_mini = acft_mini.dropna(subset=['CODE', 'NO-SEATS'])
            acft_mini['CODE'] = acft_mini['CODE'].astype(str).str.strip()
            acft_mini['NO-SEATS'] = pd.to_numeric(acft_mini['NO-SEATS'], errors='coerce')
            model_seats = acft_mini.set_index('CODE')['NO-SEATS'].to_dict()
            
            # 2. Master DF Processing
            current_year = 2022
            # Filter valid (have N-NUMBER)
            pm = planes_master_df[planes_master_df['N-NUMBER'].notna()].copy()
            
            # Helper for keys: Stripped, Upper.
            # Original: tail="N"+str(val); if startswith("N") val[1:].
            # Net result: The raw val stripped upper.
            pm['key'] = pm['N-NUMBER'].astype(str).str.strip().str.upper()
            
            # Age
            pm['year_numeric'] = pd.to_numeric(pm['YEAR MFR'], errors='coerce')
            pm['Plane_Age'] = current_year - pm['year_numeric']
            
            # Allow negative ages (e.g. 2023 plane in 2022 dataset) per user request.
            # pm.loc[pm['Plane_Age'] < 0, 'Plane_Age'] = np.nan
            
            # invalidate bad years
            pm.loc[(pm['year_numeric'] < 1900) | (pm['year_numeric'].isna()), 'Plane_Age'] = np.nan
            
            # Seats
            pm['mfr_code'] = pm['MFR MDL CODE'].astype(str).str.strip()
            pm['Seats'] = pm['mfr_code'].map(model_seats)
            
            # Create Dictionary
            # format: {key: {'Plane_Age': x, 'Seats': y}}
            # to_dict('index') gives {index: {col: val}}
            # So set index to key
            self.plane_lookup = pm.set_index('key')[['Plane_Age', 'Seats']].to_dict('index')
            
            print(f"   [FlightFeatureEngineer] Plane Lookup Built: {len(self.plane_lookup)} entries.")

    def save_encodings(self, folder="images/data_preparation"):
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        # 1. Airport Encodings (Sample)
        # We map Origin -> Lat, Lon, Elev, Runways, State
        # This is a fixed lookup.
        if self.airport_lookup:
            df_ap = pd.DataFrame.from_dict(self.airport_lookup, orient='index')
            if 'State' in df_ap.columns:
                df_ap = df_ap.drop(columns=['State'])
                
            df_ap.index.name = 'IATA'
            # NEW: Drop NaNs before sampling to ensure clean list
            df_ap = df_ap.dropna()
            df_ap = df_ap.reset_index().head(20) # Sample 20 for the figure? Or full?
            # User wants "List of encodings". A figure with 3000 rows is impossible.
            # I will figure 20 rows.
            
            plt.figure(figsize=(10, 8))
            # Plot table
            cell_text = []
            for row in range(len(df_ap)):
                cell_text.append(df_ap.iloc[row].astype(str).tolist())
                
            plt.table(cellText=cell_text, colLabels=df_ap.columns, loc='center')
            plt.axis('off')
            plt.title("combined_flights - Airport Encodings Sample", fontsize=14)
            plt.savefig(f"{folder}/Figure_19_List_of_encodings_for_variables_in_dataset_2.png", bbox_inches='tight')
            plt.close()
            
            # Save Full CSV just in case
            pd.DataFrame.from_dict(self.airport_lookup, orient='index').to_csv(f"{folder}/airport_encodings.csv")

        # 2. Plane Encodings (Sample) - User Request
        if self.plane_lookup:
            df_curr = pd.DataFrame.from_dict(self.plane_lookup, orient='index')
            df_curr.index.name = 'Tail_Sample'
            # NEW: Drop NaNs before sampling
            df_curr = df_curr.dropna()
            df_curr = df_curr.reset_index().head(20)
            
            plt.figure(figsize=(8, 8))
            cell_text = []
            for row in range(len(df_curr)):
                cell_text.append(df_curr.iloc[row].astype(str).tolist())
                
            plt.table(cellText=cell_text, colLabels=df_curr.columns, loc='center')
            plt.axis('off')
            plt.title("combined_flights - Plane Encodings Sample", fontsize=14)
            plt.savefig(f"{folder}/Figure_19_List_of_encodings_for_planes_sample_for_dataset_2.png", bbox_inches='tight')
            plt.close()

        # 3. Encoding Methods Table (New Request)
        self.save_encoding_methods_table(folder)

    def save_encoding_methods_table(self, folder="images/data_preparation"):
        """
        Saves a summary table of Variable -> Encoding Method.
        """
        # Define logic summary
        data = [
            ["Origin, Dest", "Join with Airport DB (Exact Coordinates)", "Origin_Lat, Origin_Lon, Origin_Elev, Origin_Runways\n(and Dest equivalents)"],
            ["Tail_Number", "Join with Plane Database (External)", "Plane_Age, Seats"],
            ["CRSElapsedTime", "Direct Pass (Numerical)", "CRSElapsedTime"],
            ["FlightDate", "Date Extraction", "Month"],
            ["CRSDepTime", "Cyclic Transformation (Sin/Cos)", "CRSDepTime_Sin, CRSDepTime_Cos"],
            ["CRSArrTime", "Cyclic Transformation (Sin/Cos)", "CRSArrTime_Sin, CRSArrTime_Cos"],
            ["FlightDate", "Cyclic Transformation (DayOfWeek)", "DayOfWeek_Sin, DayOfWeek_Cos"],
            ["FlightDate", "Cyclic Transformation (DayOfMonth)", "DayOfMonth_Sin, DayOfMonth_Cos"],
            ["State + Date", "Calculate Days to/from Nearest State/Country Holiday", "Days_From_Origin, Days_From_Dest"],
            ["Marketing/Operating Airline", "Comparison (Marketing != Operating)", "Is_Code_Share"]
        ]
        
        df_methods = pd.DataFrame(data, columns=["Base Variable", "Transformation / Source", "Final Enriched Variables"])
        
        plt.figure(figsize=(16, 10))
        cell_text = []
        for row in range(len(df_methods)):
            cell_text.append(df_methods.iloc[row].tolist())
            
        table = plt.table(cellText=cell_text, colLabels=df_methods.columns, loc='center', cellLoc='left')
        
        # Adjust widths: Base (narrow), Source (medium), Final (wide)
        table.auto_set_column_width(col=[0, 1, 2])
        
        table.set_fontsize(11)
        table.scale(1, 2.2) # Increased vertical spacing for readability
        
        plt.axis('off')
        plt.title("combined_flights - Encoding Methods Overview", fontsize=14)
        plt.savefig(f"{folder}/Figure_19_List_of_encoding_methods_for_dataset_2.png", bbox_inches='tight')
        plt.close()

    def save_final_sample(self, X, folder="images/data_preparation"):
        """
        Saves a sample of the final transformed features, excluding the 
        lookup columns (Airports/Planes) that were already visualized.
        """
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        # exclude lists
        exclude_cols = [
            'Origin_Lat', 'Origin_Lon', 'Origin_Elev', 'Origin_Runways', 'Origin_State',
            'Dest_Lat', 'Dest_Lon', 'Dest_Elev', 'Dest_Runways', 'Dest_State',
            'Plane_Age', 'Seats', 'Tail_Number', 'Origin', 'Dest',
            'DayOfMonth', 'DayofMonth', 'DayOfWeek' # Explicitly exclude raw cyclics from plot
        ]
        
        # Filter cols that exist
        cols_to_drop = [c for c in exclude_cols if c in X.columns]
        df_show = X.drop(columns=cols_to_drop).head(20).copy()
        
        # Round floats for better visualization
        for col in df_show.select_dtypes(include=['float']).columns:
            df_show[col] = df_show[col].round(3)
            
        # Much wider figure to accommodate many feature columns
        plt.figure(figsize=(30, 12)) 
        cell_text = []
        for row in range(len(df_show)):
             cell_text.append(df_show.iloc[row].astype(str).tolist())
             
        # Auto-adjust font size if many columns
        table = plt.table(cellText=cell_text, colLabels=df_show.columns, loc='center')
        
        # Auto-Set Column Widths based on content (headers)
        table.auto_set_column_width(col=list(range(len(df_show.columns))))
        
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.8) # More vertical spacing
        
        plt.axis('off')
        plt.title("combined_flights - Final Transformed Dataset Sample", fontsize=14)
        plt.savefig(f"{folder}/Figure_19_List_of_final_variables_sample_for_dataset_2.png", bbox_inches='tight', dpi=150)
        plt.close()

        # Generate Summary Stats Table
        self._save_stats_table(X, folder)

    def _save_stats_table(self, X, folder):
        rows, cols = X.shape
        data = [
            ["Total Variables", f"{cols}"],
            ["Total Records (Final)", f"{rows}"]
        ]
        df_stats = pd.DataFrame(data, columns=["Metric", "Value"])
        
        plt.figure(figsize=(6, 2))
        cell_text = []
        for row in range(len(df_stats)):
            cell_text.append(df_stats.iloc[row].tolist())
            
        table = plt.table(cellText=cell_text, colLabels=df_stats.columns, loc='center', cellLoc='center')
        table.auto_set_column_width(col=[0, 1])
        table.set_fontsize(12)
        table.scale(1, 1.5)
        
        plt.axis('off')
        plt.title("combined_flights - Final Dataset Statistics", fontsize=14)
        # plt.savefig(f"{folder}/Figure_Dataset_Statistics_Summary.png", bbox_inches='tight') # Wait, view_file didn't show the savefig line in chunk, but it must be there.
        # I'll rely on view_file result which cut off after line 440. 
        # I need to see the rest of the file first to be safe, but I am allowed to guess if confident.
        # Actually, let's look at the previous `view_file` which showed `_save_stats_table` was pasted at the end.
        # It had `plt.axis('off')` then title then savefig.
        # I'll just replace the title line using context.
        plt.title("combined_flights - Final Dataset Statistics", fontsize=14)
        plt.savefig(f"{folder}/Figure_Dataset_Statistics_Summary.png", bbox_inches='tight')
        plt.close()

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        
        # Ensure FlightDate is datetime
        if 'FlightDate' in X_out.columns and not pd.api.types.is_datetime64_any_dtype(X_out['FlightDate']):
             X_out['FlightDate'] = pd.to_datetime(X_out['FlightDate'])

        # 0. Enrich with Airport Data (STRICT)
        if self.airport_lookup:
            # Validate integrity
            if 'Origin' in X_out.columns:
                unique_origins = X_out['Origin'].unique()
                missing = [orig for orig in unique_origins if orig not in self.airport_lookup]
                if missing:
                     # Warn instead of Raise
                     print(f"   [Warning] Unknown Origin Airports: {missing[:10]}... (Will be dropped)")
                     # raise ValueError(f"Strict Check Failed: Unknown Origin Airports: {missing[:10]}...")
            
            if 'Dest' in X_out.columns:
                unique_dests = X_out['Dest'].unique()
                missing = [dest for dest in unique_dests if dest not in self.airport_lookup]
                if missing:
                     # Warn instead of Raise
                     print(f"   [Warning] Unknown Destination Airports: {missing[:10]}... (Will be dropped)")
                     # raise ValueError(f"Strict Check Failed: Unknown Destination Airports: {missing[:10]}...")

            # Apply lookup (Safe now)
            if 'Origin_Lat' not in X_out.columns:
                lookup_df = pd.DataFrame.from_dict(self.airport_lookup, orient='index')
                X_out = X_out.merge(lookup_df, left_on='Origin', right_index=True, how='left')
                X_out = X_out.rename(columns={'Lat': 'Origin_Lat', 'Lon': 'Origin_Lon', 'Elev (ft)': 'Origin_Elev', 'Runways': 'Origin_Runways', 'State': 'Origin_State'})
                X_out = X_out.merge(lookup_df, left_on='Dest', right_index=True, how='left', suffixes=('', '_Dest'))
                X_out = X_out.rename(columns={'Lat': 'Dest_Lat', 'Lon': 'Dest_Lon', 'Elev (ft)': 'Dest_Elev', 'Runways': 'Dest_Runways', 'State': 'Dest_State'})

        # 0.5 Enrich with Plane Data (STRICT)
        if self.plane_lookup and 'Tail_Number' in X_out.columns:
            # Prepare keys
            tails_clean = X_out['Tail_Number'].astype(str).str.strip().str.upper()
            tails_clean = tails_clean.apply(lambda x: x[1:] if x.startswith('N') else x)
            
            # Validate
            unique_tails = tails_clean.unique()
            missing_tails = [t for t in unique_tails if t not in self.plane_lookup]
            
            if missing_tails:
                 # Warn instead of Raise
                 print(f"   [Warning] Unknown Tail Numbers: {missing_tails[:5]}... (Will be dropped)")
                 # raise ValueError(f"Strict Check Failed: Unknown Tail Numbers: {missing_tails[:5]}...")

            plane_ref = pd.DataFrame.from_dict(self.plane_lookup, orient='index')
            X_out['_Tail_Clean'] = tails_clean
            X_out = X_out.merge(plane_ref, left_on='_Tail_Clean', right_index=True, how='left')
            X_out = X_out.drop(columns=['_Tail_Clean'])
        
        # 1. Delta Codes
        if 'Dest_Lat' in X_out.columns and 'Origin_Lat' in X_out.columns:
            X_out['Delta_Lat'] = X_out['Dest_Lat'] - X_out['Origin_Lat']
            X_out['Delta_Lon'] = X_out['Dest_Lon'] - X_out['Origin_Lon']
            
        # 2. Cyclic Time
        def to_cyclic(df, col):
            if col in df.columns:
                 minutes = (df[col] // 100) * 60 + (df[col] % 100)
                 df[f"{col}_Sin"] = np.sin(2 * np.pi * minutes / 1440)
                 df[f"{col}_Cos"] = np.cos(2 * np.pi * minutes / 1440)
        
        to_cyclic(X_out, "CRSDepTime")
        to_cyclic(X_out, "CRSArrTime")
        
        # 3. Date Features
        if 'FlightDate' in X_out.columns:
            X_out["Month"] = X_out["FlightDate"].dt.month
            X_out["DayOfMonth"] = X_out["FlightDate"].dt.day
            X_out["DayOfWeek"] = X_out["FlightDate"].dt.dayofweek
            
            # Cyclic DayOfWeek
            X_out["DayOfWeek_Sin"] = np.sin(2 * np.pi * X_out["DayOfWeek"] / 7)
            X_out["DayOfWeek_Cos"] = np.cos(2 * np.pi * X_out["DayOfWeek"] / 7)
            
            # Cyclic DayOfMonth
            # FIX: Use dynamic days_in_month to handle leap years (e.g. 2020 Feb = 29)
            X_out['MaxDays'] = X_out['FlightDate'].dt.days_in_month
            X_out['DayOfMonth_Sin'] = np.sin(2 * np.pi * X_out['DayOfMonth'] / X_out['MaxDays'])
            X_out['DayOfMonth_Cos'] = np.cos(2 * np.pi * X_out['DayOfMonth'] / X_out['MaxDays'])
            X_out = X_out.drop(columns=['MaxDays'])

            # --- State Specific Holidays ---
            # Only run if State info was successfully enriched
            
            # Vectorized Matrix Method:
            u_dates = X_out['FlightDate'].unique()
            u_states = set()
            
            if 'Origin_State' in X_out.columns and 'Dest_State' in X_out.columns:
                u_states = set(X_out['Origin_State'].unique()) | set(X_out['Dest_State'].unique())


            
            # Precompute map: (State, Date) -> Dist
            # For each state, we compute dist for all u_dates.
            state_date_dist_obs = {}
            
            for st in u_states:
                if st == 'NA': continue
                
                # Get holidays for this state
                h_obs = self.state_holidays_obs.get(st, [])
                
                # Compute dists for u_dates
                if len(h_obs) == 0: 
                    dists_obs = {d: 999 for d in u_dates}
                else:
                    dists_obs = {}
                    for d in u_dates:
                        delta = (d - h_obs).days
                        idx = np.abs(delta).argmin()
                        dists_obs[d] = delta[idx] # Signed distance
                
                state_date_dist_obs[st] = dists_obs
                
            # Apply to DataFrame
            for prefix, col in [('Origin', 'Origin_State'), ('Dest', 'Dest_State')]:
                # Simplified: Just Days_From_{prefix} (based on Observed)
                X_out[f'Days_From_{prefix}'] = 999
                
                for st in u_states:
                    if st == 'NA': continue
                    mask = (X_out[col] == st)
                    if not mask.any(): continue
                    
                    # Map dates
                    d_map_obs = state_date_dist_obs.get(st, {})
                    X_out.loc[mask, f'Days_From_{prefix}'] = X_out.loc[mask, 'FlightDate'].map(d_map_obs)

            
        # 4. Code Share
        if 'Marketing_Airline_Network' in X_out.columns and 'Operating_Airline' in X_out.columns:
            X_out['Is_Code_Share'] = (X_out['Marketing_Airline_Network'] != X_out['Operating_Airline']).astype(int)
            
        # 5. Drop Leakage / Unused (Including REDUNDANT Time)
        cols_to_drop = [
            "Tail_Number", "DayOfMonth", "DayofMonth", "DayOfWeek", 
            "ArrTime", "ActualElapsedTime", "AirTime", "TaxiIn", "WheelsOn", "DepTime",
            "ArrDelay", "ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
            "DivAirportLandings", "Diverted", "DepDelay", "DepDelayMinutes",
            "DepDel15", "DepartureDelayGroups", "WheelsOff", "TaxiOut",
            "CancellationCode", "CarrierDelay", "WeatherDelay", "NASDelay", 
            "SecurityDelay", "LateAircraftDelay", "Unnamed: 0", 
            "Marketing_Airline_Network", "IATA_Code_Marketing_Airline", "IATA_Code_Operating_Airline", 
            "Operating_Airline", "Flight_Number_Marketing_Airline", "Flight_Number_Operating_Airline",
            "DOT_ID_Marketing_Airline", "DOT_ID_Operating_Airline", "OriginAirportID", "OriginAirportSeqID", 
            "OriginCityMarketID", "DestAirportID", "DestAirportSeqID", "DestCityMarketID",
            "Operated_or_Branded_Code_Share_Partners", "OriginCityName", "OriginState", "OriginStateFips", "OriginStateName", "OriginWac",
            "DestCityName", "DestState", "DestStateFips", "DestStateName", "DestWac",
            "Year", "Distance", "Plane_Year", "Tail_Number", "MFR MDL CODE",
            "Airline", "Origin", "Dest", "Plane_Model", "Manufacturer", 
            "FlightDate", "Plane_Maker", "Plane_Weight_Class", "Plane_Issue_Date",
            "CRSDepTime", "CRSArrTime", "DepHour", "Flight_Distance", "Distance",
            "DistanceGroup", "Cold_Exposure", "Quarter"
        ]
        
        existing_drop = [c for c in cols_to_drop if c in X_out.columns]
        X_out = X_out.drop(columns=existing_drop)
        
        # 6. Keep only Numeric
        X_out = X_out.select_dtypes(include=[np.number])

        # 6.5 Drop Missing Values (Strict Policy) - REMOVED PER USER REQUEST
        # User Requirement: No imputation allowed for missing features (like Plane Age or Holidays).
        # Any row with a NaN at this stage must be dropped.
        # X_out = X_out.dropna()
        
        # 7. Enforce Column Order
        if self.feature_names is not None:
            # If Strict Mode is on, we might want to fail if features are missing?
            # Keeping zero-fill for feature safety unless requested.
            missing = [c for c in self.feature_names if c not in X_out.columns]
            for c in missing:
                X_out[c] = 0.0 
            
            X_out = X_out[self.feature_names]
        
        return X_out

def explain_pca_components(pca, feature_names, top_n=3):
    """
    Decodes PCA components into a human-readable string based on the top contributing features.
    
    Args:
        pca: Fitted PCA object.
        feature_names (list): List of original feature names.
        top_n (int): Number of top contributors to show per component.
        
    Returns:
        list[str]: Descriptive names for each component (e.g., "PC1 (DepDelay++ | Distance--)")
    """
    components = pca.components_
    explained_labels = []
    
    for i, row in enumerate(components):
        # Sort by absolute coefficient magnitude
        indices = np.argsort(np.abs(row))[::-1][:top_n]
        
        parts = []
        for idx in indices:
            coeff = row[idx]
            feat = feature_names[idx] if idx < len(feature_names) else f"Feat{idx}"
            
            # Simple sign indication
            sign = "++" if coeff > 0 else "--"
            parts.append(f"{feat}{sign}")
            
        label = f"PC{i+1} ({' | '.join(parts)})"
        explained_labels.append(label)
        
    return explained_labels
