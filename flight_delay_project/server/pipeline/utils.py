import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class FlightFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_names=None, airports_df=None, runways_df=None):
        self.feature_names = feature_names
        self.holidays_observed = pd.to_datetime([
            '2021-12-31', '2022-01-17', '2022-02-21', '2022-05-30', 
            '2022-06-20', '2022-07-04', '2022-09-05', '2022-10-10', 
            '2022-11-11', '2022-11-24', '2022-12-26'
        ])
        
        # Build optimized lookup dictionary from airports/runways
        # Structure: {IATA: {Lat, Lon, Elev, Runways}}
        self.airport_lookup = {}
        if airports_df is not None:
             # Process DataFrames (Simplified logic from data_loader)
             # 1. Runways Count
             if runways_df is not None:
                 runway_counts = runways_df.groupby('airport_ref').size()
             else:
                 runway_counts = pd.Series()

             # 2. Airports
             # airports_df columns expected: id, iata_code, latitude_deg, longitude_deg, elevation_ft
             for _, row in airports_df.iterrows():
                 iata = row.get('iata_code')
                 if pd.isna(iata): continue
                 
                 # Get runway count (id match)
                 ap_id = row.get('id')
                 r_count = runway_counts.get(ap_id, 0)
                 
                 self.airport_lookup[iata] = {
                     'Lat': row.get('latitude_deg', 0),
                     'Lon': row.get('longitude_deg', 0),
                     'Elev': row.get('elevation_ft', 0),
                     'Runways': r_count
                 }

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        
        # Ensure FlightDate is datetime
        if 'FlightDate' in X_out.columns and not pd.api.types.is_datetime64_any_dtype(X_out['FlightDate']):
             X_out['FlightDate'] = pd.to_datetime(X_out['FlightDate'])

        # 0. Enrich with Airport Data (If missing)
        # This allows Raw Data (just Origin/Dest str) to be processed
        if self.airport_lookup and ('Origin_Lat' not in X_out.columns):
            # Apply lookup
            def get_airport_data(iata, field):
                return self.airport_lookup.get(iata, {}).get(field, np.nan)
            
            # Vectorized mapping using map (much faster)
            # Create a DF from the lookup for faster merge-like behavior?
            # Or map directly. Map is fine for 4M rows? It's fast.
            # But dict lookup in loop is slow.
            # Convert lookup to DataFrame for merge?
            # Reconstruct small DFs and merge is robust.
            
            # FAST PATH: Create temp DF from lookup and Map
            # Actually, let's look at performance request.
            # Efficient implementation:
            lookup_df = pd.DataFrame.from_dict(self.airport_lookup, orient='index')
            # lookup_df index is IATA. Columns: Lat, Lon, Elev, Runways
            
            # Merge Origin
            X_out = X_out.merge(lookup_df, left_on='Origin', right_index=True, how='left')
            X_out = X_out.rename(columns={'Lat': 'Origin_Lat', 'Lon': 'Origin_Lon', 'Elev': 'Origin_Elev', 'Runways': 'Origin_Runways'})
            
            # Merge Dest
            X_out = X_out.merge(lookup_df, left_on='Dest', right_index=True, how='left', suffixes=('', '_Dest'))
            X_out = X_out.rename(columns={'Lat': 'Dest_Lat', 'Lon': 'Dest_Lon', 'Elev': 'Dest_Elev', 'Runways': 'Dest_Runways'})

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
            days_in_month = {1:31, 2:28, 3:31, 4:30, 5:31, 6:30, 7:31, 8:31, 9:30, 10:31, 11:30, 12:31}
            X_out['MaxDays'] = X_out['Month'].map(days_in_month)
            X_out['DayOfMonth_Sin'] = np.sin(2 * np.pi * X_out['DayOfMonth'] / X_out['MaxDays'])
            X_out['DayOfMonth_Cos'] = np.cos(2 * np.pi * X_out['DayOfMonth'] / X_out['MaxDays'])
            X_out = X_out.drop(columns=['MaxDays'])

            # Holidays
            X_out['Is_Holiday'] = X_out['FlightDate'].isin(self.holidays_observed).astype(int)
            
            # Days From Holiday
            # Optimization: Use searchsorted for speed on sorted unique dates
            unique_dates = pd.Series(X_out['FlightDate'].unique()).sort_values()
            
            def get_days_from_nearest(date, holidays):
                deltas = (date - holidays).days
                idx = np.abs(deltas).argmin()
                return deltas[idx]
                
            date_to_dist = {d: get_days_from_nearest(d, self.holidays_observed) for d in unique_dates}
            X_out['Days_From_Holiday'] = X_out['FlightDate'].map(date_to_dist)
            
        # 4. Code Share
        if 'Marketing_Airline_Network' in X_out.columns and 'Operating_Airline' in X_out.columns:
            X_out['Is_Code_Share'] = (X_out['Marketing_Airline_Network'] != X_out['Operating_Airline']).astype(int)
            
        # 5. Drop Leakage / Unused
        cols_to_drop = [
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
            "CRSDepTime", "CRSArrTime", "DepHour", "DayOfWeek", "DayOfMonth", "Flight_Distance", "Distance",
            "DistanceGroup", "Cold_Exposure", "Quarter"
        ]
        
        existing_drop = [c for c in cols_to_drop if c in X_out.columns]
        X_out = X_out.drop(columns=existing_drop)
        
        # 6. Keep only Numeric (Matches data_loader logic)
        X_out = X_out.select_dtypes(include=[np.number])

        # 7. Enforce Column Order (Crucial for Pipeline compatibility)
        if self.feature_names is not None:
            # Handle missing?
            missing = [c for c in self.feature_names if c not in X_out.columns]
            for c in missing:
                X_out[c] = 0.0 # Impute missing as 0
            
            X_out = X_out[self.feature_names]
        
        return X_out

class OutlierTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, method='keep', factor=1.5):
        self.method = method
        self.factor = factor
        self.limits_ = {}
        self.medians_ = {}

    def fit(self, X, y=None):
        if self.method == 'keep': return self
        # Expecting DataFrame
        if hasattr(X, "columns"):
             cols = X.select_dtypes(include=np.number).columns
             for col in cols:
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

class OutlierSampler(BaseEstimator):
    def __init__(self, factor=1.5):
        self.factor = factor
        self.limits_ = {}

    def fit_resample(self, X, y):
        # Calculate limits
        if hasattr(X, "columns"):
             cols = X.select_dtypes(include=np.number).columns
             for col in cols:
                q1 = X[col].quantile(0.25)
                q3 = X[col].quantile(0.75)
                iqr = q3 - q1
                self.limits_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        
        # Drop
        X_out = X.copy()
        y_out = y.copy() if y is not None else None
        
        mask = pd.Series(True, index=X_out.index)
        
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