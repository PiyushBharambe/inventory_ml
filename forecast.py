"""
Demand forecasting using historical sales data
"""
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta


class DemandForecaster:
    """Forecast demand for products at specific locations"""

    def __init__(self, model_type='linear'):
        """
        Args:
            model_type: 'linear' for LinearRegression or 'forest' for RandomForestRegressor
        """
        self.model_type = model_type
        self.scaler = StandardScaler()

        if model_type == 'forest':
            self.model = RandomForestRegressor(
                n_estimators=100, random_state=42)
        else:
            self.model = LinearRegression()

    def prepare_features(self, sales_data):
        """
        Prepare features from sales data

        Args:
            sales_data: List of dicts with 'date' and 'quantity' keys

        Returns:
            X (features), y (target quantities)
        """
        if not sales_data or len(sales_data) < 2:
            return None, None

        # Sort by date
        sales_data = sorted(sales_data, key=lambda x: x['date'])

        X = []
        y = []

        for i in range(len(sales_data)):
            # Features: day of week, day of month, trend (days since first)
            date = sales_data[i]['date']
            days_since_start = (date - sales_data[0]['date']).days

            features = [
                date.weekday(),  # 0=Monday, 6=Sunday
                date.day,  # Day of month
                days_since_start,  # Linear trend
            ]

            X.append(features)
            y.append(sales_data[i]['quantity'])

        return np.array(X), np.array(y)

    def train(self, sales_data):
        """
        Train the forecasting model

        Args:
            sales_data: List of dicts with 'date' and 'quantity' keys
        """
        X, y = self.prepare_features(sales_data)

        if X is None or len(X) < 2:
            raise ValueError("Need at least 2 data points to train model")

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train model
        self.model.fit(X_scaled, y)

    def forecast(self, days_ahead=7):
        """
        Forecast demand for next N days

        Args:
            days_ahead: Number of days to forecast

        Returns:
            List of forecasted quantities
        """
        forecasts = []
        today = datetime.now()

        for i in range(1, days_ahead + 1):
            future_date = today + timedelta(days=i)

            features = np.array([[
                future_date.weekday(),
                future_date.day,
                i,
            ]])

            features_scaled = self.scaler.transform(features)
            quantity = max(0, int(self.model.predict(features_scaled)[0]))

            forecasts.append({
                'date': future_date.date(),
                'forecasted_demand': quantity
            })

        return forecasts

    def get_confidence_score(self):
        """
        Get model confidence score (0-100)
        Based on R-squared score
        """
        # Placeholder: In production, calculate based on validation data
        return 75.0
