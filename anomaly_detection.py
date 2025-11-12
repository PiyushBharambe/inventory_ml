"""
Anomaly detection for inventory discrepancies and unusual sales patterns
"""
import numpy as np
from datetime import datetime, timedelta


class AnomalyDetector:
    """Detect anomalies in inventory and sales data"""

    @staticmethod
    def detect_inventory_anomalies(inventory_movements, threshold_std=2.0):
        """
        Detect unusual inventory movements

        Args:
            inventory_movements: List of dicts with 'quantity_change', 'movement_type'
            threshold_std: Number of standard deviations for anomaly

        Returns:
            List of anomalous movements
        """
        if not inventory_movements or len(inventory_movements) < 3:
            return []

        quantities = [m['quantity_change'] for m in inventory_movements]

        mean = np.mean(quantities)
        std = np.std(quantities)

        anomalies = []

        for movement in inventory_movements:
            z_score = abs(
                (movement['quantity_change'] - mean) / (std + 0.0001))

            if z_score > threshold_std:
                anomalies.append({
                    'movement': movement,
                    'z_score': float(z_score),
                    'anomaly_type': 'unusual_quantity'
                })

        return anomalies

    @staticmethod
    def detect_stock_discrepancies(stock_count_items, threshold_percent=10.0):
        """
        Detect significant stock count discrepancies

        Args:
            stock_count_items: List of dicts with 'counted_quantity', 'expected_quantity'
            threshold_percent: Discrepancy threshold percentage

        Returns:
            List of items with significant discrepancies
        """
        discrepancies = []

        for item in stock_count_items:
            expected = item['expected_quantity']
            counted = item['counted_quantity']

            if expected > 0:
                percent_diff = abs(counted - expected) / expected * 100

                if percent_diff > threshold_percent:
                    discrepancies.append({
                        'item': item,
                        'percent_discrepancy': float(percent_diff),
                        'discrepancy_value': counted - expected
                    })

        return discrepancies

    @staticmethod
    def detect_shrinkage_patterns(sales_data, inventory_data, threshold_ratio=0.95):
        """
        Detect shrinkage (theft, damage, misc loss) patterns

        Args:
            sales_data: Historical sales by product/location
            inventory_data: Inventory movements
            threshold_ratio: Expected vs actual ratio threshold

        Returns:
            List of products/locations with potential shrinkage
        """
        shrinkage_alerts = []

        # Group by product and location
        by_location = {}

        for sale in sales_data:
            key = (sale['product_id'], sale['location_id'])
            if key not in by_location:
                by_location[key] = {'sales': 0, 'purchases': 0}

            by_location[key]['sales'] += sale['quantity']

        for movement in inventory_data:
            key = (movement['product_id'], movement['location_id'])
            if key not in by_location:
                by_location[key] = {'sales': 0, 'purchases': 0}

            if movement['movement_type'] == 'purchase_received':
                by_location[key]['purchases'] += movement['quantity_change']

        # Check for shrinkage
        for key, data in by_location.items():
            if data['purchases'] > 0:
                ratio = data['sales'] / data['purchases']

                if ratio > 1.0 or ratio < threshold_ratio:
                    shrinkage_alerts.append({
                        'product_id': key[0],
                        'location_id': key[1],
                        'sales_to_purchase_ratio': float(ratio),
                        'potential_shrinkage': data['purchases'] - data['sales']
                    })

        return shrinkage_alerts
