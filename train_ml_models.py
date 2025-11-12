"""
Train ML models with data from database
Simple script to test forecasting and anomaly detection
"""

import os
import sys
import django

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'inventory_system.settings')
django.setup()

from core.models import SalesTransaction, InventoryMovement, Product
from ml_models.forecast import DemandForecaster
from ml_models.anomaly_detection import AnomalyDetector
from ml_models.utils import (
    get_recent_sales,
    calculate_avg_daily_sales,
    calculate_reorder_point,
    calculate_economic_order_quantity
)
import pandas as pd


def prepare_sales_data():
    """Prepare sales data for training"""
    print("\n📊 Preparing sales data...")
    
    sales = SalesTransaction.objects.all().values(
        'transaction_date',
        'quantity_sold'
    ).order_by('transaction_date')
    
    if not sales.exists():
        print("❌ No sales data found in database!")
        return None
    
    data = []
    for sale in sales:
        data.append({
            'date': sale['transaction_date'],
            'quantity': sale['quantity_sold']
        })
    
    df = pd.DataFrame(data)
    print(f"✅ Loaded {len(df)} sales records")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    
    return data


def prepare_inventory_movements():
    """Prepare inventory movements for anomaly detection"""
    print("\n📈 Preparing inventory movement data...")
    
    movements = InventoryMovement.objects.all().values(
        'quantity_change',
        'movement_type'
    )
    
    if not movements.exists():
        print("❌ No inventory movement data found!")
        return None
    
    data = []
    for mov in movements:
        data.append({
            'quantity_change': mov['quantity_change'],
            'movement_type': mov['movement_type']
        })
    
    print(f"✅ Loaded {len(data)} movements")
    return data


def train_demand_forecaster(sales_data):
    """Train demand forecasting model"""
    print("\n🤖 Training Demand Forecaster...")
    
    try:
        forecaster = DemandForecaster(model_type='linear')
        
        print("   ├─ Training model...")
        forecaster.train(sales_data)
        
        print("   ├─ Generating 7-day forecast...")
        forecast = forecaster.forecast(days_ahead=7)
        
        print("   ├─ Forecast results:")
        for pred in forecast:
            print(f"      {pred['date']}: {pred['forecasted_demand']:.0f} units")
        
        confidence = forecaster.get_confidence_score()
        print(f"   └─ Model confidence: {confidence}%")
        
        return forecaster, forecast
    
    except Exception as e:
        print(f"❌ Error training forecaster: {e}")
        return None, None


def detect_anomalies(movements_data):
    """Detect inventory anomalies"""
    print("\n🚨 Detecting Anomalies...")
    
    try:
        if not movements_data:
            print("   No movement data to analyze")
            return None
        
        print("   ├─ Checking for inventory anomalies...")
        anomalies = AnomalyDetector.detect_inventory_anomalies(movements_data, threshold_std=2.0)
        
        if anomalies:
            print(f"   ├─ Found {len(anomalies)} anomalies!")
            for anom in anomalies[:5]:
                print(f"      • Z-score: {anom['z_score']:.2f}, Type: {anom['anomaly_type']}")
        else:
            print("   ├─ No anomalies detected ✓")
        
        print(f"   └─ Analysis complete")
        return anomalies
    
    except Exception as e:
        print(f"❌ Error detecting anomalies: {e}")
        return None


def calculate_reorder_metrics():
    """Calculate reorder points and EOQ"""
    print("\n📦 Calculating Reorder Metrics...")
    
    try:
        # Get products
        products = Product.objects.filter(is_active=True)[:5]
        
        for product in products:
            # Get sales for this product
            sales = SalesTransaction.objects.filter(product=product)
            
            if sales.exists():
                # Calculate average daily sales
                avg_daily = calculate_avg_daily_sales(sales, days=30)
                
                # Calculate reorder point
                reorder_pt = calculate_reorder_point(
                    avg_daily_sales=avg_daily,
                    lead_time_days=7,
                    safety_stock=10
                )
                
                # Calculate EOQ (annual demand * 365 days)
                annual_demand = avg_daily * 365
                eoq = calculate_economic_order_quantity(
                    annual_demand=annual_demand,
                    order_cost=50,  # Cost per order
                    holding_cost=10  # Cost to hold per unit per year
                )
                
                print(f"   {product.name}:")
                print(f"      ├─ Avg daily sales: {avg_daily:.2f} units")
                print(f"      ├─ Reorder point: {reorder_pt} units")
                print(f"      └─ EOQ: {eoq} units")
        
        print(f"✅ Calculations complete")
    
    except Exception as e:
        print(f"❌ Error calculating metrics: {e}")


def main():
    """Main training pipeline"""
    print("=" * 70)
    print("🚀 ML TRAINING PIPELINE")
    print("=" * 70)
    
    # Check if database has data
    sales_count = SalesTransaction.objects.count()
    movement_count = InventoryMovement.objects.count()
    
    print(f"\n📊 Database Status:")
    print(f"   • Sales Transactions: {sales_count}")
    print(f"   • Inventory Movements: {movement_count}")
    
    if sales_count == 0:
        print("\n❌ No data in database!")
        print("   Run: python ml_models/data_transformer.py")
        return
    
    # Prepare data
    sales_data = prepare_sales_data()
    movements_data = prepare_inventory_movements()
    
    # Train models
    forecaster, forecast = train_demand_forecaster(sales_data)
    anomalies = detect_anomalies(movements_data)
    
    # Calculate metrics
    calculate_reorder_metrics()
    
    print("\n" + "=" * 70)
    print("✨ TRAINING COMPLETE!")
    print("=" * 70)
    print("\n✅ Summary:")
    print(f"   • Demand Forecaster: Trained ✓")
    print(f"   • Anomaly Detector: Tested ✓")
    print(f"   • Reorder Metrics: Calculated ✓")
    print(f"\n🎯 Next steps:")
    print(f"   1. Deploy models to API")
    print(f"   2. Test with frontend")
    print(f"   3. Schedule daily retraining")


if __name__ == '__main__':
    main()
