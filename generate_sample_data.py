"""
Generate realistic sample sales and inventory data for ML training
No Kaggle download needed - creates synthetic but realistic data
"""

import random
import pandas as pd
from datetime import datetime, timedelta
import os


def generate_sales_transactions(days=180, transactions_per_day=50):
    """
    Generate realistic sales transaction data
    
    Args:
        days: Number of days of historical data (default 6 months)
        transactions_per_day: Average transactions per day
    
    Returns:
        DataFrame with sales data
    """
    print(f"📊 Generating {days} days of sales transactions...")
    
    data = []
    start_date = datetime.now() - timedelta(days=days)
    
    # Product categories and locations
    locations = ['Store-01', 'Store-02', 'Store-03', 'Warehouse-01']
    products = ['SKU-001', 'SKU-002', 'SKU-003', 'SKU-004', 'SKU-005']
    categories = ['Electronics', 'Clothing', 'Food', 'Home', 'Sports']
    
    for day in range(days):
        current_date = start_date + timedelta(days=day)
        
        # More transactions on weekends (realistic pattern)
        is_weekend = current_date.weekday() >= 5
        daily_transactions = transactions_per_day * (1.3 if is_weekend else 1.0)
        
        for _ in range(int(daily_transactions)):
            transaction = {
                'transaction_date': current_date,
                'transaction_id': f"TXN-{current_date.strftime('%Y%m%d')}-{random.randint(1000, 9999)}",
                'product_id': random.choice(products),
                'location_id': random.choice(locations),
                'category': random.choice(categories),
                'quantity_sold': random.randint(1, 10),
                'unit_price': round(random.uniform(10, 500), 2),
            }
            data.append(transaction)
    
    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} transactions")
    return df


def generate_inventory_movements(days=180, movements_per_day=20):
    """
    Generate inventory movement data (purchases, sales, adjustments)
    
    Args:
        days: Number of days of historical data
        movements_per_day: Average movements per day
    
    Returns:
        DataFrame with inventory movements
    """
    print(f"📊 Generating {days} days of inventory movements...")
    
    data = []
    start_date = datetime.now() - timedelta(days=days)
    
    locations = ['Store-01', 'Store-02', 'Store-03', 'Warehouse-01']
    products = ['SKU-001', 'SKU-002', 'SKU-003', 'SKU-004', 'SKU-005']
    movement_types = ['sale', 'purchase_received', 'stock_count', 'transfer', 'damage']
    
    for day in range(days):
        current_date = start_date + timedelta(days=day)
        
        for _ in range(movements_per_day):
            movement_type = random.choice(movement_types)
            
            # Adjust quantity based on movement type
            if movement_type == 'sale':
                quantity_change = -random.randint(1, 15)
            elif movement_type == 'purchase_received':
                quantity_change = random.randint(20, 100)
            elif movement_type == 'damage':
                quantity_change = -random.randint(1, 5)
            else:
                quantity_change = random.randint(-10, 10)
            
            # Occasionally create anomalies (unrealistic movements)
            if random.random() < 0.05:  # 5% anomaly rate
                quantity_change *= random.randint(3, 10)  # Exaggerate the quantity
            
            movement = {
                'movement_date': current_date,
                'product_id': random.choice(products),
                'location_id': random.choice(locations),
                'movement_type': movement_type,
                'quantity_change': quantity_change,
                'previous_quantity': random.randint(10, 500),
            }
            movement['new_quantity'] = movement['previous_quantity'] + quantity_change
            data.append(movement)
    
    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} inventory movements")
    return df


def generate_product_master():
    """
    Generate product master data
    
    Returns:
        DataFrame with product info
    """
    print("📊 Generating product master data...")
    
    data = [
        {'product_id': 'SKU-001', 'name': 'Laptop', 'category': 'Electronics', 
         'unit_price': 999.99, 'supplier_id': 'SUP-001', 'lead_time_days': 7},
        {'product_id': 'SKU-002', 'name': 'T-Shirt', 'category': 'Clothing', 
         'unit_price': 29.99, 'supplier_id': 'SUP-002', 'lead_time_days': 14},
        {'product_id': 'SKU-003', 'name': 'Coffee Beans', 'category': 'Food', 
         'unit_price': 12.99, 'supplier_id': 'SUP-003', 'lead_time_days': 3},
        {'product_id': 'SKU-004', 'name': 'Bed Sheet', 'category': 'Home', 
         'unit_price': 49.99, 'supplier_id': 'SUP-004', 'lead_time_days': 10},
        {'product_id': 'SKU-005', 'name': 'Running Shoes', 'category': 'Sports', 
         'unit_price': 129.99, 'supplier_id': 'SUP-005', 'lead_time_days': 7},
    ]
    
    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} products")
    return df


def generate_locations():
    """
    Generate locations (stores/warehouses)
    
    Returns:
        DataFrame with location info
    """
    print("📊 Generating location data...")
    
    data = [
        {'location_id': 'Store-01', 'name': 'Downtown Store', 'location_type': 'store', 'city': 'New York'},
        {'location_id': 'Store-02', 'name': 'Mall Store', 'location_type': 'store', 'city': 'Los Angeles'},
        {'location_id': 'Store-03', 'name': 'Airport Store', 'location_type': 'store', 'city': 'Chicago'},
        {'location_id': 'Warehouse-01', 'name': 'Central Warehouse', 'location_type': 'warehouse', 'city': 'Dallas'},
    ]
    
    df = pd.DataFrame(data)
    print(f"✅ Generated {len(df)} locations")
    return df


def save_to_csv(directory='./ml_models/datasets'):
    """
    Save all generated data to CSV files
    
    Args:
        directory: Where to save the CSV files
    """
    print(f"\n💾 Saving data to CSV files...")
    
    # Create directory if not exists
    os.makedirs(directory, exist_ok=True)
    
    # Generate data
    sales_df = generate_sales_transactions(days=180, transactions_per_day=50)
    movements_df = generate_inventory_movements(days=180, movements_per_day=20)
    products_df = generate_product_master()
    locations_df = generate_locations()
    
    # Save to CSV
    sales_file = os.path.join(directory, 'sales_transactions.csv')
    movements_file = os.path.join(directory, 'inventory_movements.csv')
    products_file = os.path.join(directory, 'products.csv')
    locations_file = os.path.join(directory, 'locations.csv')
    
    sales_df.to_csv(sales_file, index=False)
    movements_df.to_csv(movements_file, index=False)
    products_df.to_csv(products_file, index=False)
    locations_df.to_csv(locations_file, index=False)
    
    print(f"✅ sales_transactions.csv ({len(sales_df)} rows)")
    print(f"✅ inventory_movements.csv ({len(movements_df)} rows)")
    print(f"✅ products.csv ({len(products_df)} rows)")
    print(f"✅ locations.csv ({len(locations_df)} rows)")
    
    print(f"\n📁 All files saved to: {os.path.abspath(directory)}")
    
    return {
        'sales': sales_df,
        'movements': movements_df,
        'products': products_df,
        'locations': locations_df
    }


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 GENERATING SAMPLE DATA FOR ML TRAINING")
    print("=" * 60)
    print()
    
    # Generate and save data
    dfs = save_to_csv()
    
    print("\n" + "=" * 60)
    print("✨ DATA GENERATION COMPLETE!")
    print("=" * 60)
    print(f"\n📊 SUMMARY:")
    print(f"   • Sales Transactions: {len(dfs['sales'])} rows (6 months)")
    print(f"   • Inventory Movements: {len(dfs['movements'])} rows (6 months)")
    print(f"   • Products: {len(dfs['products'])} products")
    print(f"   • Locations: {len(dfs['locations'])} locations")
    print(f"\n✅ Ready for ML training!")
    print(f"📂 Location: ./ml_models/datasets/")
