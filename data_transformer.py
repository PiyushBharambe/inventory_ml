"""
Transform Online Retail II dataset to our database schema
"""

import os
import sys
import django
import pandas as pd
import numpy as np
from datetime import datetime

# Setup Django
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'inventory_system.settings')
django.setup()

from core.models import Product, Location, SalesTransaction, InventoryMovement
from django.contrib.auth.models import User


def read_online_retail_data(file_path):
    """Read Online Retail II Excel file"""
    print("📖 Reading Online Retail II data...")
    
    try:
        # Read all sheets or first sheet
        xls = pd.ExcelFile(file_path)
        print(f"   Available sheets: {xls.sheet_names}")
        
        # Read first sheet (usually contains data)
        df = pd.read_excel(file_path, sheet_name=0)
        print(f"✅ Read {len(df)} rows from dataset")
        print(f"   Columns: {list(df.columns)}")
        
        return df
    except Exception as e:
        print(f"❌ Error reading file: {e}")
        return None


def create_locations(df):
    """Create locations from Country column"""
    print("\n📍 Creating locations...")
    
    countries = df['Country'].unique()
    location_map = {}
    
    for idx, country in enumerate(countries[:10], 1):  # Limit to 10 locations
        location, created = Location.objects.get_or_create(
            name=str(country),
            defaults={
                'location_type': 'store',
                'country': str(country),
                'is_active': True
            }
        )
        location_map[country] = location
        
        if created:
            print(f"   ✓ Created: {country}")
    
    print(f"✅ Total locations: {len(location_map)}")
    return location_map


def create_products(df):
    """Create products from Description column"""
    print("\n📦 Creating products...")
    
    descriptions = df['Description'].dropna().unique()
    product_map = {}
    
    for idx, desc in enumerate(descriptions[:100], 1):  # Limit to 100 products
        try:
            sku = f"SKU-{idx:05d}"
            
            product, created = Product.objects.get_or_create(
                sku=sku,
                defaults={
                    'name': str(desc)[:255],
                    'category': 'Retail',
                    'unit_price': 0,
                    'lead_time_days': 7,
                    'is_active': True
                }
            )
            product_map[desc] = product
            
            if created and idx % 20 == 0:
                print(f"   ✓ Created {idx} products...")
        except Exception as e:
            print(f"   ✗ Error with '{desc}': {e}")
            continue
    
    print(f"✅ Total products: {len(product_map)}")
    return product_map


def load_sales_transactions(df, product_map, location_map):
    """Load sales transactions into database"""
    print("\n📊 Loading sales transactions...")
    
    # Filter out cancelled orders (Quantity < 0)
    df_sales = df[df['Quantity'] > 0].copy()
    
    batch = []
    batch_size = 500
    count = 0
    admin_user = User.objects.first()
    
    for _, row in df_sales.iterrows():
        try:
            # Skip if product or location not in map
            if row['Description'] not in product_map or row['Country'] not in location_map:
                continue
            
            product = product_map[row['Description']]
            location = location_map[row['Country']]
            
            # Parse date
            try:
                transaction_date = pd.to_datetime(row['InvoiceDate'])
            except:
                continue
            
            transaction = SalesTransaction(
                transaction_id=f"{row['InvoiceNo']}-{row.name}",
                product=product,
                location=location,
                quantity_sold=int(row['Quantity']),
                price=float(row['Price']) if row['Price'] > 0 else 0,
                transaction_date=transaction_date,
                recorded_by=admin_user
            )
            batch.append(transaction)
            count += 1
            
            if len(batch) >= batch_size:
                SalesTransaction.objects.bulk_create(batch, ignore_conflicts=True)
                print(f"   ✓ Loaded {count} transactions...")
                batch = []
                
                if count >= 10000:  # Limit total transactions
                    break
        
        except Exception as e:
            continue
    
    # Create remaining
    if batch:
        SalesTransaction.objects.bulk_create(batch, ignore_conflicts=True)
    
    print(f"✅ Loaded {count} sales transactions")
    return count


def create_inventory_movements(sales_count):
    """Create inventory movements from sales transactions"""
    print("\n📈 Creating inventory movements...")
    
    sales = SalesTransaction.objects.all()[:sales_count]
    batch = []
    batch_size = 500
    count = 0
    
    for sale in sales:
        try:
            movement = InventoryMovement(
                product=sale.product,
                location=sale.location,
                movement_type='sale',
                quantity_change=-sale.quantity_sold,
                previous_quantity=sale.quantity_sold + 100,
                new_quantity=100,
                created_at=sale.transaction_date,
            )
            batch.append(movement)
            count += 1
            
            if len(batch) >= batch_size:
                InventoryMovement.objects.bulk_create(batch, ignore_conflicts=True)
                print(f"   ✓ Created {count} movements...")
                batch = []
        
        except Exception as e:
            continue
    
    if batch:
        InventoryMovement.objects.bulk_create(batch, ignore_conflicts=True)
    
    print(f"✅ Created {count} inventory movements")
    return count


def main():
    """Main data transformation pipeline"""
    print("=" * 70)
    print("🚀 TRANSFORMING ONLINE RETAIL II DATA TO DATABASE")
    print("=" * 70)
    
    # File path
    data_file = './data/online_retail_II.xlsx'
    
    if not os.path.exists(data_file):
        print(f"❌ File not found: {data_file}")
        return
    
    # Read data
    df = read_online_retail_data(data_file)
    if df is None:
        return
    
    # Show sample data
    print("\n📋 Sample data:")
    print(df.head())
    print(f"\n📊 Dataset shape: {df.shape}")
    
    # Create locations
    location_map = create_locations(df)
    
    # Create products
    product_map = create_products(df)
    
    # Load sales
    sales_count = load_sales_transactions(df, product_map, location_map)
    
    # Create inventory movements
    movements_count = create_inventory_movements(sales_count)
    
    print("\n" + "=" * 70)
    print("✨ DATA TRANSFORMATION COMPLETE!")
    print("=" * 70)
    print(f"\n✅ Summary:")
    print(f"   • Locations: {len(location_map)}")
    print(f"   • Products: {len(product_map)}")
    print(f"   • Sales Transactions: {sales_count}")
    print(f"   • Inventory Movements: {movements_count}")
    print(f"\n🎯 Ready for ML training!")
    print(f"📂 Data loaded into PostgreSQL")


if __name__ == '__main__':
    main()
