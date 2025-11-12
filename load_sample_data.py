"""
Load generated sample data into PostgreSQL database
"""

import os
import django
import pandas as pd
from datetime import datetime

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'inventory_system.settings')
django.setup()

from core.models import SalesTransaction, InventoryMovement, Product, Location
from django.contrib.auth.models import User


def load_locations(locations_df):
    """Load location data into database"""
    print("📍 Loading locations...")
    
    for _, row in locations_df.iterrows():
        location, created = Location.objects.get_or_create(
            id=row['location_id'],
            defaults={
                'name': row['name'],
                'location_type': row['location_type'],
                'city': row['city'],
                'is_active': True
            }
        )
        if created:
            print(f"   ✓ Created: {location.name}")
    
    print(f"✅ Loaded {len(locations_df)} locations\n")


def load_products(products_df):
    """Load product data into database"""
    print("📦 Loading products...")
    
    # Get or create default supplier (you may need to adjust this)
    for _, row in products_df.iterrows():
        product, created = Product.objects.get_or_create(
            sku=row['product_id'],
            defaults={
                'name': row['name'],
                'category': row['category'],
                'unit_price': row['unit_price'],
                'lead_time_days': row['lead_time_days'],
                'is_active': True
            }
        )
        if created:
            print(f"   ✓ Created: {product.name}")
    
    print(f"✅ Loaded {len(products_df)} products\n")


def load_sales_transactions(sales_df):
    """Load sales transaction data into database"""
    print("📊 Loading sales transactions...")
    
    count = 0
    batch = []
    batch_size = 100
    
    for _, row in sales_df.iterrows():
        try:
            product = Product.objects.get(sku=row['product_id'])
            location = Location.objects.get(id=row['location_id'])
            
            transaction = SalesTransaction(
                transaction_id=row['transaction_id'],
                product=product,
                location=location,
                quantity_sold=int(row['quantity_sold']),
                price=float(row['unit_price']),
                transaction_date=pd.to_datetime(row['transaction_date']),
                recorded_by=User.objects.first()  # Use first user (admin)
            )
            batch.append(transaction)
            count += 1
            
            # Bulk create every 100 records
            if len(batch) >= batch_size:
                SalesTransaction.objects.bulk_create(batch, ignore_conflicts=True)
                print(f"   ✓ Loaded {count} transactions...")
                batch = []
        
        except (Product.DoesNotExist, Location.DoesNotExist) as e:
            print(f"   ✗ Skipped row: {e}")
            continue
    
    # Create remaining records
    if batch:
        SalesTransaction.objects.bulk_create(batch, ignore_conflicts=True)
    
    print(f"✅ Loaded {count} sales transactions\n")


def load_inventory_movements(movements_df):
    """Load inventory movement data into database"""
    print("📈 Loading inventory movements...")
    
    count = 0
    batch = []
    batch_size = 100
    
    for _, row in movements_df.iterrows():
        try:
            product = Product.objects.get(sku=row['product_id'])
            location = Location.objects.get(id=row['location_id'])
            
            movement = InventoryMovement(
                product=product,
                location=location,
                movement_type=row['movement_type'],
                quantity_change=int(row['quantity_change']),
                previous_quantity=int(row['previous_quantity']),
                new_quantity=int(row['new_quantity']),
                created_at=pd.to_datetime(row['movement_date']),
            )
            batch.append(movement)
            count += 1
            
            # Bulk create every 100 records
            if len(batch) >= batch_size:
                InventoryMovement.objects.bulk_create(batch, ignore_conflicts=True)
                print(f"   ✓ Loaded {count} movements...")
                batch = []
        
        except (Product.DoesNotExist, Location.DoesNotExist) as e:
            print(f"   ✗ Skipped row: {e}")
            continue
    
    # Create remaining records
    if batch:
        InventoryMovement.objects.bulk_create(batch, ignore_conflicts=True)
    
    print(f"✅ Loaded {count} inventory movements\n")


def main():
    """Load all data into database"""
    print("=" * 60)
    print("🚀 LOADING SAMPLE DATA INTO DATABASE")
    print("=" * 60)
    print()
    
    # Check if data files exist
    datasets_dir = './ml_models/datasets'
    if not os.path.exists(datasets_dir):
        print("❌ Error: datasets directory not found!")
        print(f"   Run: python ml_models/generate_sample_data.py")
        return
    
    # Load CSV files
    try:
        locations_df = pd.read_csv(f'{datasets_dir}/locations.csv')
        products_df = pd.read_csv(f'{datasets_dir}/products.csv')
        sales_df = pd.read_csv(f'{datasets_dir}/sales_transactions.csv')
        movements_df = pd.read_csv(f'{datasets_dir}/inventory_movements.csv')
        
        print(f"✅ Read CSV files from {datasets_dir}\n")
    except FileNotFoundError as e:
        print(f"❌ Error reading CSV: {e}")
        print(f"   Make sure you ran: python ml_models/generate_sample_data.py")
        return
    
    # Load into database
    load_locations(locations_df)
    load_products(products_df)
    load_sales_transactions(sales_df)
    load_inventory_movements(movements_df)
    
    print("=" * 60)
    print("✨ DATA LOADING COMPLETE!")
    print("=" * 60)
    print("\n✅ Database ready for ML training!")
    print("📊 You can now:")
    print("   1. Train demand forecaster")
    print("   2. Detect anomalies")
    print("   3. Calculate reorder points")


if __name__ == '__main__':
    main()
