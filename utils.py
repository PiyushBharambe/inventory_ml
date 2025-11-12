"""
Utility functions for ML models
"""
from datetime import datetime, timedelta


def get_recent_sales(sales_transactions, days=90):
    """
    Get sales data from last N days

    Args:
        sales_transactions: QuerySet of SalesTransaction objects
        days: Number of days to look back

    Returns:
        List of dicts with date and quantity
    """
    cutoff_date = datetime.now() - timedelta(days=days)

    recent = sales_transactions.filter(
        transaction_date__gte=cutoff_date
    ).values('transaction_date', 'quantity_sold')

    return [{
        'date': item['transaction_date'],
        'quantity': item['quantity_sold']
    } for item in recent]


def get_inventory_movements_for_period(movements, days=90):
    """
    Get inventory movements from last N days

    Args:
        movements: QuerySet of InventoryMovement objects
        days: Number of days to look back

    Returns:
        List of dicts with movement details
    """
    cutoff_date = datetime.now() - timedelta(days=days)

    recent = movements.filter(
        created_at__gte=cutoff_date
    ).values('quantity_change', 'movement_type', 'product_id', 'location_id')

    return list(recent)


def calculate_avg_daily_sales(sales_transactions, days=30):
    """
    Calculate average daily sales for a product

    Args:
        sales_transactions: QuerySet of SalesTransaction objects
        days: Period in days

    Returns:
        Average quantity per day
    """
    cutoff_date = datetime.now() - timedelta(days=days)

    total = sales_transactions.filter(
        transaction_date__gte=cutoff_date
    ).values_list('quantity_sold', flat=True).sum() or 0

    return total / days if days > 0 else 0


def calculate_reorder_point(avg_daily_sales, lead_time_days, safety_stock=10):
    """
    Calculate reorder point for a product

    Formula: (Average Daily Sales × Lead Time in Days) + Safety Stock

    Args:
        avg_daily_sales: Average units sold per day
        lead_time_days: Days to receive stock from supplier
        safety_stock: Buffer stock for unexpected demand

    Returns:
        Reorder point quantity
    """
    reorder_point = (avg_daily_sales * lead_time_days) + safety_stock
    return max(1, int(reorder_point))


def calculate_economic_order_quantity(annual_demand, order_cost, holding_cost):
    """
    Calculate Economic Order Quantity (EOQ)

    Formula: EOQ = √(2×D×S / H)
    Where:
        D = Annual demand in units
        S = Cost per order
        H = Holding cost per unit per year

    Args:
        annual_demand: Total units needed per year
        order_cost: Cost to place one order
        holding_cost: Cost to hold one unit per year

    Returns:
        Optimal order quantity
    """
    if holding_cost <= 0:
        return max(1, int(annual_demand / 12))

    eoq = ((2 * annual_demand * order_cost) / holding_cost) ** 0.5
    return max(1, int(eoq))
