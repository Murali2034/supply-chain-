
import csv
import getpass
from pathlib import Path
from datetime import datetime
from decimal import Decimal
import pymysql

# ==========================================
# CONFIGURATION
# ==========================================

CSV_FILE = Path("data/processed/dataco_cleaned.csv")
BATCH_SIZE = 1000

# CSV column name : MySQL column name
COLUMN_MAP = {
    "Type": "type",
    "Days for shipping (real)": "days_for_shipping_real",
    "Days for shipment (scheduled)": "days_for_shipment_scheduled",
    "Benefit per order": "benefit_per_order",
    "Sales per customer": "sales_per_customer",
    "Delivery Status": "delivery_status",
    "Late_delivery_risk": "late_delivery_risk",
    "Category Id": "category_id",
    "Category Name": "category_name",
    "Customer City": "customer_city",
    "Customer Country": "customer_country",
    "Customer Id": "customer_id",
    "Customer Segment": "customer_segment",
    "Customer State": "customer_state",
    "Department Id": "department_id",
    "Department Name": "department_name",
    "Latitude": "latitude",
    "Longitude": "longitude",
    "Market": "market",
    "Order City": "order_city",
    "Order Country": "order_country",
    "Order Customer Id": "order_customer_id",
    "order date (DateOrders)": "order_date",
    "Order Id": "order_id",
    "Order Item Cardprod Id": "order_item_cardprod_id",
    "Order Item Discount": "order_item_discount",
    "Order Item Discount Rate": "order_item_discount_rate",
    "Order Item Id": "order_item_id",
    "Order Item Product Price": "order_item_product_price",
    "Order Item Profit Ratio": "order_item_profit_ratio",
    "Order Item Quantity": "order_item_quantity",
    "Sales": "sales",
    "Order Item Total": "order_item_total",
    "Order Profit Per Order": "order_profit_per_order",
    "Order Region": "order_region",
    "Order State": "order_state",
    "Order Status": "order_status",
    "Product Card Id": "product_card_id",
    "Product Category Id": "product_category_id",
    "Product Name": "product_name",
    "Product Price": "product_price",
    "Product Status": "product_status",
    "shipping date (DateOrders)": "shipping_date",
    "Shipping Mode": "shipping_mode"
}

TARGET_COLUMNS = [
    "order_item_id",
    "order_id",
    "type",
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "benefit_per_order",
    "sales_per_customer",
    "delivery_status",
    "late_delivery_risk",
    "category_id",
    "category_name",
    "customer_city",
    "customer_country",
    "customer_id",
    "customer_segment",
    "customer_state",
    "department_id",
    "department_name",
    "latitude",
    "longitude",
    "market",
    "order_city",
    "order_country",
    "order_customer_id",
    "order_date",
    "order_item_cardprod_id",
    "order_item_discount",
    "order_item_discount_rate",
    "order_item_product_price",
    "order_item_profit_ratio",
    "order_item_quantity",
    "sales",
    "order_item_total",
    "order_profit_per_order",
    "order_region",
    "order_state",
    "order_status",
    "product_card_id",
    "product_category_id",
    "product_name",
    "product_price",
    "product_status",
    "shipping_date",
    "shipping_mode"
]

INTEGER_COLUMNS = {
    "order_item_id", "order_id",
    "days_for_shipping_real",
    "days_for_shipment_scheduled",
    "late_delivery_risk", "category_id",
    "customer_id", "department_id",
    "order_customer_id", "order_item_cardprod_id",
    "order_item_quantity", "product_card_id",
    "product_category_id", "product_status"
}

DECIMAL_COLUMNS = {
    "benefit_per_order", "sales_per_customer",
    "latitude", "longitude", "order_item_discount",
    "order_item_discount_rate",
    "order_item_product_price",
    "order_item_profit_ratio", "sales",
    "order_item_total", "order_profit_per_order",
    "product_price"
}

DATE_COLUMNS = {"order_date", "shipping_date"}


def convert_value(value, column):

    value = value.strip()

    if value == "" or value.lower() in ("null", "none", "nan"):
        return None

    if column in INTEGER_COLUMNS:
        return int(float(value))

    if column in DECIMAL_COLUMNS:
        return Decimal(value)

    if column in DATE_COLUMNS:

        date_formats = [
            "%m/%d/%Y %H:%M",
            "%m/%d/%Y %H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M",
            "%Y-%m-%d"
        ]

        for fmt in date_formats:
            try:
                return datetime.strptime(value, fmt)
            except ValueError:
                pass

        raise ValueError(
            f"Invalid date in {column}: {value}"
        )

    return value


def main():

    connection = None

    try:

        if not CSV_FILE.exists():
            raise FileNotFoundError(
                f"CSV not found: {CSV_FILE}"
            )

        print("CSV file found.")

        password = getpass.getpass(
            "Enter MySQL root password: "
        )

        connection = pymysql.connect(
            host="localhost",
            user="root",
            password=password,
            database="supply_chain_risk_db",
            charset="utf8mb4",
            autocommit=False
        )

        print("MySQL connected successfully.")

        cursor = connection.cursor()

        cursor.execute(
            "SELECT COUNT(*) FROM orders"
        )

        existing_count = cursor.fetchone()[0]

        if existing_count != 0:
            raise ValueError(
                f"Orders table already contains {existing_count} records. "
                "Import stopped to prevent duplicates."
            )

        # Check target table columns
        cursor.execute(
            """
            SELECT COLUMN_NAME
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = 'supply_chain_risk_db'
              AND TABLE_NAME = 'orders'
            """
        )

        database_columns = {
            row[0] for row in cursor.fetchall()
        }

        if set(TARGET_COLUMNS) != database_columns:
            raise ValueError(
                "MySQL table columns do not match the import script."
            )

        # Build INSERT query
        column_names = ", ".join(
            f"`{column}`" for column in TARGET_COLUMNS
        )

        placeholders = ", ".join(
            ["%s"] * len(TARGET_COLUMNS)
        )

        insert_query = (
            f"INSERT INTO orders ({column_names}) "
            f"VALUES ({placeholders})"
        )

        reverse_map = {
            mysql_column: csv_column
            for csv_column, mysql_column in COLUMN_MAP.items()
        }

        total = 0
        batch = []

        with open(
            CSV_FILE,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            headers = reader.fieldnames or []

            if len(headers) != 44:
                raise ValueError(
                    f"Expected 44 CSV columns, found {len(headers)}"
                )

            if len(set(headers)) != 44:
                raise ValueError(
                    "Duplicate CSV headers found."
                )

            if set(headers) != set(COLUMN_MAP.keys()):
                missing = set(COLUMN_MAP.keys()) - set(headers)
                extra = set(headers) - set(COLUMN_MAP.keys())

                raise ValueError(
                    f"CSV header mismatch. Missing: {missing}; Extra: {extra}"
                )

            if len(reverse_map) != 44:
                raise ValueError(
                    "Duplicate MySQL destination mapping found."
                )

            for row in reader:

                values = []

                for mysql_column in TARGET_COLUMNS:

                    csv_column = reverse_map[mysql_column]

                    value = convert_value(
                        row[csv_column],
                        mysql_column
                    )

                    values.append(value)

                batch.append(tuple(values))

                if len(batch) == BATCH_SIZE:

                    cursor.executemany(
                        insert_query,
                        batch
                    )

                    total += len(batch)
                    print(f"Processed: {total} records")

                    batch.clear()

            if batch:

                cursor.executemany(
                    insert_query,
                    batch
                )

                total += len(batch)

        # Commit only after complete successful import
        connection.commit()

        cursor.execute(
            "SELECT COUNT(*) FROM orders"
        )

        final_count = cursor.fetchone()[0]

        print("\n========== IMPORT SUCCESS ==========")
        print("Records processed:", total)
        print("Records in MySQL:", final_count)

        if final_count != total:
            print("WARNING: Record count mismatch.")

        cursor.close()

    except Exception as error:

        if connection:
            connection.rollback()

        print("\n========== IMPORT FAILED ==========")
        print("Error:", error)
        print("Transaction rolled back.")

    finally:

        if connection:
            connection.close()


if __name__ == "__main__":
    main()
