
import pymysql
import os
from getpass import getpass


def get_connection():
    """Create MySQL database connection."""

    password = os.getenv("MYSQL_PASSWORD")

    if not password:
        password = getpass("Enter MySQL password: ")

    connection = pymysql.connect(
        host="localhost",
        user="root",
        password=password,
        database="supply_chain_risk_db",
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor
    )

    return connection


def test_connection():
    """Verify MySQL connection."""

    connection = None

    try:
        connection = get_connection()

        with connection.cursor() as cursor:
            cursor.execute("SELECT DATABASE() AS database_name")
            result = cursor.fetchone()

        print("MySQL connection successful!")
        print("Database:", result["database_name"])

        return True

    except Exception as error:
        print("MySQL connection failed:", error)
        return False

    finally:
        if connection:
            connection.close()


def get_total_orders():
    """Get total historical orders."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT COUNT(*) AS total FROM orders"
            )
            return cursor.fetchone()["total"]

    finally:
        connection.close()


def get_country_analytics():
    """Get country-wise historical risk analytics."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT
                    country_name,
                    total_orders,
                    total_risky_orders,
                    risk_percentage
                FROM countries
                ORDER BY total_orders DESC
            """)

            return cursor.fetchall()

    finally:
        connection.close()


def save_prediction(
    order_id,
    late_delivery_risk,
    risk_probability,
    prediction_status,
    model_name
):
    """Save a new prediction into prediction_history."""

    connection = get_connection()

    try:
        with connection.cursor() as cursor:
            cursor.execute("""
                INSERT INTO prediction_history (
                    order_id,
                    late_delivery_risk,
                    risk_probability,
                    prediction_status,
                    model_name
                )
                VALUES (%s, %s, %s, %s, %s)
            """, (
                order_id,
                late_delivery_risk,
                risk_probability,
                prediction_status,
                model_name
            ))

        connection.commit()
        return True

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()
