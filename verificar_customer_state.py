# c:\proyectos de programacion\Mineria de datos\mi_analisis_oilst\verificar_customer_state.py

import pandas as pd
import os

# Cargar el archivo olist_customers.csv
file_path = "olist_customers_dataset1.csv"
# Verificar si el archivo existe
if not os.path.exists(file_path):
    print(f"El archivo no se encuentra en la ruta especificada: {file_path}")
else:
    df = pd.read_csv(file_path)

    # Verificar si la columna 'customer_state' existe
    if 'customer_state' in df.columns:
        print("La columna 'customer_state' existe en olist_customers.")
    else:
        print("La columna 'customer_state' no existe en olist_customers.")