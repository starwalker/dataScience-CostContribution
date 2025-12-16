import sqlalchemy
import pyodbc
import os

# set up parameters
execution_script = 'python production_shaps.py'
write_table = '[contributionMarginShap]'

# connect the to the data base
engine = sqlalchemy.create_engine("mssql+pyodbc://" + dsn)
conn = engine.connect()

# get the number of rows
n_rows_before = conn.execute('SELECT COUNT(*) FROM ' + write_table)
print('table has ', n_rows_before)

# drop the top 10 rows
conn.execute('DELETE TOP (10) FROM ' + write_table)
n_rows = conn.execute('SELECT COUNT(*) FROM ' + write_table)
print('table has ', n_rows, ' after dropping top 10')

# excetute production script
os.system(execution_script)

# check to see if the updates came across
n_rows_after = conn.execute('SELECT COUNT(*) FROM ' + write_table)
print('table has ', n_rows, ' production script')

conn.close()
if n_rows_after == n_rows_before:
    print('rows match success!!!')
