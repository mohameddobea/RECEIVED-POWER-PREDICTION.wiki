
# Define your tolerance level for accuracy calculation
tolerance = 0.10  # 10% tolerance

# Define the features and target
X = data[['Azimuth', 'Dis_Serving', 'RSRQ']]
y = data['RSRP']
