import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import seaborn as sns

# Set plot style
sns.set(style="whitegrid")

# Plot each feature against RSRP
features = ['Azimuth', 'Dis_Serving', 'RSRQ', 'RS SINR Carrier 1']
target = 'RSRP'

for feature in features:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=data, x=feature, y=target, hue=target, palette='viridis', legend=None)
    plt.title(f'The Effect of {feature} on RSRP')
    plt.xlabel(feature)
    plt.ylabel('RSRP')
    plt.show()
![2](https://github.com/mohameddobea/RECEIVED-POWER-PREDICTION/assets/74762084/df9c7127-f461-481f-923f-b1af11617268)
