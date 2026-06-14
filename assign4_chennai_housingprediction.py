# -*- coding: utf-8 -*-
"""Assign4_Chennai_HousingPrediction.ipynb
write a python program to draw the 3d plot for the model developed for house price prediction 
"""

# Import necessary libraries
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

# Dummy prediction function (e.g., a simple linear model) that now includes locality and community
def predict_house_price(area, num_bedrooms, locality, community):
    # Mapping for localities (arbitrary factors for demonstration)
    # These factors can be learned from real data in a true model
    locality_map = {'Adyar': 1.2, 'T. Nagar': 1.5, 'Anna Nagar': 1.3, 'Velachery': 0.9, 'OMR': 0.8}
    # Mapping for communities (arbitrary factors for demonstration)
    community_map = {'Gated Community': 1.1, 'Standalone Building': 0.9, 'Apartment Complex': 1.0}

    # Ensure locality and community inputs are iterable for consistent processing
    if not isinstance(locality, (np.ndarray, list)):
        locality = np.array([locality])
    if not isinstance(community, (np.ndarray, list)):
        community = np.array([community])

    # Convert locality and community names to their numerical factors
    # Use .get() with a default of 1.0 to handle potential unknown categories gracefully
    locality_factors = np.array([locality_map.get(loc, 1.0) for loc in locality])
    community_factors = np.array([community_map.get(com, 1.0) for com in community])

    # Simulate a simple linear relationship for demonstration
    # Incorporate locality and community factors multiplicatively for simplicity
    base_price = 5000 * area + 500000 * num_bedrooms + 1000000
    price = base_price * locality_factors * community_factors

    # Add some noise to make it more realistic
    noise = np.random.normal(0, 100000, size=area.shape)
    return price + noise

# Generate synthetic data for Chennai house properties
# Assuming typical ranges for area and bedrooms
np.random.seed(42) # for reproducibility

areas = np.linspace(500, 3000, 50)  # Area in sq ft
num_bedrooms = np.arange(1, 6)      # Number of bedrooms

# Define possible categorical values for new features
possible_localities = ['Adyar', 'T. Nagar', 'Anna Nagar', 'Velachery', 'OMR']
possible_communities = ['Gated Community', 'Standalone Building', 'Apartment Complex']

# Create a meshgrid for 3D plotting for Area and Number of Bedrooms
X, Y = np.meshgrid(areas, num_bedrooms)

# For the surface plot, we need to pick a fixed locality and community
# Let's choose 'T. Nagar' and 'Gated Community' as default for the surface visualization
default_locality = 'T. Nagar'
default_community = 'Gated Community'
# Z will represent the predicted price for these default settings across the meshgrid
Z = predict_house_price(X, Y, default_locality, default_community)

# Convert Z to crores for consistency with the display
Z = Z / 10000000

# For visualization, let's also create some scattered points with varied localities and communities
num_samples = 100
sample_areas = np.random.uniform(500, 3000, num_samples)
sample_num_bedrooms = np.random.randint(1, 6, num_samples)
# Randomly assign localities and communities to the sample data
sample_localities = np.random.choice(possible_localities, num_samples)
sample_communities = np.random.choice(possible_communities, num_samples)

# Calculate sample prices using the new features
sample_prices = predict_house_price(sample_areas, sample_num_bedrooms, sample_localities, sample_communities)

# Convert sample_prices to crores
sample_prices = sample_prices / 10000000

df_sample = pd.DataFrame({
    'Area': sample_areas,
    'Num_Bedrooms': sample_num_bedrooms,
    'Locality': sample_localities,
    'Community': sample_communities, # Community data is included and available for visualization
    'Predicted_Price': sample_prices
})
display(df_sample.head())

# Save the dummy dataset to a CSV file
csv_filename = 'dummy_house_data.csv'
df_sample.to_csv(csv_filename, index=False)
print(f"Dummy dataset saved to {csv_filename}")

# Load the dataset back from the CSV file
loaded_df_sample = pd.read_csv(csv_filename)
print(f"Dummy dataset loaded from {csv_filename}. First 5 rows:")
display(loaded_df_sample.head())

# Create the 3D plot
fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111, projection='3d')

# Plot the surface of the predicted prices (for default_locality and default_community)
ax.plot_surface(X, Y, Z, cmap='cividis', alpha=0.6, label=f'Model Surface (Fixed: {default_locality}, {default_community})')

# To make the surface label appear in the legend
# Creating a dummy proxy artist for the surface
import matplotlib.patches as mpatches
patch = mpatches.Patch(color=plt.cm.cividis(0.5), label=f'Model Surface (Fixed: {default_locality}, {default_community})')

# Plot scattered points for better visualization of individual predictions
# Color points by Locality to visualize its impact

# Get unique localities for coloring
unique_localities = df_sample['Locality'].unique()
colors = plt.cm.get_cmap('tab10', len(unique_localities))

scatter_handles = []
for i, locality in enumerate(unique_localities):
    subset = df_sample[df_sample['Locality'] == locality]
    sc = ax.scatter(subset['Area'], subset['Num_Bedrooms'], subset['Predicted_Price'],
               c=[colors(i)], marker='o', label=f'Predictions ({locality})', s=50, alpha=0.9)
    scatter_handles.append(sc)

# Set labels and title
ax.set_xlabel('Area (sq ft)', labelpad=15)
ax.set_ylabel('Number of Bedrooms', labelpad=15)
ax.set_zlabel('Predicted House Price (INR in Crores)', labelpad=15)
ax.set_title('3D Plot of House Price Prediction by Locality (Chennai, 2026 Q3)', pad=20)

# Adjust the view angle for better perspective (optional)
ax.view_init(elev=20, azim=45)

# Combine legend handles for surface and scatter points
ax.legend(handles=[patch] + scatter_handles)

plt.tight_layout()
plt.show()