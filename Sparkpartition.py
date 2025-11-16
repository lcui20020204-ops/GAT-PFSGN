from pyspark import SparkContext
from skimage.measure import regionprops
import time
from skimage import io
import cv2
from skimage.segmentation import slic
from skimage.segmentation import mark_boundaries
from skimage.util import img_as_float
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance
import os

start = time.time()

# Initialize SparkContext
sc = SparkContext(appName="ImageSegmentation")


def evaluate_segmentation(image, compactness):
    # Segment image with given compactness
    segments = slic(image, n_segments=40, compactness=compactness)

    # Calculate superpixel size statistics
    props = regionprops(segments)
    sizes = [prop.area for prop in props]

    max_size = max(sizes)
    avg_size = sum(sizes) / len(sizes)
    ratio = max_size / avg_size

    return (compactness, max_size, avg_size, ratio)


# Load image
image_path = r'D:/Mydata/data3.tif'
image = cv2.imread(image_path)

# Create RDD with compactness parameters
compactness_values = range(1, 30)
compactness_rdd = sc.parallelize(compactness_values)

# Find best compactness with minimum ratio
min_ratio = float('inf')
best_compactness = None
for compactness, max_size, avg_size, ratio in compactness_rdd.map(lambda x: evaluate_segmentation(image, x)).collect():
    if ratio < min_ratio:
        min_ratio = ratio
        best_compactness = compactness

# Output results for each compactness parameter
for compactness, max_size, avg_size, ratio in compactness_rdd.map(lambda x: evaluate_segmentation(image, x)).collect():
    print(f"Compactness: {compactness}, Max size: {max_size}, Avg size: {avg_size}, Ratio: {ratio}")

print(f"Minimum ratio: {min_ratio}")

# Perform segmentation with optimal parameters
segments = slic(image, n_segments=30000, compactness=10)
print("Unique segments:", np.unique(segments))

# Display SLIC output
fig = plt.figure('Superpixels')
ax = fig.add_subplot(1, 1, 1)
out = mark_boundaries(img_as_float(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), segments)
ax.imshow(out)
plt.axis("off")
plt.show()

# Collect ratios as column vector
ratios = []
for compactness, max_size, avg_size, ratio in compactness_rdd.map(lambda x: evaluate_segmentation(image, x)).collect():
    ratios.append(round(ratio, 3))

ratios_vector = np.array(ratios).reshape(-1, 1)
print("Ratio column vector:")
print(ratios_vector)

sc.stop()

end = time.time()
print(f"Runtime: {end - start} seconds")

