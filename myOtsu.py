import cv2
import numpy as np
import time
import rasterio
import geopandas as gpd
from numba import jit
import os


@jit(nopython=True)
def threshold_integral(input_mat, integral_img, T=0.15):
    """Adaptive threshold using integral image"""
    output_mat = np.zeros(input_mat.shape, dtype=np.uint8)
    nRows, nCols = input_mat.shape
    s2 = int(max(nRows, nCols) / 32)  # Window size

    for i in range(nRows):
        y1 = max(0, i - s2)
        y2 = min(nRows - 1, i + s2)
        for j in range(nCols):
            x1 = max(0, j - s2)
            x2 = min(nCols - 1, j + s2)
            count = (x2 - x1) * (y2 - y1)
            sum_val = integral_img[y2][x2] - integral_img[y2][x1] - integral_img[y1][x2] + integral_img[y1][x1]
            if int(input_mat[i][j] * count) < int(sum_val * (1.0 - T)):
                output_mat[i][j] = 255
    return output_mat


def save_geotiff(array, output_path, transform, crs):
    """Save array as GeoTIFF with spatial reference"""
    if os.path.exists(output_path):
        os.remove(output_path)

    with rasterio.open(
            output_path, 'w',
            driver='GTiff',
            height=array.shape[0],
            width=array.shape[1],
            count=1,
            dtype=rasterio.uint8,
            crs=crs.to_proj4(),
            transform=transform
    ) as dst:
        dst.write(array, 1)


if __name__ == '__main__':
    # Load image with spatial reference
    tif_path = r'D:\Mydata\data3\data3rvi.tif'
    with rasterio.open(tif_path) as src:
        image = src.read(1).astype(np.uint8)
        transform = src.transform
        crs = gpd.GeoSeries(crs=src.crs).crs

    print(f"CRS: {crs}")

    # OTSU thresholding
    _, otsu = cv2.threshold(image, 0, 255, cv2.THRESH_OTSU)
    otsu_path = r'D:\Mydata\data3\data3otsuresults-rvi.tif'
    save_geotiff(otsu, otsu_path, transform, crs)

    # Integral image thresholding
    time_start = time.time()
    integral_img = cv2.integral(image)
    print(f'Integral image computation: {time.time() - time_start:.3f}s')

    time_start = time.time()
    thresh = threshold_integral(image, integral_img)
    print(f'Integral thresholding: {time.time() - time_start:.3f}s')

    integral_path = r'D:\Mydata\data3\data3integral_results-rvi.tif'
    save_geotiff(thresh, integral_path, transform, crs)

    # Display results
    cv2.namedWindow('OTSU threshold', 0)
    cv2.imshow('OTSU threshold', otsu)
    cv2.namedWindow('Integral threshold', 0)
    cv2.imshow('Integral threshold', thresh)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
