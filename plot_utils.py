import cartopy.crs as ccrs
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors
import numpy as np


def plot_map(arr,fac,title):
    fig = plt.figure(figsize=(15, 7.5))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.set_title(title)
    img=ax.imshow(arr*fac,cmap='jet',vmin=max((arr.mean()-3*arr.std()),arr.min())*fac,\
              vmax=min((arr.mean()+3*arr.std()),arr.max())*fac,transform=ccrs.PlateCarree())
    gl=ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,linewidth=0.5, color='black', linestyle='--',\
            x_inline=False,y_inline=False)
    _=ax.coastlines('110m')
    cbar=fig.colorbar(img,shrink = 0.75)
def plot_classified_map(arr, class_map, title):
    # Validate raster
    if not isinstance(arr, np.ndarray):
        raise TypeError("arr must be a NumPy array")
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError("arr must be a 2D uint8 array")
    if arr.size == 0:
        raise ValueError("arr must not be empty")
    # Validate mapping
    if not isinstance(class_map, dict):
        raise TypeError("class_map must be a dictionary")
    if any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or not 0 <= k <= 255 for k in class_map):
        raise ValueError("class_map keys must be integers between 0 and 255")

    classes = np.unique(arr)
    expected = set(map(int, classes))
    provided = set(class_map)

    if expected != provided:
        raise ValueError(f"Invalid class_map: missing={expected - provided}, unexpected={provided - expected}")

    labels = []
    colors = []

    for cls in classes:
        label, color = class_map[int(cls)] if (isinstance(class_map[int(cls)], (tuple, list)) and len(class_map[int(cls)]) == 2) else (None, None)

        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Class {cls} must map to (label, color) with a non-empty string label")
        if not isinstance(color, str):
            raise TypeError(f"Color for class {cls} must be a string, got {type(color).__name__}")
        try:
            rgba = ((0, 0, 0, 0) if color.lower() == "transparent" else mcolors.to_rgba(color))
        except ValueError as exc:
            raise ValueError(f"Invalid color for class {cls}: {color!r}") from exc

        labels.append(f"{cls}: {label}")
        colors.append(rgba)

    # Discrete colormap
    n = len(classes)
    indexed = np.searchsorted(classes, arr)

    cmap = mcolors.ListedColormap(colors)
    norm = mcolors.BoundaryNorm(np.arange(n + 1) - 0.5, n)

    # Plot
    fig = plt.figure(figsize=(15, 7.5))
    ax = plt.axes(projection=ccrs.Robinson())
    ax.set_title(title)
    ax.set_global()
    img = ax.imshow(indexed,cmap=cmap,norm=norm,transform=ccrs.PlateCarree(),extent=(-180, 180, -90, 90),interpolation="nearest")
    ax.gridlines(crs=ccrs.PlateCarree(),draw_labels=True,linewidth=0.5, color="black",linestyle="--", x_inline=False,y_inline=False)
    ax.coastlines("110m")

    # Discrete labeled colorbar
    cbar = fig.colorbar(img,ax=ax,ticks=np.arange(n),boundaries=np.arange(n + 1) - 0.5,spacing="uniform",shrink=0.75)
    cbar.ax.set_yticklabels(labels)


def plot_map_sub(arr,fac,title,fig,ax,idx):
    ax[idx].set_title(title)    
    img = ax[idx].imshow(arr * fac,cmap='jet',vmin=max(arr.mean() - 3 * arr.std(), arr.min()) * fac,\
                vmax=min(arr.mean() + 3 * arr.std(), arr.max()) * fac,extent=(-180, 180, -90, 90), origin='upper', transform=ccrs.PlateCarree())
    gl=ax[idx].gridlines(crs=ccrs.PlateCarree(), draw_labels=True,linewidth=0.5, color='black', linestyle='--',\
    x_inline=False,y_inline=False)
    _=ax[idx].coastlines('110m')
    cbar=fig.colorbar(img,shrink = 0.75,ax=ax[idx])

def get_nm_vectors(nmax):
    # extract coefficients and indexes
    index = np.arange(0,nmax+1,1)
    n, m = np.meshgrid(index, index,indexing='ij')
    n[n < m] = -1
    n = n.flatten(order='F')
    m = m.flatten(order='F')
    cond = (n >= 0)
    n = n[cond]
    m = m[cond]
    return n,m