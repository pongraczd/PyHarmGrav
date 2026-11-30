"""Layered Earth models, isostatic compensation, and spherical harmonic analysis."""

import numpy as np
import pyharm as ph
from typing import SupportsFloat
import os
import copy
from dataclasses import dataclass

def check_scalar(x):
    """Test whether a value is a scalar with float conversion support.

    :param x: Value to test.
    :type x: object
    :return: Whether :func:`numpy.isscalar` recognizes the value as a scalar
        and it implements :class:`typing.SupportsFloat`.
    :rtype: bool
    """
    return isinstance(x,SupportsFloat) and np.isscalar(x)

@dataclass
class CrustLayer:
    """Store the upper boundary and density of a layer.

    :param bound: Boundary height relative to the model's reference sphere.
        Supply a text matrix filename, a two-dimensional array, or a scalar
        height. Heights below the reference sphere are negative.
    :param dens: Layer density as a text matrix filename, a two-dimensional
        array, or a scalar. Use ``None`` for the final entry that stores only
        the model's lower boundary.
    """

    bound: str|np.ndarray|float
    dens: str|np.ndarray|float|None

@dataclass
class CrustModel:
    """Represent a stack of layers on a common latitude-longitude grid.

    Each layer stores its upper boundary and density. The next entry supplies
    its lower boundary. For spherical harmonic analysis, use global
    equally spaced angular cells with latitude rows ordered north to south
    and longitude columns ordered west to east from −180° to 180°.

    :param n_layers: Number of layers, excluding the final boundary entry.
    :param layers: Entries ordered from top to bottom, followed by one entry
        containing the lowest boundary and a density of ``None``.
    :param Re: Reference sphere radius in metres.
    :param nmax: Maximum spherical harmonic degree. May be ``None`` for
        operations that do not perform harmonic analysis.
    :param GM: Geocentric gravitational constant in m³/s². May be ``None``
        for operations that do not perform harmonic analysis.
    :param height_scale: Multiplier from stored boundary units to metres.
    :param dens_scale: Multiplier from stored density units to kg/m³.
    """

    n_layers: int
    layers: list[CrustLayer]
    Re: float
    nmax: int | None
    GM: float | None
    height_scale: float = 1.0
    dens_scale: float = 1.0


    @classmethod
    def from_files(cls,input_folder : str,n_layers : int, Re : float, nmax : int|None, GM : float|None, height_scale : float = 1.0, dens_scale : float = 1.0,lowest_bound : float|None = None):
        """Create a model backed by CRUST-style text matrices.

        For each layer number i starting at 1, use files named ``map-bd{i}``
        for the upper boundary and ``map-ro{i}`` for the density. The matrices
        are read when a layer is imported or exported.

        :param input_folder: Directory containing the boundary and density files.
        :param n_layers: Number of layers to load.
        :param Re: Reference sphere radius in metres.
        :param nmax: Maximum degree to use in harmonic analysis, or ``None``.
        :param GM: Geocentric gravitational constant in m³/s², or ``None``.
        :param height_scale: Multiplier from stored boundary units to metres.
        :param dens_scale: Multiplier from stored density units to kg/m³.
        :param lowest_bound: Constant lowest boundary in the stored height
            units. If ``None``, use the boundary file numbered ``n_layers + 1``.
        :return: Model containing the layer file paths and lowest boundary.
        :rtype: CrustModel
        :raises FileNotFoundError: If a required matrix file is missing.
        """
        layers : list[CrustLayer] = []
        for i in range(1,n_layers+1):
            bound = os.path.join(input_folder,f'map-bd{i}')
            dens = os.path.join(input_folder,f'map-ro{i}')
            if os.path.exists(bound)==False or os.path.exists(dens)==False:
                raise FileNotFoundError(f'Layer not found: l{i}')
            layers.append(CrustLayer(bound=bound,dens=dens))
 
        dens = None
        if lowest_bound is not None:
            bound = lowest_bound
        else:
            if os.path.exists(os.path.join(input_folder,f'map-bd{n_layers+1}')):
                bound = os.path.join(input_folder,f'map-bd{n_layers+1}')
            else:
                raise FileNotFoundError(f'Layer not found: l{n_layers+1}')
        layers.append(CrustLayer(bound=bound,dens=dens)) 
        return cls(layers=layers,n_layers = n_layers,Re=Re,nmax=nmax,GM=GM,height_scale=height_scale,dens_scale=dens_scale)


    def to_files(self, output_folder: str | os.PathLike, fmt: str = '%.3f') -> None:
        """Write boundary and density matrices for :meth:`from_files`.

        Export all boundaries as ``map-bd1`` through ``map-bd{n_layers+1}``
        and densities as ``map-ro1`` through ``map-ro{n_layers}``. File-backed
        values are loaded, and scalars are expanded to the common grid shape.
        At least one matrix must supply that shape.

        Values retain their stored units. To reload, pass the same scales,
        radius, maximum degree, and gravitational constant to :meth:`from_files`.
        The final boundary is written as a matrix, so ``lowest_bound`` can
        be omitted on reload.

        :param output_folder: Destination directory. It is created if needed,
            and files with matching names are overwritten.
        :param fmt: Numeric format passed to :func:`numpy.savetxt`.
        :raises ValueError: If the layer count is inconsistent, a matrix has
            an invalid shape, or the matrices cannot share a common grid.
        """
        if self.n_layers < 1 or len(self.layers) != self.n_layers + 1:
            raise ValueError('Expected n_layers layers and one final boundary')

        def read_matrix(value):
            if isinstance(value, (str, os.PathLike)):
                data = np.loadtxt(value, ndmin=2)
            elif isinstance(value, np.ndarray) or check_scalar(value):
                data = np.asarray(value)
            else:
                raise ValueError('Boundary or density must be a filename, array or scalar')
            if data.ndim != 0 and (data.ndim != 2 or data.size == 0):
                raise ValueError('Boundary or density must be a non-empty 2D matrix or scalar')
            return data

        # Find a grid shape before writing, including when early layers are scalars.
        shape = None
        for i, layer in enumerate(self.layers):
            values = (layer.bound, layer.dens) if i < self.n_layers else (layer.bound,)
            for value in values:
                if isinstance(value, (str, os.PathLike, np.ndarray)):
                    data = read_matrix(value)
                    if data.ndim == 0:
                        continue
                    shape = data.shape
                    break
            if shape is not None:
                break

        if shape is None:
            raise ValueError('Cannot infer a 2D grid shape from scalar values only')
        del data

        os.makedirs(output_folder, exist_ok=True)
        for i, layer in enumerate(self.layers):
            fields: list[tuple[str, str | np.ndarray | float | None]] = [
                (f'map-bd{i+1}', layer.bound)
            ]
            if i < self.n_layers:
                fields.append((f'map-ro{i+1}', layer.dens))
            for filename, value in fields:
                data = read_matrix(value)
                if data.ndim == 2 and data.shape != shape:
                    raise ValueError('All boundary and density matrices must have the same shape')
                np.savetxt(os.path.join(output_folder, filename),
                           np.broadcast_to(data, shape), fmt=fmt)
                del data


    @classmethod
    def from_arrays(cls,boundaries : list[np.ndarray|float],densities : list[np.ndarray|float], Re : float, nmax : int|None, GM : float|None, height_scale : float = 1.0, dens_scale : float = 1.0):
        """Create a model from boundary and density arrays or constants.

        :param boundaries: Heights from the top of the first layer through the
            base of the last layer. Supply one more boundary than density.
        :param densities: One density per layer, in top-to-bottom order.
        :param Re: Reference sphere radius in metres.
        :param nmax: Maximum degree to use in harmonic analysis, or ``None``.
        :param GM: Geocentric gravitational constant in m³/s², or ``None``.
        :param height_scale: Multiplier from stored boundary units to metres.
        :param dens_scale: Multiplier from stored density units to kg/m³.
        :return: Model built from the supplied boundaries and densities.
        :rtype: CrustModel
        """
        layers : list[CrustLayer] = []
        n_layers = len(boundaries) - 1
        for i in range(1,n_layers+1):
            layers.append(CrustLayer(bound=boundaries[i-1],dens=densities[i-1]))

        bound = boundaries[n_layers]
        dens = None
        layers.append(CrustLayer(bound=bound,dens=dens)) 

        return cls(layers=layers,n_layers = n_layers,Re=Re,nmax=nmax,GM=GM,height_scale=height_scale,dens_scale=dens_scale)

    
    def import_layer(self ,n_layer : int):
        """Load and scale the boundaries and density of one layer.

        At least one boundary supplies the grid shape. A scalar boundary
        uses the shape of the other boundary, and a scalar density fills
        that grid.

        :param n_layer: One-based layer index between 1 and ``n_layers``.
        :type n_layer: int
        :return: Tuple ``(upper, lower, density)`` of arrays with a common
            shape. Boundary heights are in metres and density is in kg/m³.
        :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        :raises ValueError: If the input types or array shapes are incompatible.
        """
        assert n_layer>=1, 'n_layer is indexed from 1, so cannot be 0'
        # filenames
        fupper = self.layers[n_layer-1].bound
        flower = self.layers[n_layer].bound
        fdens = self.layers[n_layer-1].dens
        assert fdens is not None, "fdens cannot be None"

        if (isinstance(flower,np.ndarray) or type(flower) == str) and (isinstance(fupper,np.ndarray) or type(fupper) == str):
            if isinstance(fupper,str):
                U = np.loadtxt(fupper) * self.height_scale
            else:
                U = fupper * self.height_scale
            if isinstance(flower,str):
                L = np.loadtxt(flower) * self.height_scale
            else:
                L = flower * self.height_scale
        elif check_scalar(fupper) and (isinstance(flower,str) or isinstance(flower,np.ndarray)):
            fupper = float(fupper)
            if isinstance(flower,str):
                L = np.loadtxt(flower) * self.height_scale
            else:
                L = flower * self.height_scale
            U = fupper * np.ones(L.shape) * self.height_scale
        elif check_scalar(flower) and (isinstance(fupper,str) or isinstance(fupper,np.ndarray)):
            flower = float(flower)
            if isinstance(fupper,str):
                U = np.loadtxt(fupper) * self.height_scale
            else:
                U = fupper * self.height_scale
            L = flower * np.ones(U.shape) * self.height_scale
        else:
            raise ValueError('layers cannot be read, wrong types')

        if isinstance(fdens,str):
            dens = np.loadtxt(fdens) * self.dens_scale
        elif check_scalar(fdens) or isinstance(fdens,np.ndarray):
            dens = fdens * np.ones(U.shape) * self.dens_scale 
        else:
            raise ValueError('Unknown Type')

        if U.shape != L.shape or U.shape != dens.shape:
            print(f'shape of U {U.shape}')
            print(f'shape of L {L.shape}')
            print(f'shape of dens {dens.shape}')
            raise ValueError('All arrays must have same shape')      

        return U,L,dens

    def model_SH_analysis(self,max_bin):
        """Compute spherical harmonic coefficients for the full layer stack.

        Analyze each layer with :func:`layer_SH_analysis`, rescale its
        coefficients to the model's reference radius, and sum over layers.
        The model's radius and gravitational constant determine the mean
        Earth density used for normalization.

        :param max_bin: Maximum degree of the binomial series expansion,
            from 1 to 8. Recommended value is at least 3.
        :type max_bin: int
        :return: Tuple ``(C, S, n, m)`` of one-dimensional arrays containing
            cosine coefficients, sine coefficients, degrees, and orders.
            Entries are grouped by order and sorted by degree within an order.
        :rtype: tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        :raises AssertionError: If the model has no maximum harmonic degree
            or gravitational constant.
        """
        assert self.nmax is not None, "nmax cannot be None"
        assert self.GM is not None, "GM cannot be None"
        sh_length = int((self.nmax+1)*( self.nmax+2)/2)
        C_nmT = np.zeros(sh_length)
        S_nmT = np.zeros(sh_length)
        G = 6.6743e-11
        Re3 = (self.Re)**3
        rhoE = 3*self.GM/(4*np.pi*G*Re3)

        for i in range(1,self.n_layers+1):
            U,L,dens = self.import_layer(i)
            if check_scalar(U):
                meanFix = U
            else:
                meanFix = U.max()
            fixRe = self.Re
            Re = self.Re + meanFix
            U = U - meanFix
            L = L - meanFix
            C_nmT_layer , S_nmT_layer, n, m = layer_SH_analysis(self.nmax,Re,rhoE,max_bin,U,L,dens) #type: ignore
            C_nmT_layer = (Re/fixRe)**(n+3) * C_nmT_layer
            S_nmT_layer = (Re/fixRe)**(n+3) * S_nmT_layer
            C_nmT += C_nmT_layer    
            S_nmT += S_nmT_layer
        return C_nmT,S_nmT , n , m

    def merge_crust_layers(self,crustLayersMinMax : list[int]):
        """Merge a contiguous range of layers using volume-weighted density.

        The merged layer spans the top of the first selected layer to the
        base of the last. Its density preserves the combined mass in each
        grid column.

        :param crustLayersMinMax: Inclusive pair ``[first, last]`` of one-based
            layer indices.
        :return: A copy of the model with the selected layers merged.
        :rtype: CrustModel
        :raises ValueError: If the range is invalid or its total volume is zero
            in any grid cell.
        """
        if len(crustLayersMinMax) != 2:
            raise ValueError("crustLayersMinMax must contain [min, max]")
        first_layer, last_layer = crustLayersMinMax
        if not 1 <= first_layer <= last_layer <= self.n_layers:
            raise ValueError("layer indices must satisfy 1 <= min <= max <= n_layers")

        mass = 0
        volume = 0
        for i in range(first_layer, last_layer + 1):
            U, L, dens = self.import_layer(i)
            layer_volume = layerVolume(self.Re, U, L)
            mass += layer_volume * dens
            volume += layer_volume
        if np.any(volume == 0):
            raise ValueError("Cannot merge layers with zero total volume")

        Model_merged = copy.deepcopy(self)
        # Retain the merged layer's top boundary and all layers below it.
        Model_merged.layers = (
            Model_merged.layers[:first_layer]
            + Model_merged.layers[last_layer:]
        )
        Model_merged.layers[first_layer - 1].dens = mass / volume / self.dens_scale
        Model_merged.n_layers = self.n_layers - (last_layer - first_layer)
        return Model_merged

    def compute_equivalent_topography(self,rho_cr):
        """Express the layer masses as equivalent topography at one density.

        Convert each layer to a thickness at the target density using its
        original lower boundary and spherical shell geometry. Sum the
        equivalent thicknesses above the model's lowest boundary.

        :param rho_cr: Target density in kg/m³.
        :type rho_cr: float
        :return: Equivalent topography heights in metres relative to the
            model's reference sphere.
        :rtype: numpy.ndarray
        """
        _,lower_bound,_ = self.import_layer(self.n_layers)
        deltaH_list = []
        for i in range(1,self.n_layers+1):
            U,L,dens = self.import_layer(i)
            r_u = self.Re + U
            r_l = self.Re + L
            deltaH_temp = (dens/rho_cr*(r_u**3-r_l**3) + r_l**3)**(1/3) - r_l
            deltaH_list.append(deltaH_temp)
        h_eq = np.array(deltaH_list).sum(axis=0) + lower_bound

        return h_eq


    def compute_Pratt_compensation(self, rho_litho=None,replace=True):
        """Solve for the deepest layer's density using Pratt compensation.

        Choose the density in each cell so that the column mass matches that
        of a reference column extending from the reference sphere to the
        compensation depth. The last layer must have a uniform lower
        boundary and a uniform initial density, each within a range of
        0.001 in its scaled units.

        :param rho_litho: Reference lithosphere density in kg/m³. If ``None``,
            use the mean of the input columns' volume-weighted densities.
        :type rho_litho: float or None
        :param replace: If ``True``, store the computed density in the model's
            last layer using its stored density units.
        :type replace: bool
        :return: Density grid in kg/m³ if ``replace`` is ``False``. Otherwise
            the method updates the model in place and returns ``None``.
        :rtype: numpy.ndarray or None
        :raises ValueError: If the last layer's lower boundary or initial
            density varies by 0.001 or more in its scaled units.
        """
        Re = self.Re
        # import last layer, needed separately
        U_last, L_last, dens_last = self.import_layer(self.n_layers)

        if isinstance(L_last, np.ndarray):
            if (L_last.max() - L_last.min()) < 1e-3:
                D_p = abs(L_last.mean())
            else:
                raise ValueError('Last layer must be scalar or array with same values')
        else:
            D_p = abs(L_last)

        # sum of layer volumes and masses except last layer
        layers_mass = 0
        weight_sum = 0
        for i in range(1, self.n_layers):
            U, L, dens = self.import_layer( i)
            V = layerVolume(Re,U, L)
            layers_mass += V * dens
            weight_sum += V

        # last layer volume
        V_last = layerVolume(Re,U_last, L_last)
        weight_sum += V_last

        # get a priori density for last layer
        if isinstance(dens_last, np.ndarray):
            rho_last = dens_last.mean() if (dens_last.max()-dens_last.min()) < 1e-3 else (_ for _ in ()).throw(ValueError('Last layer density must be scalar or array with same values'))
        else:
            rho_last = dens_last

        layers_mass_sum = layers_mass + rho_last * V_last

        # compute average density of the litosphere from the model
        if rho_litho is None:
            print((layers_mass_sum / weight_sum).std())
            rho_litho = (layers_mass_sum / weight_sum).mean()
            print(f'Average litosphere density computed from model used : {rho_litho} kg/m3')

        # compute density of last layer based on Pratt isostasy
        rho_val = (layerVolume(Re,0,-1*D_p)*rho_litho - layers_mass)/(V_last)
        if replace:
            self.layers[self.n_layers-1].dens = rho_val / self.dens_scale
        else:
            return rho_val


    def compute_Pratt_compensation_weighted(self, rho_m0: float, sigma_m : float, sigma_litho : float, rho_litho=None, replace = True):
        """Estimate deepest-layer density with a prior and a Pratt constraint.

        In each column, balance the deviation from ``rho_m0`` against the
        misfit to the reference column mass expressed as a density. Weight
        each squared residual by the inverse of its variance. The same
        deepest-layer uniformity requirements apply as in
        :meth:`compute_Pratt_compensation`.

        :param rho_m0: Prior density of the deepest layer in kg/m³.
        :param sigma_m: Standard deviation of the prior layer density in kg/m³.
        :param sigma_litho: Standard deviation of the reference lithosphere
            density in kg/m³.
        :param rho_litho: Reference lithosphere density in kg/m³. If ``None``,
            use the mean of the input columns' volume-weighted densities.
        :type rho_litho: float or None
        :param replace: If ``True``, store the estimate in the model's last
            layer using its stored density units.
        :type replace: bool
        :return: Estimated density grid in kg/m³ if ``replace`` is ``False``.
            Otherwise the method updates the model in place and returns ``None``.
        :rtype: numpy.ndarray or None
        :raises ValueError: If the last layer's lower boundary or initial
            density varies by 0.001 or more in its scaled units.
        """
        Re = self.Re
        # import last layer, needed separately
        U_last, L_last, dens_last = self.import_layer(self.n_layers)

        if isinstance(L_last, np.ndarray):
            if (L_last.max() - L_last.min()) < 1e-3:
                D_p = abs(L_last.mean())
            else:
                raise ValueError('Last layer must be scalar or array with same values')
        else:
            D_p = abs(L_last)

        # sum of layer volumes and masses except last layer
        layers_mass = 0
        weight_sum = 0
        for i in range(1, self.n_layers):
            U, L, dens = self.import_layer(i)
            V = layerVolume(Re,U, L)
            layers_mass += V * dens
            weight_sum += V

        # last layer volume
        V_m = layerVolume(Re,U_last, L_last)
        weight_sum += V_m

        # get a priori density for last layer
        if isinstance(dens_last, np.ndarray):
            rho_last = dens_last.mean() if (dens_last.max()-dens_last.min()) < 1e-3 else (_ for _ in ()).throw(ValueError('Last layer density must be scalar or array with same values'))
        else:
            rho_last = dens_last

        layers_mass_sum = layers_mass + rho_last * V_m

        # compute average density of the litosphere from the model
        if rho_litho is None:
            print((layers_mass_sum / weight_sum).std())
            rho_litho = (layers_mass_sum / weight_sum).mean()
            print(f'Average litosphere density computed from model used : {rho_litho} kg/m3')

        # compute density of last layer based on Pratt isostasy
        V_litho = layerVolume(Re,0,-1*D_p)
        rho_val = (rho_m0 * (V_litho**2) * (sigma_litho**2)  +  V_m * (sigma_m**2) * (V_litho * rho_litho - layers_mass))/(V_m**2 * (sigma_m**2) + (V_litho**2) * (sigma_litho)**2)
        if replace:
            self.layers[self.n_layers-1].dens = rho_val / self.dens_scale
        else:
            return rho_val


def layer_SH_analysis(nmax : int,Re : float,rhoE : float,max_bin : int,fupper : np.ndarray,flower : np.ndarray,fdens : np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray,np.ndarray]:
    """Compute gravitational potential coefficients for one gridded layer.

    Supply matching two-dimensional global cell grids. Rows are ordered
    north to south, and columns start at the −180° longitude edge and
    proceed eastward. The analysis uses a finite expansion in the upper
    and lower boundary heights.

    :param nmax: Maximum spherical harmonic degree and order.
    :param Re: Reference sphere radius in metres.
    :param rhoE: Mean Earth density in the same units as ``fdens``.
    :param max_bin: Maximum degree of the binomial series expansion,
        from 1 to 8. Recommended value is at least 3.
    :param fupper: Upper boundary heights relative to ``Re``, in metres.
    :param flower: Lower boundary heights relative to ``Re``, in metres.
    :param fdens: Layer density for each cell.
    :return: Tuple ``(C, S, n, m)`` of one-dimensional arrays of cosine
        coefficients, sine coefficients, degrees, and orders. Entries are
        grouped by order and sorted by degree within an order.
    :raises ValueError: If the requested expansion requires a power above 8.
    """
    shape = fupper.shape
    nlon = shape[1]
    nlat = shape[0]
    grid_res_lat = 180/nlat
    grid_res_lon = 360/nlon
    
    latmin = np.radians(np.arange(90-grid_res_lat,-90-grid_res_lat/2,-1*grid_res_lat))
    latmax = np.radians(np.arange(90,-90+grid_res_lat/2,-1*grid_res_lat))
    lonmin = np.radians(np.arange(0,360-grid_res_lon/2,grid_res_lon))
    lonmax = np.radians(np.arange(0+grid_res_lon,360+grid_res_lon/2,grid_res_lon))
    radius = np.ones(len(latmin))
    grd    = ph.crd.CellGrid.from_arrays(latmin, latmax, lonmin, lonmax, radius)

    # extract coefficients and indexes
    index = np.arange(0,nmax+1,1)
    n, m = np.meshgrid(index, index,indexing='ij')
    n[n < m] = -1

    n = n.flatten(order='F')
    m = m.flatten(order='F')
    cond = (n >= 0)
    n = n[cond]
    m = m[cond]

    C_nmT = np.zeros(n.shape)
    S_nmT = np.zeros(n.shape)
    
    for Hi in range(1,max_bin+1):
        m_layer = fdens * (fupper**Hi - flower**Hi)
        # convert data: h_eq is from latitude -180 to 180, not 0 to 360
        half = nlon // 2
        if check_scalar(m_layer):
            h_coeffs : ph.shc.Shc = ph.shc.Shc.from_zeros(nmax, mu=np.float64(1.0), r=np.float64(1.0))
            h_coeffs.set_coeffs(0, 0, c= m_layer/(Re**Hi))#(m_layer**Hi)
        else:
            m_layer =  np.roll(m_layer, shift=half, axis=1)
            h_coeffs : ph.shc.Shc = ph.sha.cell(grd,(m_layer/(Re**Hi)),nmax,ph.sha.CELL_AQ,np.float64(1.0),np.float64(1.0)) #type:ignore

        match Hi:
            case 1:
                fac = 1* np.ones(n.shape)
            case 2:
                fac = (n+2)/2
            case 3:
                fac = (n+2)*(n+1)/6
            case 4:
                fac = (n+2)*(n+1)*(n)/24
            case 5:
                fac = (n+2)*(n+1)*(n)*(n-1)/120
            case 6:
                fac = (n+2)*(n+1)*(n)*(n-1)*(n-2)/720
            case 7:
                fac = (n+2)*(n+1)*(n)*(n-1)*(n-2)*(n-3)/5040
            case 8:
                fac = (n+2)*(n+1)*(n)*(n-1)*(n-2)*(n-3)*(n-4)/40320
            case _:
                raise ValueError(f"Unsupported Hi={Hi}")
        
        C_nmT += fac * h_coeffs.c    
        S_nmT += fac * h_coeffs.s 

    C_nmT = 3/(2*n+1)/rhoE * C_nmT
    S_nmT = 3/(2*n+1)/rhoE * S_nmT

    return C_nmT, S_nmT, n, m

def layerVolume(Re,U, L):
    """Compute the difference of cubed radii for a spherical layer.

    The value is three times the layer volume per unit solid angle. Use it
    as a volume weight when the same factor applies to all layers.

    :param Re: Reference sphere radius in metres.
    :type Re: float
    :param U: Upper boundary height relative to the reference sphere, in metres.
    :type U: float or numpy.ndarray
    :param L: Lower boundary height relative to the reference sphere, in metres.
    :type L: float or numpy.ndarray
    :return: Difference of cubed radii in m³ with NumPy broadcasting for arrays.
    :rtype: float or numpy.ndarray
    """
    r_U = Re + U
    r_L = Re + L
    return r_U**3 - r_L**3



def Airy_iso_surf(h_eq,Re,D,rho_cr,rho_m):
    """Compute the crust–mantle interface under Airy isostasy.

    Balance the mass of equivalent topography against a crustal root using
    spherical shell volumes. Zero topographic height places the interface
    at the reference depth.

    :param h_eq: Equivalent topography height relative to the reference sphere,
        in metres.
    :type h_eq: float or numpy.ndarray
    :param Re: Reference sphere radius in metres.
    :type Re: float
    :param D: Positive reference depth of the interface in metres.
    :type D: float
    :param rho_cr: Crust density in kg/m³.
    :type rho_cr: float
    :param rho_m: Mantle density in kg/m³, greater than the crust density.
    :type rho_m: float
    :return: Interface height relative to ``Re`` in metres. Negative values
        are below the reference sphere.
    :rtype: float or numpy.ndarray
    """
    if isinstance(h_eq,np.ndarray):
        h_eq = h_eq.astype(np.float64)
    else:
        h_eq = float(h_eq)
    delta_rho = rho_m - rho_cr
    ##t = (Re/(Re-D))**2 * rho_cr /delta_rho * h_eq  # approximate solution
    t = Re - D - np.cbrt((Re-D)**3 - rho_cr/delta_rho * ((Re+h_eq)**3 - Re**3)) # exact solution
    depth = -1*D
    iso_surf = depth - t
    return iso_surf
