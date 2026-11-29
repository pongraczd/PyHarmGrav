import numpy as np
import pyharm as ph
from typing import SupportsFloat
import os
import copy
from dataclasses import dataclass

def check_scalar(x):
    return isinstance(x,SupportsFloat) and np.isscalar(x)

@dataclass
class CrustLayer:
    bound: str|np.ndarray|float
    dens: str|np.ndarray|float|None

@dataclass
class CrustModel:
    n_layers: int
    layers: list[CrustLayer]
    Re: float
    nmax: int | None
    GM: float | None
    height_scale: float = 1.0
    dens_scale: float = 1.0


    @classmethod
    def from_files(cls,input_folder : str,n_layers : int, Re : float, nmax : int|None, GM : float|None, height_scale : float = 1.0, dens_scale : float = 1.0,lowest_bound : float|None = None):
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
        """Write boundary and density matrices in the format used by from_files.

        Creates output_folder if needed and overwrites matching filenames.
        Boundaries are saved as map-bd1 through map-bd{n_layers+1}, and
        densities as map-ro1 through map-ro{n_layers}, using numpy.savetxt.
        File-backed values are loaded and scalar values are expanded to the
        common 2D grid shape. At least one boundary or density must supply
        that shape; all non-scalar values must have the same shape.

        Values retain their stored units (height_scale and dens_scale are
        not applied). To reload, pass the same scales, Re, nmax and GM to
        from_files; lowest_bound can be omitted because it is also saved.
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
        layers : list[CrustLayer] = []
        n_layers = len(boundaries) - 1
        for i in range(1,n_layers+1):
            layers.append(CrustLayer(bound=boundaries[i-1],dens=densities[i-1]))

        bound = boundaries[n_layers+1]
        dens = None
        layers.append(CrustLayer(bound=bound,dens=dens)) 

        return cls(layers=layers,n_layers = n_layers,Re=Re,nmax=nmax,GM=GM,height_scale=height_scale,dens_scale=dens_scale)

    
    def import_layer(self ,n_layer : int):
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

# volume of layer at unit area
def layerVolume(Re,U, L):
    r_U = Re + U
    r_L = Re + L
    return r_U**3 - r_L**3



def Airy_iso_surf(h_eq,Re,D,rho_cr,rho_m):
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
