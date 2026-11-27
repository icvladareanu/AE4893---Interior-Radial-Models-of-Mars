import numpy as np
import burnman
from burnman import Mineral, PerplexMaterial, Composite, Composition, Layer, Planet
from burnman import minerals
from burnman.tools.chemistry  import formula_mass
from burnman import BoundaryLayerPerturbation

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import constants
from scipy.optimize import root
from scipy.optimize import minimize_scalar

# 2) Use partials for pressure, gravity, and mass from the lecture slides. 
# Program a python/matlab script to propagate them using the Euler integrator. 

theoretical_mass =  0
theoretical_pressure = 0
theoretical_gravity = 0
theoretical_density = 0
theoretical_radius = 0

numerical_mass = 0
numerical_pressure = 0
numerical_gravity= 0
numerical_density = 0
numerical_radius = 0
numerical_mom_inertia = 0


G = constants.G

# dp = -rho*g(r)*dr 
# dM/dr = 4*pi*rho*(r**2)
# g(r) = GM(r) / r**2
# I = (8*pi)/3 * rho(r)*(r**4)*dr

# p_n+1 = p_n + (dp/dr)*delta_r
# M_n+1 = M_n + (dM/dr)*delta_r
# I_factor = I / M(R**2)

def integrator(r: np.ndarray, rho: np.ndarray):
    # r represents an array with my radius values (my values for the thin concentric shells, so the values for the layers to integrate, from r = 0 to r = R)
    # rho represents an array for my density values at all points, linked to r[i] (density at each layer)
    # dr is the delta step, i.e. the 'distance' between each concentric shell (e.g. R = 3000km, dr = 1km, then r = [0km, 1km, ..., 2999km, 3000km])
    n = len(r)
    dr = r[1] - r[0]

    M = np.zeros(n)
    g = np.zeros(n)
    p = np.zeros(n)

    # Upward integration of mass
    # dM/dr = 4*pi*rho*(r**2)
    # M_n+1 = M_n + (dM/dr)*delta_r

    # M(r = 0) = 0
    # g(0) = GM(0)/r**2 = 0

    M[0] = 0.0
    g[0] = 0.0
    I = 0.0
    for i in range(1, n):
        dM_dr = 4.0 * np.pi * rho[i] * (r[i]**2)
        M[i] = M[i-1] + dM_dr * dr
        g[i] = (G * M[i]) / (r[i] ** 2)
        I = I + (8.0 * np.pi/ 3.0) * rho[i] * (r[i]**4) * dr
    I_factor = I / (M[n-1] * (r[n-1]**2))

    # Downward integration of pressure
    # dp/dr = -rho*g(r)
    # p_n+1 = p_n + (dp/dr)*delta_r

    # P(r = R) = 0

    p[n-1] = 0.0
    for i in range(n-2, -1, -1):
        dp_dr = rho[i+1] * g[i+1]
        p[i] = p[i+1] +  dp_dr *dr

    return M, g, p, I_factor

# Check your code with an analytical solution to determine the appropriate delta step.
# Pick a simple planet with constant density everywhere, i.e rho[i] = rho_0 for all i

theoretical_density = 3934.0   # kg / m^3 
theoretical_radius = 3389.5 * 1000 # m

theoretical_mass = (4.0/3.0) * np.pi * (theoretical_radius**3) * theoretical_density
theoretical_gravity = (G * theoretical_mass) / (theoretical_radius**2)
theoretical_pressure = (3.0 * G * (theoretical_mass**2)) / (8.0 * np.pi * (theoretical_radius**4))

# pick a bunch of values for delta_r (dr) in km, to test which gives a good enough result in the the integrator
for test_dr in [100.0, 20, 10.0, 5.0, 2.5, 1.0, 0.1]:
    dr = test_dr * 1000               # convert to meters cause the theoretical radius and density is in meters
    num_shells = int(round(theoretical_radius / dr)) + 1 

    # build the input for the integrator: the shells and the density for each (which is constant)
    r = np.linspace(0.0, theoretical_radius, num_shells)
    rho = np.full(num_shells, theoretical_density)

    # run the integrator
    M, g, p, _ = integrator(r, rho)
    n = num_shells                    # last value in array should have the final result of the integral

    numerical_mass = M[n-1]
    numerical_gravity = g[n-1]
    numerical_pressure = p[0]

    mass_error = abs(theoretical_mass - numerical_mass) / theoretical_mass * 100
    gravity_error = abs(theoretical_gravity - numerical_gravity) / theoretical_gravity * 100
    pressure_error = abs(theoretical_pressure - numerical_pressure) / theoretical_pressure * 100

    print(f"dr = {test_dr:5.1f} km | Mass error: {mass_error:.4f}% | Gravity error: {gravity_error:.4f}% | Pressure error: {pressure_error:.4f}%")

###################################################
# MODEL 1
# Mars values, as described by literature and spaceflight observations
observed_radius = 3396.0 * 1000   # m 
observed_mass = 4.2828372e13 / G  # kg 
observed_mom_inertia = 0.3635     

# 3) Develop a multiple layered homogenous density structure that uses average densities from the composition. 
def layered_homogenous_density(r, r_core, r_mantle, r_crust, rho_core, rho_mantle, rho_crust):
    # simple 3 layer model: core, mantle, crust
    rho = np.empty(len(r))
    rho[r <= r_core] = rho_core
    rho[(r > r_core) & (r < r_mantle)] = rho_mantle
    rho[(r >= r_mantle) & (r <= r_crust)] = rho_crust

    return rho

# Calculate your own internal pressure and gravity profiles.
# Check if your model fits with the observed: Mass, Radius and Moment of Inertia.

def check_model1_fit(r, M, I_factor): 
    n = len(r) 
    R_model = r[n - 1]
    M_model = M[n - 1]

    r_error = (R_model - observed_radius) / observed_radius * 100.0
    m_error = (M_model - observed_mass) / observed_mass * 100.0
    i_error = (I_factor - observed_mom_inertia) / observed_mom_inertia * 100.0

    print("MODEL 1 FIT CHECK")
    print(f"Radius:  {R_model/1e3:.2f} km  (Observed: {observed_radius/1e3:.2f} km)  | Error: {r_error:+.3f}%")
    print(f"Mass:    {M_model:.4e} kg  (Observed: {observed_mass:.4e} kg) | Error: {m_error:+.3f}%")
    print(f"Mom. of Inertia Factor:  {I_factor:.5f}  (Observed: {observed_mom_inertia:.5f}) | Error: {i_error:+.3f}%")

# Run model 1
dr = 1.0 * 1000  # 1km (1000m) step size
num_shells = int(round(observed_radius / dr)) + 1
r = np.linspace(0.0, observed_radius, num_shells)
depth = (observed_radius - r) / 1e3

# shell boundaries/ layer thicknesses, taken from papers (in meters)
crust_thickness =  55.0 * 1000   # 50km (50000m) thick crust 
r_core = 1835.0 * 1000                          # core radius: 1700.0 km
r_mantle = observed_radius - crust_thickness    # mantle radius: 3339.5 km
r_crust = observed_radius                       # crust radius (total radius): 3389.5 km


rho_core = 6000.0     # liquid Fe-Ni-S core
rho_mantle = 3750.0   # silicate mantle
rho_crust = 3050.0    # basaltic crust (Root et al., 2026)

# build layered model, with average densities
rho = layered_homogenous_density(r, r_core, r_mantle, r_crust, rho_core, rho_mantle, rho_crust)

# calculate numerical mass, gravity, pressure, and moment of inertia factor
M, g, P, I_factor = integrator(r, rho)

# check calculated values against observed values
check_model1_fit(r, M, I_factor)

# plot density, gravity, and pressure profile in a combined plot, following the Steinberger example
def combined_plot(ax):
    ax_top = ax.twiny()

    # Y-axis: depth [km], 0 at top to 3389.5 at bottom
    ax.set_ylim(observed_radius / 1e3, 0)
    ax.set_ylabel("depth [km]")
    ax.set_yticks(np.arange(0, 3501, 500))
    ax.set_yticks(np.arange(0, 3501, 250), minor=True)

    # bottom X-axis: pressure [GPa] (0 to 50, step 5 -> 10 major intervals)
    ax.set_xlim(0, 50)
    ax.set_xlabel("pressure [GPa]")
    ax.set_xticks(np.arange(0, 51, 5))

    # top X-axis: density [g/cm^3] and gravity [m/s^2] (0 to 10, step 1 -> 10 major intervals)
    ax_top.set_xlim(0, 10)
    ax_top.set_xlabel("density [g/cm$^3$], gravity [m/s$^2$]")
    ax_top.set_xticks(np.arange(0, 11, 1))

    ax.grid(True, which="major", color="black", linewidth=0.6, alpha=0.6)
    ax.grid(True, which="minor", axis="y", color="black", linewidth=0.4, alpha=0.4)

    return ax_top

# Model 1 combined plot
fig, ax = plt.subplots(figsize=(7.5, 5.5))
ax_top = combined_plot(ax)

ax_top.plot(rho / 1e3, depth, color="blue", linestyle="-", linewidth=1.8, label="density")
ax_top.plot(g, depth, color="green", linestyle="--", linewidth=1.8, label="gravity")
ax.plot(P / 1e9, depth, color="red", linestyle=":", linewidth=1.8, label="pressure")

style_handles = [
    Line2D([0], [0], color="blue", linestyle="-", linewidth=1.8, label="density"),
    Line2D([0], [0], color="green", linestyle="--", linewidth=1.8, label="gravity"),
    Line2D([0], [0], color="red", linestyle=":", linewidth=1.8, label="pressure"),
]
ax.legend(handles=style_handles, title="Mars (Model 1)", loc="upper right", frameon=True)
plt.tight_layout()
plt.show()


# Select the least known parameter from literature (layer thickness or composition) and study the sensitivity of that parameter with respect to Mass and Moment of Inertia. 

# I will choose to study the radius of the core, so I will vary its value and see which value fits best
# I will keep the crust thickness and density values fixed, and vary the value of r_core - which also changes the value of the mantle thickness -, and see how the values of mass and mom. of inertia change because of it.

def fit_core_mantle_densities(r, r_core, r_mantle, r_crust, rho_crust):
    
    n = len(r)

    def error_function(densities):
        rho_core_guess, rho_mantle_guess = densities
        rho_try = layered_homogenous_density(r, r_core, r_mantle, r_crust, rho_core_guess, rho_mantle_guess, rho_crust)
        M_try, _, _, I_factor_try = integrator(r, rho_try)

        mass_err = (M_try[n - 1] - observed_mass) / observed_mass
        mom_inertia_err = (I_factor_try - observed_mom_inertia) / observed_mom_inertia
        return [mass_err, mom_inertia_err]

    # x0 is the first guess for the two densities.
    # the 'root' function will start the 'error function' with x0 as my first guess
    # based on the calculated errors, the 'root' function will tweak the values of the densities and recalculate, until we get a pair of densities that gives error 0
    solution = root(error_function, x0=[6000.0, 3750.0])
    return solution.x[0], solution.x[1]

r_core_range = np.linspace(1400.0e3, 1900.0e3, 50) #500km difference- > 50 steps for linspace -> ~10km increments
varied_masses = []
varied_mom_inertia = []

n = len(r)
for test_rcore in r_core_range:
    test_rho = layered_homogenous_density(r, test_rcore, r_mantle, r_crust, rho_core, rho_mantle, rho_crust)
    test_M, _, _, test_I_factor = integrator(r, test_rho)
    varied_masses.append(test_M[n - 1])
    varied_mom_inertia.append(test_I_factor)

fig, ax1 = plt.subplots(figsize=(7.2, 4.6))
ax2 = ax1.twinx()

# left axis: total mass
c_mass = "tab:blue"
ax1.plot(r_core_range / 1e3, np.array(varied_masses) / 1e23, color=c_mass, marker="o", markersize=3.5, linewidth=1.8, label="Model Mass $M$")
ax1.axhline(observed_mass / 1e23, color=c_mass, linestyle="--", linewidth=1.3, label=f"Observed Mass (${observed_mass/1e23:.4f} \\times 10^{{23}}$ kg)")
ax1.set_xlabel("Core Radius $r_{\\mathrm{core}}$ [km]", fontsize=9)
ax1.set_ylabel("Total Mass [$10^{23}$ kg]", color=c_mass, fontsize=8, labelpad=2)
ax1.tick_params(axis="x", labelsize=8)
ax1.tick_params(axis="y", labelcolor=c_mass, labelsize=7.5, pad=2)

# right axis: MoI factor
c_moi = "tab:red"
ax2.plot(r_core_range / 1e3, varied_mom_inertia, color=c_moi, marker="s", markersize=3.5, linewidth=1.8, label="Model $I/MR^2$")
ax2.axhline(observed_mom_inertia, color=c_moi, linestyle=":", linewidth=1.4, label=f"Observed $I/MR^2$ (${observed_mom_inertia:.4f}$)")
ax2.axhspan(observed_mom_inertia - 0.0012, observed_mom_inertia + 0.0012, color=c_moi, alpha=0.15, label="Observed $I/MR^2$ uncertainty ($\\pm 0.0012$)")
ax2.set_ylabel("Moment of Inertia Factor $I/MR^2$", color=c_moi, fontsize=8, labelpad=2)
ax2.tick_params(axis="y", labelcolor=c_moi, labelsize=7.5, pad=2)

# legends from both axes
handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, loc="center left", frameon=True, fontsize=7)

ax1.grid(True, alpha=0.3)
plt.tight_layout(pad=0.35)
plt.show()


# Make 3 models that fit the observations (min/mean/max). 
# I will pick the 3 values for core radius from the literature range: min (1400 km), mean (1750 km), and max (1900 km)
# I will hold the crust thickness fixed (as well as r_mantle, r_crust, rho_crust)
# I will use scipy.optimize.root to solve for the unknowns: rho_core and rho_mantle. It will optimize until the errors - compared to the theoretical values of mass and I/MR^2- become 0

end_member_models = {
    "min Core (1400 km)": 1400.0 * 1000,
    "mean Core (1750 km)": 1750.0 * 1000,
    "max Core (1900 km)": 1900.0 * 1000,
}

model_colors = {
    "min Core (1400 km)": "navy",
    "mean Core (1750 km)": "darkorange",
    "max Core (1900 km)": "teal",
}

print("\nModel 1: (min, mean, max) models")
print(f"{'Model':<21} | {'rho_core (kg/m3)':>16} | {'rho_mantle (kg/m3)':>18} | {'Mass (10^23 kg)':>15} | {'I/MR^2':>8} | {'P_center (GPa)':>14}")
print("-" * 105)

fig, ax = plt.subplots(figsize=(8, 6))
ax_top = combined_plot(ax)

for label, r_core_fit in end_member_models.items():
    rho_c_fit, rho_m_fit = fit_core_mantle_densities(r, r_core_fit, r_mantle, r_crust, rho_crust)
    rho_fit = layered_homogenous_density(r, r_core_fit, r_mantle, r_crust, rho_c_fit, rho_m_fit, rho_crust)
    M_fit, g_fit, P_fit, I_factor_fit = integrator(r, rho_fit)

    print(
        f"{label:<21} | {rho_c_fit:16.1f} | {rho_m_fit:18.1f} | "
        f"{M_fit[n - 1]/1e23:15.4f} | {I_factor_fit:8.5f} | {P_fit[0]/1e9:14.2f}"
    )

    c = model_colors[label]
    ax_top.plot(rho_fit / 1e3, depth, color=c, linestyle="-", linewidth=1.8)
    ax_top.plot(g_fit, depth, color=c, linestyle="--", linewidth=1.8)
    ax.plot(P_fit / 1e9, depth, color=c, linestyle=":", linewidth=1.8)

# legend: color = core radius model, line style = physical profile
model_handles = [
    Line2D([0], [0], color=c, linestyle="-", linewidth=2, label=lbl)
    for lbl, c in model_colors.items()
]
quantity_handles = [
    Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="density"),
    Line2D([0], [0], color="black", linestyle="--", linewidth=1.8, label="gravity"),
    Line2D([0], [0], color="black", linestyle=":", linewidth=1.8, label="pressure"),
]

legend_models = ax.legend(handles=model_handles, title="Core Radius Model", loc="upper right", frameon=True)
ax.add_artist(legend_models)
ax.legend(handles=quantity_handles, title="Profile", loc="center right", bbox_to_anchor=(1.0, 0.62), frameon=True)

plt.tight_layout()
plt.show()


###################################################
# MODEL 2

# 4) For the temperature profile, determine if each interior layer is conductive or convective.
# Do this by calculating the Rayleigh number for each spherical shell.

def calculate_rayleigh_number(rho_shell, alpha, g_shell, delta_T, D, k, Cp, eta):
    # alpha: thermal expansivity
    # g: gravitational acceleration
    # delta_t: temperature difference across the layer
    # D: thickness of layer
    # k: thermal conductivity
    # eta: dynamic viscosity
    # Cp: specific heat capacity
    # kappa: thermal diffusivity
    kappa = k / (rho_shell * Cp)
    Ra = (rho_shell * alpha * g_shell * delta_T * (D ** 3)) / (kappa * eta)
    return Ra

# Ra < Ra_critical => conduction (heat travels through material without material moving)
# Ra > Ra_critical => convection (hot material moves upwards, cool material moves downwards, transporting the heat)
Ra_critical = 450

#  using mean temp
T_center = 2100.0       # center K
T_cmb    = 1900.0       # core-mantle boundary K
T_mcb   = 450.0         # mantle-crust boundary / Base of the crust K
T_surface   = 210.0     # surface K

shells = [
    {
        "name": "Core",
        "D": r_core,
        "rho": rho_core,
        "g": np.mean(g[r <= r_core]),
        "delta_T": T_center - T_cmb,
        "alpha": 5.31e-5,
        "Cp": 840.0,
        "k": 40.0,
        "eta": 1.0e-2,
        "K": 125.0e9,
    },
    {
        "name": "Mantle",
        "D": r_mantle - r_core,
        "rho": rho_mantle,
        "g": np.mean(g[(r > r_core) & (r < r_mantle)]),
        "delta_T": T_cmb - T_mcb,
        "alpha": 2.0e-5,
        "Cp": 1142.0,
        "k": 4.0,
        "eta": 1.0e21,
        "K": 128.0e9,
    },
    {
        "name": "Crust",
        "D": r_crust - r_mantle,
        "rho": rho_crust,
        "g": np.mean(g[r >= r_mantle]),
        "delta_T": T_mcb - T_surface,
        "alpha": 2.0e-5,
        "Cp": 1000.0,
        "k": 2.5,
        "eta": 1.0e21,
        "K": 74.0e9,
    },
]

print("\nMODEL 2: RAYLEIGH NUMBER CLASSIFICATION")
print(f"{'Layer':<8} | {'D (km)':>8} | {'Mean g (m/s^2)':>14} | {'delta_T (K)':>11} | {'Ra':>12} | {'Regime':<12}")
print("-" * 78)

for shell in shells:
    Ra = calculate_rayleigh_number(
        rho_shell=shell["rho"],
        alpha=shell["alpha"],
        g_shell=shell["g"],
        delta_T=shell["delta_T"],
        D=shell["D"],
        k=shell["k"],
        Cp=shell["Cp"],
        eta=shell["eta"],
    )
    regime = "Convective" if Ra > Ra_critical else "Conductive"
    shell["Ra"] = Ra
    shell["regime"] = regime

    print(
        f"{shell['name']:<8} | {shell['D']/1e3:8.1f} | {shell['g']:14.3f} | "
        f"{shell['delta_T']:11.1f} | {Ra:12.2e} | {regime:<12}"
    )



# Then, construct the 3 possible thermal profiles for your planet using the appropriate thermal models. 
# Use 3 bottom core (r = 0) temperature values from literature (min/mean/max) for your planet in the assessment of the sensitivity to thermal characteristics of the interior. 
# If convective make use of the thermal boundary layer model.

# so I know the Rayleigh profile of my shells.
# I will now vary the T_core temperature using the 3 min,mean,max values from literature
# and I will keep the mantle-crust temperature + the surface temperature fixed
# but for the core-mantle temperature, I have to calculate it (I integrate it, starting from T[0 - center] and stepping outwards until T[r_core] which will give Tcmb)
# for the mantle, I have to the the TBL (thermal boundary layer) model, because the temperatures goes from the hot Tcmb to the cooler Tmcb
# so for the mantle I will have:
    # bottom thermal boundary later, near core-mantle boundary: conduction
    # convecting interior: adiabat temp profile
    # top thermal boundary layer, near mantle-crust boundary: conduction

core_shell = shells[0]
mantle_shell = shells[1]
crust_shell = shells[2]

# literature bottom-core (r = 0) temperatures
core_temp_cases = {
    "min core temp (1900 K)":  1900.0,
    "mean core temp (2100 K)": 2100.0,
    "max core temp (2400 K)":  2400.0,
}

def make_temperature_profile(r, g, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface):
    n = len(r)
    dr = r[1] - r[0]
    T = np.zeros(n)

    # find the indices where the core and mantle end; these are the core-mantle and mantle-crust boundaries
    idx_core   = int(round(r_core / dr))
    idx_mantle = int(round(r_mantle / dr))

    # CORE: convective formula: dT/dz = alpha*g*T / Cp
    # using radius instead of depth, we go from center outwards, so dz = -dr
    # dT/dr = -alpha*g(r)*T(r) / Cp
    # T[i] = T[i-1] + dT/dr * dr
    
    # no boundary layer - small viscosity
    T[0] = T_center
    for i in range(1, idx_core + 1):  # move from center to the boundary of the core
        alpha = core_shell["alpha"]
        Cp = core_shell["Cp"]
        dT_dr = -(alpha * g[i - 1] * T[i - 1]) / Cp
        T[i] = T[i - 1] + dT_dr * dr

    T_cmb = T[idx_core]

    # MANTLE
    # recalculate Ra_mantle using the case's actual temp (T_cmb - T_mcb)
    Ra_mantle = calculate_rayleigh_number(
        rho_shell=mantle_shell["rho"],
        alpha=mantle_shell["alpha"],
        g_shell=mantle_shell["g"],
        delta_T=(T_cmb - T_mcb),
        D=mantle_shell["D"],
        k=mantle_shell["k"],
        Cp=mantle_shell["Cp"],
        eta=mantle_shell["eta"],
    )

    # Nusselt number: Nu = C*Ra^beta
    # the Nusselt number described how efficient convection is
    Nu_mantle = 0.2 * (Ra_mantle ** (1.0 / 3.0))

    # delta_tbl is the thickness of the top and bottom TBLs 
    # stronger convection (larger Nu) = thinner TBLs
    # there are 2 TBLs so we need to divide by two => delta_tbl = D_mantle / (2.0 * Nu_mantle)
    D_mantle = mantle_shell["D"]
    delta_tbl = D_mantle / (2.0 * Nu_mantle) 
    tbl_steps = max(1, int(round(delta_tbl / dr)))     # convert the thickness into steps of 1km. max(1,...) because I don't want division by 0 in case of small values for delta_tbl

    idx_bot_tbl = idx_core + tbl_steps      # the end of the bottom TBL
    idx_top_tbl = idx_mantle - tbl_steps    # the start of the top TBL
    
    # from the bottom TBL to the top TBL, the mantle is a convective adiabat
    # so the temperature drops gradually using the convective formula for T
    # the temperature drop that is left over must be split equally between the two conductive shells, the bottom and top TBLs
    
    # start with an initial guess (40% of mantle temp drop in each TBL)
    # so (bottom TBL drop + middle adiabatic drop + top TBL drop) = (T_cmb - T_mcb)
    # repeat 5 times 
    dT_tbl = (40.0/100) * (T_cmb - T_mcb) 
    for _ in range(5):  
        T[idx_bot_tbl] = T_cmb - dT_tbl                    # set temp at end of bottom TBL (Tcmb cooled down by dT_tbl)
        for i in range(idx_bot_tbl + 1, idx_top_tbl + 1):  # do the calculation for the convective adiabat in the mantle
            alpha = mantle_shell["alpha"]
            Cp = mantle_shell["Cp"]
            dT_dr = -(alpha * g[i - 1] * T[i - 1]) / Cp
            T[i] = T[i - 1] + dT_dr * dr

        dT_adiabat = T[idx_bot_tbl] - T[idx_top_tbl]       # calculate how much temp has decreased (difference between the beginning and end of the convecting interior)
        dT_tbl = ((T_cmb - T_mcb) - dT_adiabat) / 2        # recalculate the temperature drop in the TBLs

    # bottom TBL: conductive formula (derived below in the crust section) 
    dT_dr_bot_tbl = (T[idx_bot_tbl] - T_cmb) / (r[idx_bot_tbl] - r[idx_core])
    T[idx_core : idx_bot_tbl + 1] = T_cmb + dT_dr_bot_tbl * (r[idx_core : idx_bot_tbl + 1] - r[idx_core])

    # top TBL: conductive formula
    dT_dr_top_tbl = (T_mcb - T[idx_top_tbl]) / (r[idx_mantle] - r[idx_top_tbl])
    T[idx_top_tbl : idx_mantle + 1] = T[idx_top_tbl] + dT_dr_top_tbl * (r[idx_top_tbl : idx_mantle + 1] - r[idx_top_tbl])

    # CRUST: conductive formula: T = T_0 + dT/dz*z
    # top boundary, surface, z = 0: 
        # T(0) = T_0 + dT/dz*0 = T_0 = T_surface
    # bottom boundary, base of crust, z = D_crust: 
        # T(D_crust) = T_0 + dT/dz * D_crust
        # T_mcb = T_surface + dT/dz * D_crust
        # => dT/dz = (T_mcb - T_surface) / D_crust
        # => dT/dz = (T_mcb - T_surface) / (r_crust - r_mantle)
    # So, to rewrite this using r instead of z, for any point in the crust, at a radius r, we have the equation:
        # T(r) = T_mcb + (T_surface - T_mcb) / (r_crust - r_mantle) * (r - r_mantle)

    # we start from the mantle-crust boundary, with temp T_mcb
    # we want to reach the surface, with temp T_surface
    dT_dr_crust = (T_surface - T_mcb) / (r[n - 1] - r[idx_mantle])
    T[idx_mantle:n] = T_mcb + dT_dr_crust * (r[idx_mantle:n] - r[idx_mantle])

    return T, T_cmb, delta_tbl


# Run for all 3 core temperature end-members and plot
thermal_profiles = {}

print("\nMODEL 2: THERMAL PROFILE")
print(f"{'Case':<25} | {'T(0) (K)':>10} | {'T_CMB (K)':>10} | {'T_MCB (K)':>10} | {'TBL delta (km)':>14}")
print("-" * 80)

fig, ax = plt.subplots(figsize=(7.5, 5.5))

for label, T_c in core_temp_cases.items():
    T_profile, T_cmb_val, delta_val = make_temperature_profile(
        r, g, r_core, r_mantle, r_crust, T_c, T_mcb, T_surface
    )
    thermal_profiles[label] = T_profile

    print(
        f"{label:<25} | {T_c:10.1f} | {T_cmb_val:10.1f} | {T_mcb:10.1f} | {delta_val / 1e3:14.1f}"
    )
    ax.plot(T_profile, r / 1e3, linewidth=2, label=label)

ax.axhline(r_core / 1e3, color="gray", linestyle="--", alpha=0.7, label="Core-Mantle Boundary (1835 km)")
ax.axhline(r_mantle / 1e3, color="brown", linestyle=":", alpha=0.8, label="Mantle-Crust Boundary (3341 km)")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel("Radius (km)")
ax.set_title("Model 2: (min, mean, max core temp.) Profiles")
ax.grid(True, alpha=0.3)
ax.legend(loc="lower left")
plt.tight_layout()
plt.show()


# 5) Use the thermal profile to calculate the density profile of your planet in accordance with the equation of state. 
# Select the appropriate bulk modulus and thermal expansivity factor based on the suspected composition of each layer. 

# ambient reference state for the EoS
p0 = 0.0    # Pa (surface reference pressure)
T0 = 300.0  # K  (ambient reference temperature)
rho0_crust_fixed = 2900.0  # fixed uncompressed basaltic crust density (kg/m^3)


# uncompressed reference density rho_0 (kg/m^3) and isothermal bulk modulus K (Pa)
# bcs of Martian core (Fe-Ni-S), mantle (Fe-rich peridotite), and crust (basalt)
eos_params = {
    "core":   {"rho_0": 6000.0, "K": 125.0e9, "alpha": core_shell["alpha"]},
    "mantle": {"rho_0": 3226.0, "K": 128.0e9, "alpha": mantle_shell["alpha"]},
    "crust":  {"rho_0": 2900.0, "K": 74.0e9,  "alpha": crust_shell["alpha"]},
}


def eos_density(r, P, T, r_core, r_mantle, r_crust, rho0_core, rho0_mantle, rho0_crust, p0=0.0, T0=300.0):
    rho_new = np.empty(len(r))

    core_mask   = (r <= r_core)
    mantle_mask = (r > r_core) & (r < r_mantle)
    crust_mask  = (r >= r_mantle) & (r <= r_crust)

    # equation of state: rho(p, T) = rho_0 * (1 - alpha*delta_T + (1/K)*delta_p)
    
    rho_new[core_mask] = rho0_core * (1.0 - core_shell["alpha"] * (T[core_mask] - T0) + (P[core_mask] - p0) / core_shell["K"])
    rho_new[mantle_mask] = rho0_mantle * (1.0 - mantle_shell["alpha"] * (T[mantle_mask] - T0) + (P[mantle_mask] - p0) / mantle_shell["K"])
    rho_new[crust_mask] = rho0_crust * (1.0 - crust_shell["alpha"] * (T[crust_mask] - T0) + (P[crust_mask] - p0) / crust_shell["K"])
    return rho_new


def density_profile_model2(r, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface, rho0_core, rho0_mantle, rho0_crust):
    # initialize with model 1 density profile
    rho_1 = layered_homogenous_density(r, r_core, r_mantle, r_crust, rho_core, rho_mantle, rho_crust)

    for _ in range(50):
        M_1, g_1, P_1, I_1 = integrator(r, rho_1)
        T_1, T_cmb, delta_tbl = make_temperature_profile(r, g_1, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface)
        rho_next = eos_density(r, P_1, T_1, r_core, r_mantle, r_crust, rho0_core, rho0_mantle, rho0_crust, p0=p0, T0=T0)

        relative_change = np.max(np.abs(rho_next - rho_1) / rho_1)      # max takes the largest relative change to make sure that the density has stabilized everywhere
        rho_1 = rho_next
        # when a small enough (relative) change between rho_1 and rho_next is reached, we can stop
        if relative_change < 1.0e-9:
            break

    # final integration, in case the density has changed in the last iteration - I want the others to still correspond to the final density
    M_1, g_1, P_1, I_1 = integrator(r, rho_1)
    rho0_profile = layered_homogenous_density(r, r_core, r_mantle, r_crust, rho0_core, rho0_mantle, rho0_crust)
    return {
        "rho0_core": rho0_core,
        "rho0_mantle": rho0_mantle,
        "rho0_profile": rho0_profile,
        "rho": rho_1,
        "M": M_1,
        "g": g_1,
        "P": P_1,
        "T": T_1,
        "I_factor": I_1,
        "T_cmb": T_cmb,
        "delta_tbl": delta_tbl,
    }


# run Model 2 for all 3 core temperatures found from literature
model2_results = {}
n = len(r)

print("\nMODEL 2: EoS RESULTS (MIN / MEAN / MAX CORE TEMP.)")
print(
    f"{'Case':<25} | {'Mass (10^23 kg)':>15} | {'Mass Err':>9} | {'I/MR^2':>8} | "
    f"{'I Err':>8} | {'rho(0) (kg/m3)':>14} | {'P(0) (GPa)':>10}"
)
print("-" * 105)

for label, T_c in core_temp_cases.items():
    res = density_profile_model2(r, r_core, r_mantle, r_crust, T_c, T_mcb, T_surface, eos_params["core"]["rho_0"], eos_params["mantle"]["rho_0"], eos_params["crust"]["rho_0"])
    model2_results[label] = res

    mass_total = res["M"][n - 1]
    mass_err = (mass_total - observed_mass) / observed_mass * 100.0
    i_err = (res["I_factor"] - observed_mom_inertia) / observed_mom_inertia * 100.0

    print(
        f"{label:<25} | {mass_total/1e23:15.4f} | {mass_err:+8.3f}% | "
        f"{res['I_factor']:8.5f} | {i_err:+7.3f}% | {res['rho'][0]:14.1f} | {res['P'][0]/1e9:10.2f}"
    )

temp_colors = {
    "min core temp (1900 K)": "navy",
    "mean core temp (2100 K)": "darkorange",
    "max core temp (2400 K)": "teal",
}

depth_cmb = (observed_radius - r_core) / 1e3
depth_mcb = (observed_radius - r_mantle) / 1e3


fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)

# left panel: temp
for label, res in model2_results.items():
    axs[0].plot(res["T"], depth, color=temp_colors[label], linewidth=2, label=label)

axs[0].axhline(depth_cmb, color="gray", linestyle=":", linewidth=1.1, alpha=0.8)
axs[0].axhline(depth_mcb, color="brown", linestyle=":", linewidth=1.1, alpha=0.8)
axs[0].set_xlabel("Temperature $T$ [K]")
axs[0].set_ylabel("depth [km]")
axs[0].set_title("Temperature Profile")
axs[0].grid(True, alpha=0.3)
axs[0].legend(loc="lower left", fontsize=8.5, frameon=True)

# right panel:  density, gravity, pressure 
ax_top = combined_plot(axs[1])

# plot Model 1 baseline
ax_top.plot(rho / 1e3, depth, color="dimgray", linestyle="-", linewidth=1.5, alpha=0.75)
ax_top.plot(g, depth, color="dimgray", linestyle="--", linewidth=1.5, alpha=0.75)
axs[1].plot(P / 1e9, depth, color="dimgray", linestyle=":", linewidth=1.5, alpha=0.75)

for label, res in model2_results.items():
    c = temp_colors[label]
    ax_top.plot(res["rho"] / 1e3, depth, color=c, linestyle="-", linewidth=1.8)
    ax_top.plot(res["g"], depth, color=c, linestyle="--", linewidth=1.8)
    axs[1].plot(res["P"] / 1e9, depth, color=c, linestyle=":", linewidth=1.8)

model_handles = [
    Line2D([0], [0], color="dimgray", linestyle="-", linewidth=1.6, label="Model 1 (Homogeneous)"),
    *[Line2D([0], [0], color=c, linestyle="-", linewidth=2, label=lbl) for lbl, c in temp_colors.items()],
]
quantity_handles = [
    Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="density"),
    Line2D([0], [0], color="black", linestyle="--", linewidth=1.8, label="gravity"),
    Line2D([0], [0], color="black", linestyle=":", linewidth=1.8, label="pressure"),
]

leg1 = axs[1].legend(handles=model_handles, title="Model / Scenario", loc="upper right", fontsize=8, frameon=True)
axs[1].add_artist(leg1)
axs[1].legend(handles=quantity_handles, title="Profile", loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=8, frameon=True)

plt.tight_layout()
plt.show()



# 6) Construct profiles of the pressure, gravity, density, chosen composition, and temperature for the three thermal scenarios. 
# Iterate such that model 2 fits to the observed: Mass, Radius, and Moment of Inertia

def fit_model2_to_observations(r, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface, rho0_crust):
    n_pts = len(r)

    # this is the same as solving for Model 1
    def error_function(rho0_guesses):
        rho0_c_guess, rho0_m_guess = rho0_guesses
        state = density_profile_model2(r, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface, rho0_c_guess, rho0_m_guess, rho0_crust)
        mass_err = (state["M"][n_pts - 1] - observed_mass) / observed_mass
        mom_err  = (state["I_factor"] - observed_mom_inertia) / observed_mom_inertia
        return [mass_err, mom_err]

    # x0 is the first guess for the two densities.
    # the 'root' function will start the 'error function' with x0 as my first guess
    # based on the calculated errors, the 'root' function will tweak the values of the densities and recalculate, until we get a pair of densities that gives error 0
    solution = root(error_function, x0=[6000.0, 3226.0], tol=1.0e-7)
    rho0_c_fit, rho0_m_fit = solution.x[0], solution.x[1]

    return density_profile_model2(r, r_core, r_mantle, r_crust, T_center, T_mcb, T_surface, rho0_c_fit, rho0_m_fit, rho0_crust)


fitted_model2_results = {}

print("MODEL 2: FIT TO OBSERVATIONS (MASS, RADIUS, I/MR^2)")
print(
    f"{'Thermal Scenario':<25} | {'rho0_core':>10} | {'rho0_mantle':>11} | "
    f"{'R (km)':>8} | {'Mass (10^23 kg)':>15} | {'I/MR^2':>8} | {'T_CMB (K)':>9} | {'P(0) (GPa)':>10}"
)
print("-" * 116)

for label, T_c in core_temp_cases.items():
    res = fit_model2_to_observations(r, r_core, r_mantle, r_crust, T_c, T_mcb, T_surface, rho0_crust_fixed)
    fitted_model2_results[label] = res

    print(
        f"{label:<25} | {res['rho0_core']:10.1f} | {res['rho0_mantle']:11.1f} | "
        f"{r[n - 1]/1e3:8.1f} | {res['M'][n - 1]/1e23:15.4f} | {res['I_factor']:8.5f} | "
        f"{res['T_cmb']:9.1f} | {res['P'][0]/1e9:10.2f}"
    )


fig, axs = plt.subplots(1, 3, figsize=(15.5, 5.6), sharey=True)

# panel 1: composition & fitted reference density 
axs[0].axhspan(depth_cmb, observed_radius / 1e3, color="#d95f02", alpha=0.12)
axs[0].axhspan(depth_mcb, depth_cmb, color="#1b9e77", alpha=0.10)
axs[0].axhspan(0.0, depth_mcb, color="#7570b3", alpha=0.16)

axs[0].text(4050, 2550, "CORE: Liquid Fe-Ni-S", fontsize=8.5, fontweight="bold", color="#8c3b00")
axs[0].text(4050, 850, "MANTLE: Fe-rich silicate", fontsize=8.5, fontweight="bold", color="#0e5a43")
axs[0].text(5050, 180, "CRUST: Basalt", fontsize=8.0, fontweight="bold", color="#454175")

for label, res in fitted_model2_results.items():
    axs[0].plot(res["rho0_profile"], depth, color=temp_colors[label], linewidth=2, label=label)

axs[0].set_xlim(2500, 6000)
axs[0].set_xlabel("Ref. Density $\\rho_0$ [kg/m$^3$]")
axs[0].set_ylabel("depth [km]")
axs[0].set_title("Composition & Fitted $\\rho_0$")
axs[0].grid(True, alpha=0.3)

# panel 2: temperature profile
for label, res in fitted_model2_results.items():
    axs[1].plot(res["T"], depth, color=temp_colors[label], linewidth=2, label=label)

axs[1].set_xlabel("Temperature $T$ [K]")
axs[1].set_title("Temperature Profile")
axs[1].grid(True, alpha=0.3)
axs[1].legend(loc="lower left", fontsize=8.5, frameon=True)

for ax in (axs[0], axs[1]):
    ax.axhline(depth_cmb, color="gray", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.axhline(depth_mcb, color="brown", linestyle=":", linewidth=1.1, alpha=0.8)

# panel 3: density, gravity, and pressure + Model 1
ax_top = combined_plot(axs[2])

for label, res in fitted_model2_results.items():
    c = temp_colors[label]
    ax_top.plot(res["rho"] / 1e3, depth, color=c, linestyle="-", linewidth=2.0)
    ax_top.plot(res["g"], depth, color=c, linestyle="--", linewidth=2.0)
    axs[2].plot(res["P"] / 1e9, depth, color=c, linestyle=":", linewidth=2.0)

ax_top.plot(rho / 1e3, depth, color="black", linestyle="-", linewidth=1.5, alpha=0.85, zorder=5)
ax_top.plot(g, depth, color="black", linestyle="--", linewidth=1.5, alpha=0.85, zorder=5)
axs[2].plot(P / 1e9, depth, color="black", linestyle=":", linewidth=1.5, alpha=0.85, zorder=5)

fitted_model_handles = [
    Line2D([0], [0], color="black", linestyle="-", linewidth=1.6, label="Model 1 (Homogeneous)"),
    *[Line2D([0], [0], color=c, linestyle="-", linewidth=2, label=lbl) for lbl, c in temp_colors.items()],
]
leg2 = axs[2].legend(handles=fitted_model_handles, title="Model / Scenario", loc="upper right", fontsize=8, frameon=True)
axs[2].add_artist(leg2)
axs[2].legend(handles=quantity_handles, title="Profile", loc="center right", bbox_to_anchor=(1.0, 0.56), fontsize=8, frameon=True)

plt.tight_layout()
plt.show()


###########################
# MODEL 3

# MODEL 2 inputs:
# TEMPERATURES
# #  using mean temp
# T_center = 2100.0       # center K
# T_cmb    = 1900.0       # core-mantle boundary K
# T_mcb   = 450.0         # mantle-crust boundary / Base of the crust K
# T_surface   = 210.0     # surface K

# RADII
# # shell boundaries/ layer thicknesses, taken from papers (in meters)
# crust_thickness =  55.0 * 1000   # 50km (50000m) thick crust 
# r_core = 1835.0 * 1000                           # core radius: 1700.0 km
# r_mantle = observed_radius - crust_thickness  # mantle radius: 3339.5 km
# r_crust = observed_radius                     # crust radius (total radius): 3389.5 km
# observed_radius = 3396.0 * 1000   # m 
# r_core_range = np.linspace(1400.0e3, 1900.0e3, 50) #500km difference- > 50 steps for linspace -> ~10km increments

# COMPOSITIONS
# uncompressed reference density rho_0 (kg/m^3) and isothermal bulk modulus K (Pa)
# bcs of Martian core (Fe-Ni-S), mantle (Fe-rich peridotite), and crust (basalt)
# eos_params = {
#     "core":   {"rho_0": 6000.0, "K": 125.0e9, "alpha": core_shell["alpha"]},
#     "mantle": {"rho_0": 3226.0, "K": 128.0e9, "alpha": mantle_shell["alpha"]},
#     "crust":  {"rho_0": 2900.0, "K": 74.0e9,  "alpha": crust_shell["alpha"]},
# }


r_core_3 = 1835 * 1000 #m 
r_mantle_3 = 3341.0 * 1000 #m 
r_crust_3 = 3396.0 * 1000 #m 

T_cmb_3    = 1900.0       # core-mantle boundary K
T_mantle = 1675.0         # "mantle potential temperature in the range 1630 to 1720 K" (Khan 2021)
T_mcb_3   = 450.0         # mantle-crust boundary / Base of the crust K
T_surface_3   = 210.0     # surface K

# LITERATURE VALUES:
# Stahler 2021
# "We inferred a mean core density of 5.7 to 6.3 grams per cubic centimeter, which requires a substantial complement of light elements dissolved in the iron-nickel core"
# "As a preliminary observation, our results can be construed as pointing to an Fe-Ni core that is composed of, in order of abundance, S (10 to 15 wt %), O (<5 wt %), and H and C (<1 wt % level)(38)." 
# "Although such O, H, and C contents represent upper limits, they serve to emphasize the need for light elements in Mars’ core"
core_comp = Composition({"Fe": 80.5, "Ni": 5.0, "S": 12.0, "O": 2.0, "H": 0.5}, "weight")
core_atomic = dict(core_comp.atomic_composition)
n_atoms = sum(core_atomic.values())
core_atomic = {el: n / n_atoms for el, n in core_atomic.items()}
liq_iron = minerals.other.liquid_iron()
core_params = liq_iron.params.copy()
core_params["name"] = "Liquid Fe-Ni-S-O-H core"
core_params["formula"] = core_atomic
core_params["molar_mass"] = formula_mass(core_atomic)
core_composition = Mineral(params=core_params)



# LITERATURE VALUES
# Stahler 2021
# "distinct increase around 1050-km depth, equivalent to the 410-km seismic discontinuity in Earth’s mantle that marks the onset of the mantle transition zone, where the dominant upper mantle mineral olivine transforms to wadsleyite."
# "The CMB occurs between 1520- and 1600-km depth, corresponding to CMB pressures of 18 to 19 GPa and temperatures in the range of ~1900 to 2000 K."
# "These conditions are unfavorable for the stabilization of bridgmanite and imply that the lower mantle of Mars is mineralogically comparable to Earth’s mantle transition zone"

# Khan 2021
# "an initially relatively cold state (mantle potential temperature in the range 1630 to 1720 K)"

# Shuying Yang 2024 - Mineralogy of the Martian mantle inferred from bulk chemical compositions
# "within a pressure range of 2–5 GPa. The pMELTS results align with experimental data and calculations from another thermodynamic program (Perple_X/stx11). Mineral modes from compositional models based on Martian meteorite geochemistry show relatively consistent abundances modes (olivine: 48–56 wt%, orthopyroxene: 20–25 wt%, clinopyroxene: 15–17 wt%, garnet: 6–9 wt%)." 
# "bulk Magnesium number Mg# ~= 0.75"

# Normalized midpoints: olivine 53.1 wt%, orthopyroxene 23.0 wt%, clinopyroxene 16.3 wt%, garnet 7.6 wt% (at Mg# ~ 0.75)
mantle_composition = Composite(
    phases=[
        minerals.SLB_2011.forsterite(),
        minerals.SLB_2011.fayalite(),
        minerals.SLB_2011.enstatite(),
        minerals.SLB_2011.diopside(),
        minerals.SLB_2011.hedenbergite(),
        minerals.SLB_2011.pyrope(),
        minerals.SLB_2011.almandine(),
    ],
    fractions=[
        0.341, 0.190,  # Olivine (53.1 wt%)
        0.230,         # Orthopyroxene (23.0 wt%)
        0.122, 0.041,  # Clinopyroxene (16.3 wt%)
        0.057, 0.019,  # Garnet (7.6 wt%)
    ],
    fraction_type="mass",
)



# LITERATURE VALUES
# McLennan 2026 Composition of the Martian Crust and Its Relationship to the Martian Mantle: A Post‐InSight View
# Table 16 - http://jupiter.ethz.ch/~akhan/amir/Publications_files/McLennan_etal_RoG26.pdf

# CIPW norm — Plagioclase 37.2 wt% (An 34.7%), Hypersthene 20.1 wt%, Olivine 18.5 wt% (Fo 49.7%), Diopside 13.2 wt% (normalized to 100 wt% across major silicates)
crust_composition = Composite(
    phases=[
        minerals.SLB_2011.anorthite(),
        minerals.SLB_2011.albite(),
        minerals.SLB_2011.enstatite(),
        minerals.SLB_2011.ferrosilite(),
        minerals.SLB_2011.forsterite(),
        minerals.SLB_2011.fayalite(),
        minerals.SLB_2011.diopside(),
    ],
    fractions=[
        0.347 * 0.418, 0.653 * 0.418,  # Plagioclase (41.8 wt%, An35)
        0.500 * 0.226, 0.500 * 0.226,  # Hypersthene / Opx (22.6 wt%)
        0.497 * 0.208, 0.503 * 0.208,  # Olivine (20.8 wt%, Fo50)
        0.148,                         # Diopside / Cpx (14.8 wt%)
    ],
    fraction_type="mass",
)

def model_3(r_core_parameter):
    # core layer
    r_core_layer = np.linspace(0.0, r_core_parameter, 200)
    core_layer = Layer("Core", radii=r_core_layer) 
    core_layer.set_material(core_composition)
    core_layer.set_temperature_mode("adiabatic", temperature_top=T_cmb_3)   # using core temperature/ CMB temperature from Model 2                        


    # mantle layer - top TBL, adiabatic inside, bottom TBL (TBLs are conductive so temp. changes linearly using eq. from Model 2)
    r_mantle_layer = np.linspace(r_core_parameter, r_mantle_3, 250)
    mantle_layer = Layer("Mantle", radii=r_mantle_layer)
    mantle_layer.set_material(mantle_composition)


    # DIFFERENT FROM MODEL 2
    # top TBL drops from ~1675 K to 450 K (1225 K); bottom TBL jumps ~100 K to 1900 K
    # the temp drop occurs across the upper crust (T_top ~ 1225K), leaving ~100K jump at the CMB
    dT_top_tbl = T_mantle - T_mcb_3
    dT_bot_tbl = 100.0
    dT_total_tbl = dT_top_tbl + dT_bot_tbl

    tbl_perturbation = BoundaryLayerPerturbation(
        radius_bottom=r_core_parameter,
        radius_top=r_mantle_3,
        rayleigh_number=mantle_shell["Ra"],
        temperature_change=dT_total_tbl,
        boundary_layer_ratio=dT_top_tbl / dT_bot_tbl,
    )

    mantle_layer.set_temperature_mode(
        "perturbed-adiabatic",
        temperatures=tbl_perturbation.temperature(r_mantle_layer),
        temperature_top=T_mcb_3,
    )

    # crust layer
    r_crust_layer = np.linspace(r_mantle_3, r_crust_3, 30)
    crust_layer = Layer("Crust", radii=r_crust_layer)
    crust_layer.set_material(crust_composition)
    crust_layer.set_temperature_mode("user-defined", temperatures=np.linspace(T_mcb_3, T_surface_3, 30))  # linear conductive temp. model, evenly spaced from r_mantle and r_crust(=total radius), with temps. going from T_MCB to T_surface



    model3 = Planet("Model3", [core_layer, mantle_layer, crust_layer], verbose=False)
    model3.make()
    return model3

print("\nStarting Model 3 ...", flush=True)
iter_count = [0]
# fit r_core: vary 1 param to minimize the least-squares error between mass and MoI
# restrict the core range to 1400-1900, same as Model 2

def misfit_m3(r_core_try):
    iter_count[0] += 1
    m3 = model_3(r_core_try)
    err_m = (m3.mass - observed_mass) / observed_mass
    err_i = (m3.moment_of_inertia_factor - observed_mom_inertia) / observed_mom_inertia
    misfit = err_m**2 + err_i**2
    print(
        f"[Iter {iter_count[0]:2d}] r_core = {r_core_try/1e3:7.2f} km | "
        f"Mass Err = {err_m*100:+6.3f}% | I/MR^2 Err = {err_i*100:+6.3f}% | "
        f"Misfit = {misfit:.3e}",
        flush=True,
    )
    return misfit

opt_res = minimize_scalar(misfit_m3, bounds=(1400.0e3, 1950.0e3), method="bounded", options={"xatol": 100.0})
r_core_3_fitted = opt_res.x
mars_m3 = model_3(r_core_3_fitted)

print("MODEL 3: FIT r_core TO OBSERVATIONS")
print(f"Fitted r_core:  {r_core_3_fitted/1e3:.1f} km")
print(f"Mass:           {mars_m3.mass:.4e} kg (Observed: {observed_mass:.4e} kg | Err: {(mars_m3.mass - observed_mass)/observed_mass*100:+.3f}%)")
print(f"I / MR^2:       {mars_m3.moment_of_inertia_factor:.5f} (Observed: {observed_mom_inertia:.5f} | Err: {(mars_m3.moment_of_inertia_factor - observed_mom_inertia)/observed_mom_inertia*100:+.3f}%)")
print(f"P_center:       {mars_m3.pressure[0]/1e9:.2f} GPa | P_CMB: {mars_m3.layers[0].pressure[-1]/1e9:.2f} GPa")
print(f"Mean core rho:  {np.mean(mars_m3.layers[0].density):.1f} kg/m^3")

depth_m3 = mars_m3.depth / 1e3
depth_cmb_m3 = (observed_radius - r_core_3_fitted) / 1e3

m2_mean = fitted_model2_results["mean core temp (2100 K)"]

fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.5), sharey=True)

# left panel: temperature
axs[0].plot(m2_mean["T"], depth, color="darkorange", linestyle="--", linewidth=1.8, label="Model 2")
axs[0].plot(mars_m3.temperature, depth_m3, color="crimson", linestyle="-", linewidth=2.2, label="Model 3")

axs[0].axhline(depth_cmb_m3, color="gray", linestyle=":", linewidth=1.1, alpha=0.85, label=f"CMB ({r_core_3_fitted/1e3:.0f} km)")
axs[0].axhline(depth_mcb, color="brown", linestyle=":", linewidth=1.1, alpha=0.85, label="MCB (3341 km)")
axs[0].set_xlabel("Temperature $T$ [K]")
axs[0].set_ylabel("depth [km]")
axs[0].set_title("Temperature Profile")
axs[0].grid(True, alpha=0.3)
axs[0].legend(loc="lower left", fontsize=8.5, frameon=True)

# right panel:  density, gravity, and pressure
ax_top = combined_plot(axs[1])

# model 1
ax_top.plot(rho / 1e3, depth, color="dimgray", linestyle="-", linewidth=1.4, alpha=0.7)
ax_top.plot(g, depth, color="dimgray", linestyle="--", linewidth=1.4, alpha=0.7)
axs[1].plot(P / 1e9, depth, color="dimgray", linestyle=":", linewidth=1.4, alpha=0.7)

# model 2
ax_top.plot(m2_mean["rho"] / 1e3, depth, color="darkorange", linestyle="-", linewidth=1.8)
ax_top.plot(m2_mean["g"], depth, color="darkorange", linestyle="--", linewidth=1.8)
axs[1].plot(m2_mean["P"] / 1e9, depth, color="darkorange", linestyle=":", linewidth=1.8)

# model 3
ax_top.plot(mars_m3.density / 1e3, depth_m3, color="crimson", linestyle="-", linewidth=2.2)
ax_top.plot(mars_m3.gravity, depth_m3, color="crimson", linestyle="--", linewidth=2.2)
axs[1].plot(mars_m3.pressure / 1e9, depth_m3, color="crimson", linestyle=":", linewidth=2.2)

model_handles = [
    Line2D([0], [0], color="dimgray", linestyle="-", linewidth=1.5, label="Model 1"),
    Line2D([0], [0], color="darkorange", linestyle="-", linewidth=1.8, label="Model 2"),
    Line2D([0], [0], color="crimson", linestyle="-", linewidth=2.2, label="Model 3"),
]
quantity_handles = [
    Line2D([0], [0], color="black", linestyle="-", linewidth=1.8, label="density"),
    Line2D([0], [0], color="black", linestyle="--", linewidth=1.8, label="gravity"),
    Line2D([0], [0], color="black", linestyle=":", linewidth=1.8, label="pressure"),
]

leg1 = axs[1].legend(handles=model_handles, title="Model", loc="upper right", fontsize=8.5, frameon=True)
axs[1].add_artist(leg1)
axs[1].legend(handles=quantity_handles, title="Profile", loc="center right", bbox_to_anchor=(1.0, 0.58), fontsize=8.5, frameon=True)

plt.tight_layout()
plt.show()