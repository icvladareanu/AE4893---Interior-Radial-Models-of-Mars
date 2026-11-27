# AE4893 – Interior Radial Models of Mars

This repository contains the implementation of three 1D radial interior models of Mars, developed as part of the **AE4893 – Physics of Planetary Interiors** course at TU Delft.

The models increase in physical complexity from a three-layer homogeneous density model (Model 1), to a coupled thermal and equation-of-state model (Model 2), to a thermodynamic mineralogical model in BurnMan (Model 3):

1. **Model 1 – Homogeneous density model:** A three-layer model consisting of a core, mantle, and crust, each with constant density. The model calculates the radial distributions of mass, pressure, gravity, and normalized moment of inertia.
2. **Model 2 – Thermal and equation-of-state model:** Extends the first model by incorporating temperature- and pressure-dependent density, as well as conductive and convective heat-transfer regimes per spherical shell.
3. **Model 3 – Mineralogical model:** Uses the BurnMan thermodynamic modelling toolkit to calculate the properties of the planetary layers based on their mineralogical compositions and thermodynamic behaviour.

## Requirements

- Python 3.12
- NumPy
- SciPy
- Matplotlib
- BurnMan 2.1.0

## Installation

First, clone the repository (replace `YOUR-USERNAME` with your GitHub username):

```bash
git clone https://github.com/YOUR-USERNAME/AE4893---Interior-Radial-Models-of-Mars.git
cd AE4893---Interior-Radial-Models-of-Mars
```

Create a virtual environment and install the required dependencies using one of the options below.

### Option 1: Visual Studio Code

1. Open Visual Studio Code and use **File → Open Folder** to open the cloned repository folder.
2. Open the integrated terminal using **Terminal → New Terminal**.
3. Create a virtual environment using Python 3.12:
   ```powershell
   py -3.12 -m venv .venv
   ```
4. Activate the environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If activation is successful, `(.venv)` should appear at the beginning of the terminal prompt. If PowerShell prevents script execution, temporarily allow activation scripts for the current terminal session and retry:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
   ```
5. Select the Python interpreter in VS Code:
   - Press `Ctrl + Shift + P` to open the Command Palette.
   - Search for **Python: Select Interpreter** and select the interpreter inside the project's `.venv` folder:
```text
.venv\Scripts\python.exe
```
   This ensures that VS Code uses the same Python environment as the integrated terminal when running the script.
6. With the virtual environment activated in the VS Code terminal, install and verify the required packages:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   python -c "import numpy, scipy, matplotlib, burnman; print('All packages imported successfully.')"
   ```

### Option 2: Windows PowerShell

1. Open PowerShell, navigate to your projects directory, and clone the repository:
   ```powershell
   cd "C:\path\to\your\projects"
   git clone https://github.com/YOUR-USERNAME/AE4893---Interior-Radial-Models-of-Mars.git
   cd AE4893---Interior-Radial-Models-of-Mars
   ```
2. Create and activate a virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   *(If activation is blocked by the execution policy, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process` and try again.)*
3. Install the dependencies:
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

### Option 3: Windows Command Prompt (CMD)

1. Open Command Prompt, navigate to your projects directory, and clone the repository:
   ```cmd
   cd C:\path\to\your\projects
   git clone https://github.com/YOUR-USERNAME/AE4893---Interior-Radial-Models-of-Mars.git
   cd AE4893---Interior-Radial-Models-of-Mars
   ```
2. Create and activate a virtual environment:
   ```cmd
   py -3.12 -m venv .venv
   .venv\Scripts\activate.bat
   ```
3. Install the dependencies:
   ```cmd
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

### Option 4: macOS / Linux

1. Open a terminal, navigate to your projects directory, and clone the repository:
   ```bash
   cd /path/to/your/projects
   git clone https://github.com/YOUR-USERNAME/AE4893---Interior-Radial-Models-of-Mars.git
   cd AE4893---Interior-Radial-Models-of-Mars
   ```
2. Create and activate a virtual environment using Python 3.12:
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```
3. Install the dependencies:
   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

## Running the Models

Open `build-mars-models.py` in your preferred Python editor or terminal environment. With the virtual environment activated, execute the script:

```bash
python build-mars-models.py
```

The script executes all three models and generates plots of the resulting planetary interior properties.

> **Note:** Model 3 has a long running time with the current configuration (~2–3 hours). For faster convergence, use a coarser grid (`100` / `120` / `20` points) and change `options={"xatol": 100.0}` to a larger tolerance (e.g., `5e3`).

## Course

**AE4893 – Physics of Planetary Interiors**  
Delft University of Technology (TU Delft)
