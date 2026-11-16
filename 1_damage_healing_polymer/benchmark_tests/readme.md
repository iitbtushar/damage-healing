# Developed using dolfinx:v0.10.0-r1 on Docker
1. Install Docker desktop: 
    windows: https://docs.docker.com/desktop/setup/install/windows-install/
    mac: https://docs.docker.com/desktop/setup/install/mac-install/
2. Generate mesh using gmsh: 
    cd mesh; gmsh mesh.geo -2 -o mesh.msh
3. Open terminal (or windows powershell), go to the working directory where codes are located. Then enter the following: 
    docker run -v $(pwd):/root/ -w /root/ -it dolfinx/dolfinx:v0.10.0-r1
    python3 filename.py
    mpirun -np 4 python3 filename.py
4. Postprocessing:
    Install Paraview. Open output/main.bp to see graphical output.
    Write a a few python scripts to generate line plots from the text data stored in output/main.log.