// ---- Parameters ----
l0 = 1.0; // length scale
L  = 100*l0; W = 0.5*l0; // domain 

// mesh size
lc  = l0/4;   // char. length

// number of divisions
nx = Round(L/lc);
ny = 1;

// =========================
// Points 
// =========================
Point(1)  = { 0, 0, 0, lc};  
Point(2)  = { L, 0, 0, lc}; 
Point(3)  = { L, W, 0, lc}; 
Point(4)  = { 0, W, 0, lc}; 

// =========================
// Lines 
// =========================
Line(1) = {1, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};

// =========================
// Surface
// =========================
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

// =========================
// Transfinite (STRUCTURED)
// =========================
Transfinite Curve {1, 3} = nx + 1; // horizontal
Transfinite Curve {2, 4} = ny + 1; // vertical
Transfinite Surface {1};
Recombine Surface {1}; // quads instead of triangles

// -------------------
// Element type
// -------------------
Mesh.ElementOrder = 1;

// =========================
// Physical groups
// =========================
Physical Surface("all", 20) = {1};

For i In {1:4}
  Physical Curve(i) = {i};
EndFor