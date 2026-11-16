// ---- Parameters ----
l0 = 1.0;
L = l0; W = l0;

// number of divisions
nx = 2;
ny = 2;

// =========================
// Points 
// =========================
Point(1) = {0, 0, 0, 1.0};
Point(2) = {L, 0, 0, 1.0};
Point(3) = {L, W, 0, 1.0};
Point(4) = {0, W, 0, 1.0};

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
// structured surface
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