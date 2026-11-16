// ======================================
// GEOMETRIC PARAMETERS 
// ======================================
L         = 92.0;     // total length of the specimen
Hl        = 61 / 2.;     // height of the specimen (left)
Hr        = 76.2 / 2.;   // height of the specimen (right)
Wl        = 25.4;     // length of the left segment
// hole
R         = 6.35;     // hole radius
xHole     = 12.7;     // hole center x
yHole     = 14.0;     // hole center y (offset from symmetry axis)
// notch
Wnotch    = 31.75;    // x-distance from left edge to start of notch
Wmouth    = Wnotch/20.;   // half-thickness of the notch mouth opening (slot)
rf        = 3.2;      // fillet radius
slantTheta  = 21.8 * Pi/180; // slant angle from horizontal
xGroove = 25; // length of groove
// crack
xCrackStart = Wnotch + Wmouth*Tan(60 * Pi/180); // crack mouth 
y7 = Hr - (L - Wl) * Tan(slantTheta); // y-coordinate of pt7

// refinement region
l0 = 0.05; // length scale
Hcrack = 5*l0;
// Lcrack = 0.1*(L - xCrackStart); // 200*l0;
Lcrack = (xGroove + Hcrack);
Lrefine_crack_min = 0.5*Wmouth; Lrefine_crack_max = 3*Wmouth;
// mesh
hh = l0/10.; h = R/5; h1 = h/10;


// ======================================
// POINTS
// ======================================
Point(1)  = {0,         Wmouth,   0, h};   // top of notch mouth at left edge
Point(2)  = {Wnotch,    Wmouth,   0, h};   // upper lip of notch mouth
Point(3)  = {xCrackStart, 0,      0, h};   // notch root (on symmetry axis)
Point(4)  = {xCrackStart + Lcrack, 0,        0, h};   // crack tip
Point(5)  = {L,         0,        0, h};   // bottom-right of upper half
Point(6)  = {L,         Hr,    0, h};   // top-right corner
Point(7)  = {Wl,        y7,    0, h};   // sharp re-entrant corner
Point(8)  = {Wl,        Hl,    0, h};   // top of vertical edge above corner
Point(9)  = {Wl/2,      Hl,    0, h};   // top step
Point(10) = {0,         Hl,    0, h};   // top-left corner

// FILLET 
dx = L - Wl;  dy = Hr - y7;
slen = Sqrt(dx*dx + dy*dy);
ux = dx/slen;   uy = dy/slen;
nsx = -uy;      nsy = ux;
cx = Wl + rf;
tprm = (cx - (Wl + rf*nsx)) / ux;
cy = (y7 + rf*nsy) + tprm*uy;
px = cx - Wl;  py = cy - y7;
proj = px*ux + py*uy;
Point(11) = {Wl + proj*ux, y7 + proj*uy, 0, h};  // tangency on slant
Point(12) = {Wl, cy, 0, h};                   // tangency on vertical edge
Point(13) = {cx, cy, 0, h};                   // fillet center

// refinement
Point(17)  = {xCrackStart-Hcrack/Tan(Pi/6.), Hcrack,      0, h};   // notch root (on symmetry axis)
Point(18)  = {xCrackStart + Lcrack, Hcrack,        0, h};   // crack tip

// HOLE
Theta = Pi/2 - 2/180*Pi; // decide the contact region
Point(14) = {xHole, yHole, 0, h};
Point(15) = {xHole + R, yHole, 0, h};
Point(16) = {xHole - R, yHole, 0, h};
Point(20) = {xHole, yHole-R, 0, h};
Point(21) = {xHole + R*Cos(Theta), yHole + R*Sin(Theta), 0, h};
Point(22) = {xHole + R*Cos(Pi-Theta), yHole + R*Sin(Pi-Theta), 0, h};

Point(19) = {0, yHole, 0, h};


// ======================================
// CURVES
// ======================================
Line(1)  = {1,2};
Line(2)  = {2,17};
Line(3)  = {3,4};
Line(4)  = {4,5};
Line(5)  = {5,6};
Line(6)  = {6,11};
Circle(7) = {11,13,12};
Line(8)  = {12,8};
Line(9)  = {8,9};
Line(10) = {9,10};
Line(11) = {10,19};

Circle(12) = {15,14,21};
Circle(13) = {21,14,22};
Circle(14) = {22,14,16};
Circle(15) = {16,14,20};
Circle(16) = {20,14,15};

Line(17) = {17, 3};
Line(18) = {17, 18};
Line(19) = {18, 4};
Line(20) = {15, 12};
Line(21) = {11, 2};
Line(22) = {19, 1};
Line(23) = {16, 19};

// ======================================
// SURFACES
// ======================================
//+
Curve Loop(1) = {12, 13, 14, 23, -11, -10, -9, -8, -20};
//+
Plane Surface(1) = {1};
//+
Curve Loop(2) = {15, 16, 20, -7, 21, -1, -22, -23};
//+
Plane Surface(2) = {2};
//+
Curve Loop(3) = {21, 2, 18, 19, 4, 5, 6};
//+
Plane Surface(3) = {3};
//+
Curve Loop(4) = {18, 19, -3, -17};
//+
Plane Surface(4) = {4};

// =========================
// Mesh
// =========================
//Recombine Surface{1,2,3,4};//T3->T4
// Fine mesh
Field[1] = Constant; // id=1; type ="constant"
Field[1].SurfacesList = {4}; // where
Field[1].VIn = hh; // element size
// Coarse mesh
Field[2] = Constant;
Field[2].SurfacesList = {1,2,3};
Field[2].VIn = h;

// near crack refinement
Field[3] = Distance;
Field[3].CurvesList = { 18 };
Field[3].Sampling = 500;
Field[4] = Threshold;
Field[4].InField = 3;
Field[4].SizeMin = h1;
Field[4].SizeMax = h;
Field[4].DistMin = Lrefine_crack_min;
Field[4].DistMax = Lrefine_crack_max;

// Hole
Field[5] = Distance;
Field[5].CurvesList = { 12,13,14,15,16 };
Field[5].Sampling = 20;
Field[6] = Threshold;
Field[6].InField = 5;
Field[6].SizeMin = h1;
Field[6].SizeMax = h;
Field[6].DistMin = 0;
Field[6].DistMax = R;

// Loading area refinement
Field[7] = Distance;
Field[7].CurvesList = { 13 };
Field[7].Sampling = 50;
Field[8] = Threshold;
Field[8].InField = 7;
Field[8].SizeMin = h1/2;
Field[8].SizeMax = h;
Field[8].DistMin = R/10;
Field[8].DistMax = R;

// Combine fields -------
// Min = take the minimum value from all listed fields
// mesh size = min(Field[1], Field[2], ...)
Field[101] = Min;
Field[101].FieldsList = {1,2,4,6,8};
Background Field = 101; 
Mesh.CharacteristicLengthExtendFromBoundary = 0; // Prevent boundary influence
Mesh.ElementOrder = 1;//linear/quadratic mesh

// =========================
// Physical groups
// =========================
For i In {1:23}
  Physical Curve(i) = {i};
EndFor

For i In {1:4}
  Physical Surface(i) = {i};
EndFor
