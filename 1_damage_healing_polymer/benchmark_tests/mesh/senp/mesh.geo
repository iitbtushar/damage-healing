// ---- Parameters ----
l0 = 1.0; // length scale
R  = 50*l0; // domain 
r  = 3*l0; Lrefine = 10*l0; // refined region

// mesh size
lc  = 5*l0;   // refined char. length
lc2 = l0/40; lc1 = l0;


// =========================
// Points 
// =========================
Point(1)  = { 0,                0, 0, lc2};  
Point(2)  = {-R,                0, 0, lc1}; 
Point(3)  = { R,                r, 0, lc2}; 
Point(4)  = { R,                0, 0, lc2}; 
Point(5)  = { R,                R, 0, lc};
Point(6)  = {-R,                R, 0, lc};
Point(7)  = {-r,                0, 0, lc2};   
Point(8)  = { 0,                r, 0, lc2};  
Point(9)  = { Lrefine,          r, 0, lc2};   
Point(10) = { Lrefine,          0, 0, lc2};  
           

// =========================
// Lines 
// =========================
Line(1) = {2, 7};
//+
Line(2) = {7, 1};
//+
Line(3) = {1, 10};
//+
Line(4) = {10, 4};
//+
Line(5) = {4, 3};
//+
Line(6) = {3, 5};
//+
Line(7) = {5, 6};
//+
Line(8) = {6, 2};
//+
Line(9) = {1, 8};
//+
Line(10) = {8, 9};
//+
Line(11) = {9, 10};
//+
Line(12) = {9, 3};
//+
Circle(13) = {7, 1, 8};

// =========================
// Surfaces
// =========================
Curve Loop(1) = {13, -9, -2};
//+
Plane Surface(1) = {1};
//+
Curve Loop(2) = {10, 11, -3, 9};
//+
Plane Surface(2) = {2};
//+
Curve Loop(3) = {12, -5, -4, -11};
//+
Plane Surface(3) = {3};
//+
Curve Loop(4) = {8, 1, 13, 10, 12, 6, 7};
//+
Plane Surface(4) = {4};


// -------------------
//  Element type
// -------------------
//Recombine Surface{1,2,3,4};//T3->T4
//Mesh.ElementOrder = 2;//1: linear; 2 = quadratic
// Mesh.SecondOrderIncomplete=1;//Q9->Q8


// =========================
// Physical groups
// =========================
Physical Surface("all", 20) = {1,2,3,4};
Physical Curve("top", 101) = {7};
Physical Curve("symm", 102) = {3,4};
Physical Curve("neartip", 103) = {2};
For i In {1:13}
  Physical Curve(i) = {i};
EndFor
