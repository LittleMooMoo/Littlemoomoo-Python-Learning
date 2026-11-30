syms qh lh real;
syms qt lt real;
syms qs ls real;
syms x y z real;

T_hip = @(qh)[1,    0,    0,      0;
        0,cos(qh),-sin(qh),lh*cos(qh);
        0,sin(qh),cos(qh),lh*sin(qh);
        0,    0,      0,      1];

T_thigh = @(qt)[cos(qt), 0, sin(qt),lt*sin(qt);
        0,      1,      0,      0;
        -sin(qt),0,cos(qt),lt*cos(qt);
        0,       0,     0,      1];

T_shank = @(qs)[cos(qs), 0, sin(qs),ls*sin(qs);
        0,       1,     0,      0;
        -sin(qs),0,cos(qs),ls*cos(qs);
        0,       0,     0,      1];

T_FK = simplify(T_hip(qh)*T_thigh(qt)*T_shank(qs));
foot_pos = T_FK(1:3,4);
disp("Forward Kinematic Vector: ")
disp(foot_pos);
disp([]);
% Evaluate your transform functions.
T01 = T_hip(qh);
T12 = T_thigh(qt);
T23 = T_shank(qs);

% Extract the 3-by-3 rotation blocks.
R_0     = sym(eye(3));
R_hip   = T01(1:3, 1:3);
R_thigh = T12(1:3, 1:3);
R_shank = T23(1:3, 1:3);
% hip 
hip_axis1 = [1;0;0];
thigh_axis2 = [0;1;0];
shank_axix3 = [0;1;0];

hip_axis0 = R_0 * hip_axis1;
thigh_axis0 = R_hip * thigh_axis2;
shank_axis0 = R_hip*R_thigh*shank_axix3;


hip_joint_pos = [0;0;0];
d01 = T_hip(qh);
d02 = T_hip(qh)*T_thigh(qt);

thigh_joint_pos0 = d01(1:3,4);
shank_joint_pos0 = d02(1:3,4);

J1 = cross(hip_axis0, foot_pos-hip_joint_pos);
J2 = cross(thigh_axis0,foot_pos-thigh_joint_pos0);
J3 = cross(shank_axis0,foot_pos-shank_joint_pos0);

Jacobian = @(qh,qt,qs)[J1,J2,J3];

disp("Jacobian Matrix: ");
disp(simplify(Jacobian(qh,qt,qs)));