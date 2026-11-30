function Jacobian = forwardJacobian(joint_angle,leg_config)
qh = joint_angle(1);
qt = joint_angle(2);
qs = joint_angle(3);
lh = leg_config(1);
lt = leg_config(2);
ls = leg_config(3);
T_hip = [1,    0,    0,      0;
    0,cos(qh),-sin(qh),lh*cos(qh);
    0,sin(qh),cos(qh),lh*sin(qh);
    0,    0,      0,      1];

T_thigh = [cos(qt), 0, sin(qt),lt*sin(qt);
    0,      1,      0,      0;
    -sin(qt),0,cos(qt),lt*cos(qt);
    0,       0,     0,      1];

T_shank = [cos(qs), 0, sin(qs),ls*sin(qs);
    0,       1,     0,      0;
    -sin(qs),0,cos(qs),ls*cos(qs);
    0,       0,     0,      1];

T_FK = T_hip*T_thigh*T_shank;
foot_pos = T_FK(1:3,4);
% Extract the 3-by-3 rotation blocks.
R_0     = eye(3);
R_hip   = T_hip(1:3, 1:3);
R_thigh = T_thigh(1:3, 1:3);

% hip 
hip_axis1 = [1;0;0];
thigh_axis2 = [0;1;0];
shank_axix3 = [0;1;0];

hip_axis0 = R_0 * hip_axis1;
thigh_axis0 = R_hip * thigh_axis2;
shank_axis0 = R_hip*R_thigh*shank_axix3;


d00 = [0;0;0];
d01 = T_hip;
d02 = T_hip*T_thigh;

thigh_joint_pos0 = d01(1:3,4);
shank_joint_pos0 = d02(1:3,4);

J1 = cross(hip_axis0, foot_pos-d00);
J2 = cross(thigh_axis0,foot_pos-thigh_joint_pos0);
J3 = cross(shank_axis0,foot_pos-shank_joint_pos0);

Jacobian = [J1,J2,J3];
end
